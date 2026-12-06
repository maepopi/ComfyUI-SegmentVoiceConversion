"""ComfyUI node "Segment Voice Conversion".

Converts only the spoken segments of an audio track to a target voice:

1. the generated track (e.g. the ``VAEDecodeAudio`` output of a video model such
   as MiniMax H3) and the target voice are written as ``.npy`` files into a
   temporary job folder;
2. models loaded by ComfyUI are unloaded (``free_vram``) so the converters get
   the VRAM;
3. ``runner/segment_vc.py`` runs in an external venv: Whisper finds the spoken
   words, only those segments (plus a margin) are converted by Seed-VC or
   Chatterbox VC (each in its own venv), then spliced back with crossfades;
4. outside those segments the track is bit-identical, so sobs, breaths or
   ambience from other characters never go through the converter.

Nothing is installed into ComfyUI's Python environment: the heavy dependencies
live in the venvs listed in ``config.json`` (created by ``install.sh``).
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import uuid
from pathlib import Path

import numpy as np
import torch

import comfy.model_management as mm
import folder_paths

log = logging.getLogger("SegmentVoiceConversion")
ROOT = Path(__file__).resolve().parent
RUNNER = ROOT / "runner"
CONFIG_PATH = ROOT / "config.json"
DEFAULT_METHODS = ["seedvc", "chatterboxvc"]


def load_config() -> dict | None:
    """Reads ``config.json`` (venv and model cache paths); ``None`` when install.sh has not been run yet."""
    if not CONFIG_PATH.exists():
        return None
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def require_config() -> dict:
    cfg = load_config()
    if cfg is None:
        raise RuntimeError(f"{CONFIG_PATH} not found: run install.sh in {ROOT} first (see README).")
    return cfg


def save_audio_npy(audio: dict, index: int, path: Path) -> int:
    """Writes item ``index`` of a ComfyUI AUDIO as ``.npy`` (channels x samples, float32)."""
    waveform = audio["waveform"][index].detach().float().cpu().numpy()
    np.save(path, waveform.astype(np.float32))
    return int(audio["sample_rate"])


def tail(path: Path, n: int = 40) -> str:
    """Last lines of a log file, for a readable error message in ComfyUI."""
    if not path.exists():
        return "(no log)"
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])


class SegmentVoiceConversion:
    """Converts only the spoken segments of a track to a target voice."""

    CATEGORY = "audio/voice conversion"
    FUNCTION = "convert"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    DESCRIPTION = ("Whisper finds the spoken segments, Seed-VC or Chatterbox VC converts them to the target voice, "
                   "the rest of the track (sobs, breaths, ambience) is left untouched.")

    @classmethod
    def INPUT_TYPES(cls):
        cfg = load_config()
        methods = list(cfg["methods"].keys()) if cfg else DEFAULT_METHODS
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "Track to fix (e.g. VAEDecodeAudio output)."}),
                "target_voice": ("AUDIO", {"tooltip": "Clean clip of the target voice, ideally 10-15 s."}),
                "method": (methods, {"default": methods[0],
                                     "tooltip": "seedvc = best similarity in our tests (GPL-3.0); "
                                                "chatterboxvc = MIT."}),
                "diffusion_steps": ("INT", {"default": 25, "min": 1, "max": 100,
                                            "tooltip": "Seed-VC only: more = closer to the target, slower."}),
                "inference_cfg_rate": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05,
                                                 "tooltip": "Seed-VC only."}),
                "language": ("STRING", {"default": "en",
                                        "tooltip": "Language forced on Whisper (e.g. en, fr). Empty = auto-detect."}),
                "whisper_model": (["large-v3", "medium", "small", "base"], {"default": "large-v3"}),
                "padding_ms": ("INT", {"default": 100, "min": 0, "max": 500,
                                       "tooltip": "Margin added around each detected word."}),
                "free_vram": ("BOOLEAN", {"default": True,
                                          "tooltip": "Unload ComfyUI models before converting (needed on 12 GB)."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
            },
            "optional": {
                "extra_segments": ("STRING", {"default": "", "multiline": False,
                                              "tooltip": "Extra segments to convert, in seconds, e.g. "
                                                         "\"1.2-2.0; 4.5-5.1\" (useful for whispers or 'shhh' "
                                                         "that Whisper does not transcribe)."}),
            },
        }

    def convert(self, audio, target_voice, method, diffusion_steps, inference_cfg_rate, language, whisper_model,
                padding_ms, free_vram, seed, extra_segments=""):
        cfg = require_config()
        job_dir = Path(folder_paths.get_temp_directory()) / "segment_vc" / uuid.uuid4().hex[:12]
        job_dir.mkdir(parents=True, exist_ok=True)

        if free_vram:
            log.info("Unloading ComfyUI models before voice conversion")
            mm.unload_all_models()
            mm.soft_empty_cache(True)

        target_sr = save_audio_npy(target_voice, 0, job_dir / "target.npy")
        outputs, reports = [], []
        for b in range(audio["waveform"].shape[0]):
            item_dir = job_dir / f"item{b:02d}"
            item_dir.mkdir(exist_ok=True)
            sr = save_audio_npy(audio, b, item_dir / "input.npy")
            job = {
                "input_npy": str(item_dir / "input.npy"), "sample_rate": sr,
                "target_npy": str(job_dir / "target.npy"), "target_sample_rate": target_sr,
                "out_npy": str(item_dir / "output.npy"), "report_json": str(item_dir / "report.json"),
                "work_dir": str(item_dir), "method": method, "diffusion_steps": int(diffusion_steps),
                "inference_cfg_rate": float(inference_cfg_rate), "language": language.strip() or None,
                "whisper_model": whisper_model, "whisper_download_root": cfg.get("whisper_download_root"),
                "pad_s": padding_ms / 1000.0, "extra_segments": extra_segments or "", "seed": int(seed),
                "method_cfg": cfg["methods"][method], "runner_dir": str(RUNNER),
            }
            job_path = item_dir / "job.json"
            job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
            self._run(cfg, job_path, item_dir / "runner.log")
            outputs.append(torch.from_numpy(np.load(item_dir / "output.npy")))
            reports.append(json.loads((item_dir / "report.json").read_text(encoding="utf-8")))

        report = self._format_report(reports, method, cfg)
        log.info("%s", report)
        return ({"waveform": torch.stack(outputs), "sample_rate": int(audio["sample_rate"])}, report)

    @staticmethod
    def _run(cfg: dict, job_path: Path, log_path: Path) -> None:
        """Runs the orchestrator in the external venv; raises a readable error on failure."""
        env = {**os.environ, **cfg.get("env", {}), "PYTHONUNBUFFERED": "1"}
        env.pop("PYTHONPATH", None)
        with open(log_path, "w", encoding="utf-8") as logf:
            proc = subprocess.run([cfg["orchestrator_python"], str(RUNNER / "segment_vc.py"), str(job_path)],
                                  env=env, stdout=logf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError(f"Segment Voice Conversion failed (log: {log_path})\n{tail(log_path)}")

    @staticmethod
    def _format_report(reports: list[dict], method: str, cfg: dict) -> str:
        m = cfg["methods"][method]
        lines = [f"Method: {m['label']} ({m['license']})"]
        for i, r in enumerate(reports):
            segs = ", ".join(f"{a:.2f}-{b:.2f} s" for a, b in r["segments"]) or "none"
            lines += [f"[{i}] Transcript: {r['transcript'] or '(empty)'}",
                      f"[{i}] Converted segments ({100 * r['modified_fraction']:.0f} % of the track): {segs}"]
            if r.get("warning"):
                lines.append(f"[{i}] Warning: {r['warning']}")
        return "\n".join(lines)


NODE_CLASS_MAPPINGS = {"SegmentVoiceConversion": SegmentVoiceConversion}
NODE_DISPLAY_NAME_MAPPINGS = {"SegmentVoiceConversion": "Segment Voice Conversion (Seed-VC / Chatterbox)"}
