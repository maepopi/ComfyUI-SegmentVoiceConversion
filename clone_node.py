"""ComfyUI node "Voice Clone TTS (Chatterbox)".

Speaks a text with the voice of a reference clip, using Chatterbox Multilingual (MIT) in its own venv, like the
converters of the Segment Voice Conversion node. Typical use: build the ``<Audio 1>`` reference of MiniMax H3 in
the target language, so that the generated character does not inherit the accent of a reference recorded in
another language.

Recipe that won our benchmark (French speech from an English-speaking reference): ``t3_model = v3``,
``cfg_weight = 0`` (the Chatterbox README trick against an inherited accent), ``exaggeration = 0.5``. The
cloned clip then goes into H3, and the Segment Voice Conversion node can restore the timbre afterwards.
"""
from __future__ import annotations

import json
import os
import subprocess
import uuid
from pathlib import Path

import numpy as np
import torch

import comfy.model_management as mm
import folder_paths

from .nodes import RUNNER, log, require_config, save_audio_npy, tail

# Languages of Chatterbox Multilingual (23).
LANGUAGES = ["fr", "en", "ar", "da", "de", "el", "es", "fi", "he", "hi", "it", "ja", "ko", "ms", "nl", "no", "pl",
             "pt", "ru", "sv", "sw", "tr", "zh"]
DEFAULT_TEXT = ("Je prends toujours le temps d'écouter les gens. Le soir, j'aime marcher au bord de l'eau, "
                "quand la ville devient silencieuse. Tu sais, chaque chose arrive en son temps.")


class VoiceCloneTTS:
    """Text-to-speech with the voice of a reference clip (Chatterbox Multilingual)."""

    CATEGORY = "audio/voice conversion"
    FUNCTION = "clone"
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "report")
    DESCRIPTION = ("Speaks the text with the voice of reference_audio (Chatterbox Multilingual, MIT). "
                   "cfg_weight = 0 removes most of the accent inherited from a reference in another language.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference_audio": ("AUDIO", {"tooltip": "Clean clip of the voice to clone, ideally 10-15 s."}),
                "text": ("STRING", {"default": DEFAULT_TEXT, "multiline": True,
                                    "tooltip": "Text to speak. For an H3 reference, 10-15 s of calm speech in "
                                               "the scene's language works best."}),
                "language": (LANGUAGES, {"default": "fr"}),
                "t3_model": (["v3", "v2"], {"default": "v3", "tooltip": "Chatterbox Multilingual model version."}),
                "cfg_weight": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                         "tooltip": "0 = least accent inherited from the reference (best when "
                                                    "the reference is in another language). Higher = closer "
                                                    "to the reference's delivery, accent included."}),
                "exaggeration": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.05,
                                           "tooltip": "Expressiveness. 0.25-0.3 = softer, 0.5 = neutral."}),
                "temperature": ("FLOAT", {"default": 0.8, "min": 0.05, "max": 2.0, "step": 0.05}),
                "seed": ("INT", {"default": 3, "min": 0, "max": 2**31 - 1,
                                 "tooltip": "Each seed is a different take: try a few and keep the best."}),
                "free_vram": ("BOOLEAN", {"default": True,
                                          "tooltip": "Unload ComfyUI models before cloning (needed on 12 GB)."}),
            },
        }

    def clone(self, reference_audio, text, language, t3_model, cfg_weight, exaggeration, temperature, seed,
              free_vram):
        cfg = require_config()
        tcfg = (cfg.get("tts") or {}).get("chatterbox")
        if not tcfg:
            raise RuntimeError("No 'tts.chatterbox' entry in config.json: run install.sh again (see README).")
        if not text.strip():
            raise RuntimeError("Voice Clone TTS: the text is empty.")
        job_dir = Path(folder_paths.get_temp_directory()) / "voice_clone" / uuid.uuid4().hex[:12]
        job_dir.mkdir(parents=True, exist_ok=True)
        if free_vram:
            log.info("Unloading ComfyUI models before voice cloning")
            mm.unload_all_models()
            mm.soft_empty_cache(True)

        ref_sr = save_audio_npy(reference_audio, 0, job_dir / "reference.npy")
        job = {"reference_npy": str(job_dir / "reference.npy"), "reference_sample_rate": ref_sr,
               "text": text.strip(), "language": language, "t3_model": t3_model, "cfg_weight": float(cfg_weight),
               "exaggeration": float(exaggeration), "temperature": float(temperature), "seed": int(seed),
               "out_npy": str(job_dir / "output.npy"), "report_json": str(job_dir / "report.json"),
               "work_dir": str(job_dir)}
        job_path = job_dir / "job.json"
        job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        self._run(cfg, tcfg, job_path, job_dir / "worker.log")

        rep = json.loads((job_dir / "report.json").read_text(encoding="utf-8"))
        waveform = torch.from_numpy(np.load(job_dir / "output.npy")).unsqueeze(0)  # (batch, channels, samples)
        report = (f"Chatterbox Multilingual {t3_model} ({tcfg['license']}), language {language}, cfg_weight "
                  f"{cfg_weight}, exaggeration {exaggeration}, seed {seed}: {rep['duration_s']} s of speech "
                  f"from a {rep['reference_s']} s reference")
        log.info("%s", report)
        return ({"waveform": waveform, "sample_rate": rep["sample_rate"]}, report)

    @staticmethod
    def _run(cfg: dict, tcfg: dict, job_path: Path, log_path: Path) -> None:
        """Runs the cloning worker in the Chatterbox venv; raises a readable error on failure."""
        env = {**os.environ, **cfg.get("env", {}), "PYTHONUNBUFFERED": "1"}
        env.pop("PYTHONPATH", None)
        with open(log_path, "w", encoding="utf-8") as logf:
            proc = subprocess.run([tcfg["python"], str(RUNNER / tcfg["worker"]), str(job_path)],
                                  cwd=str(RUNNER), env=env, stdout=logf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            raise RuntimeError(f"Voice Clone TTS failed (log: {log_path})\n{tail(log_path)}")


NODE_CLASS_MAPPINGS = {"VoiceCloneTTS": VoiceCloneTTS}
NODE_DISPLAY_NAME_MAPPINGS = {"VoiceCloneTTS": "Voice Clone TTS (Chatterbox)"}
