"""Segment-level conversion orchestrator (runs in the "whisper" venv: whisper, numpy, scipy, soundfile).

Usage: ``segment_vc.py job.json`` (written by the ComfyUI node).

1. Whisper (forced language, temperature 0) returns the time-stamped words of the track.
2. Each word is widened by ``pad_s``; touching intervals are merged.
   Manual segments (``extra_segments``) are added before merging.
3. Whisper is released, then the converter worker runs in its own venv. Seed-VC and Chatterbox clone a
   reference clip (``target_npy``); RVC uses a trained model instead (``rvc`` settings, no reference clip).
4. Each converted segment is put back in place: length fitted, loudness matched
   to the original, 20 ms crossfades. Outside the segments the track is untouched.
"""
from __future__ import annotations

import json
import logging
import random
import re
import subprocess
import sys
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("segment_vc")
FADE_S = 0.02
WHISPER_SR = 16000


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Resamples a mono signal (polyphase)."""
    if sr_in == sr_out:
        return x.astype(np.float32)
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def transcribe_words(mono: np.ndarray, sr: int, job: dict) -> tuple[str, list[dict]]:
    """Time-stamped words from Whisper; the model is released before returning."""
    import torch
    import whisper
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Loading straight to CUDA keeps the checkpoint and the model on the GPU at the same time (~9 GB for large-v3):
    # load on CPU, then move, so the peak stays at the model size.
    model = whisper.load_model(job["whisper_model"], device="cpu", download_root=job.get("whisper_download_root"))
    model = model.to(device)
    try:
        res = model.transcribe(resample(mono, sr, WHISPER_SR), language=job["language"], temperature=0.0,
                               word_timestamps=True, condition_on_previous_text=False, fp16=device == "cuda")
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    words = [w for seg in res.get("segments", []) for w in seg.get("words", [])]
    return res["text"].strip(), words


def parse_extra_segments(text: str) -> list[tuple[float, float]]:
    """"1.2-2.0; 4.5-5.1" -> [(1.2, 2.0), (4.5, 5.1)]; invalid entries are logged and skipped."""
    out = []
    for part in filter(None, (p.strip() for p in re.split(r"[;,\n]", text))):
        m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", part)
        if m and float(m.group(1)) < float(m.group(2)):
            out.append((float(m.group(1)), float(m.group(2))))
        else:
            log.warning("Ignoring manual segment: %r", part)
    return out


def merge_segments(spans: list[tuple[float, float]], pad_s: float, total_s: float) -> list[tuple[float, float]]:
    """Widens each interval by ``pad_s``, clamps it to the track and merges overlaps."""
    segs: list[list[float]] = []
    for a, b in sorted(spans):
        a, b = max(0.0, a - pad_s), min(total_s, b + pad_s)
        if segs and a <= segs[-1][1]:
            segs[-1][1] = max(segs[-1][1], b)
        else:
            segs.append([a, b])
    return [(a, b) for a, b in segs if b - a > 0.05]


def run_worker(job: dict, items: list[dict], target_wav: Path | None) -> None:
    """Runs the converter worker in its own venv (Seed-VC, Chatterbox VC or RVC)."""
    mcfg = job["method_cfg"]
    manifest = Path(job["work_dir"]) / "manifest.json"
    manifest.write_text(json.dumps({"target": str(target_wav) if target_wav else None, "items": items,
                                    "diffusion_steps": job["diffusion_steps"],
                                    "inference_cfg_rate": job["inference_cfg_rate"],
                                    "similarity_cfg_rate": job.get("similarity_cfg_rate", 0.7),
                                    "convert_style": job.get("convert_style", False),
                                    "rvc": job.get("rvc")}), encoding="utf-8")
    worker = Path(job["runner_dir"]) / mcfg["worker"]
    log.info("Converting %d segment(s) with %s", len(items), mcfg["label"])
    subprocess.run([mcfg["python"], str(worker), str(manifest)], cwd=mcfg.get("cwd") or job["runner_dir"], check=True)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def splice(track: np.ndarray, sr: int, segs: list, converted: list[Path]) -> np.ndarray:
    """Replaces each segment (all channels) with its converted version, loudness-matched and crossfaded."""
    out = track.copy()
    for (a, b), path in zip(segs, converted):
        i0, i1 = int(a * sr), int(b * sr)
        n = i1 - i0
        conv, csr = sf.read(str(path), dtype="float32", always_2d=True)
        conv = resample(conv.mean(axis=1), csr, sr)
        conv = conv[:n] if len(conv) >= n else np.pad(conv, (0, n - len(conv)))
        conv *= rms(track[:, i0:i1].mean(axis=0)) / max(rms(conv), 1e-6)
        w = np.ones(n, dtype=np.float32)
        f = min(int(FADE_S * sr), n // 2)
        if f:
            w[:f], w[n - f:] = np.linspace(0, 1, f), np.linspace(1, 0, f)
        out[:, i0:i1] = track[:, i0:i1] * (1 - w) + conv * w
    return np.clip(out, -1, 1)


def main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    random.seed(job["seed"])
    np.random.seed(job["seed"])
    work = Path(job["work_dir"])
    track = np.load(job["input_npy"]).astype(np.float32)  # channels x samples
    sr = int(job["sample_rate"])
    mono = track.mean(axis=0)
    total_s = track.shape[1] / sr

    text, words = transcribe_words(mono, sr, job)
    log.info("Transcript: %s", text)
    spans = [(float(w["start"]), float(w["end"])) for w in words] + parse_extra_segments(job["extra_segments"])
    segs = merge_segments(spans, job["pad_s"], total_s)
    report = {"transcript": text, "segments": segs, "modified_fraction": 0.0, "warning": None}

    if not segs:
        report["warning"] = "no speech detected: track returned unchanged"
        np.save(job["out_npy"], track)
    else:
        target_wav = None
        if job.get("target_npy"):  # absent with RVC: the target voice is the trained model
            target = np.load(job["target_npy"]).astype(np.float32).mean(axis=0)
            target_wav = work / "target.wav"
            sf.write(str(target_wav), target, int(job["target_sample_rate"]))
        (work / "segments").mkdir(exist_ok=True)
        (work / "converted").mkdir(exist_ok=True)
        items = []
        for i, (a, b) in enumerate(segs):
            src = work / "segments" / f"seg{i:02d}.wav"
            sf.write(str(src), mono[int(a * sr):int(b * sr)], sr)
            items.append({"src": str(src), "out": str(work / "converted" / src.name), "seed": job["seed"]})
        run_worker(job, items, target_wav)
        converted = [Path(i["out"]) for i in items]
        missing = [p.name for p in converted if not p.exists()]
        if missing:
            raise RuntimeError(f"Segments not converted: {missing} (see the worker log above)")
        np.save(job["out_npy"], splice(track, sr, segs, converted))
        report["modified_fraction"] = sum(b - a for a, b in segs) / total_s

    Path(job["report_json"]).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Done: %d segment(s), %.0f %% of the track", len(segs), 100 * report["modified_fraction"])


if __name__ == "__main__":
    main(sys.argv[1])
