"""Voice cloning worker (chatterbox venv, MIT): speaks a text with the voice of a reference clip.

Usage: ``worker_clone_chatterbox.py job.json`` with
``{"reference_npy", "reference_sample_rate", "text", "language", "t3_model", "exaggeration", "cfg_weight",
"temperature", "seed", "out_npy", "report_json", "work_dir"}``.

Uses Chatterbox Multilingual (Resemble AI, MIT). ``cfg_weight = 0`` is the trick from the Chatterbox README to
reduce the accent inherited from a reference recorded in another language: in our MiniMax H3 benchmark it is what
made an English-speaking reference sound native in French. The output is mono, at the model's sample rate
(24 kHz), with leading/trailing silence trimmed and loudness normalised to -23 LUFS.
"""
from __future__ import annotations

import json
import logging
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("worker_clone_chatterbox")
TARGET_LUFS = -23.0


def set_seed(seed: int) -> None:
    """Chatterbox samples speech tokens: a fixed seed makes a take reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_reference(job: dict) -> Path:
    """Chatterbox reads the reference from a file: writes the mono clip as wav."""
    ref = np.load(job["reference_npy"])
    mono = ref.mean(axis=0) if ref.ndim == 2 else ref
    path = Path(job["work_dir"]) / "reference.wav"
    sf.write(path, mono.astype(np.float32), int(job["reference_sample_rate"]))
    return path


def trim_silence(x: np.ndarray, sr: int, rel_db: float = -40.0) -> np.ndarray:
    """Removes leading and trailing silence (keeps 80 ms of margin)."""
    hop = int(0.01 * sr)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, 2 * hop)), 2 * hop)[::hop]
    db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    active = np.flatnonzero(db > np.percentile(db, 95) + rel_db)
    if not len(active):
        return x
    margin = int(0.08 * sr)
    return x[max(0, active[0] * hop - margin): min(len(x), (active[-1] + 2) * hop + margin)]


def normalise(x: np.ndarray, sr: int) -> np.ndarray:
    """Integrated loudness to -23 LUFS (pyloudnorm if available, else RMS), peak kept under -1 dBFS."""
    try:
        import pyloudnorm as pyln
        loud = pyln.Meter(sr).integrated_loudness(x)
        y = pyln.normalize.loudness(x, loud, TARGET_LUFS) if np.isfinite(loud) else x
    except ImportError:
        rms = np.sqrt(np.mean(x ** 2) + 1e-12)
        y = x * (10 ** (TARGET_LUFS / 20) / rms)
    peak = np.max(np.abs(y)) + 1e-12
    return (y * min(1.0, 10 ** (-1 / 20) / peak)).astype(np.float32)


def load_model(t3_model: str):
    """Chatterbox Multilingual on GPU if available; ``t3_model`` = v2 or v3 (weights downloaded to HF_HOME).

    On CPU, Chatterbox loads some checkpoints saved on CUDA without ``map_location``: ``torch.load`` is
    wrapped so that those tensors land on the CPU.
    """
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    if torch.cuda.is_available():
        return ChatterboxMultilingualTTS.from_pretrained(device=torch.device("cuda"), t3_model=t3_model)
    log.warning("No GPU: running on CPU (slow)")
    original_load = torch.load
    torch.load = lambda *a, **k: original_load(*a, **{**k, "map_location": torch.device("cpu")})
    try:
        return ChatterboxMultilingualTTS.from_pretrained(device=torch.device("cpu"), t3_model=t3_model)
    finally:
        torch.load = original_load


def main(job_path: str) -> None:
    job = json.load(open(job_path, encoding="utf-8"))
    reference = write_reference(job)
    model = load_model(job["t3_model"])
    set_seed(int(job["seed"]))
    wav = model.generate(job["text"], language_id=job["language"], audio_prompt_path=str(reference),
                         exaggeration=float(job["exaggeration"]), cfg_weight=float(job["cfg_weight"]),
                         temperature=float(job["temperature"]))
    audio = wav.squeeze(0).cpu().numpy().astype(np.float32)
    audio = normalise(trim_silence(audio, model.sr), model.sr)
    np.save(job["out_npy"], audio[None, :])
    report = {"sample_rate": int(model.sr), "duration_s": round(len(audio) / model.sr, 2),
              "reference_s": round(sf.info(reference).duration, 2)}
    Path(job["report_json"]).write_text(json.dumps(report), encoding="utf-8")
    log.info("Generated %.2f s of speech", report["duration_s"])


if __name__ == "__main__":
    main(sys.argv[1])
