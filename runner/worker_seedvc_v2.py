"""Seed-VC V2 worker (seedvc venv, GPL-3.0): converts a list of segments to the target voice.

Usage: ``worker_seedvc_v2.py manifest.json`` (same format as worker_seedvc, plus optional
``convert_style`` and ``similarity_cfg_rate``).
Must run with the seed-vc repository as working directory (configs/v2/ and checkpoints/).

With ``convert_style`` false (default), V2 only converts the timbre: accent, prosody and emotion
of the source are kept. This is the mode to use when the target clip has an unwanted accent.
A failing segment is logged; the orchestrator then reports missing outputs.
"""
from __future__ import annotations

import json
import logging
import os
import random
import sys

import numpy as np
import soundfile as sf
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("worker_seedvc_v2")
DTYPE = torch.float16


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_wrapper(device: torch.device):
    """Builds the V2 wrapper from configs/v2/vc_wrapper.yaml (checkpoints downloaded on first use)."""
    import yaml
    from hydra.utils import instantiate
    from omegaconf import DictConfig
    cfg = DictConfig(yaml.safe_load(open("configs/v2/vc_wrapper.yaml", "r")))
    wrapper = instantiate(cfg)
    wrapper.load_checkpoints()
    wrapper.to(device)
    wrapper.eval()
    wrapper.setup_ar_caches(max_batch_size=1, max_seq_len=4096, dtype=DTYPE, device=device)
    return wrapper


def convert(wrapper, src: str, target: str, manifest: dict, device: torch.device) -> tuple[int, np.ndarray]:
    """Runs the streaming generator to the end and returns ``(sample_rate, audio)``."""
    full_audio = None
    for _, full_audio in wrapper.convert_voice_with_streaming(
            source_audio_path=src, target_audio_path=target,
            diffusion_steps=int(manifest.get("diffusion_steps", 30)), length_adjust=1.0,
            intelligebility_cfg_rate=float(manifest.get("inference_cfg_rate", 0.7)),
            similarity_cfg_rate=float(manifest.get("similarity_cfg_rate", 0.7)),
            top_p=0.9, temperature=1.0, repetition_penalty=1.0,
            convert_style=bool(manifest.get("convert_style", False)), anonymization_only=False,
            device=device, dtype=DTYPE, stream_output=True):
        pass
    if full_audio is None:
        raise RuntimeError("Seed-VC V2 returned no audio")
    return full_audio


def main(manifest_path: str) -> None:
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    sys.path.insert(0, os.getcwd())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper = load_wrapper(device)
    for item in manifest["items"]:
        try:
            set_seed(int(item.get("seed", 0)))
            sr, audio = convert(wrapper, item["src"], manifest["target"], manifest, device)
            sf.write(item["out"], audio, sr)
            log.info("OK %s", item["out"])
        except Exception:
            log.exception("FAILED %s", item["src"])


if __name__ == "__main__":
    main(sys.argv[1])
