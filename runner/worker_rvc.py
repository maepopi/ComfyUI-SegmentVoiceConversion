"""RVC worker (rvc venv, MIT): converts a list of segments with a trained RVC model.

Usage: ``worker_rvc.py manifest.json`` with
``{"items": [{"src", "out", "seed"}], "rvc": {"model", "index", "f0_method", "f0_up_key", "index_rate",
"filter_radius", "rms_mix_rate", "protect"}}``. ``target`` is ignored: with RVC the target voice is the
trained model (``.pth``), optionally helped by its feature index (``.index``).

Inference comes from the ``rvc-python`` package (MIT), which embeds the inference code of the official
Retrieval-based-Voice-Conversion-WebUI (MIT). HuBERT and RMVPE weights are read from the package's
``base_model/`` folder (downloaded by install.sh).
A failing segment is logged; the orchestrator then reports missing outputs.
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
log = logging.getLogger("worker_rvc")
F0_METHODS = ("rmvpe", "harvest", "crepe", "pm")


def set_seed(seed: int) -> None:
    """RVC's decoder samples noise (``randn * 0.667``): seeding makes each segment reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_settings(manifest: dict) -> dict:
    """Validated RVC settings; raises if the model or the index cannot be found."""
    opts = manifest.get("rvc") or {}
    model = Path(opts.get("model") or "")
    if not model.is_file():
        raise FileNotFoundError(f"RVC model not found: {model}")
    index = (opts.get("index") or "").strip()
    if index and not Path(index).is_file():
        raise FileNotFoundError(f"RVC index not found: {index}")
    f0_method = opts.get("f0_method", "rmvpe")
    if f0_method not in F0_METHODS:
        raise ValueError(f"Unknown f0_method {f0_method!r}, expected one of {F0_METHODS}")
    return {"model": str(model), "index": index, "f0_method": f0_method,
            "f0_up_key": int(opts.get("f0_up_key", 0)), "index_rate": float(opts.get("index_rate", 0.75)),
            "filter_radius": int(opts.get("filter_radius", 3)), "rms_mix_rate": float(opts.get("rms_mix_rate", 0.25)),
            "protect": float(opts.get("protect", 0.33))}


def model_version(model_path: str) -> str:
    """``v1`` (256-dim HuBERT features) or ``v2`` (768-dim), as stored in the checkpoint."""
    return torch.load(model_path, map_location="cpu", weights_only=False).get("version", "v1")


def load_rvc(settings: dict):
    """Loads HuBERT lazily and the RVC synthesizer; fp16 on GPU, fp32 on CPU."""
    from rvc_python.infer import RVCInference
    device = "cuda:0" if torch.cuda.is_available() else "cpu:0"
    rvc = RVCInference(device=device)
    rvc.load_model(settings["model"], version=model_version(settings["model"]), index_path=settings["index"])
    log.info("RVC model %s (%s, %d Hz, f0=%s) on %s, index: %s", Path(settings["model"]).name, rvc.vc.version,
             rvc.vc.tgt_sr, rvc.vc.if_f0, device, settings["index"] or "none")
    return rvc


def convert(rvc, src: str, settings: dict) -> np.ndarray:
    """Converts one file. ``vc_single`` returns ``(traceback, ...)`` instead of raising: turn it into an error."""
    out = rvc.vc.vc_single(sid=0, input_audio_path=src, f0_up_key=settings["f0_up_key"], f0_file="",
                           f0_method=settings["f0_method"], file_index=settings["index"], file_index2="",
                           index_rate=settings["index_rate"], filter_radius=settings["filter_radius"],
                           resample_sr=0, rms_mix_rate=settings["rms_mix_rate"], protect=settings["protect"])
    if isinstance(out, tuple):
        raise RuntimeError(out[0])
    return out


def main(manifest_path: str) -> None:
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    settings = read_settings(manifest)
    log.info("Settings: %s", {k: v for k, v in settings.items() if k not in ("model", "index")})
    rvc = load_rvc(settings)
    for item in manifest["items"]:
        try:
            set_seed(int(item.get("seed", 0)))
            sf.write(item["out"], convert(rvc, item["src"], settings), rvc.vc.tgt_sr)
            log.info("OK %s", item["out"])
        except Exception:
            log.exception("FAILED %s", item["src"])


if __name__ == "__main__":
    main(sys.argv[1])
