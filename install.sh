#!/usr/bin/env bash
# Creates the external venvs used by the Segment Voice Conversion and Voice Clone TTS nodes, and writes config.json.
# Nothing is installed into ComfyUI's own Python environment.
#
#   whisper    : orchestrator (openai-whisper, numpy, scipy, soundfile)
#   seedvc     : Seed-VC (GPL-3.0), cloned from GitHub
#   chatterbox : Chatterbox VC and Chatterbox Multilingual TTS for voice cloning (MIT), from PyPI
#   rvc        : RVC inference via rvc-python (MIT), HuBERT + RMVPE weights from the official RVC repo (MIT)
#
# Usage: ./install.sh [whisper|seedvc|chatterbox|rvc|all]   (default: all)
# Install location: $SVC_HOME (default: <this folder>/.svc). Requires uv and git.
set -euo pipefail

NODE_DIR="$(cd "$(dirname "$0")" && pwd)"
SVC_HOME="${SVC_HOME:-$NODE_DIR/.svc}"
ENVS="$SVC_HOME/envs"
SRC="$SVC_HOME/src"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"
TORCH_INDEX_CHATTERBOX="${TORCH_INDEX_CHATTERBOX:-https://download.pytorch.org/whl/cu124}"
RVC_BASE_URL="https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main"

log() { echo "[$(date +%H:%M:%S)] $*"; }
command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/"; exit 1; }

make_env() { # name python_version
  [[ -x "$ENVS/$1/bin/python" ]] || uv venv --python "$2" "$ENVS/$1"
}
pipi() { local name=$1; shift; uv pip install --python "$ENVS/$name/bin/python" "$@"; }

setup_whisper() {
  log "whisper venv"
  make_env whisper 3.11
  pipi whisper torch==2.5.1 torchaudio==2.5.1 --index-url "$TORCH_INDEX"
  pipi whisper openai-whisper numpy scipy soundfile
}

setup_seedvc() {
  log "seedvc venv"
  mkdir -p "$SRC"
  [[ -d "$SRC/seed-vc" ]] || git clone --depth 1 https://github.com/Plachtaa/seed-vc "$SRC/seed-vc"
  make_env seedvc 3.10
  pipi seedvc torch==2.4.0 torchaudio==2.4.0 --index-url "$TORCH_INDEX"
  grep -v -E '^(torch|accelerate|gradio|FreeSimpleGUI|sounddevice)' "$SRC/seed-vc/requirements.txt" \
    > "$SVC_HOME/seedvc_requirements.txt"
  pipi seedvc -r "$SVC_HOME/seedvc_requirements.txt" accelerate
}

setup_chatterbox() {
  log "chatterbox venv"
  make_env chatterbox 3.11
  pipi chatterbox torch==2.6.0 torchaudio==2.6.0 --index-url "$TORCH_INDEX_CHATTERBOX"
  pipi chatterbox chatterbox-tts==0.1.7 pyloudnorm
}

setup_rvc() {
  log "rvc venv"
  make_env rvc 3.10
  pipi rvc torch==2.4.0 torchaudio==2.4.0 --index-url "$TORCH_INDEX"
  # fairseq 0.12.2 is built from source on Python 3.10; pyworld still imports pkg_resources (setuptools < 81).
  pipi rvc rvc-python==0.1.5 "setuptools<81"
  # rvc-python reads HuBERT and RMVPE from its own base_model/ folder: fetch them from the official RVC repo.
  local base
  base="$("$ENVS/rvc/bin/python" -c 'import importlib.util as u, os; print(os.path.dirname(u.find_spec("rvc_python").origin))')/base_model"
  mkdir -p "$base"
  for f in hubert_base.pt rmvpe.pt rmvpe.onnx; do
    [[ -s "$base/$f" ]] || { curl -fL --retry 3 -o "$base/$f.part" "$RVC_BASE_URL/$f" && mv "$base/$f.part" "$base/$f"; }
  done
}

write_config() {
  [[ -f "$NODE_DIR/config.json" ]] && { log "config.json already exists, left unchanged"; return; }
  sed -e "s#__SVC_HOME__#$SVC_HOME#g" "$NODE_DIR/config.example.json" > "$NODE_DIR/config.json"
  log "config.json written"
}

target=${1:-all}
for t in whisper seedvc chatterbox rvc; do
  if [[ $target == all || $target == "$t" ]]; then "setup_$t"; fi
done
write_config
log "Done. Restart ComfyUI to load the node."
