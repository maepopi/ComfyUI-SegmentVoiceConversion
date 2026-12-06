#!/usr/bin/env bash
# Creates the external venvs used by Segment Voice Conversion and writes config.json.
# Nothing is installed into ComfyUI's own Python environment.
#
#   whisper    : orchestrator (openai-whisper, numpy, scipy, soundfile)
#   seedvc     : Seed-VC (GPL-3.0), cloned from GitHub
#   chatterbox : Chatterbox VC (MIT), from PyPI
#
# Usage: ./install.sh [whisper|seedvc|chatterbox|all]   (default: all)
# Install location: $SVC_HOME (default: <this folder>/.svc). Requires uv and git.
set -euo pipefail

NODE_DIR="$(cd "$(dirname "$0")" && pwd)"
SVC_HOME="${SVC_HOME:-$NODE_DIR/.svc}"
ENVS="$SVC_HOME/envs"
SRC="$SVC_HOME/src"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"
TORCH_INDEX_CHATTERBOX="${TORCH_INDEX_CHATTERBOX:-https://download.pytorch.org/whl/cu124}"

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
  pipi chatterbox chatterbox-tts
}

write_config() {
  [[ -f "$NODE_DIR/config.json" ]] && { log "config.json already exists, left unchanged"; return; }
  sed -e "s#__SVC_HOME__#$SVC_HOME#g" "$NODE_DIR/config.example.json" > "$NODE_DIR/config.json"
  log "config.json written"
}

target=${1:-all}
for t in whisper seedvc chatterbox; do
  if [[ $target == all || $target == "$t" ]]; then "setup_$t"; fi
done
write_config
log "Done. Restart ComfyUI to load the node."
