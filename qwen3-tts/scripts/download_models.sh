#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_DIR="$(cd "$PROJECT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

if [ -f "$WORKSPACE_DIR/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  . "$WORKSPACE_DIR/.env"
  set +a
elif [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  . ".env"
  set +a
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "Missing .venv/bin/python. Create and install the qwen3-tts venv first."
  exit 1
fi

if [ ! -x ".venv/bin/huggingface-cli" ]; then
  .venv/bin/python -m pip install -U "huggingface_hub[cli]"
fi

PRESET="${1:-minimal}"

case "$PRESET" in
  minimal)
    MODELS=(
      "Qwen/Qwen3-TTS-Tokenizer-12Hz"
      "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    )
    ;;
  full)
    MODELS=(
      "Qwen/Qwen3-TTS-Tokenizer-12Hz"
      "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
      "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
      "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
      "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
      "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
    )
    ;;
  *)
    echo "Usage: $0 [minimal|full]"
    exit 1
    ;;
esac

TOKEN_ARGS=()
if [ -n "${HF_TOKEN:-}" ]; then
  TOKEN_ARGS=(--token "$HF_TOKEN")
else
  echo "HF_TOKEN is not set; proceeding with anonymous Hugging Face downloads."
fi

for model in "${MODELS[@]}"; do
  local_dir="./${model#Qwen/}"
  .venv/bin/huggingface-cli download "${TOKEN_ARGS[@]}" "$model" --local-dir "$local_dir"
done

echo "Model download complete for preset: $PRESET"
