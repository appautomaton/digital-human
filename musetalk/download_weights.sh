#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if ! command -v hf >/dev/null 2>&1; then
  echo "Missing 'hf' CLI in PATH. Install huggingface_hub CLI and login first."
  exit 1
fi

if ! command -v gdown >/dev/null 2>&1; then
  echo "Missing 'gdown' in PATH. Install it in your active environment."
  exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "Missing 'curl' in PATH."
  exit 1
fi

CHECKPOINTS_DIR="models"

mkdir -p \
  "$CHECKPOINTS_DIR/musetalk" \
  "$CHECKPOINTS_DIR/musetalkV15" \
  "$CHECKPOINTS_DIR/syncnet" \
  "$CHECKPOINTS_DIR/dwpose" \
  "$CHECKPOINTS_DIR/face-parse-bisent" \
  "$CHECKPOINTS_DIR/sd-vae" \
  "$CHECKPOINTS_DIR/whisper"

hf download TMElyralab/MuseTalk \
  --local-dir "$CHECKPOINTS_DIR" \
  --include "musetalk/musetalk.json" "musetalk/pytorch_model.bin"

hf download TMElyralab/MuseTalk \
  --local-dir "$CHECKPOINTS_DIR" \
  --include "musetalkV15/musetalk.json" "musetalkV15/unet.pth"

hf download stabilityai/sd-vae-ft-mse \
  --local-dir "$CHECKPOINTS_DIR/sd-vae" \
  --include "config.json" "diffusion_pytorch_model.bin"

hf download openai/whisper-tiny \
  --local-dir "$CHECKPOINTS_DIR/whisper" \
  --include "config.json" "pytorch_model.bin" "preprocessor_config.json"

hf download yzd-v/DWPose \
  --local-dir "$CHECKPOINTS_DIR/dwpose" \
  --include "dw-ll_ucoco_384.pth"

hf download ByteDance/LatentSync \
  --local-dir "$CHECKPOINTS_DIR/syncnet" \
  --include "latentsync_syncnet.pt"

gdown --id 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O "$CHECKPOINTS_DIR/face-parse-bisent/79999_iter.pth"
curl -L https://download.pytorch.org/models/resnet18-5c106cde.pth \
  -o "$CHECKPOINTS_DIR/face-parse-bisent/resnet18-5c106cde.pth"

echo "Model download complete."
