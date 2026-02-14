#!/usr/bin/env bash
set -euo pipefail

# Download InfiniteTalk model files in quantized 8-bit mode only (fp8).
#
# Usage:
#   apps/download_infinitetalk_weights.sh
#   apps/download_infinitetalk_weights.sh --dry-run
#   apps/download_infinitetalk_weights.sh --profile multi-fp8-lora

DRY_RUN=0
PROFILE="single-fp8"

print_usage() {
  cat <<'USAGE'
Usage: apps/download_infinitetalk_weights.sh [--dry-run] [--profile PROFILE]

PROFILE:
  single-fp8       Default fp8 quantized single-person checkpoint
  multi-fp8-lora   fp8 quantized lora checkpoint (for FusioniX/Lightx2v-style fast-step runs)
USAGE
}

while [[ $# -gt 0 ]]; do
  arg="$1"
  case "$arg" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --profile)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for --profile"
        print_usage
        exit 1
      fi
      PROFILE="$2"
      shift 2
      ;;
    *)
      print_usage
      exit 1
      ;;
  esac
done

WORKSPACE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_DIR="$WORKSPACE_DIR/infinitetalk"
WEIGHTS_DIR="$PROJECT_DIR/weights"
WAN_DIR="$WEIGHTS_DIR/Wan2.1-I2V-14B-480P"
WAV2VEC_DIR="$WEIGHTS_DIR/chinese-wav2vec2-base"
INFINITETALK_DIR="$WEIGHTS_DIR/InfiniteTalk"

if ! command -v hf >/dev/null 2>&1; then
  echo "Missing hf CLI in PATH."
  exit 1
fi

mkdir -p "$WAN_DIR" "$WAV2VEC_DIR" "$INFINITETALK_DIR"

HF_ARGS=()
if [ "$DRY_RUN" -eq 1 ]; then
  HF_ARGS+=(--dry-run)
fi

case "$PROFILE" in
  single-fp8)
    QUANT_WEIGHT_REL="quant_models/infinitetalk_single_fp8.safetensors"
    QUANT_MAP_REL="quant_models/infinitetalk_single_fp8.json"
    ;;
  multi-fp8-lora)
    QUANT_WEIGHT_REL="quant_models/infinitetalk_multi_fp8_lora.safetensors"
    QUANT_MAP_REL="quant_models/infinitetalk_multi_fp8_lora.json"
    ;;
  *)
    echo "Unsupported --profile: $PROFILE"
    print_usage
    exit 1
    ;;
esac

download_quantized() {
  echo "[1/3] Download Wan minimal base files (required by quantized run)"
  hf download Wan-AI/Wan2.1-I2V-14B-480P \
    config.json \
    Wan2.1_VAE.pth \
    models_t5_umt5-xxl-enc-bf16.pth \
    models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth \
    google/umt5-xxl/special_tokens_map.json \
    google/umt5-xxl/spiece.model \
    google/umt5-xxl/tokenizer.json \
    google/umt5-xxl/tokenizer_config.json \
    xlm-roberta-large/sentencepiece.bpe.model \
    xlm-roberta-large/special_tokens_map.json \
    xlm-roberta-large/tokenizer.json \
    xlm-roberta-large/tokenizer_config.json \
    --local-dir "$WAN_DIR" \
    "${HF_ARGS[@]}"

  echo "[2/3] Download wav2vec files used by inference"
  hf download TencentGameMate/chinese-wav2vec2-base \
    config.json \
    preprocessor_config.json \
    --local-dir "$WAV2VEC_DIR" \
    "${HF_ARGS[@]}"
  hf download TencentGameMate/chinese-wav2vec2-base \
    model.safetensors \
    --revision refs/pr/1 \
    --local-dir "$WAV2VEC_DIR" \
    "${HF_ARGS[@]}"

  echo "[3/3] Download InfiniteTalk fp8 quant files (profile: $PROFILE)"
  hf download MeiGen-AI/InfiniteTalk \
    "$QUANT_WEIGHT_REL" \
    "$QUANT_MAP_REL" \
    quant_models/t5_fp8.safetensors \
    quant_models/t5_map_fp8.json \
    --local-dir "$INFINITETALK_DIR" \
    "${HF_ARGS[@]}"
}

validate_quantized() {
  local missing=0
  local required=(
    "$WAN_DIR/config.json"
    "$WAN_DIR/Wan2.1_VAE.pth"
    "$WAN_DIR/models_t5_umt5-xxl-enc-bf16.pth"
    "$WAN_DIR/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
    "$WAN_DIR/google/umt5-xxl/special_tokens_map.json"
    "$WAN_DIR/google/umt5-xxl/spiece.model"
    "$WAN_DIR/google/umt5-xxl/tokenizer.json"
    "$WAN_DIR/google/umt5-xxl/tokenizer_config.json"
    "$WAN_DIR/xlm-roberta-large/sentencepiece.bpe.model"
    "$WAN_DIR/xlm-roberta-large/special_tokens_map.json"
    "$WAN_DIR/xlm-roberta-large/tokenizer.json"
    "$WAN_DIR/xlm-roberta-large/tokenizer_config.json"
    "$WAV2VEC_DIR/config.json"
    "$WAV2VEC_DIR/preprocessor_config.json"
    "$WAV2VEC_DIR/model.safetensors"
    "$INFINITETALK_DIR/$QUANT_WEIGHT_REL"
    "$INFINITETALK_DIR/$QUANT_MAP_REL"
    "$INFINITETALK_DIR/quant_models/t5_fp8.safetensors"
    "$INFINITETALK_DIR/quant_models/t5_map_fp8.json"
  )
  for path in "${required[@]}"; do
    if [ ! -e "$path" ]; then
      echo "Missing: $path"
      missing=1
    fi
  done
  return "$missing"
}

echo "Selected profile: $PROFILE"
download_quantized
if [ "$DRY_RUN" -eq 0 ]; then
  echo "Validating quantized fp8 file set..."
  if ! validate_quantized; then
    exit 1
  fi
fi

echo "Download complete (fp8, profile: $PROFILE)."
