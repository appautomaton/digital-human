# InfiniteTalk + Wrapper Guide

This file documents how to run `digi-human/infinitetalk` through the local wrapper.

## Scope

- Upstream project: `infinitetalk/`
- Wrapper entrypoint: `apps/infinitetalk_run.py`
- Download helper: `apps/download_infinitetalk_weights.sh`

## What the Wrapper Enforces

`apps/infinitetalk_run.py` adds guardrails around upstream `generate_infinitetalk.py`:

- CUDA-only execution (no CPU fallback).
- Toolchain checks before run:
  - always: `ffmpeg`, `ffprobe`
  - when Marlin path is enabled: `gcc`, `g++`, `ninja`, `nvcc`
- `frame_num` safety:
  - enforces `4n+1`
  - auto-caps by audio length to avoid runtime assertion failure
- Optional RAM/VRAM monitoring to CSV.

## Required Files

Run from repo root (`/home/user/repo/digi-human`).

1. Create/install `infinitetalk/.venv` first.
2. Download required model files:

```bash
bash apps/download_infinitetalk_weights.sh
```

Default profile is `single-fp8`.

Other profile:

```bash
bash apps/download_infinitetalk_weights.sh --profile multi-fp8-lora
```

Profile meaning:

- `single-fp8` -> `infinitetalk/weights/InfiniteTalk/quant_models/infinitetalk_single_fp8.safetensors`
- `multi-fp8-lora` -> `infinitetalk/weights/InfiniteTalk/quant_models/infinitetalk_multi_fp8_lora.safetensors`

Note:

- The download script does not fetch external FusioniX/Lightx2v LoRA files.
- Put external LoRA files under `infinitetalk/weights/lora/` (or pass an absolute path).

Preview only:

```bash
bash apps/download_infinitetalk_weights.sh --dry-run
```

## Basic Usage

Precheck (dry-run, no generation):

```bash
python3 apps/infinitetalk_run.py --toolchain-bin-dir /home/user/envs/default/bin
```

Execute:

```bash
python3 apps/infinitetalk_run.py \
  --toolchain-bin-dir /home/user/envs/default/bin \
  --execute \
  --monitor
```

Default output prefix is `output/infinitetalk_run`.
Generated video is typically `output/infinitetalk_run.mp4`.

## Direct Asset Mode (No Manual JSON Editing)

You can directly provide:

- image path
- audio path
- duration in seconds

Wrapper behavior in this mode:

- trims audio from start (`--audio-start-seconds`, default `0`)
- writes trimmed wav to `--prepared-audio-dir`
- writes generated JSON to `--prepared-input-json`
- computes `frame_num` from requested seconds using 25fps + 4n+1 constraints

Example:

```bash
python3 apps/infinitetalk_run.py \
  --toolchain-bin-dir /home/user/envs/default/bin \
  --input-image input/fvcc_source.png \
  --input-audio infinitetalk/examples/single/1.wav \
  --clip-seconds 4 \
  --sample-steps 4 \
  --lora-dir infinitetalk/weights/lora/Wan21_T2V_14B_lightx2v_cfg_step_distill_lora_rank32.safetensors \
  --lora-scale 1.0 \
  --save-file output/infinitetalk_direct_4s_s4 \
  --monitor \
  --execute
```

## Input JSON Contract

`--input-json` must contain at least:

```json
{
  "cond_video": "...",
  "cond_audio": {
    "person1": "..."
  }
}
```

Notes:

- `cond_audio.person2` is optional for two-person mode.
- Relative paths in JSON are resolved against `infinitetalk/` (project root), not the JSON file directory.

## FP8 + LoRA Usage

For external LoRA, pass `--lora-dir` and (optionally) `--lora-scale`.

Example (Lightx2v-style, 4 steps):

```bash
python3 apps/infinitetalk_run.py \
  --toolchain-bin-dir /home/user/envs/default/bin \
  --input-json input/infinitetalk_fvcc_4s.json \
  --quant-dir infinitetalk/weights/InfiniteTalk/quant_models/infinitetalk_single_fp8.safetensors \
  --sample-steps 4 \
  --lora-dir infinitetalk/weights/lora/Wan21_T2V_14B_lightx2v_cfg_step_distill_lora_rank32.safetensors \
  --lora-scale 1.0 \
  --save-file output/infinitetalk_fvcc_4s_lightx2v_s4 \
  --monitor \
  --execute
```

Example (FusioniX-style, 8 steps):

```bash
python3 apps/infinitetalk_run.py \
  --toolchain-bin-dir /home/user/envs/default/bin \
  --input-json input/infinitetalk_fvcc_4s.json \
  --quant-dir infinitetalk/weights/InfiniteTalk/quant_models/infinitetalk_single_fp8.safetensors \
  --sample-steps 8 \
  --lora-dir infinitetalk/weights/lora/Wan2.1_I2V_14B_FusionX_LoRA.safetensors \
  --lora-scale 1.0 \
  --save-file output/infinitetalk_fvcc_4s_fusionix_s8 \
  --monitor \
  --execute
```

## Important Flags

- `--frame-num`: target clip frames; wrapper auto-fixes by default.
- `--no-auto-fix-frame-num`: disable auto fix (strict/manual mode).
- `--sample-steps`: denoise steps (speed/quality tradeoff).
- `--quant-dir`: fp8 quant checkpoint path.
- `--monitor-log`: CSV path for resource metrics.

## Known Behavior

- If `INFINITETALK_DISABLE_MARLIN_FP8=1` is set, wrapper skips `nvcc` check and uses non-Marlin fp8 path.
- Upstream pipeline expects 25 fps internals; lowering compute cost is mainly via shorter audio, lower resolution, fewer steps, and LoRA choice.
