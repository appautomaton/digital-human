# INSTALLATION

This document has two parts:

1. Human setup (system-level packages).
2. Agent setup (project-level `.venv` and Python deps).

## 1) HUMAN SETUP (SYSTEM LEVEL)

Run these with your OS package manager, outside any project `.venv`.

### Ubuntu / Debian

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg git-lfs espeak-ng gcc g++
```

### Fedora / RHEL / Rocky / Alma

```bash
sudo dnf install -y ffmpeg git-lfs espeak-ng gcc gcc-c++
```

### Verify System Tools

```bash
for t in ffmpeg ffprobe gcc g++ git-lfs; do
  echo "=== $t ==="
  command -v "$t" || echo "missing"
done
```

### Hugging Face CLI (one-time, global)

```bash
python3 -m pip install -U "huggingface_hub[cli]"
hf auth login
hf auth whoami
```

Notes:

- This is a human one-time setup.
- Do not reinstall `hf` inside each project `.venv`.
- After this login, all subprojects (`infinitetalk`, `musetalk`, `qwen3-tts`) can download from Hugging Face.

## 2) AGENT SETUP (PROJECT LEVEL)

Hard rules:

- No conda/mamba.
- `uv` is not available.
- Use one `.venv` per project.
- Use `python -m pip` only (never bare `pip`).

### 2.1 InfiniteTalk (Current Priority)

From repo root (`/home/user/repo/digi-human`):

```bash
PY310=/path/to/python3.10
$PY310 -m venv infinitetalk/.venv
PY=infinitetalk/.venv/bin/python

$PY -m pip install --upgrade pip setuptools wheel
$PY -m pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121
$PY -m pip install xformers==0.0.28 --index-url https://download.pytorch.org/whl/cu121
$PY -m pip install -r infinitetalk/requirements.txt
$PY -m pip install ninja psutil packaging
```

Install FlashAttention wheel for the current stack (Python 3.10 + Torch 2.4 + CUDA 12 + cxx11abi FALSE):

```bash
PY=infinitetalk/.venv/bin/python
$PY -m pip install --no-cache-dir --force-reinstall --no-deps \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
```

Download required fp8 model files:

```bash
bash apps/download_infinitetalk_weights.sh
```

Run precheck:

```bash
python3 apps/infinitetalk_run.py --toolchain-bin-dir /home/user/envs/default/bin
```

Run execute:

```bash
python3 apps/infinitetalk_run.py --toolchain-bin-dir /home/user/envs/default/bin --execute --monitor
```

Expected output:

- `output/infinitetalk_run.mp4`

### 2.2 MuseTalk (When Needed)

```bash
PY310=/path/to/python3.10
$PY310 -m venv musetalk/.venv
PY=musetalk/.venv/bin/python

$PY -m pip install --upgrade pip setuptools wheel
$PY -m pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
$PY -m pip install -r musetalk/requirements.txt
$PY -m pip install --no-cache-dir -U openmim
$PY -m pip install mmengine "mmcv==2.0.1" "mmdet==3.1.0" "mmpose==1.1.0"
```

### 2.3 Qwen3-TTS (When Needed)

```bash
PY312=/path/to/python3.12
$PY312 -m venv qwen3-tts/.venv
PY=qwen3-tts/.venv/bin/python

$PY -m pip install --upgrade pip setuptools wheel
$PY -m pip install -e qwen3-tts
```

Optional acceleration:

```bash
PY=qwen3-tts/.venv/bin/python
$PY -m pip install -U flash-attn --no-build-isolation
```

## Source Files For Dependency Definitions

- `infinitetalk/requirements.txt`
- `musetalk/requirements.txt`
- `qwen3-tts/pyproject.toml`
