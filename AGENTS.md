# AGENTS.md

Last updated: 2026-02-13

## Scope
These rules apply to this `digi-human` workspace directory (`/home/user/repo/digi-human`) and all subprojects under it.

## Critical Project Facts
- Current bring-up priority is `infinitetalk`.
- Do not start full 14B inference runs unless explicitly requested by the user.
- InfiniteTalk model stack in scope:
  - `Wan-AI/Wan2.1-I2V-14B-480P`
  - `TencentGameMate/chinese-wav2vec2-base`
  - `MeiGen-AI/InfiniteTalk`
- Use `hf` CLI for Hub operations (`huggingface-cli` may not be present).
- `uv` is not available in this environment. Do not use `uv` commands in this workspace.
- `ffmpeg` binary path currently known on this machine: `/home/user/envs/default/bin/ffmpeg`.
- `.env` is not required for current operations and may not exist.
- Workspace folders in active use: `apps`, `.cache`, `input`, `output`.

## Project Layout
- Keep each upstream repo separate: `musetalk`, `infinitetalk`, `qwen3-tts`.
- Keep custom orchestration code in `apps`.
- Use shared runtime folders: `.cache`, `input`, `output`.
- Do not introduce alternate runtime folder names (for example `_runtime_models`, `_runtime_outputs`, `_runtime_cache`) in this workspace.

## Environment Policy
- No conda/mamba for project envs. This is strict.
- One local `.venv` per project (`musetalk/.venv`, `infinitetalk/.venv`, `qwen3-tts/.venv`).
- Create envs with `python -m venv`.
- Install/manage packages only with `python -m pip` or `{python_path} -m pip`.
- Never use bare `pip`.
- If a required CPython version is missing, use Astral Python Build Standalone releases as the approved source:
  - `https://github.com/astral-sh/python-build-standalone/releases`

## Model & Hub Policy
- Hugging Face CLI (`hf`) is the default model download/auth workflow.
- `.env` is optional and not required for current day-to-day operation.
- Do not require creating `.env` unless a specific task explicitly needs environment-file configuration.
- If downloading without `--local-dir`, model artifacts are expected in Hugging Face cache.
- Keep Hub cache under `.cache` (for example via `HF_HOME` / `HUGGINGFACE_HUB_CACHE`).

## Operational Rules
- Prefer reproducible installs from committed requirement/lock files.
- Use PyPI as default source unless project requires otherwise.
- For PyTorch CUDA, use the project-required wheel index (e.g. `download.pytorch.org`).
- Keep each repo independently runnable from its own `.venv`.
- Avoid mutating global/base Python environments.
- For InfiniteTalk execution, prefer wrappers under `apps/` instead of invoking project entry scripts directly.
