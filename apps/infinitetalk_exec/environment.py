from __future__ import annotations

import argparse
import os
import shutil
import subprocess


def build_run_env(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    toolchain_dir = str(args.toolchain_bin_dir)
    venv_bin_dir = str(args.python_bin.parent)
    current_path = env.get("PATH", "")
    prefix_parts = [toolchain_dir, venv_bin_dir]
    prefix = ":".join(part for part in prefix_parts if part)
    env["PATH"] = f"{prefix}:{current_path}" if current_path else prefix

    gcc_path = shutil.which("gcc", path=env["PATH"])
    gpp_path = shutil.which("g++", path=env["PATH"])
    if gcc_path:
        env["CC"] = gcc_path
    if gpp_path:
        env["CXX"] = gpp_path
    return env


def validate_toolchain(args: argparse.Namespace, run_env: dict[str, str]) -> int:
    if not args.toolchain_bin_dir.exists():
        print(f"Toolchain directory does not exist: {args.toolchain_bin_dir}")
        return 1

    disable_marlin = run_env.get("INFINITETALK_DISABLE_MARLIN_FP8", "").strip().lower()
    marlin_enabled = disable_marlin not in {"1", "true", "yes", "on"}

    if marlin_enabled:
        required_bins: tuple[str, ...] = ("ffmpeg", "ffprobe", "gcc", "g++", "ninja")
    else:
        required_bins = ("ffmpeg", "ffprobe")

    missing: list[str] = []
    resolved: list[tuple[str, str]] = []
    for tool in required_bins:
        path = shutil.which(tool, path=run_env["PATH"])
        if path is None:
            missing.append(tool)
        else:
            resolved.append((tool, path))

    if missing:
        print(
            "Missing required tools in subprocess PATH "
            f"(after injecting {args.toolchain_bin_dir}): {', '.join(missing)}"
        )
        return 1

    print("Toolchain resolution:")
    for tool, path in resolved:
        print(f"- {tool}: {path}")
    if "CXX" in run_env:
        print(f"- CXX: {run_env['CXX']}")
    if "CC" in run_env:
        print(f"- CC: {run_env['CC']}")

    if not marlin_enabled:
        print("- INFINITETALK_DISABLE_MARLIN_FP8 is enabled; skipping nvcc check.")
        return 0

    nvcc_path = shutil.which("nvcc", path=run_env["PATH"])
    if nvcc_path is None:
        print("Missing required CUDA compiler: nvcc")
        return 1

    try:
        nvcc_result = subprocess.run(
            [nvcc_path, "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5.0,
            env=run_env,
        )
    except Exception as exc:
        print(f"Failed to run nvcc --version: {exc}")
        return 1

    if nvcc_result.returncode != 0:
        print("nvcc exists but is not runnable (needed for Marlin FP8 JIT extensions).")
        if nvcc_result.stdout.strip():
            print(nvcc_result.stdout.strip())
        if nvcc_result.stderr.strip():
            print(nvcc_result.stderr.strip())
        return 1

    print(f"- nvcc: {nvcc_path}")
    return 0


def validate_cuda(args: argparse.Namespace, run_env: dict[str, str]) -> int:
    # Hard requirement: do not run CPU fallback.
    check_code = (
        "import sys, torch; "
        "ok = bool(torch.cuda.is_available()) and torch.cuda.device_count() > 0; "
        "print(f'cuda_available={torch.cuda.is_available()} device_count={torch.cuda.device_count()}'); "
        "sys.exit(0 if ok else 2)"
    )
    try:
        result = subprocess.run(
            [str(args.python_bin), "-c", check_code],
            capture_output=True,
            text=True,
            check=False,
            env=run_env,
        )
    except Exception as exc:
        print(f"CUDA validation failed to run: {exc}")
        return 1

    if result.returncode != 0:
        stdout = result.stdout.strip()
        stderr = result.stderr.strip()
        print("CUDA check failed. This runner is CUDA-only and CPU fallback is disabled.")
        if stdout:
            print(stdout)
        if stderr:
            print(stderr)
        return 1
    return 0
