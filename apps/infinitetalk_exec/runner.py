from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import threading
from pathlib import Path

from .cli import build_parser
from .command import build_cmd
from .environment import build_run_env, validate_cuda, validate_toolchain
from .inputs import auto_fix_frame_num, prepare_inputs, validate_paths
from .monitoring import monitor_usage


PATH_ARGS = (
    "project_dir",
    "python_bin",
    "entrypoint",
    "ckpt_dir",
    "wav2vec_dir",
    "quant_dir",
    "input_json",
    "input_image",
    "input_audio",
    "input_audio_person2",
    "prepared_input_json",
    "prepared_audio_dir",
    "save_file",
    "audio_save_dir",
    "monitor_log",
    "toolchain_bin_dir",
)


def normalize_args_paths(args: argparse.Namespace) -> None:
    cwd = Path.cwd()

    for name in PATH_ARGS:
        value = getattr(args, name, None)
        if value is None:
            continue
        expanded = value.expanduser()
        if not expanded.is_absolute():
            expanded = cwd / expanded
        setattr(args, name, Path(os.path.abspath(str(expanded))))

    if args.lora_dir:
        normalized: list[Path] = []
        for path in args.lora_dir:
            expanded = path.expanduser()
            if not expanded.is_absolute():
                expanded = cwd / expanded
            normalized.append(Path(os.path.abspath(str(expanded))))
        args.lora_dir = normalized


def run_with_monitoring(args: argparse.Namespace, cmd: list[str], run_env: dict[str, str]) -> int:
    proc = subprocess.Popen(cmd, cwd=str(args.project_dir), env=run_env)

    stop_event = threading.Event()
    monitor_thread: threading.Thread | None = None
    monitor_summary: dict[str, float] = {}

    if args.monitor:
        monitor_thread = threading.Thread(
            target=monitor_usage,
            args=(
                proc,
                args.monitor_interval,
                args.gpu_id,
                args.monitor_log,
                stop_event,
                monitor_summary,
            ),
            daemon=True,
        )
        monitor_thread.start()

    try:
        rc = proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        rc = 130
    finally:
        stop_event.set()
        if monitor_thread is not None:
            monitor_thread.join(timeout=3.0)

    if args.monitor:
        print(f"Monitor log written to: {args.monitor_log}")
        if "peak_system_ram_gb" in monitor_summary:
            print(f"Peak system RAM: {monitor_summary['peak_system_ram_gb']:.2f} GiB")
        if "peak_process_rss_gb" in monitor_summary:
            print(f"Peak process RSS: {monitor_summary['peak_process_rss_gb']:.2f} GiB")
        if "peak_gpu_used_mb" in monitor_summary:
            print(f"Peak GPU memory used: {monitor_summary['peak_gpu_used_mb']:.0f} MiB")

    return rc


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    normalize_args_paths(args)

    run_env = build_run_env(args)

    prepare_rc = prepare_inputs(args, run_env)
    if prepare_rc != 0:
        return prepare_rc

    if args.auto_fix_frame_num:
        autofix_rc = auto_fix_frame_num(args, run_env)
        if autofix_rc != 0:
            return autofix_rc
    elif args.frame_num % 4 != 1:
        print(
            f"Invalid --frame-num {args.frame_num}; "
            "InfiniteTalk requires frame_num=4n+1."
        )
        return 1

    if args.lora_scale and not args.lora_dir:
        print("--lora-scale requires --lora-dir.")
        return 1
    if args.lora_dir and args.lora_scale and len(args.lora_dir) != len(args.lora_scale):
        print("--lora-scale count must match --lora-dir count.")
        return 1

    if args.monitor_interval < 1.0:
        print("monitor interval below 1.0s is not allowed; clamping to 1.0s.")
        args.monitor_interval = 1.0

    cmd = build_cmd(args)
    print("Command:")
    print(shlex.join(cmd))

    args.save_file.parent.mkdir(parents=True, exist_ok=True)
    args.audio_save_dir.mkdir(parents=True, exist_ok=True)
    if args.monitor:
        args.monitor_log.parent.mkdir(parents=True, exist_ok=True)

    path_rc = validate_paths(args)
    if path_rc != 0:
        return path_rc

    toolchain_rc = validate_toolchain(args, run_env)
    if toolchain_rc != 0:
        return toolchain_rc

    cuda_rc = validate_cuda(args, run_env)
    if cuda_rc != 0:
        return cuda_rc

    if not args.execute:
        print("Dry run only. Re-run with --execute to run.")
        if args.monitor:
            print(
                f"Monitor config: interval={args.monitor_interval:.1f}s "
                f"log={args.monitor_log}"
            )
        return 0

    return run_with_monitoring(args, cmd, run_env)
