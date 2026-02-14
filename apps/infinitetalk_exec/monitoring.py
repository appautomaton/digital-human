from __future__ import annotations

import csv
import subprocess
import threading
import time
from pathlib import Path


def read_system_ram_gb() -> tuple[float, float] | tuple[None, None]:
    meminfo_path = Path("/proc/meminfo")
    if not meminfo_path.exists():
        return (None, None)

    values: dict[str, int] = {}
    with meminfo_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            parts = rest.strip().split()
            if not parts:
                continue
            try:
                values[key] = int(parts[0])
            except ValueError:
                continue

    total_kb = values.get("MemTotal")
    avail_kb = values.get("MemAvailable")
    if total_kb is None or avail_kb is None:
        return (None, None)

    used_kb = max(total_kb - avail_kb, 0)
    gb_div = 1024 * 1024
    return (used_kb / gb_div, total_kb / gb_div)


def read_process_rss_gb(pid: int) -> float | None:
    status_path = Path(f"/proc/{pid}/status")
    if not status_path.exists():
        return None

    with status_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("VmRSS:"):
                continue
            parts = line.split()
            if len(parts) < 2:
                return None
            try:
                rss_kb = int(parts[1])
            except ValueError:
                return None
            return rss_kb / (1024 * 1024)
    return None


def read_gpu_vram_mb(gpu_id: int) -> tuple[float, float] | tuple[None, None]:
    cmd = [
        "nvidia-smi",
        "--id",
        str(gpu_id),
        "--query-gpu=memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=1.0)
    except (FileNotFoundError, subprocess.SubprocessError):
        return (None, None)

    line = out.strip().splitlines()
    if not line:
        return (None, None)

    parts = [p.strip() for p in line[0].split(",")]
    if len(parts) != 2:
        return (None, None)

    try:
        used_mb = float(parts[0])
        total_mb = float(parts[1])
    except ValueError:
        return (None, None)
    return (used_mb, total_mb)


def monitor_usage(
    proc: subprocess.Popen[bytes] | subprocess.Popen[str],
    interval_s: float,
    gpu_id: int,
    log_path: Path,
    stop_event: threading.Event,
    summary: dict[str, float],
) -> None:
    start_ts = time.monotonic()
    headers = [
        "elapsed_s",
        "system_ram_used_gb",
        "system_ram_total_gb",
        "process_rss_gb",
        "gpu_used_mb",
        "gpu_total_mb",
    ]

    with log_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)

        while True:
            elapsed = time.monotonic() - start_ts
            sys_used, sys_total = read_system_ram_gb()
            proc_rss = read_process_rss_gb(proc.pid)
            gpu_used, gpu_total = read_gpu_vram_mb(gpu_id)

            writer.writerow(
                [
                    f"{elapsed:.2f}",
                    "" if sys_used is None else f"{sys_used:.3f}",
                    "" if sys_total is None else f"{sys_total:.3f}",
                    "" if proc_rss is None else f"{proc_rss:.3f}",
                    "" if gpu_used is None else f"{gpu_used:.1f}",
                    "" if gpu_total is None else f"{gpu_total:.1f}",
                ]
            )
            handle.flush()

            if sys_used is not None:
                summary["peak_system_ram_gb"] = max(
                    summary.get("peak_system_ram_gb", 0.0),
                    sys_used,
                )
            if proc_rss is not None:
                summary["peak_process_rss_gb"] = max(
                    summary.get("peak_process_rss_gb", 0.0),
                    proc_rss,
                )
            if gpu_used is not None:
                summary["peak_gpu_used_mb"] = max(
                    summary.get("peak_gpu_used_mb", 0.0),
                    gpu_used,
                )

            if stop_event.is_set() or proc.poll() is not None:
                break
            stop_event.wait(interval_s)
