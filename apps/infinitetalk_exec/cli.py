from __future__ import annotations

import argparse
from pathlib import Path

from .defaults import DEFAULT_TOOLCHAIN_BIN_DIR


def build_parser() -> argparse.ArgumentParser:
    workspace = Path(__file__).resolve().parents[2]
    project_dir = workspace / "infinitetalk"
    output_dir = workspace / "output"

    parser = argparse.ArgumentParser(
        description="Prepare and run InfiniteTalk with guarded defaults."
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=project_dir,
        help="Path to infinitetalk project root.",
    )
    parser.add_argument(
        "--python-bin",
        type=Path,
        default=project_dir / ".venv" / "bin" / "python",
        help="Python executable used to run generate_infinitetalk.py.",
    )
    parser.add_argument(
        "--entrypoint",
        type=Path,
        default=project_dir / "generate_infinitetalk.py",
        help="InfiniteTalk entrypoint script.",
    )
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=project_dir / "weights" / "Wan2.1-I2V-14B-480P",
    )
    parser.add_argument(
        "--wav2vec-dir",
        type=Path,
        default=project_dir / "weights" / "chinese-wav2vec2-base",
    )
    parser.add_argument(
        "--quant-dir",
        type=Path,
        default=project_dir
        / "weights"
        / "InfiniteTalk"
        / "quant_models"
        / "infinitetalk_single_fp8.safetensors",
        help="Path to fp8 quantized InfiniteTalk weights.",
    )
    parser.add_argument(
        "--lora-dir",
        type=Path,
        nargs="+",
        default=None,
        help="Optional external LoRA safetensors to apply.",
    )
    parser.add_argument(
        "--lora-scale",
        type=float,
        nargs="+",
        default=None,
        help="Optional LoRA scales (defaults to 1.0 for each provided --lora-dir).",
    )
    parser.add_argument(
        "--input-json",
        type=Path,
        default=project_dir / "examples" / "single_example_image.json",
    )
    parser.add_argument(
        "--input-image",
        type=Path,
        default=None,
        help="Direct image input path. If set with --input-audio, wrapper builds input JSON automatically.",
    )
    parser.add_argument(
        "--input-audio",
        type=Path,
        default=None,
        help="Direct audio input path for person1.",
    )
    parser.add_argument(
        "--input-audio-person2",
        type=Path,
        default=None,
        help="Optional direct audio input path for person2.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "A person is speaking naturally in a static, front-facing shot with "
            "stable background and natural lip sync."
        ),
        help="Prompt text used in direct asset mode.",
    )
    parser.add_argument(
        "--clip-seconds",
        type=float,
        default=None,
        help=(
            "If set, wrapper trims input audio from start offset and "
            "auto-computes frame_num for the requested duration."
        ),
    )
    parser.add_argument(
        "--audio-start-seconds",
        type=float,
        default=0.0,
        help="Audio trim start offset in seconds (used with --clip-seconds).",
    )
    parser.add_argument(
        "--prepared-input-json",
        type=Path,
        default=output_dir / "infinitetalk_auto_input.json",
        help="Generated input JSON path for direct asset mode.",
    )
    parser.add_argument(
        "--prepared-audio-dir",
        type=Path,
        default=output_dir / "infinitetalk_prepared_audio",
        help="Directory for auto-trimmed audio files in direct asset mode.",
    )
    parser.add_argument(
        "--save-file",
        type=Path,
        default=output_dir / "infinitetalk_run",
        help="Output prefix/path passed to --save_file.",
    )
    parser.add_argument(
        "--audio-save-dir",
        type=Path,
        default=output_dir / "infinitetalk_audio",
        help="Directory passed to --audio_save_dir.",
    )
    parser.add_argument(
        "--size",
        default="infinitetalk-480",
        choices=["infinitetalk-480", "infinitetalk-720"],
    )
    parser.add_argument("--mode", default="clip", choices=["clip", "streaming"])

    # Align defaults with upstream generate_infinitetalk.py.
    parser.add_argument("--frame-num", type=int, default=81)
    parser.add_argument(
        "--auto-fix-frame-num",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Auto-fix frame_num for InfiniteTalk constraints: enforce 4n+1 and "
            "cap by input audio duration to avoid runtime assertion."
        ),
    )
    parser.add_argument("--max-frame-num", type=int, default=1000)
    parser.add_argument("--sample-steps", type=int, default=40)
    parser.add_argument("--motion-frame", type=int, default=9)
    parser.add_argument("--num-persistent-param-in-dit", type=int, default=0)

    parser.add_argument(
        "--monitor",
        action="store_true",
        help="Monitor RAM/VRAM usage during execution and write a CSV log.",
    )
    parser.add_argument(
        "--monitor-interval",
        type=float,
        default=2.0,
        help="Seconds between monitor samples (minimum 1.0).",
    )
    parser.add_argument(
        "--monitor-log",
        type=Path,
        default=output_dir / "infinitetalk_run_usage.csv",
        help="Path to CSV usage log written when --monitor is enabled.",
    )
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=0,
        help="GPU id for VRAM query via nvidia-smi.",
    )
    parser.add_argument(
        "--toolchain-bin-dir",
        type=Path,
        default=DEFAULT_TOOLCHAIN_BIN_DIR,
        help=(
            "Directory prepended to PATH for subprocess runs "
            "(expected to contain ffmpeg, ffprobe, gcc, g++)."
        ),
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually run the command. Default is dry-run only.",
    )
    return parser
