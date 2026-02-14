from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path


def _resolve_json_path(project_dir: Path, raw_path: str | Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return project_dir / path


def _relative_to_project(project_dir: Path, path: Path) -> str:
    return Path(os.path.relpath(path, project_dir)).as_posix()


def _load_input_payload(input_json: Path) -> dict | None:
    try:
        return json.loads(input_json.read_text(encoding="utf-8"))
    except Exception:
        return None


def _resolve_audio_paths(project_dir: Path, payload: dict) -> list[Path]:
    cond_audio = payload.get("cond_audio", {})
    if not isinstance(cond_audio, dict):
        return []

    paths: list[Path] = []
    for rel in cond_audio.values():
        if not rel:
            continue
        paths.append(_resolve_json_path(project_dir, rel))
    return paths


def _read_audio_duration_s(audio_path: Path, run_env: dict[str, str]) -> float | None:
    ffprobe = shutil.which("ffprobe", path=run_env.get("PATH"))
    if ffprobe is None:
        return None
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    try:
        out = subprocess.check_output(
            cmd,
            text=True,
            timeout=5.0,
            env=run_env,
        ).strip()
        return float(out) if out else None
    except Exception:
        return None


def _trim_audio_with_ffmpeg(
    ffmpeg_bin: str,
    src: Path,
    dst: Path,
    start_seconds: float,
    clip_seconds: float,
    run_env: dict[str, str],
) -> int:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_seconds}",
        "-t",
        f"{clip_seconds}",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        str(dst),
    ]
    try:
        result = subprocess.run(cmd, env=run_env, check=False)
    except Exception as exc:
        print(f"Failed to run ffmpeg for audio trim: {exc}")
        return 1
    if result.returncode != 0:
        print(f"Audio trim failed for input: {src}")
        return 1
    return 0


def _frame_num_from_seconds(seconds: float) -> int:
    emb_len = int(seconds * 25.0)
    max_allowed = max(emb_len - 1, 1)
    return ((max_allowed - 1) // 4) * 4 + 1


def prepare_inputs(args: argparse.Namespace, run_env: dict[str, str]) -> int:
    direct_mode = any(
        [
            args.input_image is not None,
            args.input_audio is not None,
            args.input_audio_person2 is not None,
            args.clip_seconds is not None,
        ]
    )
    if not direct_mode:
        return 0

    if args.input_image is None or args.input_audio is None:
        print(
            "Direct asset mode requires both --input-image and --input-audio "
            "(person1)."
        )
        return 1

    if not args.input_image.exists():
        print(f"Missing --input-image: {args.input_image}")
        return 1
    if not args.input_audio.exists():
        print(f"Missing --input-audio: {args.input_audio}")
        return 1
    if args.input_audio_person2 is not None and not args.input_audio_person2.exists():
        print(f"Missing --input-audio-person2: {args.input_audio_person2}")
        return 1

    if args.clip_seconds is not None and args.clip_seconds <= 0:
        print("--clip-seconds must be > 0.")
        return 1
    if args.audio_start_seconds < 0:
        print("--audio-start-seconds must be >= 0.")
        return 1

    image_path = args.input_image
    audio1_path = args.input_audio
    audio2_path = args.input_audio_person2

    if args.clip_seconds is not None:
        ffmpeg_bin = shutil.which("ffmpeg", path=run_env.get("PATH"))
        if ffmpeg_bin is None:
            print("ffmpeg not found in PATH; cannot trim audio for --clip-seconds.")
            return 1

        args.prepared_audio_dir.mkdir(parents=True, exist_ok=True)
        start_ms = int(args.audio_start_seconds * 1000)
        dur_ms = int(args.clip_seconds * 1000)

        prepared_audio1 = args.prepared_audio_dir / (
            f"{audio1_path.stem}_s{start_ms}_d{dur_ms}.wav"
        )
        rc = _trim_audio_with_ffmpeg(
            ffmpeg_bin=ffmpeg_bin,
            src=audio1_path,
            dst=prepared_audio1,
            start_seconds=args.audio_start_seconds,
            clip_seconds=args.clip_seconds,
            run_env=run_env,
        )
        if rc != 0:
            return rc
        audio1_path = prepared_audio1

        if audio2_path is not None:
            prepared_audio2 = args.prepared_audio_dir / (
                f"{audio2_path.stem}_s{start_ms}_d{dur_ms}.wav"
            )
            rc = _trim_audio_with_ffmpeg(
                ffmpeg_bin=ffmpeg_bin,
                src=audio2_path,
                dst=prepared_audio2,
                start_seconds=args.audio_start_seconds,
                clip_seconds=args.clip_seconds,
                run_env=run_env,
            )
            if rc != 0:
                return rc
            audio2_path = prepared_audio2

        computed_frame_num = _frame_num_from_seconds(args.clip_seconds)
        print(
            "Computed frame_num from --clip-seconds: "
            f"{args.clip_seconds:.3f}s -> frame_num={computed_frame_num}"
        )
        args.frame_num = computed_frame_num

    input_payload = {
        "prompt": args.prompt,
        "cond_video": _relative_to_project(args.project_dir, image_path),
        "cond_audio": {
            "person1": _relative_to_project(args.project_dir, audio1_path),
        },
    }
    if audio2_path is not None:
        input_payload["cond_audio"]["person2"] = _relative_to_project(
            args.project_dir, audio2_path
        )

    args.prepared_input_json.parent.mkdir(parents=True, exist_ok=True)
    args.prepared_input_json.write_text(
        json.dumps(input_payload, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )
    args.input_json = args.prepared_input_json
    print(f"Prepared input JSON: {args.input_json}")
    return 0


def auto_fix_frame_num(args: argparse.Namespace, run_env: dict[str, str]) -> int:
    if args.frame_num < 1:
        print(f"Invalid --frame-num {args.frame_num}; must be >= 1.")
        return 1

    # InfiniteTalk requires 4n+1.
    if args.frame_num % 4 != 1:
        fixed = ((args.frame_num - 1) // 4) * 4 + 1
        if fixed < 1:
            fixed = 1
        print(f"Auto-fix frame_num: {args.frame_num} -> {fixed} (enforce 4n+1)")
        args.frame_num = fixed

    payload = _load_input_payload(args.input_json)
    if payload is None:
        return 0

    audio_paths = _resolve_audio_paths(args.project_dir, payload)
    if not audio_paths:
        return 0

    durations: list[float] = []
    for audio_path in audio_paths:
        # Skip precomputed embedding paths (e.g., .pt).
        if audio_path.suffix.lower() == ".pt":
            continue
        dur = _read_audio_duration_s(audio_path, run_env)
        if dur is not None and dur > 0:
            durations.append(dur)

    if not durations:
        return 0

    min_duration = min(durations)
    # Upstream uses `video_length = audio_duration * 25` and then `int(video_length)`.
    audio_emb_len = int(min_duration * 25.0)
    # Runtime assertion is: full_audio_emb.shape[0] <= frame_num -> fail.
    max_allowed = audio_emb_len - 1
    if max_allowed < 1:
        print(
            "Audio is too short for clip generation after embedding. "
            f"duration={min_duration:.3f}s"
        )
        return 1

    max_allowed_4n1 = ((max_allowed - 1) // 4) * 4 + 1
    if max_allowed_4n1 < 1:
        max_allowed_4n1 = 1

    if args.frame_num > max_allowed_4n1:
        print(
            "Auto-cap frame_num by audio length: "
            f"{args.frame_num} -> {max_allowed_4n1} "
            f"(min_audio={min_duration:.3f}s, emb_len={audio_emb_len})"
        )
        args.frame_num = max_allowed_4n1
    return 0


def validate_paths(args: argparse.Namespace) -> int:
    missing = []
    basic_checks = [
        ("python", args.python_bin),
        ("entrypoint", args.entrypoint),
        ("ckpt_dir", args.ckpt_dir),
        ("wav2vec_dir", args.wav2vec_dir),
        ("input_json", args.input_json),
    ]
    for name, path in basic_checks:
        if not path.exists():
            missing.append(f"- {name}: {path}")

    if args.lora_dir:
        for idx, lora_path in enumerate(args.lora_dir, start=1):
            if not lora_path.exists():
                missing.append(f"- lora_dir[{idx}]: {lora_path}")

    # Minimal base files required from Wan2.1 repo for quant mode.
    wan_minimal_required = [
        ("wan_config", args.ckpt_dir / "config.json"),
        ("wan_vae", args.ckpt_dir / "Wan2.1_VAE.pth"),
        ("wan_t5_checkpoint", args.ckpt_dir / "models_t5_umt5-xxl-enc-bf16.pth"),
        (
            "wan_clip_checkpoint",
            args.ckpt_dir / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
        ),
        ("wan_t5_tokenizer", args.ckpt_dir / "google" / "umt5-xxl" / "spiece.model"),
        (
            "wan_clip_tokenizer",
            args.ckpt_dir / "xlm-roberta-large" / "sentencepiece.bpe.model",
        ),
        ("wav2vec_config", args.wav2vec_dir / "config.json"),
        ("wav2vec_preprocessor", args.wav2vec_dir / "preprocessor_config.json"),
    ]
    for name, path in wan_minimal_required:
        if not path.exists():
            missing.append(f"- {name}: {path}")

    if not (
        (args.wav2vec_dir / "model.safetensors").exists()
        or (args.wav2vec_dir / "pytorch_model.bin").exists()
    ):
        missing.append(
            "- wav2vec_model: "
            f"expected {(args.wav2vec_dir / 'model.safetensors')} or "
            f"{(args.wav2vec_dir / 'pytorch_model.bin')}"
        )

    # fp8 quant-specific files.
    if not args.quant_dir.exists():
        missing.append(f"- quant_dir: {args.quant_dir}")
    quant_map = args.quant_dir.with_suffix(".json")
    if not quant_map.exists():
        missing.append(f"- quant_map_json: {quant_map}")

    quant_root = args.quant_dir.parent
    t5_quant = quant_root / "t5_fp8.safetensors"
    t5_quant_map = quant_root / "t5_map_fp8.json"
    if not t5_quant.exists():
        missing.append(f"- t5_quant_weights: {t5_quant}")
    if not t5_quant_map.exists():
        missing.append(f"- t5_quant_map_json: {t5_quant_map}")

    # Validate sample assets referenced by input_json.
    if args.input_json.exists():
        payload = _load_input_payload(args.input_json)
        if payload is None:
            missing.append(f"- input_json parse error: {args.input_json}")
        else:
            prompt = payload.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                missing.append("- input_json missing required non-empty field: prompt")
            cond_video = payload.get("cond_video")
            cond_audio = payload.get("cond_audio", {})
            if cond_video:
                cond_video_path = _resolve_json_path(args.project_dir, cond_video)
                if not cond_video_path.exists():
                    missing.append(f"- cond_video from input_json: {cond_video_path}")
            if isinstance(cond_audio, dict):
                for key, rel_path in cond_audio.items():
                    if rel_path:
                        audio_path = _resolve_json_path(args.project_dir, rel_path)
                        if not audio_path.exists():
                            missing.append(
                                f"- cond_audio[{key}] from input_json: {audio_path}"
                            )

    if missing:
        print("Missing required paths:")
        print("\n".join(missing))
        return 1
    return 0
