from __future__ import annotations

import argparse


def build_cmd(args: argparse.Namespace) -> list[str]:
    cmd = [
        str(args.python_bin),
        str(args.entrypoint),
        "--ckpt_dir",
        str(args.ckpt_dir),
        "--wav2vec_dir",
        str(args.wav2vec_dir),
        "--input_json",
        str(args.input_json),
        "--size",
        args.size,
        "--mode",
        args.mode,
        "--frame_num",
        str(args.frame_num),
        "--max_frame_num",
        str(args.max_frame_num),
        "--sample_steps",
        str(args.sample_steps),
        "--motion_frame",
        str(args.motion_frame),
        "--offload_model",
        "true",
        "--num_persistent_param_in_dit",
        str(args.num_persistent_param_in_dit),
        "--save_file",
        str(args.save_file),
        "--audio_save_dir",
        str(args.audio_save_dir),
    ]
    cmd.extend(["--quant", "fp8", "--quant_dir", str(args.quant_dir)])

    if args.lora_dir:
        cmd.append("--lora_dir")
        cmd.extend(str(path) for path in args.lora_dir)
        cmd.append("--lora_scale")
        if args.lora_scale:
            cmd.extend(str(v) for v in args.lora_scale)
        else:
            cmd.extend(["1.0"] * len(args.lora_dir))
    return cmd
