"""Evaluate FSRCNN against bicubic on held-out high-resolution video frames."""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from train import select_device
from upscale_video import (
    DEFAULT_CHECKPOINT,
    find_default_test_video,
    load_model,
    probe_video,
    read_frame,
    require_program,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    return parser.parse_args()


def psnr(mse: float) -> float:
    return 10.0 * math.log10(1.0 / max(mse, 1e-12))


def main() -> None:
    args = parse_args()
    if args.frames < 1:
        raise ValueError("--frames must be positive.")
    input_path = (args.input or find_default_test_video()).resolve()
    ffmpeg = require_program("ffmpeg")
    ffprobe = require_program("ffprobe")
    width, height, _ = probe_video(ffprobe, input_path)
    if width % 2 or height % 2:
        raise ValueError("Held-out video dimensions must be even for 2x evaluation.")

    device = select_device(args.device)
    model = load_model(args.checkpoint.resolve(), device)
    decoder = subprocess.Popen(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if decoder.stdout is None:
        raise RuntimeError("Could not open the ffmpeg decode pipe.")

    frame_bytes = width * height * 3
    neural_mse = 0.0
    bicubic_mse = 0.0
    evaluated = 0
    try:
        with torch.inference_mode():
            while evaluated < args.frames:
                raw_frame = read_frame(decoder.stdout, frame_bytes)
                if not raw_frame:
                    break
                if len(raw_frame) != frame_bytes:
                    raise RuntimeError("Decoder returned a truncated frame.")

                rgb = np.frombuffer(raw_frame, dtype=np.uint8).reshape(
                    height, width, 3
                )
                target = (
                    torch.from_numpy(rgb.copy())
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device=device, dtype=torch.float32)
                    .div_(255.0)
                )
                low_resolution = F.interpolate(
                    target,
                    size=(height // 2, width // 2),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                )
                prediction = model(low_resolution).clamp_(0.0, 1.0)
                baseline = F.interpolate(
                    low_resolution,
                    size=(height, width),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                ).clamp_(0.0, 1.0)
                neural_mse += F.mse_loss(prediction, target).item()
                bicubic_mse += F.mse_loss(baseline, target).item()
                evaluated += 1
    finally:
        decoder.terminate()
        decoder.stdout.close()
        decoder.wait()

    if not evaluated:
        raise RuntimeError("No video frames were decoded.")
    neural_psnr = psnr(neural_mse / evaluated)
    bicubic_psnr = psnr(bicubic_mse / evaluated)
    print(f"Evaluated {evaluated} held-out frames on {device}")
    print(f"FSRCNN PSNR:  {neural_psnr:.2f} dB")
    print(f"Bicubic PSNR: {bicubic_psnr:.2f} dB")
    print(f"Delta:         {neural_psnr - bicubic_psnr:+.2f} dB")
    if neural_psnr <= bicubic_psnr:
        print("Result: the checkpoint does not yet beat the bicubic baseline.")
    else:
        print("Result: the checkpoint beats the bicubic baseline.")


if __name__ == "__main__":
    main()
