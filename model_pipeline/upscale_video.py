"""Upscale a held-out video with a trained FSRCNN checkpoint."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import torch

from model import FSRCNN
from train import select_device

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DEFAULT_CHECKPOINT = SCRIPT_DIR / "fsrcnn_x2_best.pth"
DEFAULT_TEST_DIR = PROJECT_DIR / "data" / "videos" / "test"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "data" / "outputs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        help="Held-out input video. Defaults to the only video in data/videos/test.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    parser.add_argument("--preset", default="medium", help="libx264 encoder preset.")
    parser.add_argument("--crf", type=int, default=18, help="Output H.264 quality.")
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Optional frame limit for short smoke tests.",
    )
    return parser.parse_args()


def require_program(name: str) -> str:
    executable = shutil.which(name)
    if executable is None:
        raise RuntimeError(f"{name} is required and was not found on PATH.")
    return executable


def find_default_test_video() -> Path:
    extensions = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
    videos = sorted(
        path
        for path in DEFAULT_TEST_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    ) if DEFAULT_TEST_DIR.exists() else []
    if len(videos) != 1:
        raise ValueError(
            "Pass an input path, or place exactly one video in "
            f"{DEFAULT_TEST_DIR.resolve()}."
        )
    return videos[0]


def probe_video(ffprobe: str, video_path: Path) -> tuple[int, int, Fraction]:
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate",
        "-of",
        "json",
        str(video_path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    if not streams:
        raise ValueError(f"No video stream found in {video_path}.")
    stream = streams[0]
    width = int(stream["width"])
    height = int(stream["height"])
    frame_rate = Fraction(stream["avg_frame_rate"])
    if frame_rate <= 0:
        raise ValueError("The input video has an invalid frame rate.")
    return width, height, frame_rate


def load_model(checkpoint_path: Path, device: torch.device) -> FSRCNN:
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path.resolve()}. Train the model first."
        )
    checkpoint: Any = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Expected a training checkpoint containing model_state_dict.")
    model = FSRCNN(**checkpoint.get("model_config", {}))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model


def read_frame(stream: BinaryIO, frame_bytes: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < frame_bytes:
        chunk = stream.read(frame_bytes - len(chunks))
        if not chunk:
            break
        chunks.extend(chunk)
    return bytes(chunks)


def main() -> None:
    args = parse_args()
    input_path = (args.input or find_default_test_video()).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")
    if not 0 <= args.crf <= 51:
        raise ValueError("--crf must be between 0 and 51.")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("--max-frames must be positive.")

    output_path = (
        args.output
        or DEFAULT_OUTPUT_DIR / f"{input_path.stem}_fsrcnn_x2.mp4"
    ).resolve()
    if output_path == input_path:
        raise ValueError("Input and output paths must be different.")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = require_program("ffmpeg")
    ffprobe = require_program("ffprobe")
    width, height, frame_rate = probe_video(ffprobe, input_path)
    device = select_device(args.device)
    model = load_model(args.checkpoint.resolve(), device)
    output_width = width * 2
    output_height = height * 2
    fps_string = f"{frame_rate.numerator}/{frame_rate.denominator}"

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
    encoder = subprocess.Popen(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{output_width}x{output_height}",
            "-r",
            fps_string,
            "-i",
            "pipe:0",
            "-i",
            str(input_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-preset",
            args.preset,
            "-crf",
            str(args.crf),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-shortest",
            "-movflags",
            "+faststart",
            str(output_path),
        ],
        stdin=subprocess.PIPE,
    )
    if decoder.stdout is None or encoder.stdin is None:
        raise RuntimeError("Could not open ffmpeg frame pipes.")

    frame_bytes = width * height * 3
    frame_count = 0
    stopped_early = False
    try:
        with torch.inference_mode():
            while True:
                raw_frame = read_frame(decoder.stdout, frame_bytes)
                if not raw_frame:
                    break
                if len(raw_frame) != frame_bytes:
                    raise RuntimeError("Decoder returned a truncated video frame.")

                rgb = np.frombuffer(raw_frame, dtype=np.uint8).reshape(
                    height, width, 3
                )
                tensor = (
                    torch.from_numpy(rgb.copy())
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device=device, dtype=torch.float32)
                    .div_(255.0)
                )
                prediction = model(tensor).clamp_(0.0, 1.0)
                output_rgb = (
                    prediction.squeeze(0)
                    .mul_(255.0)
                    .round_()
                    .to(dtype=torch.uint8)
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                )
                encoder.stdin.write(output_rgb.tobytes())
                frame_count += 1
                if frame_count % 30 == 0:
                    print(f"Upscaled {frame_count} frames", flush=True)
                if args.max_frames is not None and frame_count >= args.max_frames:
                    stopped_early = True
                    break
    finally:
        if stopped_early:
            decoder.terminate()
        decoder.stdout.close()
        encoder.stdin.close()

    decoder_code = decoder.wait()
    encoder_code = encoder.wait()
    if (decoder_code and not stopped_early) or encoder_code:
        raise RuntimeError(
            f"ffmpeg failed (decoder={decoder_code}, encoder={encoder_code})."
        )
    print(f"Saved {frame_count} upscaled frames to {output_path}")


if __name__ == "__main__":
    main()
