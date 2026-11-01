"""Extract domain video frames into leakage-reduced train/validation sets."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_VIDEO_DIR = PROJECT_DIR / "data" / "videos" / "train"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "data" / "frames"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=2.0,
        help="Frames extracted per second. Lower values reduce near-duplicate samples.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="Temporal tail of each video reserved for validation.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete an existing frame dataset before extraction.",
    )
    return parser.parse_args()


def find_videos(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def require_ffmpeg() -> str:
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError("ffmpeg is required and was not found on PATH.")
    return executable


def extract_frames(
    ffmpeg: str,
    video_path: Path,
    output_dir: Path,
    sample_fps: float,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={sample_fps}",
        "-pix_fmt",
        "rgb24",
        str(output_dir / "%08d.png"),
    ]
    subprocess.run(command, check=True)
    return sorted(output_dir.glob("*.png"))


def main() -> None:
    args = parse_args()
    if args.sample_fps <= 0:
        raise ValueError("--sample-fps must be positive.")
    if not 0.0 < args.val_fraction < 0.5:
        raise ValueError("--val-fraction must be greater than 0 and below 0.5.")

    videos = find_videos(args.video_dir)
    if not videos:
        raise FileNotFoundError(
            f"No training videos found below {args.video_dir.resolve()}."
        )

    train_dir = args.output_dir / "train"
    val_dir = args.output_dir / "val"
    if args.output_dir.exists():
        if not args.overwrite and (train_dir.exists() or val_dir.exists()):
            raise FileExistsError(
                f"{args.output_dir.resolve()} already contains frames; "
                "pass --overwrite to rebuild it."
            )
        if args.overwrite:
            shutil.rmtree(args.output_dir)
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    ffmpeg = require_ffmpeg()
    train_count = 0
    val_count = 0
    with tempfile.TemporaryDirectory(prefix="sr-video-frames-") as temporary:
        temporary_dir = Path(temporary)
        for video_index, video_path in enumerate(videos):
            stem = f"{video_index:03d}_{video_path.stem}"
            frames = extract_frames(
                ffmpeg,
                video_path,
                temporary_dir / stem,
                args.sample_fps,
            )
            if len(frames) < 2:
                raise ValueError(
                    f"{video_path.name} produced fewer than two sampled frames."
                )

            # Reserve the temporal tail instead of randomly mixing adjacent
            # frames across train/validation, which would inflate validation PSNR.
            val_size = max(1, round(len(frames) * args.val_fraction))
            split_index = len(frames) - val_size
            for frame_index, frame_path in enumerate(frames):
                destination_root = train_dir if frame_index < split_index else val_dir
                destination = destination_root / f"{stem}_{frame_path.name}"
                shutil.move(frame_path, destination)
                if frame_index < split_index:
                    train_count += 1
                else:
                    val_count += 1
            print(
                f"{video_path.name}: {split_index} train, {val_size} validation frames"
            )

    print(f"Dataset ready: {train_count} train and {val_count} validation frames")
    print(f"Train: {train_dir.resolve()}")
    print(f"Validation: {val_dir.resolve()}")


if __name__ == "__main__":
    main()
