"""Download a 1080p sample and write paired 480p / 1080p training frames.

The clip is Big Buck Bunny from the public Google sample bucket. FFmpeg trims
the first minute and writes matching frames:

    data/train_hr/frame_0000.png   1920 x 1080
    data/train_lr/frame_0000.png    854 x 480

``train.py`` only needs the high-resolution images. Point it at the HR folder:

    python train.py --data-dir data/train_hr

Pass ``--every 1`` to keep every frame in that minute (about 1,400–1,800
pairs). The default keeps 2 frames per second, which is enough to train on
without storing several gigabytes of near-duplicate frames.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
VIDEO_URL = "https://storage.googleapis.com/gtv-videos-bucket/sample/BigBuckBunny.mp4"
# The Google sample bucket currently rejects anonymous downloads. This 1080p
# Big Buck Bunny clip is the public fallback used when that URL returns 403.
FALLBACK_VIDEO_URL = (
    "https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/1080/"
    "Big_Buck_Bunny_1080_10s_20MB.mp4"
)
HR_SIZE = (1920, 1080)
LR_SIZE = (854, 480)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=VIDEO_URL)
    parser.add_argument(
        "--video",
        type=Path,
        default=SCRIPT_DIR / "sample_1080p.mp4",
        help="Where the downloaded 1080p source is stored.",
    )
    parser.add_argument(
        "--hr-dir",
        type=Path,
        default=SCRIPT_DIR / "data" / "train_hr",
    )
    parser.add_argument(
        "--lr-dir",
        type=Path,
        default=SCRIPT_DIR / "data" / "train_lr",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
        help="Seconds of the source clip to turn into frame pairs.",
    )
    parser.add_argument(
        "--every",
        type=int,
        default=15,
        help="Keep one frame out of every N source frames. 1 keeps them all.",
    )
    parser.add_argument(
        "--web-sample",
        type=Path,
        default=SCRIPT_DIR.parent / "web_app" / "public" / "sample_480p.mp4",
        help="854x480 H.264 clip written for the React player. Pass '' to skip.",
    )
    parser.add_argument(
        "--web-seconds",
        type=float,
        default=10.0,
        help="Length of the browser sample clip.",
    )
    return parser.parse_args()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"Using existing video: {destination}")
        return

    candidates = [url]
    if url == VIDEO_URL and FALLBACK_VIDEO_URL not in candidates:
        candidates.append(FALLBACK_VIDEO_URL)

    last_error: Exception | None = None
    for candidate in candidates:
        temporary = destination.with_suffix(".mp4.part")
        if temporary.exists():
            temporary.unlink()
        print(f"Downloading 1080p sample training video from {candidate} ...")
        try:
            request = urllib.request.Request(
                candidate,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                with temporary.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
        except Exception as error:
            last_error = error
            temporary.unlink(missing_ok=True)
            print(f"Download failed ({error}).")
            continue
        temporary.replace(destination)
        print("Download complete.")
        return

    raise RuntimeError(f"Could not download a 1080p sample video: {last_error}")


def probe_fps(video: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return 24.0
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate",
            "-of",
            "csv=p=0",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rate = result.stdout.strip()
    if "/" in rate:
        numerator, denominator = rate.split("/", 1)
        denominator_value = float(denominator)
        if denominator_value == 0:
            return 24.0
        return float(numerator) / denominator_value
    return float(rate) if rate else 24.0


def clear_frames(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for path in directory.glob("frame_*.png"):
        path.unlink()


def extract_with_ffmpeg(
    video: Path,
    hr_dir: Path,
    lr_dir: Path,
    duration: float,
    every: int,
) -> int:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("ffmpeg")

    fps = probe_fps(video)
    output_fps = fps / every
    clear_frames(hr_dir)
    clear_frames(lr_dir)

    def export(width: int, height: int, directory: Path) -> None:
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-t",
                f"{duration}",
                "-i",
                str(video),
                "-vf",
                f"fps={output_fps},scale={width}:{height}:flags=bicubic",
                "-start_number",
                "0",
                str(directory / "frame_%04d.png"),
            ],
            check=True,
        )

    print(
        f"Writing {output_fps:.3f} fps pairs for {duration:.0f}s "
        f"({HR_SIZE[0]}x{HR_SIZE[1]} and {LR_SIZE[0]}x{LR_SIZE[1]}) ..."
    )
    export(*HR_SIZE, hr_dir)
    export(*LR_SIZE, lr_dir)
    return len(list(hr_dir.glob("frame_*.png")))


def extract_with_opencv(
    video: Path,
    hr_dir: Path,
    lr_dir: Path,
    duration: float,
    every: int,
) -> int:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "Install ffmpeg, or install opencv-python to extract frames."
        ) from error

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
    max_frames = int(fps * duration)
    clear_frames(hr_dir)
    clear_frames(lr_dir)

    written = 0
    frame_index = 0
    print("Processing frames into LR/HR pairs ...")
    try:
        while capture.isOpened() and frame_index < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % every == 0:
                hr_frame = cv2.resize(frame, HR_SIZE, interpolation=cv2.INTER_CUBIC)
                lr_frame = cv2.resize(frame, LR_SIZE, interpolation=cv2.INTER_CUBIC)
                cv2.imwrite(str(hr_dir / f"frame_{written:04d}.png"), hr_frame)
                cv2.imwrite(str(lr_dir / f"frame_{written:04d}.png"), lr_frame)
                written += 1
            frame_index += 1
    finally:
        capture.release()
    return written


def write_web_sample(video: Path, destination: Path, seconds: float) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to encode the browser sample.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Encoding {seconds:.0f}s 480p browser sample to {destination} ...")
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-t",
            f"{seconds}",
            "-i",
            str(video),
            "-an",
            "-vf",
            f"scale={LR_SIZE[0]}:{LR_SIZE[1]}:flags=bicubic",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        check=True,
    )


def main() -> None:
    args = parse_args()
    if args.every < 1:
        raise SystemExit("--every must be at least 1")
    if args.duration <= 0:
        raise SystemExit("--duration must be positive")

    download(args.url, args.video)
    try:
        count = extract_with_ffmpeg(
            args.video, args.hr_dir, args.lr_dir, args.duration, args.every
        )
    except FileNotFoundError:
        count = extract_with_opencv(
            args.video, args.hr_dir, args.lr_dir, args.duration, args.every
        )

    hr_count = len(list(args.hr_dir.glob("frame_*.png")))
    lr_count = len(list(args.lr_dir.glob("frame_*.png")))
    if hr_count == 0 or hr_count != lr_count:
        raise SystemExit(
            f"Frame pair mismatch: {hr_count} HR frames and {lr_count} LR frames."
        )

    web_sample = str(args.web_sample).strip()
    if web_sample:
        write_web_sample(args.video, Path(web_sample), args.web_seconds)

    print(f"Successfully extracted {count} frame pairs for PyTorch training.")
    print(f"HR: {args.hr_dir}")
    print(f"LR: {args.lr_dir}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(error, file=sys.stderr)
        raise SystemExit(error.returncode) from error
