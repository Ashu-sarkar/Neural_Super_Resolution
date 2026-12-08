"""Lecture test pairs: what a viewer of a 480p lecture stream gets.

HR (truth) is the lecture at 960p (1080p sources) or 720p (720p sources).
LR is a 2x bicubic downscale, kept clean and also encoded at streaming-like
bitrates with H.264 and AV1 (the codec YouTube served in our 480p test).

    python lecture_pairs.py data/videos/nptel data/pairs/lecture_test
    python lecture_pairs.py data/videos/nptel_train data/pairs/lecture_train 5   # frames per clip
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_pairs import decode, pick, probe

FRAMES = 8
# kbit/s for an 854x480 stream; scaled by pixel count for other sizes
BITRATE_480P = {"h264": 500, "av1": 300}


def encode(src: Path, vf: str, out: Path, codec: str, kbps: int) -> None:
    enc = ["-c:v", "libx264", "-preset", "medium"] if codec == "h264" else ["-c:v", "libsvtav1", "-preset", "8"]
    rate = ["-b:v", f"{kbps}k"] + (
        ["-maxrate", f"{int(kbps * 1.5)}k", "-bufsize", f"{kbps * 2}k"] if codec == "h264" else []
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(src),
            "-vf",
            vf,
            "-fps_mode",
            "passthrough",
            *enc,
            *rate,
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(out),
        ],
        check=True,
    )


def one(path: Path, out_dir: Path, frames: int) -> None:
    w0, h0 = probe(path)
    w, h = (1708, 960) if h0 >= 1080 else (w0 // 4 * 4, h0 // 4 * 4)
    hr_vf = f"scale={w}:{h}:flags=lanczos" if (w, h) != (w0, h0) else "null"
    hr = decode(path, hr_vf, w, h)
    ids = pick(0, len(hr), frames)
    lr_vf = f"{hr_vf},scale={w // 2}:{h // 2}:flags=bicubic"
    lrs = {"lr_clean": decode(path, lr_vf, w // 2, h // 2)}
    scale = (w // 2) * (h // 2) / (854 * 480)
    with tempfile.TemporaryDirectory() as tmp:
        for codec, kbps in BITRATE_480P.items():
            enc = Path(tmp) / f"{codec}.mkv"
            encode(path, lr_vf, enc, codec, max(100, int(kbps * scale)))
            lrs[f"lr_{codec}"] = decode(enc, "null", w // 2, h // 2)
    n = min(len(hr), *(len(v) for v in lrs.values()))
    ids = [i for i in ids if i < n]
    np.savez(out_dir / f"{path.stem}.npz", hr=hr[ids], **{k: v[ids] for k, v in lrs.items()})
    counts = [len(v) for v in lrs.values()]
    print(
        f"{path.stem:18s} HR {w}x{h} LR {w // 2}x{h // 2} frames {len(ids)} (src {len(hr)}, codecs {counts})",
        flush=True,
    )


def main(src_dir: Path, out_dir: Path, frames: int = FRAMES) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor

    paths = [p for p in sorted(src_dir.glob("*.mp4")) if not (out_dir / f"{p.stem}.npz").exists()]
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(one, paths, [out_dir] * len(paths), [frames] * len(paths)))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), *(int(a) for a in sys.argv[3:4]))
