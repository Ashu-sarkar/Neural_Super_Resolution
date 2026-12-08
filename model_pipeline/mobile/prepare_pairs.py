"""Build HR/LR frame pairs, including H.264-damaged LR, for train_mixed.py.

For every source clip the HR target is the clip itself (deinterlaced and
cropped to even size). LR inputs are made by FFmpeg: a 2x bicubic downscale,
stored clean and after an H.264 round trip at several CRFs, so the model
sees the compression damage real web video carries.

Clips listed with a split are cut in time: the first 70% trains, the next
10% validates (checkpoint choice) and the last 15% is the test set, with
gaps between them. Clips marked "test" are used only for testing.

Output: data/pairs/<split>/<clip>.npz with uint8 arrays hr, lr_clean, lr_crf<N>.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "pairs"
SAMPLES = Path.home() / "Desktop" / "Samples"
CRFS = (23, 28, 33)

# name: (path, interlaced, max frames per role, which roles)
CLIPS = {
    "akiyo": (SAMPLES / "akiyo_cif.y4m", False, "split"),
    "bus": (SAMPLES / "bus_cif.y4m", False, "split"),
    "football": (SAMPLES / "football_422_ntsc.y4m", True, "split"),
    "godachinmalki": (ROOT / "data/videos/train/Godachinmalki_waterfalls_video.webm", False, "train"),
    "racehorse": (ROOT / "data/videos/train/Racehorse_Falls_video_01.webm", False, "train"),
    "sipi_falls": (ROOT / "data/videos/test/Sipi_Falls_view.webm", False, "test"),
    "big_buck_bunny": (ROOT / "data/videos/test_extra/Big_Buck_Bunny_1080_10s_20MB.mp4", False, "test"),
    "thetestdata": (ROOT / "web_app/public/local/test2.mp4", False, "test"),
}
# REDS validation set, sharp frames 4x-downscaled to 320x180 (CC BY 4.0,
# https://seungjunnah.github.io/Datasets/reds.html). Whole sequences are split.
REDS = SAMPLES / "val 3" / "val_sharp_bicubic" / "X4"
REDS_TEST, REDS_VAL = {0, 5, 10, 15, 20, 25}, {3, 18}
for seq in range(30):
    role = "test" if seq in REDS_TEST else "val" if seq in REDS_VAL else "train"
    CLIPS[f"reds_{seq:03d}"] = (REDS / f"{seq:03d}", False, role)
PER_ROLE = {"train": 60, "val": 6, "test": 10}
PER_ROLE_REDS = {"train": 20, "val": 6, "test": 10}


def source(path: Path) -> list[str]:
    """FFmpeg input args: a video file, or a folder of numbered PNG frames."""
    return ["-framerate", "24", "-i", str(path / "%08d.png")] if path.is_dir() else ["-i", str(path)]


def probe(path: Path) -> tuple[int, int]:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            *(["-f", "image2"] if path.is_dir() else []),
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            str(path / "%08d.png") if path.is_dir() else str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    s = json.loads(out.stdout)["streams"][0]
    return s["width"], s["height"]


def decode(path: Path, vf: str, w: int, h: int) -> np.ndarray:
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            *source(path),
            "-vf",
            vf,
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def pick(lo: int, hi: int, n: int) -> list[int]:
    return sorted(set(np.linspace(lo, hi - 1, num=min(n, hi - lo)).round().astype(int).tolist()))


def main() -> None:
    only = set(sys.argv[1:])
    for name, (path, interlaced, kind) in CLIPS.items():
        if only and name not in only:
            continue
        if not path.exists():
            print(f"{name}: {path} not found, skipped", flush=True)
            continue
        w, h = probe(path)
        # Big sources are halved first so HR is a sharp, realistic 1080p-to-540p target.
        pre = ["bwdif=mode=0"] if interlaced else []
        if h > 720:
            pre.append("scale=iw/2:ih/2:flags=lanczos")
            w, h = w // 2, h // 2
        w, h = w // 4 * 4, h // 4 * 4  # LR stays even for 4:2:0 encoding
        base = ",".join([*pre, f"crop={w}:{h}:0:0"])
        hr = decode(path, base, w, h)
        n = len(hr)
        if kind == "split":
            roles = {"train": (0, int(0.7 * n)), "val": (int(0.72 * n), int(0.82 * n)), "test": (int(0.85 * n), n)}
        else:
            roles = {kind: (0, n)}
        per = PER_ROLE_REDS if name.startswith("reds_") else PER_ROLE
        idx = {r: pick(a, b, per[r]) for r, (a, b) in roles.items()}

        down = f"{base},scale={w // 2}:{h // 2}:flags=bicubic"
        lrs = {"lr_clean": decode(path, down, w // 2, h // 2)}
        with tempfile.TemporaryDirectory() as tmp:
            for crf in CRFS:
                enc = Path(tmp) / f"crf{crf}.mp4"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-y",
                        *source(path),
                        "-vf",
                        down,
                        "-fps_mode",
                        "passthrough",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "medium",
                        "-crf",
                        str(crf),
                        "-pix_fmt",
                        "yuv420p",
                        str(enc),
                    ],
                    check=True,
                )
                lrs[f"lr_crf{crf}"] = decode(enc, "null", w // 2, h // 2)
        for k, v in lrs.items():
            assert len(v) == n, f"{name} {k}: {len(v)} frames vs {n}"
        for role, ids in idx.items():
            (OUT / role).mkdir(parents=True, exist_ok=True)
            np.savez(OUT / role / f"{name}.npz", hr=hr[ids], **{k: v[ids] for k, v in lrs.items()})
            print(f"{name:15s} {role:5s} {len(ids):3d} frames  HR {w}x{h}  LR {w // 2}x{h // 2}", flush=True)


if __name__ == "__main__":
    main()
