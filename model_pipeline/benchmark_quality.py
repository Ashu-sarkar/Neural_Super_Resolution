"""Quality gate: compare SR models against bicubic on held-out HR videos.

Each HR frame is downscaled 2x (bicubic, antialiased, as in training), then
upscaled by every model and by bicubic. Outputs are quantised to 8 bits
(what the browser displays) and scored with a 4 px border crop:

* PSNR (RGB)          - pixel fidelity
* SSIM (Y, 11x11 gauss) - structural fidelity
* colour bias         - worst per-channel mean error in 8-bit levels;
                        catches casts PSNR can hide

Models can be PyTorch checkpoints (FSRCNN or FastSR) or ONNX files (run with
onnxruntime on CPU; FP16-IO models are fed FP16).

Example:
    python benchmark_quality.py fsrcnn_x2_best.pth fastsr.pth web.onnx \\
        --videos ../data/videos/test ../data/videos/test_extra --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import build_model
from train import select_device
from upscale_video import probe_video, require_program

VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
BORDER = 4

Upscaler = Callable[[torch.Tensor], torch.Tensor]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", type=Path, nargs="+", help=".pth checkpoints or .onnx models")
    parser.add_argument("--videos", type=Path, nargs="+", required=True, help="Video files or directories")
    parser.add_argument("--frames", type=int, default=24, help="Evenly spaced frames per video")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--json", type=Path, help="Write results as JSON")
    return parser.parse_args()


def expand_videos(paths: list[Path]) -> list[Path]:
    videos: list[Path] = []
    for path in paths:
        if path.is_dir():
            videos += sorted(p for p in path.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)
        else:
            videos.append(path)
    if not videos:
        raise FileNotFoundError("No test videos found.")
    return videos


def read_frames(path: Path, count: int) -> list[np.ndarray]:
    ffmpeg = require_program("ffmpeg")
    width, height, _ = probe_video(require_program("ffprobe"), path)
    width, height = width - width % 2, height - height % 2
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vf",
            f"crop={width}:{height}:0:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
    )
    frame_bytes = width * height * 3
    total = len(proc.stdout) // frame_bytes
    picks = np.linspace(0, total - 1, num=min(count, total)).round().astype(int)
    return [
        np.frombuffer(proc.stdout, np.uint8, frame_bytes, i * frame_bytes).reshape(height, width, 3)
        for i in sorted(set(picks.tolist()))
    ]


def gaussian_window(device: torch.device) -> torch.Tensor:
    coords = torch.arange(11, dtype=torch.float32, device=device) - 5
    g = torch.exp(-(coords**2) / (2 * 1.5**2))
    g /= g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim_y(a: torch.Tensor, b: torch.Tensor, window: torch.Tensor) -> float:
    weights = torch.tensor([0.299, 0.587, 0.114], device=a.device).view(1, 3, 1, 1)
    x = (a * weights).sum(1, keepdim=True)
    y = (b * weights).sum(1, keepdim=True)
    c1, c2 = 0.01**2, 0.03**2
    mu_x, mu_y = F.conv2d(x, window), F.conv2d(y, window)
    sxx = F.conv2d(x * x, window) - mu_x**2
    syy = F.conv2d(y * y, window) - mu_y**2
    sxy = F.conv2d(x * y, window) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2))
    return float(s.mean())


def torch_upscaler(path: Path, device: torch.device) -> Upscaler:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint.get("model_config"))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return lambda lr: model(lr)


def onnx_upscaler(path: Path) -> Upscaler:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    meta = session.get_inputs()[0]
    dtype = np.float16 if meta.type == "tensor(float16)" else np.float32

    def run(lr: torch.Tensor) -> torch.Tensor:
        out = torch.from_numpy(session.run(None, {meta.name: lr.cpu().numpy().astype(dtype)})[0].astype(np.float32))
        if out.shape[1] == lr.shape[1] * 4:  # --gpu-subpixel export: shuffle like the shader
            out = F.pixel_shuffle(out, 2)
        return out.to(lr.device)

    return run


def bicubic(lr: torch.Tensor) -> torch.Tensor:
    return F.interpolate(lr, scale_factor=2, mode="bicubic", align_corners=False)


def evaluate(upscale: Upscaler, frames: list[torch.Tensor], window: torch.Tensor) -> dict[str, float]:
    psnrs, ssims, bias = [], [], torch.zeros(3, device=frames[0].device)
    with torch.inference_mode():
        for hr in frames:
            lr = F.interpolate(hr, scale_factor=0.5, mode="bicubic", align_corners=False, antialias=True)
            sr = (upscale(lr).clamp(0, 1) * 255).round() / 255  # 8-bit, as displayed
            sr = sr[..., BORDER:-BORDER, BORDER:-BORDER]
            gt = hr[..., BORDER:-BORDER, BORDER:-BORDER]
            mse = float(F.mse_loss(sr, gt))
            psnrs.append(10 * math.log10(1 / max(mse, 1e-12)))
            ssims.append(ssim_y(sr, gt, window))
            bias += (sr - gt).mean(dim=(0, 2, 3)) * 255
    bias /= len(frames)
    return {
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
        "colour_bias": float(bias.abs().max()),
    }


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    window = gaussian_window(device)
    upscalers: dict[str, Upscaler] = {"bicubic": bicubic}
    for path in args.models:
        upscalers[path.name] = onnx_upscaler(path) if path.suffix == ".onnx" else torch_upscaler(path, device)

    results: dict[str, dict[str, dict[str, float]]] = {}
    for video in expand_videos(args.videos):
        frames = [
            torch.from_numpy(f.copy()).permute(2, 0, 1)[None].float().div(255).to(device)
            for f in read_frames(video, args.frames)
        ]
        h, w = frames[0].shape[-2:]
        print(f"\n{video.name}: {len(frames)} frames, HR {w}x{h} (LR {w // 2}x{h // 2})")
        print(f"  {'model':34s} {'PSNR':>8s} {'ΔPSNR':>7s} {'SSIM':>7s} {'bias':>6s}")
        results[video.name] = {}
        for name, upscale in upscalers.items():
            r = evaluate(upscale, frames, window)
            results[video.name][name] = r
            delta = r["psnr"] - results[video.name]["bicubic"]["psnr"]
            print(f"  {name:34s} {r['psnr']:8.2f} {delta:+7.2f} {r['ssim']:7.4f} {r['colour_bias']:6.2f}")

    if args.json:
        args.json.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
