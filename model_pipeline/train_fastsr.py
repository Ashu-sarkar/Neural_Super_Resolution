"""Train a FastSR x2 model (see model.FastSR) on extracted HR frames.

Compared with train.py: frames are decoded once and cached in memory,
LR patches are made on-device with the same antialiased bicubic downscale
used by benchmark_quality.py, the loss is L1 (sharper than MSE for SR), and
the learning rate follows a cosine schedule over a fixed iteration budget.
The checkpoint with the best full-frame validation PSNR is kept.

Example:
    python train_fastsr.py --d 56 --s 12 --m 4 --out fastsr_d56s12m4.pth
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from dataset import find_images
from model import FastSR
from train import DEFAULT_DATA_DIR, DEFAULT_VAL_DATA_DIR, seed_everything, select_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--val-data-dir", type=Path, default=DEFAULT_VAL_DATA_DIR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--d", type=int, default=56)
    parser.add_argument("--s", type=int, default=12)
    parser.add_argument("--m", type=int, default=4)
    parser.add_argument("--no-residual", action="store_true")
    parser.add_argument("--iters", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patch-size", type=int, default=128, help="HR patch size")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    return parser.parse_args()


def load_frames(root: Path) -> list[torch.Tensor]:
    paths = find_images(root)
    if not paths:
        raise FileNotFoundError(f"No frames in {root}; run prepare_video_dataset.py first.")
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frames.append(torch.from_numpy(np.asarray(image.convert("RGB")).copy()).permute(2, 0, 1))
    return frames  # uint8 [3, H, W]


def sample_batch(frames: list[torch.Tensor], batch: int, size: int) -> torch.Tensor:
    patches = []
    for _ in range(batch):
        frame = random.choice(frames)
        _, h, w = frame.shape
        top, left = random.randint(0, h - size), random.randint(0, w - size)
        patch = frame[:, top : top + size, left : left + size]
        if random.random() < 0.5:
            patch = patch.flip(2)
        if random.random() < 0.5:
            patch = patch.flip(1)
        patch = torch.rot90(patch, random.randint(0, 3), dims=(1, 2))
        patches.append(patch)
    return torch.stack(patches)


def downscale(hr: torch.Tensor) -> torch.Tensor:
    return F.interpolate(hr, scale_factor=0.5, mode="bicubic", align_corners=False, antialias=True)


@torch.inference_mode()
def validate(model: FastSR, frames: list[torch.Tensor], device: torch.device) -> float:
    model.eval()
    psnrs = []
    for frame in frames:
        hr = frame[None].to(device).float().div(255)
        hr = hr[..., : hr.shape[-2] // 2 * 2, : hr.shape[-1] // 2 * 2]
        sr = model(downscale(hr)).clamp(0, 1)
        mse = float(F.mse_loss(sr[..., 4:-4, 4:-4], hr[..., 4:-4, 4:-4]))
        psnrs.append(10 * math.log10(1 / max(mse, 1e-12)))
    model.train()
    return float(np.mean(psnrs))


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = select_device(args.device)
    train_frames = load_frames(args.data_dir)
    val_frames = load_frames(args.val_data_dir)

    model = FastSR(d=args.d, s=args.s, m=args.m, residual=not args.no_residual).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.iters, eta_min=args.lr * 0.01)

    print(
        f"FastSR d={args.d} s={args.s} m={args.m} residual={not args.no_residual} on {device}: "
        f"{len(train_frames)} train / {len(val_frames)} val frames, {args.iters} iters"
    )
    best = -math.inf
    started = time.time()
    running = 0.0
    for step in range(1, args.iters + 1):
        hr = sample_batch(train_frames, args.batch_size, args.patch_size).to(device).float().div(255)
        loss = F.l1_loss(model(downscale(hr)), hr)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        running += float(loss)

        if step % args.val_every == 0 or step == args.iters:
            psnr = validate(model, val_frames, device)
            saved = ""
            if psnr > best:
                best = psnr
                torch.save(
                    {
                        "iter": step,
                        "model_state_dict": model.state_dict(),
                        "model_config": model.config,
                        "val_psnr": psnr,
                    },
                    args.out,
                )
                saved = " | saved"
            print(
                f"iter {step:6d} | L1 {running / args.val_every:.5f} | val PSNR {psnr:.2f} dB | "
                f"lr {scheduler.get_last_lr()[0]:.1e} | {time.time() - started:.0f}s{saved}",
                flush=True,
            )
            running = 0.0
    print(f"Best val PSNR {best:.2f} dB -> {args.out}")


if __name__ == "__main__":
    main()
