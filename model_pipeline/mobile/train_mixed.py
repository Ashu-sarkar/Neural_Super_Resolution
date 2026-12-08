"""Train a variant on data/pairs (see prepare_pairs.py): varied clips, clean
and H.264-damaged LR inputs. Same loss, schedule and seed as train_variants.py,
so differences come from the data.

    python train_mixed.py rgb_d56 rgb_d56_mixed
"""

from __future__ import annotations

import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from variants import Chain

from train import seed_everything, select_device
from train_fastsr import downscale

PAIRS = HERE.parents[1] / "data" / "pairs"
ITERS, BATCH, PATCH = 20000, 32, 128
# Which LR a training sample uses. "torch" = clean on-the-fly downscale (as before).
MIX = {"torch": 0.25, "lr_clean": 0.15, "lr_crf23": 0.2, "lr_crf28": 0.2, "lr_crf33": 0.2}


def load(role: str) -> dict[str, dict[str, torch.Tensor]]:
    return {
        p.stem: {k: torch.from_numpy(v).permute(0, 3, 1, 2).contiguous() for k, v in np.load(p).items()}
        for p in sorted((PAIRS / role).glob("*.npz"))
    }


def augment(t: torch.Tensor | None, flip_h: bool, flip_v: bool, rot: int) -> torch.Tensor | None:
    """Flip and rotate a CHW patch; None passes through."""
    if t is None:
        return None
    t = t.flip(2) if flip_h else t
    t = t.flip(1) if flip_v else t
    return torch.rot90(t, rot, dims=(1, 2))


def batch(clips, device):
    names, kinds = list(clips), list(MIX)
    reds = sum(n.startswith("reds_") for n in names)
    weights = (
        [0.5 / reds if n.startswith("reds_") else 0.5 / (len(names) - reds) for n in names]
        if 0 < reds < len(names)
        else None
    )
    hrs, lrs = [], []
    for _ in range(BATCH):
        clip = clips[random.choices(names, weights=weights)[0]]
        i = random.randrange(len(clip["hr"]))
        kind = random.choices(kinds, weights=MIX.values())[0]
        _, h, w = clip["hr"][i].shape
        y, x = random.randrange(0, (h - PATCH) // 2 + 1), random.randrange(0, (w - PATCH) // 2 + 1)
        hr = clip["hr"][i][:, 2 * y : 2 * y + PATCH, 2 * x : 2 * x + PATCH]
        lr = None if kind == "torch" else clip[kind][i][:, y : y + PATCH // 2, x : x + PATCH // 2]
        flips = random.random() < 0.5, random.random() < 0.5, random.randint(0, 3)
        hrs.append(augment(hr, *flips))
        lrs.append(augment(lr, *flips))
    hr = torch.stack(hrs).to(device).float().div(255)
    lr = torch.empty(BATCH, 3, PATCH // 2, PATCH // 2, device=device)
    clean = [j for j, t in enumerate(lrs) if t is None]
    if clean:
        lr[clean] = downscale(hr[clean])
    for j, t in enumerate(lrs):
        if t is not None:
            lr[j] = t.to(device).float().div(255)
    return lr, hr


@torch.inference_mode()
def validate(model, clips, device) -> float:
    model.eval()
    scores = []
    for clip in clips.values():
        for kind in ("lr_clean", "lr_crf28"):
            for lr, hr in zip(clip[kind], clip["hr"], strict=True):
                sr = model(lr[None].to(device).float().div(255)).clamp(0, 1)
                gt = hr[None].to(device).float().div(255)
                mse = float(F.mse_loss(sr[..., 4:-4, 4:-4], gt[..., 4:-4, 4:-4]))
                scores.append(10 * math.log10(1 / max(mse, 1e-12)))
    model.train()
    return float(np.mean(scores))


def main(variant: str, out: str) -> None:
    seed_everything(42)
    device = select_device("auto")
    train, val = load("train"), load("val")
    print(f"train clips {list(train)}; val clips {list(val)}", flush=True)
    model = Chain(variant).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ITERS, eta_min=1e-5)
    best, start = -math.inf, time.time()
    for step in range(1, ITERS + 1):
        lr, hr = batch(train, device)
        loss = F.l1_loss(model(lr), hr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 2000 == 0:
            psnr = validate(model, val, device)
            if psnr > best:
                best = psnr
                torch.save({"name": variant, "state": model.state_dict()}, HERE / "runs" / f"{out}.pth")
            print(f"{out} iter {step} val {psnr:.2f} best {best:.2f} {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
