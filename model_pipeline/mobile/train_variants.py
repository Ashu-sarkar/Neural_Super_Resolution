"""Train one or more variants with the same data, loss and schedule."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from variants import Chain, luma

from train import DEFAULT_DATA_DIR, DEFAULT_VAL_DATA_DIR, seed_everything, select_device
from train_fastsr import downscale, load_frames, sample_batch

ITERS = 20000


def run(name: str) -> None:
    seed_everything(42)
    device = select_device("auto")
    train, val = load_frames(DEFAULT_DATA_DIR), load_frames(DEFAULT_VAL_DATA_DIR)
    model = Chain(name).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3 if model.cin == 1 else 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ITERS, eta_min=1e-5)
    target = (lambda t: t) if model.cin == 3 else luma
    best, start = -math.inf, time.time()
    for step in range(1, ITERS + 1):
        hr = sample_batch(train, 32, 128).to(device).float().div(255)
        loss = F.l1_loss(model(target(downscale(hr))), target(hr))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 2000 == 0:
            with torch.inference_mode():
                scores = []
                for frame in val:
                    h = frame[None].to(device).float().div(255)
                    h = h[..., : h.shape[-2] // 2 * 2, : h.shape[-1] // 2 * 2]
                    sr = model(target(downscale(h))).clamp(0, 1)
                    mse = float(F.mse_loss(sr[..., 4:-4, 4:-4], target(h)[..., 4:-4, 4:-4]))
                    scores.append(10 * math.log10(1 / max(mse, 1e-12)))
            psnr = sum(scores) / len(scores)
            if psnr > best:
                best = psnr
                torch.save({"name": name, "state": model.state_dict()}, HERE / "runs" / f"{name}.pth")
            print(f"{name} iter {step} val {psnr:.2f} best {best:.2f} {time.time() - start:.0f}s", flush=True)


for variant in sys.argv[1:]:
    run(variant)
