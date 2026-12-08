"""Train a variant from scratch on lecture video only (see lecture_pairs.py).

Starts from random weights: nothing from the earlier general-video models is
reused. Inputs are mostly streaming-damaged (H.264 / AV1 at 480p bitrates),
and patches are biased towards text and strokes, where upscaling shows.
Whole courses are held out for validation; the 7 test courses in
data/pairs/lecture_test are never seen.

    python train_lecture.py rgb_d56 rgb_d56_lecture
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
from train_mixed import augment
from variants import Chain

from train import seed_everything, select_device
from train_fastsr import downscale

PAIRS = HERE.parents[1] / "data" / "pairs" / "lecture_train"
ITERS, BATCH, PATCH = 30000, 32, 128
MIX = {"torch": 0.1, "lr_clean": 0.2, "lr_h264": 0.35, "lr_av1": 0.35}
TEXTURE_SHARE, MIN_STD = 0.8, 12.0  # 80% of patches must show strokes (HR std > 12/255)
N_VAL_COURSES = 5


def load() -> tuple[dict, dict]:
    files = sorted(PAIRS.glob("*.npz"))
    courses = sorted({p.stem.rsplit("_", 1)[0] for p in files})
    val_courses = set(courses[:: len(courses) // N_VAL_COURSES][:N_VAL_COURSES])
    train, val = {}, {}
    for p in files:
        data = {k: torch.from_numpy(v).permute(0, 3, 1, 2).contiguous() for k, v in np.load(p).items()}
        (val if p.stem.rsplit("_", 1)[0] in val_courses else train)[p.stem] = data
    return train, val


def batch(clips, device):
    names, kinds = list(clips), list(MIX)
    hrs, lrs = [], []
    for _ in range(BATCH):
        clip = clips[random.choice(names)]
        i = random.randrange(len(clip["hr"]))
        kind = random.choices(kinds, weights=MIX.values())[0]
        _, h, w = clip["hr"][i].shape
        want_texture = random.random() < TEXTURE_SHARE
        for _try in range(10):
            y, x = random.randrange(0, (h - PATCH) // 2 + 1), random.randrange(0, (w - PATCH) // 2 + 1)
            hr = clip["hr"][i][:, 2 * y : 2 * y + PATCH, 2 * x : 2 * x + PATCH]
            if not want_texture or hr.float().std() > MIN_STD:
                break
        lr = None if kind == "torch" else clip[kind][i][:, y : y + PATCH // 2, x : x + PATCH // 2]
        flips = random.random() < 0.5, False, random.randint(0, 3)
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
        for kind in ("lr_h264", "lr_av1"):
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
    train, val = load()
    tc = sorted({n.rsplit("_", 1)[0] for n in train})
    vc = sorted({n.rsplit("_", 1)[0] for n in val})
    print(f"train: {len(train)} clips from {len(tc)} courses; val: {len(val)} clips from courses {vc}", flush=True)
    model = Chain(variant).to(device)  # fresh random weights
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ITERS, eta_min=1e-5)
    best, start = -math.inf, time.time()
    print(f"{out} iter 0 val {validate(model, val, device):.2f} (random init)", flush=True)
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
