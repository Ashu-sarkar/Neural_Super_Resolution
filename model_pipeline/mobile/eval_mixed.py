"""Score bicubic and trained variants on data/pairs/test, clean and H.264 LR.

python eval_mixed.py rgb_d56 rgb_d56_mixed     (names of runs/*.pth)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from variants import Chain

PAIRS = HERE.parents[1] / "data" / "pairs" / "test"


def ssim_y(a, b):
    c = torch.arange(11, dtype=torch.float32) - 5
    g = torch.exp(-(c**2) / 4.5)
    g /= g.sum()
    win = (g[:, None] * g[None])[None, None]
    wts = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    x, y = (a * wts).sum(1, keepdim=True), (b * wts).sum(1, keepdim=True)
    mx, my = F.conv2d(x, win), F.conv2d(y, win)
    sxx, syy, sxy = F.conv2d(x * x, win) - mx**2, F.conv2d(y * y, win) - my**2, F.conv2d(x * y, win) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    return float((((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx**2 + my**2 + c1) * (sxx + syy + c2))).mean())


def main(names: list[str]) -> None:
    ups = {"bicubic": lambda lr: F.interpolate(lr, scale_factor=2, mode="bicubic", align_corners=False)}
    for n in names:
        ck = torch.load(HERE / "runs" / f"{n}.pth", weights_only=True)
        m = Chain(ck["name"])
        m.load_state_dict(ck["state"])
        m.eval()
        ups[n] = m
    res = {}
    for p in sorted(PAIRS.glob("*.npz")):
        d = np.load(p)
        hr = torch.from_numpy(d["hr"]).permute(0, 3, 1, 2).float().div(255)
        for kind, label in (("lr_clean", "clean"), ("lr_crf28", "H.264 crf28")):
            lr = torch.from_numpy(d[kind]).permute(0, 3, 1, 2).float().div(255)
            row = {}
            for name, up in ups.items():
                ps, ss = [], []
                with torch.inference_mode():
                    for i in range(len(hr)):
                        out = (up(lr[i : i + 1]).clamp(0, 1) * 255).round()[..., 4:-4, 4:-4] / 255
                        gt = hr[i : i + 1, :, 4:-4, 4:-4]
                        ps.append(10 * math.log10(1 / max(float(F.mse_loss(out, gt)), 1e-12)))
                        ss.append(ssim_y(out, gt))
                row[name] = [round(float(np.mean(ps)), 2), round(float(np.mean(ss)), 4)]
            res[f"{p.stem} | {label}"] = row
            print(
                f"{p.stem:15s} {label:12s} " + "  ".join(f"{k} {v[0]:.2f}/{v[1]:.4f}" for k, v in row.items()),
                flush=True,
            )
    (HERE / "runs" / "mixed_quality.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
