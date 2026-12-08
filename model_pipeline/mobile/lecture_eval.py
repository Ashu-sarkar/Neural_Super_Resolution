"""Score upscalers on lecture pairs: PSNR, SSIM and text readability.

Readability: Apple Vision OCR reads the true HR frame and each upscaled frame;
character error rate (CER) = edit distance between the two readings / length
of the HR reading. Lower is better. Frames whose HR shows no text are skipped.

    python lecture_eval.py <pairs dir> <ocr binary> <work dir> rgb_d56 rgb_d56_reds ...
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from eval_mixed import ssim_y
from variants import Chain

INPUTS = {"lr_clean": "clean", "lr_h264": "H.264", "lr_av1": "AV1"}


def cer(ref: str, hyp: str) -> float:
    ref, hyp = re.sub(r"\s+", " ", ref).strip(), re.sub(r"\s+", " ", hyp).strip()
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1] / max(len(ref), 1)


def main(pairs: Path, ocr: str, work: Path, names: list[str]) -> None:
    work.mkdir(parents=True, exist_ok=True)
    ups = {"bicubic": lambda lr: F.interpolate(lr, scale_factor=2, mode="bicubic", align_corners=False)}
    for n in names:
        ck = torch.load(HERE / "runs" / f"{n}.pth", weights_only=True)
        m = Chain(ck["name"])
        m.load_state_dict(ck["state"])
        m.eval()
        ups[n] = m
    rows, images = [], []
    for p in sorted(pairs.glob("*.npz")):
        d = np.load(p)
        hr = torch.from_numpy(d["hr"]).permute(0, 3, 1, 2).float().div(255)
        for i in range(len(hr)):
            hr_path = work / f"{p.stem}_{i}_hr.png"
            Image.fromarray(d["hr"][i]).save(hr_path)
            images.append(str(hr_path))
            for key, label in INPUTS.items():
                lr = torch.from_numpy(d[key][i : i + 1]).permute(0, 3, 1, 2).float().div(255)
                for name, up in ups.items():
                    with torch.inference_mode():
                        out = (up(lr).clamp(0, 1) * 255).round()
                    path = work / f"{p.stem}_{i}_{key}_{name}.png"
                    Image.fromarray(out[0].permute(1, 2, 0).byte().numpy()).save(path)
                    images.append(str(path))
                    o, g = out[..., 4:-4, 4:-4] / 255, hr[i : i + 1, :, 4:-4, 4:-4]
                    rows.append(
                        dict(
                            clip=p.stem,
                            frame=i,
                            input=label,
                            model=name,
                            hr=str(hr_path),
                            out=str(path),
                            psnr=10 * math.log10(1 / max(float(F.mse_loss(o, g)), 1e-12)),
                            ssim=ssim_y(o, g),
                        )
                    )
        print(f"upscaled {p.stem}", flush=True)
    (work / "list.txt").write_text("\n".join(images))
    subprocess.run([ocr, str(work / "list.txt"), str(work / "ocr.json")], check=True)
    text = json.loads((work / "ocr.json").read_text())
    for r in rows:
        ref = text.get(r["hr"], "")
        r["chars"] = len(re.sub(r"\s+", " ", ref).strip())
        r["cer"] = cer(ref, text.get(r["out"], "")) if r["chars"] >= 10 else None
    (HERE / "runs" / "lecture_eval.json").write_text(json.dumps(rows))
    text_frames = len({(r["clip"], r["frame"]) for r in rows if r["cer"] is not None})
    header = f"{'input':6s} {'model':16s} {'PSNR':>6s} {'SSIM':>7s} {'CER %':>6s}"
    print(f"\n{header}  (CER over {text_frames} frames with text)")
    for label in INPUTS.values():
        for name in ups:
            sel = [r for r in rows if r["input"] == label and r["model"] == name]
            c = [r["cer"] for r in sel if r["cer"] is not None]
            psnr, ssim = np.mean([r["psnr"] for r in sel]), np.mean([r["ssim"] for r in sel])
            print(f"{label:6s} {name:16s} {psnr:6.2f} {ssim:7.4f} {100 * np.mean(c):6.2f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
