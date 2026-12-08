"""After training: score every variant and export it for the browser.

Writes mobile/runs/quality.json, web_app/lab/data/{models.json, verify_*.bin}
and web_app/public/models/sweep/lab_*.onnx (for the ONNX Runtime comparison).

usage: evaluate_export.py <dir containing deskclip/hr_1708.mkv>
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from variants import VARIANTS, Chain, luma, upscale_rgb

import benchmark_quality as bq

ROOT = HERE.parent.parent
DATA, SWEEP = ROOT / "web_app/lab/data", ROOT / "web_app/public/models/sweep"


def tensor(frame: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(frame.copy()).permute(2, 0, 1)[None].float().div(255)


def quant(x: torch.Tensor) -> torch.Tensor:
    """Round to 8-bit levels, as the browser output is."""
    return (x.clamp(0, 1) * 255).round() / 255


def bicubic(x):
    return F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)


def sharpen(x, amount=0.6):
    """Cheap non-neural tier: bicubic then a 3x3 unsharp mask on luma."""
    up = bicubic(x)
    y = luma(up)
    blur = F.avg_pool2d(F.pad(y, [1, 1, 1, 1], mode="replicate"), 3, 1)
    return up + amount * (y - blur)


def load(name):
    model = Chain(name)
    model.load_state_dict(torch.load(HERE / "runs" / f"{name}.pth", weights_only=True)["state"])
    return model.eval()


def score(upscale, pairs, window):
    psnr, ssim = [], []
    for lr, hr in pairs:
        out = quant(upscale(lr))[..., 4:-4, 4:-4]
        gt = hr[..., 4:-4, 4:-4]
        psnr.append(10 * math.log10(1 / max(float(F.mse_loss(out, gt)), 1e-12)))
        ssim.append(bq.ssim_y(out, gt, window))
    return round(float(np.mean(psnr)), 2), round(float(np.mean(ssim)), 4)


def export_onnx(model, path):
    cin, nodes, inits = model.cin, [], []

    def const(a):
        name = f"w{len(inits)}"
        inits.append(nh.from_array(a.astype(np.float16), name))
        return name

    x, layers = "input", model.plain_layers()
    for i, (w, b) in enumerate(layers):
        k = w.shape[-1]
        nodes.append(
            h.make_node(
                "Conv", [x, const(w.numpy()), const(b.numpy())], [f"c{i}"], pads=[k // 2] * 4, kernel_shape=[k, k]
            )
        )
        x = f"c{i}"
        if i < len(layers) - 1:
            nodes.append(h.make_node("Relu", [x], [f"r{i}"]))
            x = f"r{i}"
    skip = np.zeros((cin * 4, cin, 1, 1))
    for c in range(cin):
        skip[c * 4 : c * 4 + 4, c] = 1
    nodes.append(h.make_node("Conv", ["input", const(skip)], ["skip"], kernel_shape=[1, 1]))
    nodes.append(h.make_node("Add", [x, "skip"], ["output"]))
    graph = h.make_graph(
        nodes,
        "sr",
        [h.make_tensor_value_info("input", T.FLOAT16, [1, cin, 480, 854])],
        [h.make_tensor_value_info("output", T.FLOAT16, [1, cin * 4, 480, 854])],
        inits,
    )
    proto = h.make_model(graph, opset_imports=[h.make_opsetid("", 14)])
    proto.ir_version = 7
    onnx.checker.check_model(proto)
    onnx.save(proto, str(path))


def main():
    scratch = Path(sys.argv[1])
    DATA.mkdir(parents=True, exist_ok=True)
    SWEEP.mkdir(parents=True, exist_ok=True)
    window = bq.gaussian_window(torch.device("cpu"))

    def down(hr):
        return F.interpolate(hr, scale_factor=0.5, mode="bicubic", align_corners=False, antialias=True)

    sets = {}
    for label, path in (
        ("waterfall (unseen)", ROOT / "data/videos/test"),
        ("animation", ROOT / "data/videos/test_extra"),
    ):
        frames = [tensor(f) for f in bq.read_frames(bq.expand_videos([path])[0], 12)]
        sets[label] = [(down(f), f) for f in frames]
    hr = [tensor(f) for f in bq.read_frames(scratch / "deskclip/hr_1708.mkv", 12)]
    lr = [tensor(f) for f in bq.read_frames(ROOT / "web_app/public/local/sample_480p.mp4", 12)]
    sets["your clip, clean"] = [(down(f), f) for f in hr]
    sets["your clip, H.264 480p"] = list(zip(lr, hr, strict=True))

    methods = {"bicubic": (bicubic, 0), "bicubic+sharpen": (sharpen, 0)}
    models = {name: load(name) for name in VARIANTS}
    for name, m in models.items():
        methods[name] = (lambda x, m=m: upscale_rgb(m, x), m.macs_per_pixel())

    results = {}
    with torch.inference_mode():
        for name, (fn, macs) in methods.items():
            results[name] = {"macs_per_px": macs, "scores": {k: score(fn, v, window) for k, v in sets.items()}}
            print(name, macs, results[name]["scores"], flush=True)

        exported = {}
        frame = lr[6]
        for name, m in models.items():
            exported[name] = {
                "cin": m.cin,
                "layers": [
                    {
                        "cin": w.shape[1],
                        "cout": w.shape[0],
                        "k": w.shape[-1],
                        "w": [round(v, 6) for v in w.flatten().tolist()],
                        "b": [round(v, 6) for v in b.tolist()],
                    }
                    for w, b in m.plain_layers()
                ],
            }
            export_onnx(m, SWEEP / f"lab_{name}.onnx")
            # Reference output with the browser runner's chroma path (bilinear).
            if m.cin == 3:
                out = m(frame)
            else:
                base = F.interpolate(frame, scale_factor=2, mode="bilinear", align_corners=False)
                y_net = F.pixel_shuffle(_subpixel(m, luma(frame)), 2)
                out = base + (y_net - luma(base))
            (quant(out)[0] * 255).permute(1, 2, 0).numpy().round().astype(np.uint8).tofile(DATA / f"verify_{name}.bin")
        (quant(frame)[0] * 255).permute(1, 2, 0).numpy().round().astype(np.uint8).tofile(DATA / "verify_input.bin")
    (DATA / "models.json").write_text(json.dumps(exported))
    (HERE / "runs/quality.json").write_text(json.dumps(results, indent=1))


def _subpixel(model, x):
    y = x
    for layer in model.layers[:-1]:
        y = F.relu(layer(y))
    return model.layers[-1](y) + x.repeat_interleave(4, dim=1)


if __name__ == "__main__":
    main()
