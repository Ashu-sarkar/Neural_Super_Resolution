"""Add one trained run to the browser's model list without re-scoring everything.

Writes the run's weights into web_app/lab/data/models.json under its run name
and a reference output, verify_<run>.bin, for the existing verify_input.bin
frame (RGB models only).

    python export_model.py rgb_d56_lecture
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from variants import Chain

DATA = HERE.parents[1] / "web_app/lab/data"


def main(run: str) -> None:
    ck = torch.load(HERE / "runs" / f"{run}.pth", weights_only=True)
    model = Chain(ck["name"])
    model.load_state_dict(ck["state"])
    model.eval()
    assert model.cin == 3, "only RGB models are supported here"
    models = json.loads((DATA / "models.json").read_text())
    models[run] = {
        "cin": model.cin,
        "layers": [
            {
                "cin": w.shape[1],
                "cout": w.shape[0],
                "k": w.shape[-1],
                "w": [round(v, 6) for v in w.flatten().tolist()],
                "b": [round(v, 6) for v in b.tolist()],
            }
            for w, b in model.plain_layers()
        ],
    }
    (DATA / "models.json").write_text(json.dumps(models))
    frame = np.fromfile(DATA / "verify_input.bin", np.uint8).reshape(480, 854, 3)
    with torch.inference_mode():
        out = model(torch.from_numpy(frame).permute(2, 0, 1)[None].float().div(255)).clamp(0, 1)
    (out[0] * 255).round().byte().permute(1, 2, 0).numpy().tofile(DATA / f"verify_{run}.bin")
    print(f"exported {run} ({ck['name']}) to models.json and verify_{run}.bin")


if __name__ == "__main__":
    main(sys.argv[1])
