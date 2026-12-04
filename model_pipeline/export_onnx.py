"""Export an SR x2 checkpoint (FSRCNN or FastSR) to browser-friendly ONNX.

Writes two files:
  * ``--output``          FP16 weights, FP32 in/out (WASM fallback, CPU-staged path)
  * ``--output-fp16-io``  FP16 in/out, no boundary casts (GPU-resident WebGPU path)

With ``--gpu-subpixel`` (FastSR only) the FP16-IO model stops before the pixel
shuffle and returns ``[1, 12, H, W]``; the browser's present shader performs
the shuffle. The FP32-IO model always includes it (the CPU path needs RGB).
"""

from __future__ import annotations

import argparse
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxconverter_common import float16

from make_fp16_io import strip_boundary_casts
from model import FSRCNN, FastSR, SubpixelExport, build_model

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = SCRIPT_DIR / "fsrcnn_x2_best.pth"
MODELS_DIR = SCRIPT_DIR.parent / "web_app" / "public" / "models"
DEFAULT_OUTPUT = MODELS_DIR / "fsrcnn_x2_fp16.onnx"
DEFAULT_OUTPUT_FP16_IO = MODELS_DIR / "fsrcnn_x2_fp16io.onnx"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-fp16-io", type=Path, default=DEFAULT_OUTPUT_FP16_IO)
    parser.add_argument(
        "--gpu-subpixel",
        action="store_true",
        help="FP16-IO model omits the final pixel shuffle (done in the browser shader).",
    )
    return parser.parse_args()


def load_model(checkpoint_path: Path) -> torch.nn.Module:
    """Restore a training checkpoint, or return a random model for quick tests."""
    if not checkpoint_path.exists():
        warnings.warn(
            f"Checkpoint not found at {checkpoint_path}; exporting random weights.",
            stacklevel=2,
        )
        return FSRCNN()

    checkpoint: Any = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model = build_model(checkpoint.get("model_config"))
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        # Also accept a plain state_dict created with torch.save(model.state_dict()).
        model = FSRCNN()
        model.load_state_dict(checkpoint)
    print(f"Loaded checkpoint: {checkpoint_path}")
    return model


def export_fp16(module: torch.nn.Module, dummy: torch.Tensor, fp32_path: Path) -> onnx.ModelProto:
    """Export to ONNX, then store weights/compute in FP16 with FP32 boundaries."""
    torch.onnx.export(
        module,
        dummy,
        str(fp32_path),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch", 2: "out_height", 3: "out_width"},
        },
        dynamo=False,
    )
    fp32_model = onnx.load(str(fp32_path))
    onnx.checker.check_model(fp32_model)
    fp16_model = float16.convert_float_to_float16(
        fp32_model, keep_io_types=True, disable_shape_infer=False
    )
    onnx.checker.check_model(fp16_model)
    return fp16_model


def run_onnx(model_path: Path, input_array: np.ndarray) -> np.ndarray:
    session = ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    return session.run(["output"], {"input": input_array})[0]


def main() -> None:
    args = parse_args()
    model = load_model(args.checkpoint)
    model.eval()

    # Standard 480p-ish RGB input in NCHW layout. Output is [1, 3, 960, 1708].
    dummy_input = torch.randn(1, 3, 480, 854, dtype=torch.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="fsrcnn_export_") as temp_dir:
        fp32_path = Path(temp_dir) / "fsrcnn_x2_fp32.onnx"
        fp16_model = export_fp16(model, dummy_input, fp32_path)
        onnx.save(fp16_model, str(args.output))

        if args.gpu_subpixel:
            if not isinstance(model, FastSR):
                raise ValueError("--gpu-subpixel requires a FastSR checkpoint.")
            sub_path = Path(temp_dir) / "subpixel_fp32.onnx"
            fp16_io_model = strip_boundary_casts(
                export_fp16(SubpixelExport(model).eval(), dummy_input, sub_path)
            )
        else:
            fp16_io_model = strip_boundary_casts(onnx.load(str(args.output)))
        onnx.checker.check_model(fp16_io_model)
        onnx.save(fp16_io_model, str(args.output_fp16_io))

        if args.gpu_subpixel:
            # The browser shader's shuffle must reproduce the full model exactly.
            full = run_onnx(args.output, dummy_input.numpy())
            session = ort.InferenceSession(
                str(args.output_fp16_io), providers=["CPUExecutionProvider"]
            )
            sub = session.run(None, {"input": dummy_input.numpy().astype(np.float16)})[0]
            shuffled = torch.pixel_shuffle(torch.from_numpy(sub.astype(np.float32)), 2).numpy()
            print(f"Subpixel FP16-IO output {sub.shape}; shuffle vs full model "
                  f"max diff {float(np.max(np.abs(shuffled - full))):.3e}")

        input_array = dummy_input.numpy()
        with torch.inference_mode():
            torch_output = model(dummy_input).numpy()
        fp32_output = run_onnx(fp32_path, input_array)
        fp16_output = run_onnx(args.output, input_array)

        fp32_error = float(np.max(np.abs(torch_output - fp32_output)))
        fp16_error = float(np.max(np.abs(torch_output - fp16_output)))
        fp32_size = fp32_path.stat().st_size / (1024 * 1024)
        fp16_size = args.output.stat().st_size / (1024 * 1024)

    expected_shape = (1, 3, 960, 1708)
    if fp16_output.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected output shape {fp16_output.shape}; expected {expected_shape}."
        )
    print(f"Saved FP16 ONNX model: {args.output}")
    print(f"Saved FP16-IO ONNX model: {args.output_fp16_io}")
    print(f"Output shape: {fp16_output.shape}")
    print(f"Model size: FP32 {fp32_size:.2f} MiB -> FP16 {fp16_size:.2f} MiB")
    print(f"Max absolute error: FP32 {fp32_error:.3e}, FP16 {fp16_error:.3e}")


if __name__ == "__main__":
    main()
