"""Derive an FP16-in / FP16-out FSRCNN model from the FP32-IO export.

`export_onnx.py` keeps FP32 at the model boundary (``keep_io_types=True``),
which wraps the graph in two Cast nodes. The browser's WebGPU pipeline
writes and reads FP16 directly on the GPU, so those casts (and the doubled
input/output buffer sizes) are pure overhead. This script removes them and
retypes the graph input/output to float16. Weights are untouched.

Usage:
    python make_fp16_io.py [--input ...fsrcnn_x2_fp16.onnx] [--output ...fsrcnn_x2_fp16io.onnx]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto

SCRIPT_DIR = Path(__file__).resolve().parent
MODELS_DIR = SCRIPT_DIR.parent / "web_app" / "public" / "models"
DEFAULT_INPUT = MODELS_DIR / "fsrcnn_x2_fp16.onnx"
DEFAULT_OUTPUT = MODELS_DIR / "fsrcnn_x2_fp16io.onnx"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def strip_boundary_casts(model: onnx.ModelProto) -> onnx.ModelProto:
    graph = model.graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise RuntimeError("Expected a single-input, single-output model.")
    input_name = graph.input[0].name
    output_name = graph.output[0].name

    input_cast = next(
        (n for n in graph.node if n.op_type == "Cast" and n.input[0] == input_name), None
    )
    output_cast = next(
        (n for n in graph.node if n.op_type == "Cast" and n.output[0] == output_name), None
    )
    if input_cast is None or output_cast is None:
        raise RuntimeError("Boundary Cast nodes not found; is this already FP16-IO?")

    # Consumers of the input cast now read the graph input directly.
    cast_out = input_cast.output[0]
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == cast_out:
                node.input[i] = input_name

    # The producer feeding the output cast now writes the graph output directly.
    cast_in = output_cast.input[0]
    for node in graph.node:
        for i, name in enumerate(node.output):
            if name == cast_in:
                node.output[i] = output_name

    graph.node.remove(input_cast)
    graph.node.remove(output_cast)
    graph.input[0].type.tensor_type.elem_type = TensorProto.FLOAT16
    graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT16

    # Stale value_info for the removed cast tensors would confuse checkers.
    stale = {cast_out, cast_in}
    kept = [vi for vi in graph.value_info if vi.name not in stale]
    del graph.value_info[:]
    graph.value_info.extend(kept)
    return model


def main() -> None:
    args = parse_args()
    model = strip_boundary_casts(onnx.load(str(args.input)))
    onnx.checker.check_model(model)
    onnx.save(model, str(args.output))

    # Parity check against the FP32-IO model on a small random frame.
    rng = np.random.default_rng(0)
    x32 = rng.random((1, 3, 48, 64), dtype=np.float32)
    ref = ort.InferenceSession(str(args.input), providers=["CPUExecutionProvider"])
    new = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    y_ref = ref.run(None, {"input": x32})[0]
    y_new = new.run(None, {"input": x32.astype(np.float16)})[0].astype(np.float32)
    err = float(np.max(np.abs(y_ref - y_new)))
    print(f"Saved FP16-IO model: {args.output}")
    print(f"Max abs diff vs FP32-IO model: {err:.3e} (8-bit pixel step is {1/255:.3e})")


if __name__ == "__main__":
    main()
