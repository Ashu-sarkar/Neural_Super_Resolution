"""Build random-weight FP16-IO candidate SR graphs for web_app/sweep.html latency timing.

Latency depends on architecture, not weights. Usage:
    python make_latency_sweep.py ../web_app/public/models/sweep
"""

import json
import sys

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

OUT = sys.argv[1]
rng = np.random.default_rng(0)


def build(name, cin, d, s, m, tail, act):
    nodes, inits = [], []

    def w(shape):
        a = (rng.standard_normal(shape) * 0.05).astype(np.float16)
        n = f"w{len(inits)}"
        inits.append(nh.from_array(a, n))
        return n

    def conv(x, cout, cin_, k, a=True):
        y = f"t{len(nodes)}"
        nodes.append(
            h.make_node("Conv", [x, w((cout, cin_, k, k)), w((cout,))], [y], pads=[k // 2] * 4, kernel_shape=[k, k])
        )
        if not a:
            return y
        z = y + "a"
        if act == "prelu":
            nodes.append(h.make_node("PRelu", [y, w((cout, 1, 1))], [z]))
        else:
            nodes.append(h.make_node("Relu", [y], [z]))
        return z

    x = conv("input", d, cin, 5)
    x = conv(x, s, d, 1)
    for _ in range(m):
        x = conv(x, s, s, 3)
    if tail == "deconv":
        x = conv(x, d, s, 1)
        nodes.append(
            h.make_node(
                "ConvTranspose",
                [x, w((d, cin, 5, 5)), w((cin,))],
                ["output"],
                strides=[2, 2],
                pads=[2, 2, 2, 2],
                output_padding=[1, 1],
                kernel_shape=[5, 5],
            )
        )
    else:  # ESPCN-style: 3x3 conv from s channels to cin*4, then DepthToSpace
        y = conv(x, cin * 4, s, 3, a=False)
        nodes.append(h.make_node("DepthToSpace", [y], ["output"], blocksize=2, mode="CRD"))
    g = h.make_graph(
        nodes,
        name,
        [h.make_tensor_value_info("input", T.FLOAT16, [1, cin, "h", "w"])],
        [h.make_tensor_value_info("output", T.FLOAT16, [1, cin, "h2", "w2"])],
        inits,
    )
    mdl = h.make_model(g, opset_imports=[h.make_opsetid("", 14)])
    mdl.ir_version = 7
    onnx.checker.check_model(mdl)
    onnx.save(mdl, f"{OUT}/{name}.onnx")
    # MACs per LR pixel
    macs = 25 * cin * d + d * s + m * 9 * s * s + (s * d + d * cin * 25 if tail == "deconv" else 9 * s * cin * 4)
    return {"name": name, "ch": cin, "macsPerPx": macs}


C = []
for cin in (3, 1):
    for tail in ("deconv", "shuffle"):
        for act in ("prelu", "relu"):
            C.append(build(f"c{cin}_d56s12m4_{tail}_{act}", cin, 56, 12, 4, tail, act))
# slimmer / wider-middle variants (Y-only, shuffle) to map the quality-latency frontier
for d, s, m in ((32, 12, 4), (32, 16, 4), (56, 16, 4), (64, 16, 6), (32, 12, 2)):
    for act in ("prelu", "relu"):
        C.append(build(f"c1_d{d}s{s}m{m}_shuffle_{act}", 1, d, s, m, "shuffle", act))
json.dump(C, open(f"{OUT}/index.json", "w"), indent=1)
print(len(C), "models")
