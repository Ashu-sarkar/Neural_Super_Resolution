"""Small SR x2 variants for mid-range phones.

Every variant is a plain chain: conv -> ReLU -> ... -> conv, plus a fixed
nearest-neighbour residual, followed by a 2x pixel shuffle. ``cin=3`` works on
RGB; ``cin=1`` works on luma only (chroma is upscaled conventionally).
``rep=True`` trains each conv as a multi-branch block (RepVGG / ECBSR style)
that ``merged()`` collapses into one plain conv for inference.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

# name: (input channels, [(out channels, kernel), ...] before the tail, tail kernel, rep)
VARIANTS: dict[str, tuple[int, list[tuple[int, int]], int, bool]] = {
    "rgb_d56": (3, [(56, 5), (12, 1), (12, 3), (12, 3), (12, 3)], 3, False),  # current design
    "rgb_d32": (3, [(32, 5), (12, 1), (12, 3), (12, 3), (12, 3)], 3, False),
    "rgb_d16": (3, [(16, 5), (8, 1), (8, 3), (8, 3)], 3, False),
    # laptop-sized: wider middle, one more layer; "_rep" trains multi-branch
    "rgb_big": (3, [(56, 5), (16, 1), (16, 3), (16, 3), (16, 3), (16, 3)], 3, False),
    "rgb_big_rep": (3, [(56, 5), (16, 1), (16, 3), (16, 3), (16, 3), (16, 3)], 3, True),
    "y_d32": (1, [(32, 5), (12, 1), (12, 3), (12, 3), (12, 3)], 3, False),
    "y_d16": (1, [(16, 5), (8, 1), (8, 3), (8, 3)], 3, False),
    "y_c8": (1, [(8, 3), (8, 3), (8, 3)], 3, False),
    "y_c8_rep": (1, [(8, 3), (8, 3), (8, 3)], 3, True),
}
LUMA = (0.299, 0.587, 0.114)

_LAPLACIAN = torch.tensor([[0.0, 1, 0], [1, -4, 1], [0, 1, 0]])


class RepConv(nn.Module):
    """3x3 + 1x1 + identity + (1x1 -> fixed Laplacian) while training."""

    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.conv3 = nn.Conv2d(cin, cout, 3, padding=1)
        self.conv1 = nn.Conv2d(cin, cout, 1)
        self.edge = nn.Conv2d(cin, cout, 1, bias=False)
        self.scale = nn.Parameter(torch.full((cout, 1, 1, 1), 0.1))
        self.identity = cin == cout

    def merged(self) -> tuple[torch.Tensor, torch.Tensor]:
        weight = self.conv3.weight + F.pad(self.conv1.weight, [1, 1, 1, 1])
        lap = _LAPLACIAN.to(weight.device)
        weight = weight + self.scale * self.edge.weight * lap  # [out, in, 3, 3]
        if self.identity:
            eye = torch.zeros_like(weight)
            for c in range(weight.shape[0]):
                eye[c, c, 1, 1] = 1.0
            weight = weight + eye
        return weight, self.conv3.bias + self.conv1.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight, bias = self.merged()  # same maths as the branches, and exact by construction
        return F.conv2d(x, weight, bias, padding=1)


class Chain(nn.Module):
    def __init__(self, name: str) -> None:
        super().__init__()
        cin, body, tail_k, rep = VARIANTS[name]
        self.name, self.cin = name, cin
        layers, c = [], cin
        for cout, k in [*body, (cin * 4, tail_k)]:
            conv = RepConv(c, cout) if rep and k == 3 else nn.Conv2d(c, cout, k, padding=k // 2)
            layers.append(conv)
            c = cout
        self.layers = nn.ModuleList(layers)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        tail = self.layers[-1]
        for m in ([tail.conv3, tail.conv1, tail.edge] if isinstance(tail, RepConv) else [tail]):
            nn.init.normal_(m.weight, std=1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x
        for layer in self.layers[:-1]:
            y = F.relu(layer(y))
        y = self.layers[-1](y) + x.repeat_interleave(4, dim=1)
        return F.pixel_shuffle(y, 2)

    def plain_layers(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """(weight [out,in,k,k], bias [out]) per layer, rep branches merged."""
        out = []
        for layer in self.layers:
            w, b = layer.merged() if isinstance(layer, RepConv) else (layer.weight, layer.bias)
            out.append((w.detach().cpu().float(), b.detach().cpu().float()))
        return out

    def macs_per_pixel(self) -> int:
        return sum(w.numel() for w, _ in self.plain_layers())


def luma(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb * rgb.new_tensor(LUMA).view(1, 3, 1, 1)).sum(1, keepdim=True)


def upscale_rgb(model: Chain, lr: torch.Tensor) -> torch.Tensor:
    """RGB in, RGB out for either kind of variant."""
    if model.cin == 3:
        return model(lr)
    base = F.interpolate(lr, scale_factor=2, mode="bicubic", align_corners=False)
    return base + (model(luma(lr)) - luma(base))
