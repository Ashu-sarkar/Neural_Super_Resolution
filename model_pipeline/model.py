"""Compact RGB FSRCNN model for 2x super-resolution."""

from __future__ import annotations

import torch
from torch import nn


class FSRCNN(nn.Module):
    """Fast Super-Resolution CNN operating directly on low-resolution RGB data.

    Input:  ``[batch, 3, height, width]`` in the range ``[0, 1]``.
    Output: ``[batch, 3, height * scale, width * scale]``.
    """

    def __init__(
        self,
        scale: int = 2,
        in_channels: int = 3,
        d: int = 56,
        s: int = 12,
        m: int = 4,
        deconv_kernel_size: int = 5,
    ) -> None:
        super().__init__()
        if scale != 2:
            raise ValueError("This lightweight configuration currently supports scale=2.")
        if deconv_kernel_size != 5:
            raise ValueError(
                "kernel_size=5 is required for exact 2x output with padding=2 "
                "and output_padding=1."
            )

        self.config = {
            "scale": scale,
            "in_channels": in_channels,
            "d": d,
            "s": s,
            "m": m,
            "deconv_kernel_size": deconv_kernel_size,
        }

        # [B, 3, H, W] -> [B, d, H, W]
        self.feature_extraction = nn.Sequential(
            nn.Conv2d(in_channels, d, kernel_size=5, padding=2),
            nn.PReLU(num_parameters=d),
        )
        # [B, d, H, W] -> [B, s, H, W]
        self.shrinking = nn.Sequential(
            nn.Conv2d(d, s, kernel_size=1),
            nn.PReLU(num_parameters=s),
        )
        # Spatial dimensions and channel count remain unchanged.
        mapping_layers: list[nn.Module] = []
        for _ in range(m):
            mapping_layers.extend(
                [
                    nn.Conv2d(s, s, kernel_size=3, padding=1),
                    nn.PReLU(num_parameters=s),
                ]
            )
        self.mapping = nn.Sequential(*mapping_layers)
        # [B, s, H, W] -> [B, d, H, W]
        self.expanding = nn.Sequential(
            nn.Conv2d(s, d, kernel_size=1),
            nn.PReLU(num_parameters=d),
        )
        # Formula: (H - 1) * 2 - 2 * 2 + 5 + 1 = 2H.
        self.deconvolution = nn.ConvTranspose2d(
            d,
            in_channels,
            kernel_size=deconv_kernel_size,
            stride=scale,
            padding=2,
            output_padding=1,
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Use the initialization scheme from the FSRCNN paper."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(
                    module.weight,
                    mean=0.0,
                    std=(2.0 / (module.out_channels * module.kernel_size[0] ** 2))
                    ** 0.5,
                )
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.ConvTranspose2d):
                nn.init.normal_(module.weight, mean=0.0, std=0.001)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.feature_extraction(x)
        x = self.shrinking(x)
        x = self.mapping(x)
        x = self.expanding(x)
        return self.deconvolution(x)


class FastSR(nn.Module):
    """Latency-oriented FSRCNN variant for real-time WebGPU inference.

    Differences from :class:`FSRCNN`, each chosen from measured WebGPU cost:

    * ReLU instead of PReLU: ONNX Runtime fuses Conv+ReLU into one kernel,
      while PReLU costs an extra full-resolution pass (~10 ms at 480p).
    * Sub-pixel (pixel-shuffle / DepthToSpace) tail from the ``s``-channel
      mapping features instead of expand + ConvTranspose: all convolutions
      stay at low resolution (~12-20 ms saved at 480p).
    * Global nearest-neighbour residual: the input is replicated into each
      sub-pixel slot before the shuffle, so the network only learns the
      detail that interpolation misses. It is a fixed (untrained) 1x1 conv,
      which exports as a plain Conv and keeps colours anchored to the input.

    Input/output contract is identical to FSRCNN: ``[B, C, H, W]`` in ``[0, 1]``
    to ``[B, C, 2H, 2W]``.
    """

    def __init__(
        self,
        scale: int = 2,
        in_channels: int = 3,
        d: int = 56,
        s: int = 12,
        m: int = 4,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.config = {
            "arch": "fastsr",
            "scale": scale,
            "in_channels": in_channels,
            "d": d,
            "s": s,
            "m": m,
            "residual": residual,
        }
        self.scale = scale
        out_channels = in_channels * scale * scale

        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, d, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(d, s, kernel_size=1),
            nn.ReLU(inplace=True),
        ]
        for _ in range(m):
            layers += [nn.Conv2d(s, s, kernel_size=3, padding=1), nn.ReLU(inplace=True)]
        self.body = nn.Sequential(*layers)
        self.tail = nn.Conv2d(s, out_channels, kernel_size=3, padding=1)
        self.shuffle = nn.PixelShuffle(scale)

        self.residual = residual
        # Channel c of the input feeds sub-pixel channels c*r^2 ... c*r^2 + r^2 - 1,
        # matching PixelShuffle / DepthToSpace(CRD) ordering.
        skip = torch.zeros(out_channels, in_channels, 1, 1)
        for c in range(in_channels):
            skip[c * scale * scale : (c + 1) * scale * scale, c] = 1.0
        self.register_buffer("skip_weight", skip, persistent=False)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)
        # Start as (nearly) pure nearest-neighbour upscaling.
        nn.init.normal_(self.tail.weight, std=1e-3)

    def forward_subpixel(self, x: torch.Tensor) -> torch.Tensor:
        """Everything except the final pixel shuffle: ``[B, C*r*r, H, W]``.

        The browser's GPU path exports this and performs the shuffle while
        drawing (a pure re-indexing), saving a full-resolution memory pass.
        """
        y = self.tail(self.body(x))
        if self.residual:
            y = y + nn.functional.conv2d(x, self.skip_weight)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shuffle(self.forward_subpixel(x))


class SubpixelExport(nn.Module):
    """Export wrapper: a FastSR graph that stops before PixelShuffle."""

    def __init__(self, model: FastSR) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.forward_subpixel(x)


def build_model(config: dict | None = None) -> nn.Module:
    """Instantiate FSRCNN or FastSR from a checkpoint's ``model_config``."""
    config = dict(config or {})
    arch = config.pop("arch", "fsrcnn")
    if arch == "fastsr":
        return FastSR(**config)
    return FSRCNN(**config)


if __name__ == "__main__":
    model = FSRCNN().eval()
    sample = torch.randn(1, 3, 48, 64)
    with torch.inference_mode():
        result = model(sample)
    assert result.shape == (1, 3, 96, 128)
    print(f"FSRCNN shape check passed: {tuple(sample.shape)} -> {tuple(result.shape)}")

    fast = FastSR().eval()
    with torch.inference_mode():
        # A fresh FastSR is ~nearest-neighbour: residual path must be wired right.
        out = fast(sample.clamp(0, 1))
        nearest = nn.functional.interpolate(sample.clamp(0, 1), scale_factor=2, mode="nearest")
    assert out.shape == (1, 3, 96, 128)
    assert float((out - nearest).abs().max()) < 0.05
    print("FastSR shape + residual check passed")
