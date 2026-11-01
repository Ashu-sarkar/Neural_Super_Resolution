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


if __name__ == "__main__":
    model = FSRCNN().eval()
    sample = torch.randn(1, 3, 48, 64)
    with torch.inference_mode():
        result = model(sample)
    assert result.shape == (1, 3, 96, 128)
    print(f"FSRCNN shape check passed: {tuple(sample.shape)} -> {tuple(result.shape)}")
