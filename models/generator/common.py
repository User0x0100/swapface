"""Shared building blocks for generator architectures."""

from __future__ import annotations

import math

from torch import Tensor, nn

NEGATIVE_SLOPE = 0.2


def apply_film(x: Tensor, gamma_beta: Tensor) -> Tensor:
    """Apply precomputed channel-wise FiLM scale/bias using static ONNX-friendly slices."""
    channels = x.shape[1]
    if gamma_beta.shape[1] != channels * 2:
        raise ValueError(f"gamma_beta 通道数必须为 {channels * 2}，实际为 {gamma_beta.shape[1]}")
    # 静态 Slice 与 chunk 等价，避免无优化 ONNX 导出 CPU-only SplitToSequence。
    gamma = gamma_beta[:, :channels]
    beta = gamma_beta[:, channels : channels * 2]
    return x * gamma[:, :, None, None] + beta[:, :, None, None]


class FromRGB(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__(
            nn.Conv2d(in_ch, out_ch // 2, kernel_size=7, stride=1, padding=3, padding_mode="reflect"),
            nn.LeakyReLU(NEGATIVE_SLOPE),
            nn.Conv2d(out_ch // 2, out_ch, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(NEGATIVE_SLOPE),
        )


class ToRGB(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__(
            nn.Conv2d(in_ch, in_ch // 2, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(NEGATIVE_SLOPE),
            nn.Conv2d(in_ch // 2, out_ch, kernel_size=7, stride=1, padding=3, padding_mode="reflect"),
        )


class UpSample(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(NEGATIVE_SLOPE),
        )


class DownSample(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(NEGATIVE_SLOPE),
        )


class WSpaceMap(nn.Sequential):
    """Linear-LeakyReLU-Linear mapping identity into one shared W."""

    def __init__(self, id_dim: int) -> None:
        super().__init__(
            nn.Linear(id_dim, id_dim),
            nn.LeakyReLU(NEGATIVE_SLOPE),
            nn.Linear(id_dim, id_dim),
        )
        self.input_scale = math.sqrt(id_dim)
        nn.init.zeros_(self[0].bias)
        nn.init.zeros_(self[2].bias)

    def forward(self, x: Tensor) -> Tensor:
        # Restore unit RMS for L2-normalized identity embeddings.
        return super().forward(x * self.input_scale)


__all__ = [
    "NEGATIVE_SLOPE",
    "DownSample",
    "FromRGB",
    "ToRGB",
    "UpSample",
    "WSpaceMap",
    "apply_film",
]
