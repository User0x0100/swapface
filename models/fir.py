"""Shared StyleGAN2 FIR resampling primitives re-exported from upfirdn2d."""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor, nn

from .discriminator.upfirdn2d import DownFIRDn2d, UpFIRDn2d, upfirdn2d
from .discriminator.upfirdn2d.upfirdn2d import setup_filter


class FIRBlur(nn.Module):
    """Apply the repository's UpFirDn kernel with StyleGAN2 symmetric/asymmetric padding."""

    def __init__(self, kernel: Sequence[int], padding: tuple[int, int], gain: float = 1.0) -> None:
        super().__init__()
        self.register_buffer("kernel", setup_filter(list(kernel)), persistent=False)
        self.padding = padding
        self.gain = gain

    def forward(self, x: Tensor) -> Tensor:
        p0, p1 = self.padding
        return upfirdn2d(x, self.get_buffer("kernel"), 1, 1, 1, 1, p0, p1, p0, p1, False, self.gain)


__all__ = ["DownFIRDn2d", "FIRBlur", "UpFIRDn2d", "setup_filter", "upfirdn2d"]
