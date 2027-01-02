"""Unified Generator dispatcher selecting an independent architecture implementation."""

from __future__ import annotations

from typing import Any

from torch import Tensor, nn

from .dfm import DFM
from .inswapper import InSwapper
from .stylegan2 import StyleGAN2Swap

_ARCHITECTURES: dict[str, type[InSwapper | DFM | StyleGAN2Swap]] = {
    "inswapper": InSwapper,
    "dfm": DFM,
    "stylegan2": StyleGAN2Swap,
}


class Generator(nn.Module):
    """Single-stage generator, selecting InSwapper, DFM or StyleSwap synthesis."""

    def __init__(
        self,
        img_resolution: int | None = None,
        id_dim: int = 512,
        type: str = "inswapper",
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if "img_channels" in kwargs:
            raise TypeError("Generator.__init__() got an unexpected keyword argument 'img_channels'")
        arch_cls = _ARCHITECTURES.get(type)
        if arch_cls is None:
            raise ValueError(f"unknown Generator type: {type!r}")
        if img_resolution is None:
            img_resolution = arch_cls.DEFAULT_IMG_RESOLUTION
        img_channels = 3
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.id_dim = id_dim
        self.type = type
        self.core = arch_cls(
            img_resolution=img_resolution,
            img_channels=img_channels,
            id_dim=id_dim,
            **kwargs,
        )
        self.network_cfg = dict(self.core.network_cfg)

    def forward(
        self,
        target: Tensor,
        id_feat: Tensor,
        return_mask: bool = False,
        return_mask_logits: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if target.ndim != 4 or target.shape[1:] != (self.img_channels, self.img_resolution, self.img_resolution):
            raise ValueError("target shape does not match Generator")
        if id_feat.shape != (target.shape[0], self.id_dim):
            raise ValueError("identity feature shape does not match Generator")
        if return_mask or return_mask_logits:
            if not isinstance(self.core, StyleGAN2Swap):
                raise ValueError("Mask requires StyleGAN2")
            return self.core(target, id_feat, return_mask=return_mask, return_mask_logits=return_mask_logits)
        return self.core(target, id_feat)


__all__ = ["Generator"]


if __name__ == "__main__":
    from tools.profile_model import main

    main(default_target="generator")
