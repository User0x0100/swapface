"""InSwapper U-Net generator architecture with FiLM identity-modulated bottleneck."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .common import NEGATIVE_SLOPE, DownSample, FromRGB, ToRGB, UpSample, WSpaceMap, apply_film


class FiLM(nn.Module):
    def __init__(
        self,
        channels: int,
        w_dim: int,
        *,
        gamma_std: float = 0.01,
        gamma_bias: float = 1.0,
        beta_std: float = 0.01,
    ) -> None:
        super().__init__()

        # Identity-conditioned channel-wise scale and bias without normalization.
        self.linear = nn.Linear(w_dim, channels * 2)
        nn.init.normal_(self.linear.weight[:channels], std=gamma_std)
        nn.init.normal_(self.linear.weight[channels:], std=beta_std)
        nn.init.constant_(self.linear.bias[:channels], gamma_bias)
        nn.init.zeros_(self.linear.bias[channels:])

    def forward(self, x: Tensor, id_feat: Tensor) -> Tensor:
        return apply_film(x, self.linear(id_feat))


def residual_rms_norm(x: Tensor) -> Tensor:
    """Normalize each residual sample over CHW, retaining channel/spatial ratios."""
    # FP32 accumulation; ReduceSum exports constant axes with optimize=False,
    # unlike the current ReduceMean exporter, which TensorRT cannot parse.
    feature = x.float()
    count = x.shape[1] * x.shape[2] * x.shape[3]
    mean_square = feature.square().sum(dim=(1, 2, 3), keepdim=True) / count
    return (feature * torch.rsqrt(mean_square + 1e-5)).to(x.dtype)


class IDInject(nn.Module):
    def __init__(self, channels: int, w_dim: int) -> None:
        super().__init__()

        self.act = nn.LeakyReLU(NEGATIVE_SLOPE)

        self.film0 = FiLM(channels, w_dim)
        self.conv0 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, padding_mode="reflect")

        self.film1 = FiLM(channels, w_dim, gamma_std=0.01, gamma_bias=0.1, beta_std=0.01)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, padding_mode="reflect")

    def forward(self, x: Tensor, w: Tensor) -> Tensor:
        residual = self.act(self.film0(residual_rms_norm(self.conv0(x)), w))
        residual = self.film1(residual_rms_norm(self.conv1(residual)), w)
        return x + residual


class LatentBlock(nn.Module):
    def __init__(self, channels: int, w_dim: int, num_layers: int) -> None:
        super().__init__()

        self.layers = nn.ModuleList([IDInject(channels, w_dim) for _ in range(num_layers)])

    def forward(self, x: Tensor, w: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x, w)
        return x


class InSwapper(nn.Module):
    """Full-resolution U-Net generator with identity-modulated bottleneck."""

    DEFAULT_IMG_RESOLUTION = 128

    def __init__(
        self,
        img_resolution: int = 128,
        img_channels: int = 3,
        latent_resolution: int = 32,
        num_latent: int = 6,
        base_ch: int = 64,
        max_ch: int = 256,
        id_dim: int = 512,
        skip_mode: str = "cat",
        skip_layers: tuple[int, ...] | list[int] = (),
    ) -> None:
        super().__init__()
        if max_ch < base_ch or base_ch < 2 or max_ch < 2:
            raise ValueError("invalid base_ch/max_ch")
        if latent_resolution < 2 or img_resolution < latent_resolution or img_resolution % latent_resolution:
            raise ValueError("latent_resolution must be >= 2 and divide img_resolution")
        scale = img_resolution // latent_resolution
        if scale < 2 or scale & (scale - 1):
            raise ValueError("img_resolution / latent_resolution must be a power of 2 >= 2")
        depth = scale.bit_length() - 1
        if skip_mode not in ("cat", "add"):
            raise ValueError("skip_mode must be cat or add")
        if not isinstance(skip_layers, (list, tuple)) or any(type(i) is not int or i < 0 or i >= depth for i in skip_layers) or len(set(skip_layers)) != len(skip_layers):
            raise ValueError(f"skip_layers must be unique integer indices in [0,{depth - 1}]")
        self.img_resolution = img_resolution
        self.skip_mode = skip_mode
        self.skip_layers = tuple(sorted(skip_layers))
        enabled = set(self.skip_layers)
        channels = [min(max_ch, base_ch * 2**i) for i in range(depth + 1)]
        self.from_rgb = FromRGB(img_channels, base_ch)
        self.encoder = nn.ModuleList(DownSample(channels[i], channels[i + 1]) for i in range(depth))
        self.w_space_map = WSpaceMap(id_dim)
        self.latent_space = LatentBlock(channels[-1], id_dim, num_latent)
        self.decoder = nn.ModuleList()
        current_ch = channels[-1]
        for index in range(depth):
            out_ch = channels[-index - 2]
            self.decoder.append(UpSample(current_ch, out_ch))
            current_ch = out_ch * (2 if index in enabled and skip_mode == "cat" else 1)
        self.to_rgb = ToRGB(current_ch, img_channels)
        if skip_mode == "cat":
            # Scale only the Skip half of each consuming convolution at initialization.
            with torch.no_grad():
                for index in self.skip_layers:
                    resolution = latent_resolution * 2 ** (index + 1)
                    conv = self.decoder[index + 1][1] if index + 1 < depth else self.to_rgb[0]
                    conv.weight[:, conv.in_channels // 2 :].mul_(0.1 if resolution <= 64 else 0.25)
        self.network_cfg = {
            "type": "inswapper",
            "img_resolution": img_resolution,
            "id_dim": id_dim,
            "latent_resolution": latent_resolution,
            "num_latent": num_latent,
            "base_ch": base_ch,
            "max_ch": max_ch,
            "skip_mode": skip_mode,
            "skip_layers": list(self.skip_layers),
        }

    @staticmethod
    def run_unet(
        x: Tensor,
        *,
        img_resolution: int,
        from_rgb: nn.Module,
        encoder: nn.ModuleList,
        decoder: nn.ModuleList,
        to_rgb: nn.Module,
        skip_layers: tuple[int, ...],
        skip_mode: str,
        apply_bottleneck,
    ) -> tuple[Tensor, Tensor]:
        resized = x if x.shape[-2:] == (img_resolution, img_resolution) else F.interpolate(x, size=img_resolution, mode="bilinear", align_corners=False)
        feature = from_rgb(resized)
        # Retain only encoder features consumed by enabled Decoder skip layers.
        skips: dict[int, Tensor] = {}
        last_skip = len(decoder) - 1
        if last_skip in skip_layers:
            skips[last_skip] = feature
        for encoder_index, block in enumerate(encoder):
            feature = block(feature)
            skip_index = len(encoder) - encoder_index - 2
            if skip_index in skip_layers:
                skips[skip_index] = feature
        feature = apply_bottleneck(feature)
        for index, block in enumerate(decoder):
            feature = block(feature)
            if index in skip_layers:
                target_feature = skips.pop(index)
                feature = torch.cat((feature, target_feature), dim=1) if skip_mode == "cat" else feature + target_feature
        return to_rgb(feature), resized

    def forward(self, x: Tensor, id_feat: Tensor, return_resize_in: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        result, resized = self.run_unet(
            x,
            img_resolution=self.img_resolution,
            from_rgb=self.from_rgb,
            encoder=self.encoder,
            decoder=self.decoder,
            to_rgb=self.to_rgb,
            skip_layers=self.skip_layers,
            skip_mode=self.skip_mode,
            apply_bottleneck=lambda feat: self.latent_space(feat, self.w_space_map(id_feat)),
        )
        return (result, resized) if return_resize_in else result


__all__ = [
    "FiLM",
    "IDInject",
    "InSwapper",
    "LatentBlock",
    "residual_rms_norm",
]
