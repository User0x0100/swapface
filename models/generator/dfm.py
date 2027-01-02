"""DFM-inspired global attribute bottleneck generator architecture."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .common import NEGATIVE_SLOPE, DownSample, FromRGB, ToRGB, UpSample, WSpaceMap, apply_film


class DFMIdentityProjection(nn.Module):
    """All source-only identity conditions in one precomputable projection."""

    def __init__(
        self,
        id_dim: int,
        width: int,
        film_channels: tuple[int, ...] = (),
        attribute_width: int = 0,
    ) -> None:
        super().__init__()
        self.mapping = WSpaceMap(id_dim)
        # Seed, decoder (gamma, beta) pairs in decode order, then attribute gamma delta.
        self.width = width + 2 * sum(film_channels) + attribute_width
        # Keep the classic seed-only projection bias-free.
        self.to_seed = nn.Linear(id_dim, self.width, bias=bool(attribute_width or any(film_channels)))

    def forward(self, identity: Tensor) -> Tensor:
        return self.to_seed(self.mapping(identity))


class DFMAttributeBottleneck(nn.Module):
    """Discard the spatial bypass: every target feature passes through one vector."""

    def __init__(self, channels: int, resolution: int, bottleneck_channels: int, bottleneck_dim: int) -> None:
        super().__init__()
        self.resolution = resolution
        self.channels = bottleneck_channels
        self.width = resolution**2 * bottleneck_channels
        self.compress = nn.Sequential(nn.Conv2d(channels, bottleneck_channels, 1), nn.LeakyReLU(NEGATIVE_SLOPE))
        self.to_attributes = nn.Sequential(nn.Linear(self.width, bottleneck_dim), nn.LeakyReLU(NEGATIVE_SLOPE))
        self.from_attributes = nn.Linear(bottleneck_dim, self.width)
        self.expand = nn.Conv2d(bottleneck_channels, channels, 1)

    def forward(self, feature: Tensor, identity_seed: Tensor, gamma_delta: Tensor | None = None) -> Tensor:
        attributes = self.to_attributes(self.compress(feature).flatten(1))
        if gamma_delta is not None:
            attributes = attributes * (1 + gamma_delta)
        seed = F.leaky_relu(self.from_attributes(attributes) + identity_seed, NEGATIVE_SLOPE)
        return self.expand(seed.reshape(-1, self.channels, self.resolution, self.resolution))


class DFMResidual(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: Tensor, gamma_beta: Tensor | None = None) -> Tensor:
        h = self.conv1(x)
        if gamma_beta is not None:
            h = apply_film(h, gamma_beta)
        return x + self.conv2(F.leaky_relu(h, NEGATIVE_SLOPE))


class DFMUpStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, *, conditioned: bool) -> None:
        super().__init__()
        self.expand = nn.Conv2d(in_ch, 4 * out_ch, 3, padding=1)
        self.residual = DFMResidual(out_ch) if conditioned else None

    def forward(self, x: Tensor, gamma_beta: Tensor | None = None) -> Tensor:
        x = F.leaky_relu(F.pixel_shuffle(self.expand(x), 2), NEGATIVE_SLOPE)
        return self.residual(x, gamma_beta) if self.residual is not None else x


class DFM(nn.Module):
    """DFM-inspired global bottleneck with dynamic identity-conditioned decoding."""

    DEFAULT_IMG_RESOLUTION = 512

    def __init__(
        self,
        img_resolution: int = 512,
        img_channels: int = 3,
        id_dim: int = 512,
        bottleneck_resolution: int = 8,
        bottleneck_channels: int = 64,
        bottleneck_dim: int = 1024,
        base_ch: int = 64,
        max_ch: int = 256,
        architecture: str = "classic",
    ) -> None:
        super().__init__()
        if base_ch < 2 or max_ch < base_ch or not (1 <= bottleneck_channels <= max_ch) or bottleneck_dim < 1:
            raise ValueError("invalid DFM channel or bottleneck dimension")
        if bottleneck_resolution < 2 or img_resolution % bottleneck_resolution:
            raise ValueError("DFM bottleneck_resolution must be >= 2 and divide img_resolution")
        scale = img_resolution // bottleneck_resolution
        if scale < 2 or scale & (scale - 1):
            raise ValueError("img_resolution / bottleneck_resolution must be a power of 2 >= 2")
        depth = scale.bit_length() - 1
        channels = [min(max_ch, base_ch * 2**i) for i in range(depth + 1)]
        self.img_resolution = img_resolution
        if architecture == "classic":
            self.from_rgb = FromRGB(img_channels, base_ch)
            self.encoder = nn.ModuleList(DownSample(channels[i], channels[i + 1]) for i in range(depth))
            self.bottleneck = DFMAttributeBottleneck(channels[-1], bottleneck_resolution, bottleneck_channels, bottleneck_dim)
            self.identity_projection = DFMIdentityProjection(id_dim, self.bottleneck.width)
            self.decoder = nn.ModuleList(UpSample(channels[i], channels[i - 1]) for i in range(depth, 0, -1))
            self.to_rgb = ToRGB(base_ch, img_channels)
            self.film_channels = (0,) * depth
            rgb_head = self.to_rgb[-1]
        elif architecture == "residual":
            # channels at successive encoder outputs (64, 128, 256, 256 for 128px).
            # First two levels above the seed, excluding the RGB resolution.
            coarse_levels = range(1, min(depth, 3))
            down = []
            in_ch = img_channels
            for i, ch in enumerate(channels[:depth]):
                k = 5 if i == 0 else 3
                layers = [nn.Conv2d(in_ch, ch, k, stride=2, padding=k // 2), nn.LeakyReLU(NEGATIVE_SLOPE)]
                if depth - i - 1 in coarse_levels:
                    layers.append(DFMResidual(ch))
                down.append(nn.Sequential(*layers))
                in_ch = ch
            self.from_rgb, self.encoder = down[0], nn.ModuleList(down[1:])
            self.bottleneck = DFMAttributeBottleneck(in_ch, bottleneck_resolution, bottleneck_channels, bottleneck_dim)
            self.decoder = nn.ModuleList()
            film_channels = []
            for i, ch in enumerate([*reversed(channels[: depth - 1]), base_ch // 2]):
                use_film = i + 1 in coarse_levels
                self.decoder.append(DFMUpStage(in_ch, ch, conditioned=use_film))
                film_channels.append(ch if use_film else 0)
                in_ch = ch
            self.film_channels = tuple(film_channels)
            self.identity_projection = DFMIdentityProjection(id_dim, self.bottleneck.width, self.film_channels, bottleneck_dim)
            self.to_rgb = rgb_head = nn.Conv2d(in_ch, img_channels, 3, padding=1)
        else:
            raise ValueError("DFM architecture must be classic or residual")
        self.condition_width = self.identity_projection.width
        self.attribute_gamma_offset = self.condition_width - bottleneck_dim if architecture == "residual" else None

        # The no-skip target path must survive both low-contrast and bright
        # inputs. LeakyReLU is positively homogeneous, unlike SiLU whose
        # effective gain changes with activation magnitude. Match its
        # fan-in initialization at every depth, without adding normalization.
        activation_gain = nn.init.calculate_gain("leaky_relu", NEGATIVE_SLOPE)
        linear_gains = {
            # Keep the independently precomputable identity mapping gains.
            self.identity_projection.mapping[0]: 1.7,
            self.identity_projection.mapping[2]: 1.0,
            self.identity_projection.to_seed: 0.5,
            self.bottleneck.from_attributes: 1.0,
            self.bottleneck.expand: 1.0,
            rgb_head: 0.25,
        }
        for block in self.modules():
            if isinstance(block, DFMResidual):
                linear_gains[block.conv2] = 0.1  # initialize close to the identity
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                gain = linear_gains.get(module, activation_gain)
                nn.init.normal_(module.weight, std=gain / math.sqrt(module.weight[0].numel()))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        if architecture == "residual":
            with torch.no_grad():
                # ICNR: four subpixel phases start from the same kernel.
                for stage in self.decoder:
                    weight = stage.expand.weight
                    weight.copy_(weight[::4].repeat_interleave(4, dim=0))
                # FiLM starts near an identity transform, not a zero gain.
                projection = self.identity_projection.to_seed
                offset = self.bottleneck.width
                for ch in self.film_channels:
                    if ch:
                        projection.weight[offset : offset + 2 * ch].mul_(0.02)
                        projection.bias[offset : offset + ch].fill_(1)
                        offset += 2 * ch
                # A zero suffix (including its zero-initialized bias) preserves the additive seed.
                projection.weight[offset:].zero_()

        self.network_cfg = {
            "type": "dfm",
            "img_resolution": img_resolution,
            "id_dim": id_dim,
            "bottleneck_resolution": bottleneck_resolution,
            "bottleneck_channels": bottleneck_channels,
            "bottleneck_dim": bottleneck_dim,
            "base_ch": base_ch,
            "max_ch": max_ch,
        }
        if architecture != "classic":
            self.network_cfg["architecture"] = architecture

    def forward(self, x: Tensor, id_feat: Tensor, return_resize_in: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        condition = self.identity_projection(id_feat)
        resized = x if x.shape[-2:] == (self.img_resolution, self.img_resolution) else F.interpolate(
            x, size=self.img_resolution, mode="bilinear", align_corners=False
        )
        feature = self.from_rgb(resized)
        for block in self.encoder:
            feature = block(feature)
        offset = self.bottleneck.width
        seed = condition if offset == self.condition_width else condition[:, :offset]
        gamma_delta = condition[:, self.attribute_gamma_offset :] if self.attribute_gamma_offset is not None else None
        feature = self.bottleneck(feature, seed, gamma_delta)
        for block, ch in zip(self.decoder, self.film_channels, strict=True):
            if ch:
                feature = block(feature, condition[:, offset : offset + 2 * ch])
                offset += 2 * ch
            else:
                feature = block(feature)
        result = self.to_rgb(feature)
        return (result, resized) if return_resize_in else result


__all__ = [
    "DFM",
    "DFMAttributeBottleneck",
    "DFMIdentityProjection",
    "DFMResidual",
    "DFMUpStage",
]
