import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class HQRefiner(nn.Module):
    """独立双图 HQ 模块：换脸结果与原始目标面部，不包含 Generator 或身份条件。"""

    def __init__(
        self,
        img_resolution: int = 512,
        img_channels: int = 3,
        input_resolution: int = 128,
        bottleneck_resolution: int = 16,
        base_ch: int = 8,
        max_ch: int = 128,
    ) -> None:
        super().__init__()

        if input_resolution <= 0 or input_resolution >= img_resolution or img_resolution % input_resolution:
            raise ValueError(f"input_resolution must be a positive divisor smaller than {img_resolution}, got {input_resolution}")
        if bottleneck_resolution <= 0 or img_resolution % bottleneck_resolution != 0:
            raise ValueError(f"img_resolution={img_resolution} must be divisible by bottleneck_resolution={bottleneck_resolution}")

        scale = img_resolution // bottleneck_resolution
        if scale <= 1 or scale & (scale - 1):
            raise ValueError(f"img_resolution / bottleneck_resolution must be a power of 2 greater than 1, got {img_resolution} / {bottleneck_resolution} = {scale}")
        if base_ch <= 0 or max_ch < base_ch:
            raise ValueError(f"invalid HQ channels: base_ch={base_ch}, max_ch={max_ch}")

        num_down = int(math.log2(scale))
        num_levels = num_down + 1

        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.input_resolution = input_resolution
        self.bottleneck_resolution = bottleneck_resolution
        self.network_cfg = {"type": "hq_refiner", "img_resolution": img_resolution,
                            "input_resolution": input_resolution, "bottleneck_resolution": bottleneck_resolution,
                            "base_ch": base_ch, "max_ch": max_ch}

        self.feature_channels = tuple(min(max_ch, base_ch * (2**level)) for level in range(num_levels))

        self.pool = nn.MaxPool2d(2, 2)

        encoder: list[nn.Module] = []
        in_ch = img_channels * 2
        for out_ch in self.feature_channels[:-1]:
            encoder.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1),
                    nn.SiLU(),
                    nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
                    nn.SiLU(),
                )
            )
            in_ch = out_ch
        self.encoder = nn.ModuleList(encoder)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(self.feature_channels[-2], self.feature_channels[-1], kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.Conv2d(self.feature_channels[-1], self.feature_channels[-1], kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
        )

        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        decoder: list[nn.Module] = []
        decoder_ch = self.feature_channels[-1]
        for skip_ch in reversed(self.feature_channels[:-1]):
            concat_ch = skip_ch + decoder_ch
            mid_ch = concat_ch // 2
            decoder.append(
                nn.Sequential(
                    nn.Conv2d(concat_ch, mid_ch, kernel_size=3, stride=1, padding=1),
                    nn.SiLU(),
                    nn.Conv2d(mid_ch, skip_ch, kernel_size=3, stride=1, padding=1),
                    nn.SiLU(),
                )
            )
            decoder_ch = skip_ch
        self.decoder = nn.ModuleList(decoder)
        self.to_rgb = nn.Conv2d(decoder_ch, img_channels, kernel_size=1, bias=True)

    def forward(self, swapped: Tensor, original: Tensor) -> Tensor:
        if swapped.ndim != 4 or swapped.shape[1:] != (self.img_channels, self.input_resolution, self.input_resolution):
            raise ValueError(f"HQRefiner swapped input must be [B,{self.img_channels},{self.input_resolution},{self.input_resolution}]")
        if original.ndim != 4 or original.shape[:2] != swapped.shape[:2]:
            raise ValueError("HQRefiner original input must have matching batch and RGB channels")
        size = (self.img_resolution, self.img_resolution)
        swapped = F.interpolate(swapped, size=size, mode="bilinear", align_corners=False)
        if original.shape[-2:] != size:
            original = F.interpolate(original, size=size, mode="bilinear", align_corners=False)
        x = torch.cat((swapped, original), dim=1)

        skips: list[Tensor] = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        for block, skip in zip(self.decoder, reversed(skips), strict=True):
            x = block(torch.cat((skip, self.up(x)), dim=1))

        return self.to_rgb(x)
