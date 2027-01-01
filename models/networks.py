import math
from collections.abc import Callable
from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .stylegan2 import Generator as StyleGAN2Generator


def apply_film(x: Tensor, gamma_beta: Tensor) -> Tensor:
    """Apply precomputed channel-wise FiLM scale/bias using static ONNX-friendly slices."""
    channels = x.shape[1]
    if gamma_beta.shape[1] != channels * 2:
        raise ValueError(f"gamma_beta 通道数必须为 {channels * 2}，实际为 {gamma_beta.shape[1]}")
    # 静态 Slice 与 chunk 等价，避免无优化 ONNX 导出 CPU-only SplitToSequence。
    gamma = gamma_beta[:, :channels]
    beta = gamma_beta[:, channels : channels * 2]
    return x * gamma[:, :, None, None] + beta[:, :, None, None]


class FiLM(nn.Module):
    def __init__(
        self, channels: int, w_dim: int, *,
        gamma_std: float = 0.01, gamma_bias: float = 1.0, beta_std: float = 0.01,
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

        self.act = nn.SiLU()

        self.film0 = FiLM(channels, w_dim)
        self.conv0 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, padding_mode="reflect")

        self.film1 = FiLM(channels, w_dim, gamma_std=0.01, gamma_bias=0.1, beta_std=0.01)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, padding_mode="reflect")

    def forward(self, x: Tensor, w: Tensor) -> Tensor:
        residual = self.act(self.film0(residual_rms_norm(self.conv0(x)), w))
        residual = self.film1(residual_rms_norm(self.conv1(residual)), w)
        return x + residual


class FromRGB(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, *, activation: Callable[[], nn.Module] = nn.SiLU) -> None:
        super().__init__(
            nn.Conv2d(in_ch, out_ch // 2, kernel_size=7, stride=1, padding=3, padding_mode="reflect"),
            activation(),
            nn.Conv2d(out_ch // 2, out_ch, kernel_size=3, stride=1, padding=1),
            activation(),
        )


class ToRGB(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, *, activation: Callable[[], nn.Module] = nn.SiLU) -> None:
        super().__init__(
            nn.Conv2d(in_ch, in_ch // 2, kernel_size=3, stride=1, padding=1),
            activation(),
            nn.Conv2d(in_ch // 2, out_ch, kernel_size=7, stride=1, padding=3, padding_mode="reflect"),
        )


class UpSample(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, *, activation: Callable[[], nn.Module] = nn.SiLU) -> None:
        super().__init__(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1),
            activation(),
        )


class DownSample(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, *, activation: Callable[[], nn.Module] = nn.SiLU) -> None:
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
            activation(),
        )


class WSpaceMap(nn.Sequential):
    """Linear-SiLU-Linear mapping identity into one shared W."""

    def __init__(self, id_dim: int) -> None:
        super().__init__(
            nn.Linear(id_dim, id_dim),
            nn.SiLU(),
            nn.Linear(id_dim, id_dim),
        )
        self.input_scale = math.sqrt(id_dim)
        nn.init.zeros_(self[0].bias)
        nn.init.zeros_(self[2].bias)

    def forward(self, x: Tensor) -> Tensor:
        # Restore unit RMS for L2-normalized identity embeddings.
        return super().forward(x * self.input_scale)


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

    def __init__(
        self,
        img_resolution: int = 512,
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
            raise ValueError(f"skip_layers must be unique integer indices in [0,{depth-1}]")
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
                    conv.weight[:, conv.in_channels // 2:].mul_(0.1 if resolution <= 64 else 0.25)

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


class DFMIdentityProjection(nn.Module):
    """All source-only identity conditions in one precomputable projection."""

    def __init__(self, id_dim: int, width: int, film_channels: tuple[int, ...] = (),
                 attribute_width: int = 0) -> None:
        super().__init__()
        self.mapping = WSpaceMap(id_dim)
        # Seed, decoder (gamma, beta) pairs in decode order, then attribute gamma delta.
        self.width = width + 2 * sum(film_channels) + attribute_width
        # Keep the classic seed-only projection bias-free.
        self.to_seed = nn.Linear(id_dim, self.width, bias=bool(attribute_width or any(film_channels)))

    def forward(self, identity: Tensor) -> Tensor:
        return self.to_seed(self.mapping(identity))


_DFM_NEGATIVE_SLOPE = 0.2


class DFMAttributeBottleneck(nn.Module):
    """Discard the spatial bypass: every target feature passes through one vector."""

    def __init__(self, channels: int, resolution: int, bottleneck_channels: int, bottleneck_dim: int) -> None:
        super().__init__()
        self.resolution = resolution
        self.channels = bottleneck_channels
        self.width = resolution ** 2 * bottleneck_channels
        self.compress = nn.Sequential(nn.Conv2d(channels, bottleneck_channels, 1), nn.LeakyReLU(_DFM_NEGATIVE_SLOPE))
        self.to_attributes = nn.Sequential(nn.Linear(self.width, bottleneck_dim), nn.LeakyReLU(_DFM_NEGATIVE_SLOPE))
        self.from_attributes = nn.Linear(bottleneck_dim, self.width)
        self.expand = nn.Conv2d(bottleneck_channels, channels, 1)

    def forward(self, feature: Tensor, identity_seed: Tensor, gamma_delta: Tensor | None = None) -> Tensor:
        attributes = self.to_attributes(self.compress(feature).flatten(1))
        if gamma_delta is not None:
            attributes = attributes * (1 + gamma_delta)
        seed = F.leaky_relu(self.from_attributes(attributes) + identity_seed, _DFM_NEGATIVE_SLOPE)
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
        return x + self.conv2(F.leaky_relu(h, _DFM_NEGATIVE_SLOPE))


class DFMUpStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, *, conditioned: bool) -> None:
        super().__init__()
        self.expand = nn.Conv2d(in_ch, 4 * out_ch, 3, padding=1)
        self.residual = DFMResidual(out_ch) if conditioned else None

    def forward(self, x: Tensor, gamma_beta: Tensor | None = None) -> Tensor:
        x = F.leaky_relu(F.pixel_shuffle(self.expand(x), 2), _DFM_NEGATIVE_SLOPE)
        return self.residual(x, gamma_beta) if self.residual is not None else x


class DFM(nn.Module):
    """DFM-inspired global bottleneck with dynamic identity-conditioned decoding."""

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
        activation = partial(nn.LeakyReLU, negative_slope=_DFM_NEGATIVE_SLOPE)
        if architecture == "classic":
            self.from_rgb = FromRGB(img_channels, base_ch, activation=activation)
            self.encoder = nn.ModuleList(DownSample(channels[i], channels[i + 1], activation=activation) for i in range(depth))
            self.bottleneck = DFMAttributeBottleneck(channels[-1], bottleneck_resolution, bottleneck_channels, bottleneck_dim)
            self.identity_projection = DFMIdentityProjection(id_dim, self.bottleneck.width)
            self.decoder = nn.ModuleList(UpSample(channels[i], channels[i - 1], activation=activation) for i in range(depth, 0, -1))
            self.to_rgb = ToRGB(base_ch, img_channels, activation=activation)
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
                layers = [nn.Conv2d(in_ch, ch, k, stride=2, padding=k // 2), activation()]
                if depth - i - 1 in coarse_levels:
                    layers.append(DFMResidual(ch))
                down.append(nn.Sequential(*layers))
                in_ch = ch
            self.from_rgb, self.encoder = down[0], nn.ModuleList(down[1:])
            self.bottleneck = DFMAttributeBottleneck(in_ch, bottleneck_resolution, bottleneck_channels, bottleneck_dim)
            self.decoder = nn.ModuleList()
            film_channels = []
            for i, ch in enumerate([*reversed(channels[:depth - 1]), base_ch // 2]):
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
        activation_gain = nn.init.calculate_gain("leaky_relu", _DFM_NEGATIVE_SLOPE)
        linear_gains = {
            # The independently precomputable WSpaceMap still uses SiLU.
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
                        projection.weight[offset:offset + 2 * ch].mul_(0.02)
                        projection.bias[offset:offset + ch].fill_(1)
                        offset += 2 * ch
                # A zero suffix (including its zero-initialized bias) preserves the additive seed.
                projection.weight[offset:].zero_()

    def forward(self, x: Tensor, id_feat: Tensor, return_resize_in: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        condition = self.identity_projection(id_feat)
        resized = x if x.shape[-2:] == (self.img_resolution, self.img_resolution) else F.interpolate(
            x, size=self.img_resolution, mode="bilinear", align_corners=False)
        feature = self.from_rgb(resized)
        for block in self.encoder:
            feature = block(feature)
        offset = self.bottleneck.width
        seed = condition if offset == self.condition_width else condition[:, :offset]
        gamma_delta = condition[:, self.attribute_gamma_offset:] if self.attribute_gamma_offset is not None else None
        feature = self.bottleneck(feature, seed, gamma_delta)
        for block, ch in zip(self.decoder, self.film_channels):
            if ch:
                feature = block(feature, condition[:, offset:offset + 2 * ch])
                offset += 2 * ch
            else:
                feature = block(feature)
        result = self.to_rgb(feature)
        return (result, resized) if return_resize_in else result


class StyleGAN2Swap(nn.Module):
    """Single-stage StyleSwap synthesis with optional mask head."""

    def __init__(
        self,
        img_resolution: int = 128,
        img_channels: int = 3,
        id_dim: int = 512,
        w_dim: int = 512,
        mapping_layers: int = 8,
        start_resolution: int = 4,
        channels: tuple[int, int] | list[int] = (128, 512),
        target_inject_mode: str = "concat",
        target_inject_layers: tuple[int, ...] | list[int] | None = None,
        mask_enabled: bool = False,
        mask_noise_blank_level: int = 9,
        mask_guidance_epsilon: float = 1e-4,
        mask_guidance_interpolation: str = "bilinear",
    ) -> None:
        super().__init__()
        self.img_resolution = img_resolution
        self.generator = StyleGAN2Generator(
            img_resolution=img_resolution,
            img_channels=img_channels,
            id_dim=id_dim,
            w_dim=w_dim,
            mapping_layers=mapping_layers,
            start_resolution=start_resolution,
            channels=channels,
            target_inject_mode=target_inject_mode,
            target_inject_layers=target_inject_layers,
            mask_enabled=mask_enabled,
            mask_noise_blank_level=mask_noise_blank_level,
            mask_guidance_epsilon=mask_guidance_epsilon,
            mask_guidance_interpolation=mask_guidance_interpolation,
        )

    def forward(
        self, x: Tensor, id_feat: Tensor, return_resize_in: bool = False, return_mask: bool = False,
        return_mask_logits: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
        resize_in = x if x.shape[-2:] == (self.img_resolution, self.img_resolution) else F.interpolate(x, size=self.img_resolution, mode="bilinear", align_corners=False)
        # Preserve StyleGAN2's unbounded RGB output; the loss functions
        # supervise its range without saturating the output gradient.
        result = self.generator(
            resize_in, id_feat, return_mask=return_mask, return_mask_logits=return_mask_logits,
        )
        if return_mask or return_mask_logits:
            output, mask_or_logits = result
            return (output, resize_in, mask_or_logits) if return_resize_in else (output, mask_or_logits)
        if return_resize_in:
            return result, resize_in
        return result


class Generator(nn.Module):
    """Single-stage generator, selecting InSwapper, DFM or StyleSwap synthesis."""

    def __init__(
        self,
        img_resolution: int = 512,
        id_dim: int = 512,
        type: str = "inswapper",
        latent_resolution: int = 32,
        num_latent: int = 6,
        base_ch: int = 64,
        max_ch: int = 256,
        skip_mode: str = "cat",
        skip_layers: tuple[int, ...] | list[int] = (),
        w_dim: int = 512,
        mapping_layers: int = 8,
        start_resolution: int = 4,
        channels: tuple[int, int] | list[int] = (128, 512),
        target_inject_mode: str = "concat",
        target_inject_layers: tuple[int, ...] | list[int] | None = None,
        mask_enabled: bool = False,
        mask_noise_blank_level: int = 9,
        mask_guidance_epsilon: float = 1e-4,
        mask_guidance_interpolation: str = "bilinear",
        bottleneck_resolution: int = 8,
        bottleneck_channels: int = 64,
        bottleneck_dim: int = 1024,
        architecture: str = "classic",
    ) -> None:
        super().__init__()
        img_channels = 3
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.id_dim = id_dim
        self.type = type
        common = {"type": type, "img_resolution": img_resolution, "id_dim": id_dim}
        if type == "inswapper":
            self.core = InSwapper(img_resolution=img_resolution, img_channels=img_channels,
                                  latent_resolution=latent_resolution, num_latent=num_latent,
                                  base_ch=base_ch, max_ch=max_ch, id_dim=id_dim,
                                  skip_mode=skip_mode, skip_layers=skip_layers)
            self.network_cfg = common | {
                "latent_resolution": latent_resolution, "num_latent": num_latent,
                "base_ch": base_ch, "max_ch": max_ch,
                "skip_mode": skip_mode, "skip_layers": list(self.core.skip_layers),
            }
        elif type == "dfm":
            self.core = DFM(
                img_resolution=img_resolution, img_channels=img_channels, id_dim=id_dim,
                bottleneck_resolution=bottleneck_resolution, bottleneck_channels=bottleneck_channels,
                bottleneck_dim=bottleneck_dim, base_ch=base_ch, max_ch=max_ch, architecture=architecture,
            )
            self.network_cfg = common | {
                "bottleneck_resolution": bottleneck_resolution, "bottleneck_channels": bottleneck_channels,
                "bottleneck_dim": bottleneck_dim, "base_ch": base_ch, "max_ch": max_ch,
            }
            if architecture != "classic":
                self.network_cfg["architecture"] = architecture
        elif type == "stylegan2":
            self.core = StyleGAN2Swap(
                img_resolution=img_resolution, img_channels=img_channels,
                id_dim=id_dim, w_dim=w_dim, mapping_layers=mapping_layers,
                start_resolution=start_resolution, channels=channels,
                target_inject_mode=target_inject_mode, target_inject_layers=target_inject_layers,
                mask_enabled=mask_enabled, mask_noise_blank_level=mask_noise_blank_level,
                mask_guidance_epsilon=mask_guidance_epsilon,
                mask_guidance_interpolation=mask_guidance_interpolation,
            )
            self.network_cfg = common | {
                "w_dim": w_dim, "mapping_layers": mapping_layers, "start_resolution": start_resolution,
                "channels": list(channels), "target_inject_mode": target_inject_mode,
                "target_inject_layers": list(self.core.generator.target_inject_layers),
                "mask_enabled": mask_enabled, "mask_noise_blank_level": mask_noise_blank_level,
                "mask_guidance_epsilon": mask_guidance_epsilon,
                "mask_guidance_interpolation": mask_guidance_interpolation,
            }
        else:
            raise ValueError(f"unknown Generator type: {type!r}")

    def forward(self, target: Tensor, id_feat: Tensor, return_mask: bool = False,
                return_mask_logits: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        if target.ndim != 4 or target.shape[1:] != (self.img_channels, self.img_resolution, self.img_resolution):
            raise ValueError("target shape does not match Generator")
        if id_feat.shape != (target.shape[0], self.id_dim):
            raise ValueError("identity feature shape does not match Generator")
        if return_mask or return_mask_logits:
            if not isinstance(self.core, StyleGAN2Swap):
                raise ValueError("Mask requires StyleGAN2")
            return self.core(target, id_feat, return_mask=return_mask, return_mask_logits=return_mask_logits)
        return self.core(target, id_feat)


if __name__ == "__main__":
    from tools.profile_model import main

    main(default_target="generator")
