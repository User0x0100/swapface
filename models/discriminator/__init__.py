from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from torch import nn

from .network import (
    INSTANCE_NORM_RESIDUAL_MIN_RESOLUTION,
    FIRMinibatchStdDiscriminator,
    InstanceNormResidualDiscriminator,
)
from .unet import UNetDiscriminatorSN


class DiscriminatorType(StrEnum):
    FIR_MINIBATCH_STD = "fir_minibatch_std"
    INSTANCE_NORM_RESIDUAL = "instance_norm_residual"
    UNET = "unet"


def build_discriminator(config: Mapping[str, Any]) -> nn.Module:
    cfg = {"img_channels": 3, **config}
    raw_type = str(cfg.pop("type"))
    try:
        discriminator_type = DiscriminatorType[raw_type]
    except KeyError:
        discriminator_type = DiscriminatorType(raw_type.lower())
    if discriminator_type is DiscriminatorType.FIR_MINIBATCH_STD:
        model: nn.Module = FIRMinibatchStdDiscriminator(**cfg)
    elif discriminator_type is DiscriminatorType.INSTANCE_NORM_RESIDUAL:
        model = InstanceNormResidualDiscriminator(**cfg)
    elif discriminator_type is DiscriminatorType.UNET:
        model = UNetDiscriminatorSN(
            num_in_ch=int(cfg["img_channels"]),
            num_feat=int(cfg["base_ch"]),
            skip_connection=bool(cfg["skip_connection"]),
        )
    else:
        raise AssertionError(f"未处理的判别器类型：{discriminator_type}")
    model.network_cfg = dict(config)
    return model


__all__ = [
    "INSTANCE_NORM_RESIDUAL_MIN_RESOLUTION",
    "DiscriminatorType",
    "FIRMinibatchStdDiscriminator",
    "InstanceNormResidualDiscriminator",
    "UNetDiscriminatorSN",
    "build_discriminator",
]
