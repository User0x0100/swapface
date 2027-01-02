"""训练检查点、配置枚举与部署模型共享的轻量契约。"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

# v10: fixed LeakyReLU replaces SiLU in InSwapper, DFM identity mapping and HQRefiner.
# The same weight shapes no longer imply the same forward semantics.
CHECKPOINT_VERSION = 10


class FaceAlignment(StrEnum):
    FFHQ = "ffhq"
    ARCFACE = "arcface"


class Precision(StrEnum):
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"


class DatasetLayout(StrEnum):
    FLAT = "flat"
    IDENTITY = "identity"


class ImageDecoderBackend(StrEnum):
    CPU = "cpu"
    MIXED = "mixed"


class ReconstructionScope(StrEnum):
    SAME = "same"
    ALL = "all"


class SchedulerType(StrEnum):
    NONE = "none"
    COSINE = "cosine"


class GeneratorType(StrEnum):
    INSWAPPER = "inswapper"
    DFM = "dfm"
    STYLEGAN2 = "stylegan2"


class SkipMode(StrEnum):
    CAT = "cat"
    ADD = "add"


class TargetInjectMode(StrEnum):
    CONCAT = "concat"
    ADD = "add"


class MaskGuidanceInterpolation(StrEnum):
    BILINEAR = "bilinear"
    NEAREST = "nearest"


class PyStartMethod(StrEnum):
    SPAWN = "spawn"
    FORK = "fork"
    FORKSERVER = "forkserver"


ONNX_CONTRACT = {
    "swapface.format": "3",
    "swapface.face_alignment": FaceAlignment.FFHQ.value,
    "swapface.identity_alignment": "arcface112",
    "swapface.color": "RGB",
    "swapface.range": "[-1,1]",
}


def load_checkpoint_envelope(checkpoint_path: str | Path) -> tuple[dict[str, Any], dict[str, Any], str, int]:
    """统一校验推理与导出用检查点的版本、对齐标准与步数（不依赖训练栈）。"""
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint must be a dict")
    if "version" not in checkpoint:
        raise ValueError("checkpoint 缺少 version")
    if checkpoint["version"] != CHECKPOINT_VERSION:
        raise ValueError(f"仅支持当前 train.py 保存的 v{CHECKPOINT_VERSION} checkpoint")
    if "face_alignment" not in checkpoint:
        raise ValueError("checkpoint 缺少 face_alignment")
    face_alignment = checkpoint["face_alignment"]
    if face_alignment not in (FaceAlignment.FFHQ.value, FaceAlignment.ARCFACE.value):
        raise ValueError(f"checkpoint 人脸对齐标准无效：{face_alignment!r}")
    if "step" not in checkpoint:
        raise ValueError("checkpoint 缺少 step")
    completed_step = checkpoint["step"]
    if type(completed_step) is not int or completed_step <= 0:
        raise ValueError(f"checkpoint.step 必须是正整数：{completed_step!r}")
    config = checkpoint["net_g"]["network_cfg"]
    return checkpoint, config, face_alignment, completed_step
