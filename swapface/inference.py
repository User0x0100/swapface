"""当前训练 checkpoint 与 ONNX 推理共用的输入约定。"""

import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from misc.face_alignment import FFHQ_TO_ARCFACE_112_AFFINE_512
from misc.models.id_encoder import IDEncoderProvider, get_alignment_template
from models.generator import Generator
from models.hq_refiner import HQRefiner

from .contracts import load_checkpoint_envelope


def configure_deterministic_inference_runtime() -> None:
    random.seed(42)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False


def load_generator(checkpoint_path: str | Path) -> tuple[Generator, IDEncoderProvider, int]:
    checkpoint, config, face_alignment, completed_step = load_checkpoint_envelope(checkpoint_path)
    if config.get("type") == "hq_refiner":
        raise ValueError("HQRefiner checkpoint requires load_hq_refiner")
    try:
        provider = IDEncoderProvider[checkpoint["identity_encoders"]["generator"]]
    except (KeyError, TypeError) as error:
        raise ValueError("checkpoint 缺少有效的 Generator 身份编码器配置") from error
    if "type" not in config:
        raise ValueError("checkpoint Generator 配置缺少 type")
    if config["id_dim"] != 512:
        raise ValueError("当前推理要求 RGB 图像和 512 维身份特征")
    model = Generator(**config)
    # train.py 将用于推理的 EMA 权重存入 net_g；training_state.net_g 是训练权重。
    model.load_state_dict(checkpoint["net_g"]["state_dict"])
    model.face_alignment = face_alignment
    return model.eval(), provider, completed_step


def load_hq_refiner(checkpoint_path: str | Path) -> tuple[HQRefiner, int]:
    """读取独立 HQRefiner EMA；不读取训练配置中的 InSwapper 路径。"""
    checkpoint, config, alignment, step = load_checkpoint_envelope(checkpoint_path)
    if config.get("type") != "hq_refiner":
        raise ValueError("not an HQRefiner checkpoint")
    model = HQRefiner(**{key: value for key, value in config.items() if key != "type"})
    model.load_state_dict(checkpoint["net_g"]["state_dict"], strict=True)
    model.face_alignment = alignment
    return model.eval(), step


def validate_hq_attachment(hq: HQRefiner, generator_resolution: int, face_alignment: str) -> None:
    if hq.input_resolution != generator_resolution:
        raise ValueError("HQRefiner input_resolution must match Generator output resolution")
    if hq.face_alignment != face_alignment:
        raise ValueError("HQRefiner and Generator face_alignment must match")


class HQPipeline(nn.Module):
    """仅用于部署的组合模型，两个训练模型仍独立保存。"""

    def __init__(self, generator: nn.Module, hq: HQRefiner) -> None:
        super().__init__()
        self.generator = generator
        self.hq = hq

    def forward(self, original: Tensor, identity: Tensor) -> Tensor:
        low_resolution = self.hq.input_resolution
        low = F.interpolate(original, size=(low_resolution, low_resolution), mode="bilinear", align_corners=False)
        swapped = self.generator(low, identity)
        return self.hq(swapped, original)


def get_arcface_alignment_template(output_size: int, device: torch.device) -> Tensor:
    """ArcFace-128 五点模板线性缩放到 Generator 分辨率，不使用 112 模板。"""
    if output_size <= 0:
        raise ValueError("output_size 必须为正数")
    return torch.as_tensor(get_alignment_template(128), device=device, dtype=torch.float32) * (output_size / 128.0)


def get_ffhq_alignment_template(output_size: int, device: torch.device) -> Tensor:
    """反解训练端的 canonical 映射，得到检测器五点对应的 FFHQ 目标坐标。"""
    if output_size <= 0:
        raise ValueError("output_size 必须为正数")
    affine = torch.tensor(FFHQ_TO_ARCFACE_112_AFFINE_512, device=device, dtype=torch.float32)
    arcface = torch.as_tensor(get_alignment_template(112), device=device, dtype=torch.float32)
    # 五点对齐遵循训练的固定映射；若需完整 FFHQ 68 点裁剪，需更换关键点检测器。
    return torch.linalg.solve(affine[:, :2], (arcface - affine[:, 2]).T).T * (output_size / 512.0)
