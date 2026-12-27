import math
from collections.abc import Callable
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, autocast, nn

Reduction = Literal["none", "mean", "sum"]
LossFn = Callable[[Tensor, Tensor], Tensor]
CriterionFn = Callable[..., Tensor]
_VALID_REDUCTIONS = frozenset({"none", "mean", "sum"})


def validate_reduction(reduction: Reduction) -> None:
    if reduction not in _VALID_REDUCTIONS:
        raise ValueError(f"Invalid reduction: {reduction!r}")


def _reduce_loss(loss: Tensor, reduction: Reduction) -> Tensor:
    """按 ``none``、``mean`` 或 ``sum`` 聚合损失张量。"""
    match reduction:
        case "none":
            return loss
        case "mean":
            return loss.mean()
        case "sum":
            return loss.sum()
        case _:
            raise ValueError(f"Invalid reduction: {reduction!r}")


def _weighted_feature_loss(
    criterion: CriterionFn,
    prediction: Tensor,
    target: Tensor,
    weight: float,
    reduction: Reduction,
) -> Tensor:
    """计算单层特征损失，并统一 ``reduction="none"`` 的逐样本语义。"""
    if reduction == "none":
        difference = criterion(prediction, target, reduction="none")
        reduced = difference.flatten(1).mean(dim=1) if difference.ndim > 1 else difference
    else:
        reduced = criterion(prediction, target, reduction=reduction)
    return reduced * weight


def charbonnier_loss(pred: Tensor, target: Tensor, reduction: Reduction = "mean") -> Tensor:
    """平滑 L1 损失，低精度输入升至 FP32，避免 1e-8 在 FP16 下溢。"""
    if pred.dtype in (torch.float16, torch.bfloat16):
        pred = pred.float()
    if target.dtype in (torch.float16, torch.bfloat16):
        target = target.float()
    return _reduce_loss(torch.sqrt((pred - target).square() + 1e-8), reduction)


def make_l1_loss(weight: float = 1.0, reduction: Reduction = "mean") -> LossFn:
    """创建带权重的 L1 损失函数。"""
    validate_reduction(reduction)

    def wrapper(pred: Tensor, target: Tensor) -> Tensor:
        return weight * F.l1_loss(pred, target, reduction=reduction)

    return wrapper


def gaussian_blur_parameters(resolution: int, blur_divisor: int = 384) -> tuple[float, int]:
    """Gaussian blur 的 sigma = resolution / blur_divisor；分母越小越模糊。"""
    if resolution <= 0:
        raise ValueError(f"resolution must be > 0, got {resolution}")
    if isinstance(blur_divisor, bool) or not isinstance(blur_divisor, int):
        raise TypeError(f"blur_divisor must be an integer, got {type(blur_divisor).__name__}")
    if blur_divisor <= 0:
        raise ValueError(f"blur_divisor must be > 0, got {blur_divisor}")
    sigma = resolution / blur_divisor
    radius = max(1, math.ceil(3.0 * sigma))
    if radius >= resolution:
        raise ValueError(f"Gaussian blur radius {radius} must be < resolution {resolution} for reflect padding")
    return sigma, radius * 2 + 1


# 向后兼容别名（供历史内部测试引用）。
_gaussian_blur_parameters = gaussian_blur_parameters


def _make_gaussian_kernel(sigma: float, kernel_size: int) -> Tensor:
    """构造归一化的一维 FP32 Gaussian kernel。"""
    radius = kernel_size // 2
    coordinates = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(coordinates.square().mul_(-0.5 / (sigma * sigma)))
    return kernel.div_(kernel.sum())


def _gaussian_blur(image: Tensor, kernel: Tensor) -> Tensor:
    """使用预计算的一维 kernel 做 separable depthwise Gaussian blur。"""
    kernel_size = kernel.numel()
    radius = kernel_size // 2
    channels = image.shape[-3]

    horizontal = kernel.view(1, 1, 1, kernel_size).expand(channels, 1, 1, kernel_size)
    vertical = kernel.view(1, 1, kernel_size, 1).expand(channels, 1, kernel_size, 1)
    blurred = F.pad(image, (radius, radius, 0, 0), mode="reflect")
    blurred = F.conv2d(blurred, horizontal, groups=channels)
    blurred = F.pad(blurred, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(blurred, vertical, groups=channels)


class BlurredL1Loss(nn.Module):
    """Gaussian blur 后的 L1 重建损失（使用非持久化 buffer 管理一维可分离卷积核）。

    ``sigma = resolution / blur_divisor``，分母越小，模糊越强。
    先相减再滤波与先滤波再相减线性等价，可将卷积开销减半。
    """

    def __init__(self, weight: float, resolution: int, reduction: Reduction = "mean", *, blur_divisor: int = 384) -> None:
        super().__init__()
        validate_reduction(reduction)
        sigma, kernel_size = gaussian_blur_parameters(resolution, blur_divisor)
        self.weight = weight
        self.resolution = resolution
        self.reduction: Reduction = reduction
        self._kernel_cpu = _make_gaussian_kernel(sigma, kernel_size)
        self._device_kernels: dict[torch.device, Tensor] = {}
        self.register_buffer("kernel", self._kernel_cpu.clone(), persistent=False)

    def _apply(self, fn, recurse: bool = True):  # type: ignore[override]
        # 迁移设备/精度时清空旧设备缓存，避免 .cpu()/.to() 后残留旧设备张量。
        self._device_kernels.clear()
        return super()._apply(fn, recurse=recurse)

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state.pop("_device_kernels", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self._device_kernels = {}

    def _resolve_kernel(self, device: torch.device) -> Tensor:
        buf = self.get_buffer("kernel")
        if buf.device == device and buf.dtype == torch.float32:
            return buf
        cached = self._device_kernels.get(device)
        if cached is None:
            cached = self._kernel_cpu.to(device=device, dtype=torch.float32)
            self._device_kernels[device] = cached
        return cached

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        if prediction.shape != target.shape:
            raise ValueError(f"blurred L1 input shape mismatch: {tuple(prediction.shape)} != {tuple(target.shape)}")
        if prediction.shape[-2:] != (self.resolution, self.resolution):
            raise ValueError(f"blurred L1 expected {self.resolution}x{self.resolution}, got {tuple(prediction.shape[-2:])}")
        with autocast(device_type=prediction.device.type, enabled=False):
            kernel = self._resolve_kernel(prediction.device)
            difference = _gaussian_blur(prediction.float() - target.float(), kernel).abs_()
            return self.weight * _reduce_loss(difference, self.reduction)


def make_blurred_l1_loss(weight: float, resolution: int, reduction: Reduction = "mean", *, blur_divisor: int = 384) -> BlurredL1Loss:
    """创建 Gaussian blur 后的 L1 重建损失模块。"""
    return BlurredL1Loss(weight=weight, resolution=resolution, reduction=reduction, blur_divisor=blur_divisor)


def r1_reg_loss(real_score: Tensor, real_image: Tensor, gamma: float = 10.0) -> Tensor:
    """计算 R1 判别器梯度惩罚。"""
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    if not real_image.requires_grad:
        raise ValueError("real_image must have requires_grad=True for R1 regularization")

    (gradients,) = torch.autograd.grad(
        outputs=real_score.sum(),
        inputs=real_image,
        create_graph=True,
        only_inputs=True,
    )
    gradient_penalty = gradients.float().square().flatten(1).sum(dim=1).mean()
    return 0.5 * gamma * gradient_penalty
