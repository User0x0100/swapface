from collections.abc import Mapping
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from misc.models import IMAGENET_MEAN, IMAGENET_STD, ImageInputRange

from .base import FrozenTeacherLoss
from .functional import CriterionFn, Reduction, _weighted_feature_loss, charbonnier_loss, validate_reduction
from .vgg import VGGFeatureExtractor, get_vgg_layer_names

_CRITERIA: dict[str, CriterionFn] = {
    "l1": F.l1_loss,
    "mse": F.mse_loss,
    "charbonnier": charbonnier_loss,
}


class VGGPerceptualLoss(FrozenTeacherLoss):
    """基于冻结 torchvision VGG 中间特征的感知损失。

    层名对应真实 VGG 执行位置；VGG 的 ReLU 被设置为非原地，确保 ``conv*`` 层保存的是
    稳定的 ReLU 前特征。层权重按网络执行顺序与输出严格对齐。"""

    def __init__(
        self,
        layer_weights: Mapping[str, float],
        criterion: Literal["l1", "mse", "charbonnier"] = "l1",
        reduction: Reduction = "mean",
        vgg_type: str = "vgg19",
        use_input_norm: bool = True,
        input_range: ImageInputRange = ImageInputRange.MINUS_ONE_TO_ONE,
    ) -> None:
        super().__init__()
        if not isinstance(input_range, ImageInputRange):
            raise TypeError(f"input_range 必须为 ImageInputRange，实际为 {type(input_range).__name__}")
        if not layer_weights:
            raise ValueError("layer_weights must not be empty")
        if criterion not in _CRITERIA:
            raise ValueError(f"Unsupported perceptual criterion: {criterion!r}. Supported: {sorted(_CRITERIA)}")
        validate_reduction(reduction)

        available_layers = get_vgg_layer_names(vgg_type)
        layer_order = {name: index for index, name in enumerate(available_layers)}
        unknown_layers = [name for name in layer_weights if name not in layer_order]
        if unknown_layers:
            raise ValueError(f"Unknown {vgg_type} layer names: {unknown_layers}")

        ordered_layers = sorted(layer_weights, key=layer_order.__getitem__)
        self.layer_weights = tuple(layer_weights[name] for name in ordered_layers)
        self.vgg = VGGFeatureExtractor(layer_names=ordered_layers, vgg_type=vgg_type)
        self._freeze_teacher(self.vgg)

        self.criterion: CriterionFn = _CRITERIA[criterion]
        self.reduction: Reduction = reduction
        self.use_input_norm = use_input_norm
        if use_input_norm:
            self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

        self.input_range = input_range
        self.eval()

    def _prepare_input(self, x: Tensor) -> Tensor:
        x = self.input_range.to_zero_one(x)
        if self.use_input_norm:
            x = (x - self.get_buffer("mean")) / self.get_buffer("std")
        return x

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        predicted_features = self.vgg(self._prepare_input(prediction))
        with torch.no_grad():
            target_features = self.vgg(self._prepare_input(target))

        total: Tensor | None = None
        for weight, predicted_feature, target_feature in zip(self.layer_weights, predicted_features, target_features, strict=True):
            term = _weighted_feature_loss(self.criterion, predicted_feature, target_feature, weight, self.reduction)
            total = term if total is None else total + term

        assert total is not None
        return total
