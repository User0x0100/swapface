from typing import Literal, get_args

import torch
import torch.nn.functional as F
from torch import Tensor, autocast, nn

from .functional import Reduction, _reduce_loss, validate_reduction

AdversarialLossType = Literal["hinge", "wgan", "ls", "bce"]


class _BaseAdversarialLoss(nn.Module):
    SUPPORTED_TYPES = frozenset(get_args(AdversarialLossType))

    def __init__(
        self,
        loss_type: AdversarialLossType = "hinge",
        weight: float = 1.0,
        reduction: Reduction = "none",
    ) -> None:
        super().__init__()
        if loss_type not in self.SUPPORTED_TYPES:
            raise ValueError(f"Unsupported loss_type: {loss_type!r}. Supported types: {sorted(self.SUPPORTED_TYPES)}")
        validate_reduction(reduction)
        self.loss_type = loss_type
        self.reduction: Reduction = reduction
        self.weight = weight


class DiscriminatorAdversarialLoss(_BaseAdversarialLoss):
    """计算判别器对抗损失（支持 hinge / wgan / ls / bce）。"""

    @staticmethod
    def _hinge(fake_score: Tensor, real_score: Tensor) -> Tensor:
        return torch.relu(1.0 - real_score) + torch.relu(1.0 + fake_score)

    @staticmethod
    def _wgan(fake_score: Tensor, real_score: Tensor) -> Tensor:
        return fake_score - real_score

    @staticmethod
    def _ls(fake_score: Tensor, real_score: Tensor) -> Tensor:
        return (real_score - 1).square() + fake_score.square()

    @staticmethod
    def _bce(fake_score: Tensor, real_score: Tensor) -> Tensor:
        with autocast(device_type=fake_score.device.type, enabled=False):
            return F.softplus(-real_score.float()) + F.softplus(fake_score.float())

    def forward(self, fake_score: Tensor, real_score: Tensor) -> Tensor:
        match self.loss_type:
            case "hinge":
                loss = self._hinge(fake_score, real_score)
            case "wgan":
                loss = self._wgan(fake_score, real_score)
            case "ls":
                loss = self._ls(fake_score, real_score)
            case "bce":
                loss = self._bce(fake_score, real_score)
            case _:
                raise ValueError(f"Unsupported loss_type: {self.loss_type!r}")
        return _reduce_loss(loss * self.weight, self.reduction)


class GeneratorAdversarialLoss(_BaseAdversarialLoss):
    """计算生成器对抗损失（支持 hinge / wgan / ls / bce）。"""

    @staticmethod
    def _hinge_or_wgan(predicted_score: Tensor) -> Tensor:
        return -predicted_score

    @staticmethod
    def _ls(predicted_score: Tensor) -> Tensor:
        return (predicted_score - 1).square()

    @staticmethod
    def _bce(predicted_score: Tensor) -> Tensor:
        with autocast(device_type=predicted_score.device.type, enabled=False):
            return F.softplus(-predicted_score.float())

    def forward(self, predicted_score: Tensor) -> Tensor:
        match self.loss_type:
            case "hinge" | "wgan":
                loss = self._hinge_or_wgan(predicted_score)
            case "ls":
                loss = self._ls(predicted_score)
            case "bce":
                loss = self._bce(predicted_score)
            case _:
                raise ValueError(f"Unsupported loss_type: {self.loss_type!r}")
        return _reduce_loss(loss * self.weight, self.reduction)
