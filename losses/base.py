"""Frozen teacher loss base class preventing accidental BN/Dropout drift."""

from __future__ import annotations

from typing import Self

from torch import nn


class FrozenTeacherLoss(nn.Module):
    """Base class for losses backed by frozen pretrained teacher networks.

    Overrides ``train()`` so calling ``.train(True)`` on a parent container
    never switches teacher BatchNorm / Dropout layers out of eval mode.
    """

    def _freeze_teacher(self, module: nn.Module) -> None:
        module.eval().requires_grad_(False)

    def train(self, mode: bool = True) -> Self:
        super().train(False)
        return self
