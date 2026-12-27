from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn import BatchNorm1d, BatchNorm2d, Conv2d, Dropout, Flatten, Linear, MaxPool2d, Module, PReLU, Sequential


@torch.no_grad()
def initialize_weights(modules) -> None:
    """Weight initialize: conv2d and linear with kaiming_normal."""
    for m in modules:
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


class BasicBlockIR(Module):
    """BasicBlock for AdaFace IR-101."""

    def __init__(self, in_channel: int, depth: int, stride: int) -> None:
        super().__init__()
        if in_channel == depth:
            self.shortcut_layer: Module = MaxPool2d(1, stride)
        else:
            self.shortcut_layer = Sequential(
                Conv2d(in_channel, depth, (1, 1), stride, bias=False),
                BatchNorm2d(depth),
            )
        self.res_layer = Sequential(
            BatchNorm2d(in_channel),
            Conv2d(in_channel, depth, (3, 3), (1, 1), 1, bias=False),
            BatchNorm2d(depth),
            PReLU(depth),
            Conv2d(depth, depth, (3, 3), stride, 1, bias=False),
            BatchNorm2d(depth),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.res_layer(x) + self.shortcut_layer(x)


@dataclass(frozen=True, slots=True)
class _BlockSpec:
    in_channel: int
    depth: int
    stride: int


def _make_block(in_channel: int, depth: int, num_units: int, stride: int = 2) -> list[_BlockSpec]:
    return [_BlockSpec(in_channel, depth, stride), *(_BlockSpec(depth, depth, 1) for _ in range(num_units - 1))]


class Backbone(Module):
    def __init__(self, input_size: tuple[int, int]) -> None:
        super().__init__()
        if input_size[0] not in (112, 224):
            raise ValueError("input_size should be (112, 112) or (224, 224)")
        self.input_layer = Sequential(Conv2d(3, 64, (3, 3), 1, 1, bias=False), BatchNorm2d(64), PReLU(64))
        blocks = (
            _make_block(64, 64, 3),
            _make_block(64, 128, 13),
            _make_block(128, 256, 30),
            _make_block(256, 512, 3),
        )
        spatial = 7 if input_size[0] == 112 else 14
        self.output_layer = Sequential(
            BatchNorm2d(512),
            Dropout(0.4),
            Flatten(),
            Linear(512 * spatial * spatial, 512),
            BatchNorm1d(512, affine=False),
        )
        self.body = Sequential(*(BasicBlockIR(b.in_channel, b.depth, b.stride) for block in blocks for b in block))
        initialize_weights(self.modules())

    def forward(self, x: Tensor) -> Tensor:
        x = self.output_layer(self.body(self.input_layer(x)))
        return F.normalize(x, p=2, dim=1)


def IR_101(input_size: tuple[int, int] = (112, 112)) -> Module:
    """Constructs an AdaFace IR-101 model."""
    return Backbone(input_size)
