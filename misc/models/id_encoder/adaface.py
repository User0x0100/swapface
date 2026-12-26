from collections import namedtuple

import torch
from torch import nn
from torch.nn import (
    BatchNorm1d,
    BatchNorm2d,
    Conv2d,
    Dropout,
    Linear,
    MaxPool2d,
    Module,
    PReLU,
    Sequential,
)


def initialize_weights(modules):
    """Weight initialize: conv2d and linear with kaiming_normal."""
    for m in modules:
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()


class Flatten(Module):
    def forward(self, input):
        return input.view(input.size(0), -1)


class BasicBlockIR(Module):
    """BasicBlock for IRNet."""

    def __init__(self, in_channel, depth, stride):
        super().__init__()
        if in_channel == depth:
            self.shortcut_layer = MaxPool2d(1, stride)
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

    def forward(self, x):
        return self.res_layer(x) + self.shortcut_layer(x)


class Bottleneck(namedtuple("Block", ["in_channel", "depth", "stride"])):
    """A named tuple describing a ResNet block."""


def _make_block(in_channel, depth, num_units, stride=2):
    return [Bottleneck(in_channel, depth, stride)] + [Bottleneck(depth, depth, 1) for _ in range(num_units - 1)]


class Backbone(Module):
    def __init__(self, input_size, num_layers=100, mode="ir"):
        super().__init__()
        assert input_size[0] in [112, 224], "input_size should be [112, 112] or [224, 224]"
        assert num_layers == 100 and mode == "ir"
        self.input_layer = Sequential(Conv2d(3, 64, (3, 3), 1, 1, bias=False), BatchNorm2d(64), PReLU(64))
        blocks = [
            _make_block(64, 64, 3),
            _make_block(64, 128, 13),
            _make_block(128, 256, 30),
            _make_block(256, 512, 3),
        ]
        spatial = 7 if input_size[0] == 112 else 14
        self.output_layer = Sequential(
            BatchNorm2d(512),
            Dropout(0.4),
            Flatten(),
            Linear(512 * spatial * spatial, 512),
            BatchNorm1d(512, affine=False),
        )
        self.body = Sequential(
            *(BasicBlockIR(b.in_channel, b.depth, b.stride) for block in blocks for b in block)
        )
        initialize_weights(self.modules())

    def forward(self, x):
        x = self.input_layer(x)
        for module in self.body:
            x = module(x)
        x = self.output_layer(x)
        return torch.div(x, torch.norm(x, 2, 1, True))


def IR_101(input_size: tuple[int, int] = (112, 112)) -> Module:
    """Constructs an ir-101 model."""
    return Backbone(input_size, 100, "ir")
