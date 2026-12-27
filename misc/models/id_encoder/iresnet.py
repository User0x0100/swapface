import torch
from torch import Tensor, nn

__all__ = ["IBasicBlock", "IResNet", "iresnet50", "iresnet100", "qcface_iresnet100", "w600k_iresnet50"]


def conv3x3(in_planes: int, out_planes: int, stride: int = 1, bias: bool = False) -> nn.Conv2d:
    """3x3 convolution with padding."""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=bias)


def conv1x1(in_planes: int, out_planes: int, stride: int = 1, bias: bool = False) -> nn.Conv2d:
    """1x1 convolution."""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=bias)


class IBasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        *,
        fused_bn: bool = False,
        bn_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(inplanes, eps=bn_eps)
        self.conv1 = conv3x3(inplanes, planes, bias=fused_bn)
        self.bn2 = nn.Identity() if fused_bn else nn.BatchNorm2d(planes, eps=bn_eps)
        self.prelu = nn.PReLU(planes)
        self.conv2 = conv3x3(planes, planes, stride, bias=fused_bn)
        self.bn3 = nn.Identity() if fused_bn else nn.BatchNorm2d(planes, eps=bn_eps)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = self.bn1(x)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.prelu(out)
        out = self.conv2(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        return out + identity


class IResNet(nn.Module):
    def __init__(
        self,
        block: type[IBasicBlock],
        layers: tuple[int, int, int, int] | list[int],
        dropout: float = 0.0,
        num_features: int = 512,
        zero_init_residual: bool = False,
        fc_scale: int = 7 * 7,
        *,
        fused_bn: bool = False,
        bn_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.inplanes = 64
        self.fused_bn = fused_bn
        self.bn_eps = bn_eps
        if fused_bn and zero_init_residual:
            raise ValueError("zero_init_residual is unsupported for fused_bn")

        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=fused_bn)
        if not fused_bn:
            self.bn1 = nn.BatchNorm2d(self.inplanes, eps=bn_eps)
        self.prelu = nn.PReLU(self.inplanes)
        self.layer1 = self._make_layer(block, 64, layers[0], stride=2)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        # The folded checkpoint names its final 512-channel BN "bn1":
        # the original stem BN no longer exists after fusion.
        if fused_bn:
            self.bn1 = nn.BatchNorm2d(512 * block.expansion, eps=bn_eps)
        else:
            self.bn2 = nn.BatchNorm2d(512 * block.expansion, eps=bn_eps)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(512 * block.expansion * fc_scale, num_features)
        self.features = nn.BatchNorm1d(num_features, eps=bn_eps)
        nn.init.constant_(self.features.weight, 1.0)
        self.features.weight.requires_grad = False

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, 0.1)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, IBasicBlock) and isinstance(m.bn3, nn.BatchNorm2d):
                    nn.init.constant_(m.bn3.weight, 0)

    def _make_layer(self, block: type[IBasicBlock], planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample: nn.Module | None = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            if self.fused_bn:
                downsample = conv1x1(self.inplanes, planes * block.expansion, stride, bias=True)
            else:
                downsample = nn.Sequential(
                    conv1x1(self.inplanes, planes * block.expansion, stride),
                    nn.BatchNorm2d(planes * block.expansion, eps=self.bn_eps),
                )
        layers: list[nn.Module] = [
            block(self.inplanes, planes, stride, downsample, fused_bn=self.fused_bn, bn_eps=self.bn_eps)
        ]
        self.inplanes = planes * block.expansion
        layers.extend(
            block(self.inplanes, planes, fused_bn=self.fused_bn, bn_eps=self.bn_eps)
            for _ in range(1, blocks)
        )
        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        if not self.fused_bn:
            x = self.bn1(x)
        x = self.prelu(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.bn1(x) if self.fused_bn else self.bn2(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return self.features(x)


def iresnet50(**kwargs) -> IResNet:
    return IResNet(IBasicBlock, (3, 4, 14, 3), **kwargs)


def iresnet100(**kwargs) -> IResNet:
    return IResNet(IBasicBlock, (3, 13, 30, 3), **kwargs)


def qcface_iresnet100() -> IResNet:
    """IResNet-100 backbone with official QCFace checkpoint BN epsilon (2e-5)."""
    return iresnet100(bn_eps=2e-5)


def w600k_iresnet50() -> IResNet:
    """InsightFace IResNet50 with already-folded BN weights from buffalo_l.

    The original pre-fusion topology is:
    stem Conv-BN-PReLU; blocks BN-Conv-BN-PReLU-Conv-BN + skip.
    The w600k ONNX/PyTorch checkpoint has folded Conv-adjacent BNs
    into Conv weights/biases, while retaining block-input BNs and head BN.
    Use this constructor only with the fused checkpoint.
    """
    return IResNet(IBasicBlock, (3, 4, 14, 3), fused_bn=True)
