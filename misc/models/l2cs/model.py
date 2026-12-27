"""L2CS-Net Gaze360 的冻结 PyTorch 推理封装（复用 torchvision ResNet-50）。"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch import Tensor, nn
from torchvision.models.resnet import Bottleneck, ResNet

from .. import IMAGENET_MEAN, IMAGENET_STD, ImageInputRange

L2CS_REPOSITORY_ID = "tianfxc/l2cs"
L2CS_REVISION = "424a499580d1217b57f8f1f3c2a5582c30cd6610"
L2CS_WEIGHT_FILENAME = "L2CSNet_gaze360.pkl"


class L2CSNet(ResNet):
    """使用官方 ``L2CSNet_gaze360.pkl`` 权重的 ResNet-50 gaze estimator。

    模型输入采用官方训练/测试路径的 448×448 RGB + ImageNet normalization。
    权重中的 ``fc_yaw_gaze`` / ``fc_pitch_gaze`` 名称按原 checkpoint 保留；
    历史未使用的 ``fc_finetune`` 权重在加载时过滤，不占用显存。
    """

    INPUT_SIZE = 448
    NUM_BINS = 90
    BIN_WIDTH_DEGREES = 4.0
    ANGLE_OFFSET_DEGREES = -180.0

    def __init__(self, input_range: ImageInputRange = ImageInputRange.MINUS_ONE_TO_ONE) -> None:
        if not isinstance(input_range, ImageInputRange):
            raise TypeError(f"input_range 必须为 ImageInputRange，实际为 {type(input_range).__name__}")
        super().__init__(Bottleneck, [3, 4, 6, 3])
        del self.fc

        self.input_range = input_range
        feature_dim = 512 * Bottleneck.expansion
        self.fc_yaw_gaze = nn.Linear(feature_dim, self.NUM_BINS)
        self.fc_pitch_gaze = nn.Linear(feature_dim, self.NUM_BINS)

        self.register_buffer("image_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

        checkpoint_path = hf_hub_download(repo_id=L2CS_REPOSITORY_ID, filename=L2CS_WEIGHT_FILENAME, revision=L2CS_REVISION)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(state_dict, dict):
            raise TypeError(f"L2CS checkpoint 必须为 state_dict，实际为 {type(state_dict).__name__}")
        state_dict = {key: value for key, value in state_dict.items() if not key.startswith("fc_finetune.")}
        self.load_state_dict(state_dict, strict=True)
        self.eval().requires_grad_(False)

    def _prepare_input(self, images: Tensor) -> Tensor:
        if images.ndim != 4:
            raise ValueError(f"images 必须为 NCHW，实际 shape={tuple(images.shape)}")
        if images.shape[1] != 3:
            raise ValueError(f"images 必须为 RGB 三通道，实际 C={images.shape[1]}")

        x = self.input_range.to_zero_one(images.float())
        if x.shape[-2:] != (self.INPUT_SIZE, self.INPUT_SIZE):
            x = F.interpolate(x, size=(self.INPUT_SIZE, self.INPUT_SIZE), mode="bilinear", align_corners=False, antialias=True)
        return (x - self.get_buffer("image_mean")) / self.get_buffer("image_std")

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """返回上游训练/测试语义顺序的两个 90-bin gaze logits。"""
        x = self._prepare_input(images)
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).flatten(1)
        return self.fc_yaw_gaze(x), self.fc_pitch_gaze(x)
