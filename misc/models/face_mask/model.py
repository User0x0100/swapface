from typing import Literal

import torch
from huggingface_hub import hf_hub_download
from torch import Tensor, nn
from torch.nn import functional as F

from ...models import IMAGENET_MEAN, IMAGENET_STD, MODEL_REPOSITORY_ID, ImageInputRange

FACE_PARSING_NUM_CLASSES = 19


class FaceMasker(nn.Module):
    def __init__(
        self,
        input_range: ImageInputRange = ImageInputRange.MINUS_ONE_TO_ONE,
        mode: Literal["parsing", "occlusion"] = "parsing",
    ) -> None:
        """
        Args:
            input_range: 输入张量值域。
            mode: 使用 face parsing 或 occlusion 模型生成二值 mask。
        """
        super().__init__()
        if not isinstance(input_range, ImageInputRange):
            raise TypeError(f"input_range 必须为 ImageInputRange，实际为 {type(input_range).__name__}")
        if mode not in {"parsing", "occlusion"}:
            raise ValueError(f"unsupported mode: {mode}")

        self.input_range = input_range
        self.mode = mode

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer(
            "face_part_indices",
            torch.tensor([1, 2, 3, 4, 5, 6, 10, 11, 12, 13], dtype=torch.long),
            persistent=False,
        )

        if self.mode == "occlusion":
            # https://github.com/face3d0725/FaceExtraction
            from segmentation_models_pytorch import Unet

            self.model = Unet(
                encoder_name="resnet18",
                encoder_weights=None,
                decoder_attention_type=None,
                classes=1,
                activation=None,
            )

            checkpoint_path = hf_hub_download(repo_id=MODEL_REPOSITORY_ID, filename="epoch_16_best.ckpt")
            state_dict: dict[str, Tensor] = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
            self.model.load_state_dict(state_dict)

        else:
            # https://github.com/yakhyo/face-parsing
            from .bisenet import BiSeNet

            self.model = BiSeNet(n_classes=FACE_PARSING_NUM_CLASSES)
            weight_path = hf_hub_download(repo_id=MODEL_REPOSITORY_ID, filename="79999_iter.pth")
            # PyTorch 2.16 的 weights_only 加载不兼容此已知旧版非 ZIP 权重，临时使用兼容加载。
            state_dict = torch.load(weight_path, map_location=torch.device("cpu"), weights_only=False)
            # 过滤训练阶段遗留的辅助输出头（推理前向不使用）。
            state_dict = {key: value for key, value in state_dict.items() if not key.startswith(("conv_out16.", "conv_out32."))}
            self.model.load_state_dict(state_dict)

        self.requires_grad_(False)
        # 当前 occlusion checkpoint 在 eval 模式下会输出全零，需保持 train() 使用 batch BN 统计。
        self.train(self.mode == "occlusion")

    def train(self, mode: bool = True) -> "FaceMasker":
        """parsing 始终保持 eval；occlusion 需保持 train 以启用 batch BN 统计。"""
        return super().train(self.mode == "occlusion")

    def _predict_scores(self, images: Tensor) -> Tensor:
        height, width = images.shape[-2:]

        if self.mode == "occlusion":
            images = F.interpolate(images, [224, 224], mode="bicubic")
        else:
            images = F.interpolate(images, [512, 512], mode="bicubic")

        images = self.input_range.to_zero_one(images)
        images = images.sub(self.get_buffer("mean")).div(self.get_buffer("std"))

        scores: Tensor = self.model(images)
        return F.interpolate(scores, (height, width), mode="bicubic")

    def forward(self, images: Tensor) -> Tensor:
        scores = self._predict_scores(images)
        if self.mode == "occlusion":
            return (scores > 0).float()
        parsing = scores.argmax(dim=1)
        return torch.isin(parsing, self.get_buffer("face_part_indices")).float().unsqueeze(1)

    @torch.no_grad()
    def predict_labels(self, images: Tensor) -> Tensor:
        """返回原始图像分辨率的 19 类解析标签 (B,H,W)，仅 parsing 模式可用。"""
        if self.mode != "parsing":
            raise ValueError("predict_labels 仅支持 parsing 模式")
        return self._predict_scores(images).argmax(dim=1)
