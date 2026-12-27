from enum import StrEnum

from torch import Tensor

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageInputRange(StrEnum):
    """图像张量的输入值域及统一缩放转换方法。"""

    ZERO_TO_255 = "zero_to_255"
    ZERO_TO_ONE = "zero_to_one"
    MINUS_ONE_TO_ONE = "minus_one_to_one"

    def to_zero_one(self, images: Tensor) -> Tensor:
        match self:
            case ImageInputRange.ZERO_TO_255:
                return images.div(255.0)
            case ImageInputRange.MINUS_ONE_TO_ONE:
                return images.add(1.0).mul(0.5)
            case ImageInputRange.ZERO_TO_ONE:
                return images

    def to_zero_255(self, images: Tensor) -> Tensor:
        match self:
            case ImageInputRange.ZERO_TO_255:
                return images
            case ImageInputRange.ZERO_TO_ONE:
                return images.mul(255.0)
            case ImageInputRange.MINUS_ONE_TO_ONE:
                return images.add(1.0).mul(127.5)


MODEL_REPOSITORY_ID = "leehx/model_hub"
