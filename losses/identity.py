import math

import torch
import torch.nn.functional as F
from torch import Tensor

from misc.models.id_encoder import IDEncoder, IDEncoderProvider

from .base import FrozenTeacherLoss
from .functional import Reduction, _reduce_loss, validate_reduction

# FP32 cosine similarity has ~1e-7 resolution around 1.0.
MIN_IDENTITY_TRANSITION_WIDTH = 1e-6


class IdentityLoss(FrozenTeacherLoss):
    """基于冻结身份编码器的余弦身份损失。

    编码器参数被冻结，但不会对输入使用 ``no_grad``，因此生成图像经过身份编码器后的梯度仍可
    回传到生成器。"""

    def __init__(
        self,
        provider: IDEncoderProvider = IDEncoderProvider.MS1MV3_ARCFACE_R50_FP16,
        weight: float = 1.0,
        reduction: Reduction = "mean",
        min_similarity: float | None = None,
        transition_width: float = 0.03,
    ) -> None:
        super().__init__()
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"weight must be finite and >= 0, got {weight}")
        validate_reduction(reduction)
        if min_similarity is not None and (not math.isfinite(min_similarity) or not -1.0 <= min_similarity <= 1.0):
            raise ValueError("min_similarity must be in [-1, 1] or None")
        if not math.isfinite(transition_width) or transition_width < MIN_IDENTITY_TRANSITION_WIDTH:
            raise ValueError(f"transition_width must be finite and >= {MIN_IDENTITY_TRANSITION_WIDTH}")
        self.weight = weight
        self.reduction: Reduction = reduction
        self.min_similarity = min_similarity
        self.transition_width = transition_width
        self.id_encoder = IDEncoder(provider=provider)
        self._freeze_teacher(self.id_encoder)
        self.eval()

    def extract_identity_embeddings(self, faces: Tensor) -> Tensor:
        """从人脸图像提取 L2 归一化身份嵌入向量。"""
        return self.id_encoder(faces)

    def forward(
        self,
        generated_embeddings: Tensor,
        reference_embeddings: Tensor,
        *,
        return_similarity: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if generated_embeddings.shape != reference_embeddings.shape:
            raise ValueError(f"generated and reference embedding shapes must match: {tuple(generated_embeddings.shape)} != {tuple(reference_embeddings.shape)}")
        if self.min_similarity is None:
            # Preserve exact legacy loss and dtype path when not configured.
            similarity = F.cosine_similarity(generated_embeddings, reference_embeddings, dim=1)
            loss = 1.0 - similarity
        else:
            # Use FP32 for stable threshold comparison under FP16/BF16 autocast.
            similarity = F.cosine_similarity(generated_embeddings.float(), reference_embeddings.float(), dim=1)
            excess = (self.min_similarity - similarity).clamp_min(0.0)
            loss = F.smooth_l1_loss(excess, torch.zeros_like(excess), beta=self.transition_width, reduction="none")
        result = _reduce_loss(loss * self.weight, self.reduction)
        return (result, similarity.detach()) if return_similarity else result
