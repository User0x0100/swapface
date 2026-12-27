"""TransFace / PLSC FaceViT 骨干网络（复用 timm 原语与 PyTorch SDPA）。"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from timm.layers import DropPath, Mlp, to_2tuple
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


def transface_s() -> VisionTransformer:
    """Official TransFace-S backbone recipe used by MS1MV2/Glint360K checkpoints."""
    return VisionTransformer(img_size=112, patch_size=9, num_classes=512, embed_dim=512, depth=12, num_heads=8, drop_path_rate=0.05)


def transface_b() -> VisionTransformer:
    """Official TransFace-B backbone recipe used by MS1MV2/Glint360K checkpoints."""
    return VisionTransformer(img_size=112, patch_size=9, num_classes=512, embed_dim=512, depth=24, num_heads=8, drop_path_rate=0.05, using_checkpoint=True)


def transface_l() -> VisionTransformer:
    """Official TransFace-L backbone recipe used by MS1MV2/Glint360K checkpoints."""
    return VisionTransformer(img_size=112, patch_size=9, num_classes=512, embed_dim=768, depth=24, num_heads=8, drop_path_rate=0.05, using_checkpoint=True)


def plsc_face_vit_b() -> VisionTransformer:
    """PLSC FaceViT-B used by the WebFace42M CosFace PFC-0.3 model."""
    return VisionTransformer(img_size=112, patch_size=9, num_classes=512, embed_dim=512, depth=24, num_heads=8, drop_path_rate=0.05, use_patch_se=False)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_scale: float | None = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.attn_drop_p = attn_drop
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: Tensor) -> Tensor:
        batch_size, num_token, embed_dim = x.shape
        qkv = self.qkv(x).reshape(batch_size, num_token, 3, self.num_heads, embed_dim // self.num_heads).permute(2, 0, 3, 1, 4)
        # Keep attention accumulation and softmax in FP32 for numerical stability & ONNX parity.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q, k, v = qkv[0].float(), qkv[1].float(), qkv[2].float()
            x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop_p if self.training else 0.0, scale=self.scale)
        x = x.to(qkv.dtype).transpose(1, 2).reshape(batch_size, num_token, embed_dim)
        return self.proj_drop(self.proj(x))


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: float | None = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        act_layer: Callable[[], nn.Module] = nn.ReLU6,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, img_size: int = 108, patch_size: int = 9, in_channels: int = 3, embed_dim: int = 768) -> None:
        super().__init__()
        img_hw = to_2tuple(img_size)
        patch_hw = to_2tuple(patch_size)
        self.img_size = img_hw
        self.patch_size = patch_hw
        self.num_patches = (img_hw[1] // patch_hw[1]) * (img_hw[0] // patch_hw[0])
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_hw, stride=patch_hw)

    def forward(self, x: Tensor) -> Tensor:
        _, _, height, width = x.shape
        if height != self.img_size[0] or width != self.img_size[1]:
            raise ValueError(f"Input image size ({height}x{width}) doesn't match model ({self.img_size[0]}x{self.img_size[1]}).")
        return self.proj(x).flatten(2).transpose(1, 2)


class VisionTransformer(nn.Module):
    """Face recognition Vision Transformer matching TransFace / PLSC checkpoints."""

    def __init__(
        self,
        img_size: int = 112,
        patch_size: int = 16,
        in_channels: int = 3,
        num_classes: int = 512,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: float | None = None,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        using_checkpoint: bool = False,
        use_patch_se: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_channels=in_channels, embed_dim=embed_dim)
        self.using_checkpoint = using_checkpoint
        self.use_patch_se = use_patch_se
        num_patches = self.patch_embed.num_patches
        self.num_patches = num_patches

        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
            )
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.feature = nn.Sequential(
            nn.Linear(in_features=embed_dim * num_patches, out_features=embed_dim, bias=False),
            nn.BatchNorm1d(num_features=embed_dim, eps=2e-5),
            nn.Linear(in_features=embed_dim, out_features=num_classes, bias=False),
            nn.BatchNorm1d(num_features=num_classes, eps=2e-5),
        )
        # Keep mask_token parameter for exact state_dict compatibility with TransFace/PLSC checkpoints.
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

        if use_patch_se:
            self.senet: nn.Sequential | None = nn.Sequential(
                nn.Linear(in_features=embed_dim * num_patches, out_features=num_patches, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(in_features=num_patches, out_features=num_patches, bias=False),
                nn.Sigmoid(),
            )
        else:
            self.senet = None

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    def forward_features(self, x: Tensor) -> Tensor:
        batch = x.shape[0]
        x = self.pos_drop(self.patch_embed(x) + self.pos_embed)
        for block in self.blocks:
            x = checkpoint(block, x, use_reentrant=False) if self.using_checkpoint and self.training else block(x)
        x = self.norm(x.float())

        flattened = x.reshape(batch, self.num_patches * self.embed_dim)
        if self.senet is None:
            return flattened
        patch_weight = self.senet(flattened).reshape(batch, self.num_patches, 1)
        return (patch_weight * x).reshape(batch, self.num_patches * self.embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.feature(self.forward_features(x))
