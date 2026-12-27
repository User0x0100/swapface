"""训练样本预览拼图（纯 Pillow，无 OpenCV 依赖）与逐损失梯度热力图统计。"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor
from torchvision.utils import make_grid

EPS = 1e-8
SAMPLE_LABEL_WIDTH = 300
SAMPLE_GRID_PADDING = 2
# 默认保留原有逐损失亮度归一化；改为 "shared" 可直观比较同 stage 各梯度图的绝对强度。
SAMPLE_GRADIENT_HEATMAP_SCALE: Literal["independent", "shared"] = "independent"
# 合成梯度低于各项梯度范数总和的 20% 时，EFF 投影比例容易被抵消放大，显示 N/A。
SAMPLE_MIN_RESULTANT_RATIO_FOR_EFFECT = 0.2


def _load_label_font() -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=16)
    except TypeError:
        return ImageFont.load_default()


def render_sample_row_rgb(images: Tensor, label: str, nrow: int) -> np.ndarray:
    """把一个 sample row 转为 RGB uint8，并在左侧添加含义标签面板。"""
    images = images.detach().float().add(1.0).mul(127.5).clamp(0.0, 255.0)
    grid = make_grid(images, nrow=nrow, padding=SAMPLE_GRID_PADDING)
    image = grid.permute(1, 2, 0).to(device="cpu", dtype=torch.uint8).numpy()

    height = image.shape[0]
    panel = Image.new("RGB", (SAMPLE_LABEL_WIDTH, height), color=(20, 20, 20))
    draw = ImageDraw.Draw(panel)
    font = _load_label_font()
    label_lines = label.splitlines()
    line_height = 24
    start_y = max(4, (height - len(label_lines) * line_height) // 2)
    for index, line in enumerate(label_lines):
        draw.text((14, start_y + index * line_height), line, fill=(235, 235, 235), font=font)
    return np.concatenate((np.asarray(panel, dtype=np.uint8), image), axis=1)


def format_sample_gradient_rows(
    rows: list[tuple[str, Tensor]],
    gradients: list[Tensor],
    *,
    heatmap_scale: Literal["independent", "shared"] = "independent",
) -> list[tuple[str, Tensor]]:
    """输出已加权 loss 的梯度强度、合成方向投影与 stage 抵消率。

    指标在 Generator 输出图像空间计算，而非模型参数空间。热力图默认逐损失归一化；
    shared 模式在当前 stage 的所有损失之间使用同一份逐样本亮度标尺。
    """
    if len(rows) != len(gradients):
        raise ValueError("gradient row/count mismatch")
    if not rows:
        return []
    if heatmap_scale not in ("independent", "shared"):
        raise ValueError(f"unsupported gradient heatmap scale: {heatmap_scale}")
    if any(grad.shape != gradients[0].shape for grad in gradients):
        raise ValueError("gradient shapes mismatch")

    grads = [grad.detach().float() for grad in gradients]
    norms = torch.stack([torch.linalg.vector_norm(grad) for grad in grads])
    total_grad = grads[0].clone()
    for grad in grads[1:]:
        total_grad.add_(grad)
    total_norm = torch.linalg.vector_norm(total_grad)
    sum_norm = norms.sum()
    values = torch.cat((norms, total_norm[None], sum_norm[None])).cpu().tolist()
    if not all(np.isfinite(value) and value >= 0 for value in values):
        raise FloatingPointError("sample loss gradient norms contain invalid values")

    strength_denominator = sum_norm.clamp_min(torch.finfo(torch.float32).tiny)
    strengths = norms / strength_denominator * 100.0
    rms = norms / (grads[0].numel() ** 0.5)
    direction_defined = values[-1] > 0.0 and values[-2] > 1e-4 * values[-1]
    effect_defined = direction_defined and values[-2] > SAMPLE_MIN_RESULTANT_RATIO_FOR_EFFECT * values[-1]
    if direction_defined:
        dots = torch.stack([torch.sum(grad * total_grad) for grad in grads])
        alignments = dots / (norms * total_norm).clamp_min(torch.finfo(torch.float32).tiny)
        effects = dots / total_norm.square() if effect_defined else torch.zeros_like(norms)
    else:
        alignments = torch.zeros_like(norms)
        effects = torch.zeros_like(norms)

    metrics = torch.stack((rms, strengths, alignments, effects), dim=1).cpu().tolist()
    cancel_pct = min(100.0, max(0.0, (1.0 - values[-2] / values[-1]) * 100.0)) if values[-1] > 0 else None
    if not all(all(np.isfinite(v) for v in metric) for metric in metrics):
        raise FloatingPointError("sample loss gradient metrics contain invalid values")

    maps = [torch.log1p(heatmap.detach().float()) for _, heatmap in rows]
    if heatmap_scale == "shared":
        shared_max = maps[0].amax(dim=(2, 3), keepdim=True)
        for heatmap in maps[1:]:
            shared_max = torch.maximum(shared_max, heatmap.amax(dim=(2, 3), keepdim=True))
    result: list[tuple[str, Tensor]] = []
    for index, ((label, _), heatmap, (grad_rms, strength, alignment, effect)) in enumerate(zip(rows, maps, metrics, strict=True)):
        max_value = heatmap.amax(dim=(2, 3), keepdim=True) if heatmap_scale == "independent" else shared_max
        display_map = heatmap / max_value.clamp_min(EPS)
        display_map = display_map.mul(2.0).sub(1.0).expand(-1, 3, -1, -1).contiguous()

        direction_text = f"{alignment:+.2f}" if direction_defined and values[index] > 0 else "N/A"
        effective_text = f"{effect * 100.0:+.1f}%" if effect_defined else "N/A"
        label_lines = [label]
        if index == 0:
            label_lines.append(f"STAGE CANCEL {cancel_pct:.1f}%" if cancel_pct is not None else "STAGE CANCEL N/A")
        label_lines.extend((
            f"RMS {grad_rms:.2e}  STR {strength:.1f}%",
            f"DIR {direction_text}  EFF {effective_text}",
        ))
        result.append(("\n".join(label_lines), display_map))
    return result
