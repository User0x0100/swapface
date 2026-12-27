# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""Custom PyTorch ops for efficient resampling of 2D images."""

import math
import threading
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _parse_scaling(scaling):
    if isinstance(scaling, int):
        scaling = [scaling, scaling]
    assert isinstance(scaling, (list, tuple))
    assert all(isinstance(x, int) for x in scaling)
    sx, sy = scaling
    assert sx >= 1 and sy >= 1
    return sx, sy


def _parse_padding(padding):
    if isinstance(padding, int):
        padding = [padding, padding]
    assert isinstance(padding, (list, tuple))
    assert all(isinstance(x, int) for x in padding)
    if len(padding) == 2:
        padx, pady = padding
        padding = [padx, padx, pady, pady]
    padx0, padx1, pady0, pady1 = padding
    return padx0, padx1, pady0, pady1


def _get_filter_size(f: Tensor):
    assert isinstance(f, torch.Tensor) and f.ndim in [1, 2]
    fw = f.shape[-1]
    fh = f.shape[0]
    assert fw >= 1 and fh >= 1
    return fw, fh


def setup_filter(f, normalize: bool = True, flip_filter: bool = False, gain: int = 1, separable=None) -> Tensor:
    r"""Convenience function to setup 2D FIR filter for `upfirdn2d()`.

    Args:
        f:           Torch tensor, numpy array, or python list of the shape
                     `[filter_height, filter_width]` (non-separable),
                     `[filter_taps]` (separable),
                     `[]` (impulse), or
                     `None` (identity).
        normalize:   Normalize the filter so that it retains the magnitude
                     for constant input signal (DC)? (default: True).
        flip_filter: Flip the filter? (default: False).
        gain:        Overall scaling factor for signal magnitude (default: 1).
        separable:   Return a separable filter? (default: select automatically).

    Returns:
        Float32 tensor of the shape
        `[filter_height, filter_width]` (non-separable) or
        `[filter_taps]` (separable).
    """
    # Validate.
    if f is None:
        f = 1
    f = torch.as_tensor(f, dtype=torch.float32)
    assert f.ndim in [0, 1, 2]
    assert f.numel() > 0
    if f.ndim == 0:
        f = f.unsqueeze(0)

    # Separable?
    if separable is None:
        separable = f.ndim == 1 and f.numel() >= 8
    if f.ndim == 1 and not separable:
        f = torch.outer(f, f)
    assert f.ndim == (1 if separable else 2)

    # Apply normalize, flip, gain, and device.
    if normalize:
        f /= f.sum()
    if flip_filter:
        f = f.flip(list(range(f.ndim)))
    if f.ndim == 1 and gain < 0:
        raise ValueError(f"gain must be non-negative for separable 1D filters, got {gain}")
    f = f * (math.sqrt(gain) if f.ndim == 1 else float(gain))
    return f


def _upfirdn2d_native_2d(
    x: Tensor,
    f: Tensor,
    upx: int,
    upy: int,
    downx: int,
    downy: int,
    padx0: int,
    padx1: int,
    pady0: int,
    pady1: int,
    flip_filter: bool,
    gain: float,
) -> Tensor:
    """使用标准 PyTorch 算子实现二维 UpFirDn，供 ROCm/CPU 后端使用。"""
    n, c, h, w = x.shape

    if upx != 1 or upy != 1:
        x = x.reshape(n, c, h, 1, w, 1)
        x = F.pad(x, (0, upx - 1, 0, 0, 0, upy - 1))
        x = x.reshape(n, c, h * upy, w * upx)

    x = F.pad(x, (max(padx0, 0), max(padx1, 0), max(pady0, 0), max(pady1, 0)))
    crop_x0, crop_x1 = max(-padx0, 0), max(-padx1, 0)
    crop_y0, crop_y1 = max(-pady0, 0), max(-pady1, 0)
    if crop_x0 or crop_x1 or crop_y0 or crop_y1:
        x = x[:, :, crop_y0 : x.shape[2] - crop_y1, crop_x0 : x.shape[3] - crop_x1]

    kernel = f if flip_filter else f.flip((0, 1))
    kernel = kernel.to(device=x.device, dtype=x.dtype).mul(gain).reshape(1, 1, f.shape[0], f.shape[1])
    x = x.reshape(n * c, 1, x.shape[2], x.shape[3])
    x = F.conv2d(x, kernel, stride=(downy, downx))
    return x.reshape(n, c, x.shape[2], x.shape[3])


def _upfirdn2d_native(
    x: Tensor,
    f: Tensor,
    upx: int,
    upy: int,
    downx: int,
    downy: int,
    padx0: int,
    padx1: int,
    pady0: int,
    pady1: int,
    flip_filter: bool,
    gain: float,
) -> Tensor:
    if f.ndim == 2:
        return _upfirdn2d_native_2d(x, f, upx, upy, downx, downy, padx0, padx1, pady0, pady1, flip_filter, gain)

    sqrt_gain_x = math.sqrt(abs(gain))
    sqrt_gain_y = math.copysign(sqrt_gain_x, gain)
    x = _upfirdn2d_native_2d(x, f.unsqueeze(0), upx, 1, downx, 1, padx0, padx1, 0, 0, flip_filter, sqrt_gain_x)
    return _upfirdn2d_native_2d(x, f.unsqueeze(1), 1, upy, 1, downy, 0, 0, pady0, pady1, flip_filter, sqrt_gain_y)


def upfirdn2d(
    x: Tensor,
    f: Tensor,
    upx: int,
    upy: int,
    downx: int,
    downy: int,
    padx0: int,
    padx1: int,
    pady0: int,
    pady1: int,
    flip_filter: bool,
    gain: float,
) -> Tensor:
    r"""
    Perform fused upsample → FIR filter → downsample (UpFirDn) on 2D images.

    This is a high-performance resampling primitive widely used in GANs
    (e.g., StyleGAN2/3) to ensure alias-free scaling.

    Pipeline:
        1. Upsample (insert zeros between pixels)
        2. Apply FIR filter (low-pass filtering)
        3. Downsample (strided subsampling)

    On GPUs this function dispatches to a fused CUDA/HIP kernel:
        torch.ops.upfirdn2d.upfirdn2d

    Args:
        x:
            Input tensor of shape [N, C, H, W]

        f:
            FIR filter:
                - [kh, kw]&#58; 2D filter
                - [k]&#58; separable 1D filter

        upx, upy:
            Upsampling factors (>=1)

        downx, downy:
            Downsampling factors (>=1)

        padx0, padx1, pady0, pady1:
            Padding applied AFTER upsampling, BEFORE filtering.
            Negative values indicate cropping.

        flip_filter:
            False → convolution (filter flipped)
            True  → correlation (no flip)

        gain:
            Output scaling factor

    Returns:
        Tensor:
            Output shape:
                H_out = floor((H * upy + pady0 + pady1 - fh) / downy) + 1
                W_out = floor((W * upx + padx0 + padx1 - fw) / downx) + 1

    Implementation details:
        - If f is 2D → single fused GPU kernel call
        - If f is 1D → separable filtering:
            * horizontal pass
            * vertical pass
        - gain is split as sqrt(gain) per pass for separable case

    Notes:
        - Padding is NOT standard conv padding; it is applied in signal space
        - This operator is fully differentiable (custom backward registered)
        - Critical for preventing aliasing in downsampling
    """

    # ONNX exports standard ATen ops instead of the fused GPU kernel.
    # NVIDIA CUDA 与 AMD ROCm 都使用 fused C++ 扩展；CPU/ONNX 保留原生算子。
    if torch.onnx.is_in_onnx_export() or x.device.type != "cuda":
        return _upfirdn2d_native(x, f, upx, upy, downx, downy, padx0, padx1, pady0, pady1, flip_filter, gain)

    initialize_upfirdn2d()

    if f.device != x.device or f.dtype != torch.float32:
        f = f.to(device=x.device, dtype=torch.float32)

    if f.ndim == 2:
        x = torch.ops.upfirdn2d.upfirdn2d(x, f, upx, upy, downx, downy, padx0, padx1, pady0, pady1, flip_filter, gain)
    else:
        sqrt_gain_x = math.sqrt(abs(gain))
        sqrt_gain_y = math.copysign(sqrt_gain_x, gain)
        x = torch.ops.upfirdn2d.upfirdn2d(x, f.unsqueeze(0), upx, 1, downx, 1, padx0, padx1, 0, 0, flip_filter, sqrt_gain_x)
        x = torch.ops.upfirdn2d.upfirdn2d(x, f.unsqueeze(1), 1, upy, 1, downy, 0, 0, pady0, pady1, flip_filter, sqrt_gain_y)
    return x


def _binomial_filter(filt_size: int) -> list[float]:
    if filt_size < 1:
        raise ValueError(f"filt_size must be >= 1, got {filt_size}")
    return [float(math.comb(filt_size - 1, k)) for k in range(filt_size)]


class _FIRResample2d(nn.Module):
    def _init_fir(
        self,
        *,
        up: tuple[int, int],
        down: tuple[int, int],
        padx: tuple[int, int],
        pady: tuple[int, int],
        flip_filter: bool,
        gain: int,
    ) -> None:
        self.upx, self.upy = up
        self.downx, self.downy = down
        self.padx0, self.padx1 = padx
        self.pady0, self.pady1 = pady
        self.flip_filter = flip_filter
        self.gain = gain

    def _register_binomial_filter(self, filt_size: int, flip_filter: bool) -> tuple[int, int]:
        resample_filter = setup_filter(_binomial_filter(filt_size), flip_filter=flip_filter)
        self.register_buffer("f", resample_filter, persistent=False)
        return _get_filter_size(resample_filter)

    def forward(self, x: Tensor) -> Tensor:
        return upfirdn2d(
            x,
            self.get_buffer("f"),
            self.upx,
            self.upy,
            self.downx,
            self.downy,
            self.padx0,
            self.padx1,
            self.pady0,
            self.pady1,
            self.flip_filter,
            self.gain,
        )


class UpFIRDn2d(_FIRResample2d):
    """Anti-aliased upsampling layer using binomial FIR filtering (StyleGAN2)."""

    def __init__(self, filt_size: int = 4, scale_factor: int = 2, padding: int = 0, flip_filter: bool = False, gain: int = 1) -> None:
        super().__init__()
        fw, fh = self._register_binomial_filter(filt_size, flip_filter)
        upx, upy = _parse_scaling(scale_factor)
        padx0, padx1, pady0, pady1 = _parse_padding(padding)
        self._init_fir(
            up=(upx, upy),
            down=(1, 1),
            padx=(padx0 + (fw + upx - 1) // 2, padx1 + (fw - upx) // 2),
            pady=(pady0 + (fh + upy - 1) // 2, pady1 + (fh - upy) // 2),
            flip_filter=flip_filter,
            gain=gain * upx * upy,
        )


class DownFIRDn2d(_FIRResample2d):
    """StyleGAN2 FIR prefilter (or fused decimating filter when ``decimate=True``).

    When ``decimate=False`` (default), this module only prefilters for a following
    strided convolution with ``stride=scale_factor``. When ``decimate=True`` (only
    valid with ``conv_kernel_size=1``), it decimates directly inside ``upfirdn2d``
    so a subsequent 1×1 ``stride=1`` conv produces the identical result without
    computing discarded pixels.
    """

    def __init__(
        self,
        filt_size: int = 4,
        scale_factor: int = 2,
        padding: int = 0,
        flip_filter: bool = False,
        gain: int = 1,
        *,
        conv_kernel_size: int,
        decimate: bool = False,
    ) -> None:
        super().__init__()
        if type(conv_kernel_size) is not int or conv_kernel_size <= 0 or conv_kernel_size % 2 != 1:
            raise ValueError("conv_kernel_size must be a positive odd integer")
        if type(scale_factor) is not int or scale_factor < 2:
            raise ValueError("scale_factor must be an integer >= 2")
        if decimate and conv_kernel_size != 1:
            raise ValueError("decimate=True is only valid for conv_kernel_size=1")

        fw, fh = self._register_binomial_filter(filt_size, flip_filter)
        padx0, padx1, pady0, pady1 = _parse_padding(padding)
        # FIR padding for the next stride-`scale_factor` convolution (or fused decimation).
        px = fw - scale_factor + conv_kernel_size - 1
        py = fh - scale_factor + conv_kernel_size - 1
        down = (scale_factor, scale_factor) if decimate else (1, 1)
        self._init_fir(
            up=(1, 1),
            down=down,
            padx=(padx0 + (px + 1) // 2, padx1 + px // 2),
            pady=(pady0 + (py + 1) // 2, pady1 + py // 2),
            flip_filter=flip_filter,
            gain=gain,
        )


def setup_context(
    ctx,
    inputs: tuple[Tensor, Tensor, int, int, int, int, int, int, int, int, bool, float],
    output: Tensor,
):
    x, f, upx, upy, downx, downy, padx0, _padx1, pady0, _pady1, flip_filter, gain = inputs
    ctx.save_for_backward(f)
    ctx.x_shape = x.shape

    ctx.padx0, ctx.pady0 = padx0, pady0
    ctx.upx, ctx.upy, ctx.downx, ctx.downy = upx, upy, downx, downy
    ctx.flip_filter = flip_filter
    ctx.gain = gain


def backward(ctx, dy: Tensor):
    f = ctx.saved_tensors[0]
    _, _, ih, iw = ctx.x_shape
    _, _, oh, ow = dy.shape
    fh, fw = f.shape
    padx0, pady0 = ctx.padx0, ctx.pady0
    upx, upy, downx, downy = ctx.upx, ctx.upy, ctx.downx, ctx.downy
    flip_filter = ctx.flip_filter
    gain = ctx.gain

    px0 = fw - padx0 - 1
    px1 = iw * upx - ow * downx + padx0 - upx + 1
    py0 = fh - pady0 - 1
    py1 = ih * upy - oh * downy + pady0 - upy + 1

    dx = None
    df = None

    if ctx.needs_input_grad[0]:
        dx = upfirdn2d(dy, f, downx, downy, upx, upy, px0, px1, py0, py1, not flip_filter, gain)

    if ctx.needs_input_grad[1]:
        raise NotImplementedError("upfirdn2d does not support gradients with respect to filter f")
    return dx, df, None, None, None, None, None, None, None, None, None, None


def _upfirdn2d_fake(
    x: Tensor,
    f: Tensor,
    upx: int,
    upy: int,
    downx: int,
    downy: int,
    padx0: int,
    padx1: int,
    pady0: int,
    pady1: int,
    flip_filter: bool,
    gain: float,
) -> Tensor:
    del flip_filter, gain
    torch._check(x.ndim == 4, lambda: "x must be rank 4")
    torch._check(x.is_floating_point(), lambda: "x must be a floating-point tensor")
    torch._check(f.ndim == 2, lambda: "f must be rank 2")
    torch._check(f.dtype == torch.float32, lambda: "f must be float32")
    torch._check(f.shape[0] >= 1 and f.shape[1] >= 1, lambda: "f must be at least 1x1")
    torch._check(upx >= 1 and upy >= 1, lambda: "upsampling factor must be at least 1")
    torch._check(downx >= 1 and downy >= 1, lambda: "downsampling factor must be at least 1")
    n, c, h, w = x.shape
    kh, kw = f.shape
    torch._check(h >= 1 and w >= 1, lambda: "x spatial dimensions must be at least 1x1")
    out_h = (h * upy + pady0 + pady1 - kh + downy) // downy
    out_w = (w * upx + padx0 + padx1 - kw + downx) // downx
    torch._check(out_h >= 1 and out_w >= 1, lambda: "output must be at least 1x1")
    memory_format = torch._prims_common.suggest_memory_format(x)
    return torch.empty((n, c, out_h, out_w), dtype=x.dtype, device=x.device, memory_format=memory_format)


_kernel_loaded = False
_kernel_init_lock = threading.Lock()


def initialize_upfirdn2d() -> None:
    """加载 GPU fused 扩展；ROCm 由 PyTorch HIPIFY 自动转换 CUDA 源码。

    初始化完成后的快速路径不加锁。锁同时覆盖扩展加载与 autograd 注册，
    避免并发首次调用观察到或发布未完整初始化的算子。若初始化抛出异常，
    已加载标志保持为 false，后续调用仍可再次尝试。
    """
    global _kernel_loaded

    if _kernel_loaded:
        return

    with _kernel_init_lock:
        if _kernel_loaded:
            return

        from torch.library import register_autograd, register_fake
        from torch.utils.cpp_extension import load

        base_dir = Path(__file__).resolve().parent
        load(
            "upfirdn2d",
            sources=[str(base_dir / "upfirdn2d.cpp"), str(base_dir / "upfirdn2d.cu")],
            is_python_module=False,
            verbose=True,
            extra_cuda_cflags=["-O3"] if torch.version.hip is not None else ["-O3", "--expt-relaxed-constexpr"],
            extra_cflags=["-O3"],
        )

        register_fake("upfirdn2d::upfirdn2d", _upfirdn2d_fake)
        register_autograd("upfirdn2d::upfirdn2d", backward, setup_context=setup_context)
        _kernel_loaded = True
