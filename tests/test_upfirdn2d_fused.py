"""GPU fused upfirdn2d correctness and differentiability, including ROCm."""

import pytest
import torch

from models.discriminator import FIRMinibatchStdDiscriminator
from models.discriminator.upfirdn2d.upfirdn2d import _upfirdn2d_native, upfirdn2d


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize(
    ("filter_1d", "scale", "padding", "flip"),
    [
        (False, (1, 1, 2, 2), (1, 1, 1, 1), False),
        (False, (2, 2, 1, 1), (1, 1, 1, 1), False),
        (True, (1, 1, 2, 2), (1, 1, 1, 1), False),
        (False, (1, 1, 1, 1), (-1, 2, -1, 2), True),
        (False, (1, 1, 2, 2), (3, 3, 3, 3), False),
    ],
)
def test_fused_matches_float32_reference(dtype, channels_last, filter_1d, scale, padding, flip):
    if dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is unsupported")

    torch.manual_seed(42)
    x = torch.randn(2, 5, 16, 20, device="cuda", dtype=torch.float32).to(dtype)
    if channels_last:
        x = x.to(memory_format=torch.channels_last)
    f = torch.randn(4 if filter_1d else (4, 4), device="cuda")
    args = (*scale, *padding, flip, 1.5)

    result = upfirdn2d(x, f, *args)
    # The custom kernel accumulates with float32 filter coefficients even for BF16 inputs.
    # Native BF16 conv2d instead rounds filter coefficients to BF16.
    reference = _upfirdn2d_native(x.float(), f, *args).to(dtype)
    torch.testing.assert_close(result, reference, rtol=0.03 if dtype is torch.bfloat16 else 0.003,
                               atol=0.06 if dtype is torch.bfloat16 else 0.01)


def test_fused_first_and_second_order_gradients():
    torch.manual_seed(43)
    f = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]], device="cuda") / 16
    args = (1, 1, 2, 2, 1, 1, 1, 1, False, 1.)

    x = torch.randn(2, 5, 16, 20, device="cuda", requires_grad=True)
    y = upfirdn2d(x, f, *args)
    first = torch.autograd.grad(y.square().mean(), x, create_graph=True)[0]
    r1 = first.square().sum()
    second = torch.autograd.grad(r1, x)[0]
    assert first.isfinite().all()
    assert second.isfinite().all()
    assert second.abs().max() > 0

    ref_x = x.detach().clone().requires_grad_(True)
    ref_y = _upfirdn2d_native(ref_x, f, *args)
    ref_first = torch.autograd.grad(ref_y.square().mean(), ref_x)[0]
    torch.testing.assert_close(first, ref_first, atol=1e-6, rtol=1e-5)


def test_fused_discriminator_r1_on_gpu():
    torch.manual_seed(44)
    model = FIRMinibatchStdDiscriminator(
        img_resolution=32, base_ch=8, max_ch=32, minibatch_std_group_size=2
    ).cuda()
    real = torch.randn(2, 3, 32, 32, device="cuda", requires_grad=True)
    with torch.autocast(device_type="cuda", enabled=False):
        real_score = model(real)
        input_gradient = torch.autograd.grad(real_score.sum(), real, create_graph=True)[0]
        r1 = input_gradient.square().mean()
    r1.backward()
    grad = model.down_blocks[0].conv1.weight.grad
    assert grad is not None and grad.isfinite().all()


def test_fused_1d_separable_backward_and_channels_last_5x5_6x6():
    torch.manual_seed(45)
    # 1D separable filter exercises non-square (1, k) and (k, 1) backward shapes.
    f1d = torch.tensor([1.0, 3.0, 3.0, 1.0], device="cuda") / 8.0
    x = torch.randn(2, 4, 16, 20, device="cuda", requires_grad=True)
    y = upfirdn2d(x, f1d, 1, 1, 2, 2, 1, 1, 1, 1, False, 1.0)
    grad = torch.autograd.grad(y.square().mean(), x)[0]

    ref_x = x.detach().clone().requires_grad_(True)
    ref_y = _upfirdn2d_native(ref_x, f1d, 1, 1, 2, 2, 1, 1, 1, 1, False, 1.0)
    ref_grad = torch.autograd.grad(ref_y.square().mean(), ref_x)[0]
    torch.testing.assert_close(grad, ref_grad, atol=1e-5, rtol=1e-4)

    # channels_last 5x5 and 6x6 kernels must not truncate to 4x4.
    for size in (3, 5, 6):
        f2d = torch.randn(size, size, device="cuda")
        xc = torch.randn(2, 8, 16, 16, device="cuda").to(memory_format=torch.channels_last)
        pad = size // 2
        actual = upfirdn2d(xc, f2d, 1, 1, 1, 1, pad, pad, pad, pad, False, 1.0)
        expected = _upfirdn2d_native(xc, f2d, 1, 1, 1, 1, pad, pad, pad, pad, False, 1.0)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_fused_fir_modules_support_model_dtype_cast(dtype):
    if dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 is unsupported")
    from models.fir import DownFIRDn2d, FIRBlur, UpFIRDn2d

    x = torch.randn(2, 4, 16, 16, device="cuda", dtype=dtype)
    for mod in (
        FIRBlur((1, 3, 3, 1), (1, 1)).cuda().to(dtype),
        UpFIRDn2d(filt_size=4).cuda().to(dtype),
        DownFIRDn2d(filt_size=4, conv_kernel_size=3).cuda().to(dtype),
    ):
        out = mod(x)
        assert out.dtype == dtype and torch.isfinite(out).all()


def test_fused_empty_tensors_meta_checks_and_filter_grad_guard():
    from models.discriminator.upfirdn2d import initialize_upfirdn2d

    initialize_upfirdn2d()
    f = torch.tensor([[1.0, 2.0], [2.0, 1.0]], device="cuda") / 6.0
    for shape in ((0, 3, 8, 8), (2, 0, 8, 8)):
        empty = torch.empty(shape, device="cuda")
        out = upfirdn2d(empty, f, 1, 1, 1, 1, 1, 0, 1, 0, False, 1.0)
        assert out.shape == shape

    x_meta = torch.empty((1, 3, 8, 8), device="meta")
    f_meta = torch.empty((4, 4), device="meta")
    with pytest.raises(RuntimeError, match="downsampling factor"):
        torch.ops.upfirdn2d.upfirdn2d(x_meta, f_meta, 1, 1, 0, 1, 0, 0, 0, 0, False, 1.0)
    with pytest.raises(RuntimeError, match="at least 1x1"):
        torch.ops.upfirdn2d.upfirdn2d(torch.empty((1, 3, 2, 2), device="meta"), f_meta, 1, 1, 1, 1, 0, 0, 0, 0, False, 1.0)
    with pytest.raises(RuntimeError, match="floating-point"):
        torch.ops.upfirdn2d.upfirdn2d(torch.empty((1, 3, 8, 8), device="meta", dtype=torch.int64), f_meta, 1, 1, 1, 1, 1, 1, 1, 1, False, 1.0)
    with pytest.raises(RuntimeError, match="spatial dimensions"):
        torch.ops.upfirdn2d.upfirdn2d(torch.empty((1, 3, 0, 8), device="cuda"), f, 1, 1, 1, 1, 1, 1, 2, 2, False, 1.0)

    from models.discriminator.upfirdn2d.upfirdn2d import setup_filter
    with pytest.raises(ValueError, match="non-negative"):
        setup_filter([1, 3, 3, 1], gain=-1, separable=True)

    # Dynamic batch symbolic shape must work under torch.export without specializing batch.
    from models.fir import UpFIRDn2d
    batch_dim = torch.export.Dim("batch", min=1, max=16)
    exported = torch.export.export(
        UpFIRDn2d().cuda().eval(),
        (torch.randn(2, 4, 16, 16, device="cuda"),),
        dynamic_shapes={"x": {0: batch_dim}},
        strict=True,
    )
    out3 = exported.module()(torch.randn(3, 4, 16, 16, device="cuda"))
    assert out3.shape == (3, 4, 32, 32)

    # Fake/meta memory-format strides must match CUDA even for degenerate C=1 / H=W=1 channels_last tensors.
    for edge_shape in ((2, 1, 16, 16), (2, 4, 1, 1)):
        x_cl = torch.randn(edge_shape, device="cuda").to(memory_format=torch.channels_last)
        f_3x3 = torch.randn(3, 3, device="cuda")
        y_cuda = torch.ops.upfirdn2d.upfirdn2d(x_cl, f_3x3, 1, 1, 1, 1, 1, 1, 1, 1, False, 1.0)
        x_m = torch.empty_strided(x_cl.shape, x_cl.stride(), device="meta", dtype=x_cl.dtype)
        y_m = torch.ops.upfirdn2d.upfirdn2d(x_m, torch.empty((3, 3), device="meta"), 1, 1, 1, 1, 1, 1, 1, 1, False, 1.0)
        assert y_m.shape == y_cuda.shape and y_m.stride() == y_cuda.stride()

    x_req = torch.randn(1, 2, 8, 8, device="cuda")
    f_req = f.clone().requires_grad_(True)
    with pytest.raises(NotImplementedError):
        upfirdn2d(x_req, f_req, 1, 1, 1, 1, 1, 0, 1, 0, False, 1.0).sum().backward()
