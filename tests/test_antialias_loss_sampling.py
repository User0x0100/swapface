"""Regression: spatial loss sampling covers each destination pixel's source footprint."""
import math

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from losses.smirk import SMIRKMotionLoss
from misc.face_alignment import (
    FFHQ_TO_ARCFACE_112_AFFINE_512,
    ffhq_to_arcface_112,
    make_arcface128_to_arcface112_grid,
    make_ffhq_to_arcface_112_grid,
    transform_sampling_grid,
)
from misc.models.id_encoder.model import IDEncoder
from swapface.train import Trainer


DEVICE = torch.device("cpu")


@pytest.mark.parametrize("resolution", [128, 256, 512, 1024])
@pytest.mark.parametrize("alignment", ["ffhq", "arcface"])
def test_identity_sampling_coverage_geometry_and_rms(resolution, alignment):
    if alignment == "ffhq":
        maker = make_ffhq_to_arcface_112_grid
        a, b, _ = FFHQ_TO_ARCFACE_112_AFFINE_512[0]
        crop_fraction = (112 / (512 * math.hypot(a, b))) ** 2
    else:
        maker = make_arcface128_to_arcface112_grid
        crop_fraction = (112 / 128) ** 2
    old_grid = maker(resolution, 1, DEVICE)
    new_grid = maker(resolution, 1, DEVICE, max_scale=1.0)
    samples = new_grid.shape[1] // 112
    centers = F.avg_pool2d(new_grid.permute(0, 3, 1, 2), samples, samples).permute(0, 2, 3, 1)
    torch.testing.assert_close(centers, old_grid, atol=2e-6, rtol=0)

    ramp = torch.linspace(-1, 1, resolution)
    image = (ramp[None, :] + ramp[:, None])[None, None].requires_grad_()
    old = ffhq_to_arcface_112(image, old_grid)
    new = ffhq_to_arcface_112(image, new_grid)
    assert new.shape == (1, 1, 112, 112)
    # Interior linear samples are unchanged. ArcFace's top row touches the
    # border; replicated padding intentionally changes its area integral.
    torch.testing.assert_close(new[:, :, 1:-1, 1:-1], old[:, :, 1:-1, 1:-1], atol=2e-5, rtol=0)
    constant = ffhq_to_arcface_112(torch.ones_like(image), new_grid)
    torch.testing.assert_close(constant, torch.ones_like(constant))
    prev_grad, = torch.autograd.grad(old.mean(), image)
    grad, = torch.autograd.grad(new.mean(), image)
    assert torch.isfinite(grad).all()
    torch.testing.assert_close(grad.sum(), torch.tensor(1.0), atol=2e-6, rtol=0)
    coverage = grad.count_nonzero().item() / resolution**2
    assert coverage >= 0.97 * crop_fraction
    assert grad.count_nonzero() >= prev_grad.count_nonzero()
    if resolution >= 512:
        assert grad.square().mean() < prev_grad.square().mean()
    if samples == 1:
        torch.testing.assert_close(new, old, atol=0, rtol=0)


@pytest.mark.parametrize("alignment", ["ffhq", "arcface"])
def test_identity_antialias_restores_rotated_scaled_geometry(alignment):
    maker = make_ffhq_to_arcface_112_grid if alignment == "ffhq" else make_arcface128_to_arcface112_grid
    resolution = 512
    theta = torch.tensor([[[1.12, -.36, .02], [.36, 1.12, -.01]]])
    shared = maker(resolution, 2, DEVICE, max_scale=1.25)
    assert shared.stride(0) == 0
    grid = shared[:1]
    base = maker(resolution, 1, DEVICE)
    transformed = transform_sampling_grid(grid, theta)
    centers = F.avg_pool2d(transformed.permute(0, 3, 1, 2), grid.shape[1] // 112).permute(0, 2, 3, 1)
    torch.testing.assert_close(centers, transform_sampling_grid(base, theta), atol=2e-6, rtol=0)
    # Compare a checkerboard's alias amplitude with the old point sampling.
    v = torch.arange(resolution)
    x = (((v[:, None] + v[None, :]) % 2).float() * 2 - 1)[None, None].requires_grad_()
    before = ffhq_to_arcface_112(x, transform_sampling_grid(base, theta), padding_mode="reflection")
    after = ffhq_to_arcface_112(x, transformed, padding_mode="reflection")
    assert after.square().mean() < before.square().mean() * .2
    grad, = torch.autograd.grad(after.mean(), x)
    old_grad, = torch.autograd.grad(before.mean(), x)
    assert grad.count_nonzero() > old_grad.count_nonzero() * 2


def test_geometry_restore_grid_downsamples_with_area():
    trainer = Trainer.__new__(Trainer)
    trainer.geometry_augmentation_enabled = True
    trainer.geometry_restore_samples = 2
    trainer.geometry_loss_resolution = 32
    image = torch.randn(2, 3, 32, 32, requires_grad=True)
    theta = torch.tensor([[[1.25, 0., .03], [0., 1.25, -.04]]]).expand(2, -1, -1)
    grid = trainer._make_geometry_restore_grid(theta, image)
    assert grid.shape == (2, 64, 64, 2)
    got = trainer._restore_for_geometry_loss(image, (32, 32), grid)
    expected = F.avg_pool2d(F.grid_sample(image, grid, padding_mode="reflection", align_corners=False), 2)
    torch.testing.assert_close(got, expected)
    grad, = torch.autograd.grad(got.mean(), image)
    assert torch.isfinite(grad).all()
    assert grad.count_nonzero() == grad.numel()


def test_smirk_antialias_subsample_has_dense_gradient():
    image = torch.randn(1, 3, 512, 512, requires_grad=True)
    result = SMIRKMotionLoss._preprocess(image)
    assert result.shape == (1, 3, 224, 224)
    grad, = torch.autograd.grad(result.mean(), image)
    assert grad.count_nonzero() == grad.numel()


def test_identity_encoder_internal_resize_antialias():
    class Backbone(nn.Module):
        def forward(self, images):
            self.input = images
            return images.mean((-2, -1))
    encoder = IDEncoder.__new__(IDEncoder)
    nn.Module.__init__(encoder)
    encoder.backbone = Backbone()
    encoder.register_buffer("input_mean", None)
    encoder.register_buffer("input_std", None)
    image = (torch.rand(1, 3, 512, 512) * .6 + .2).requires_grad_()
    output = encoder(image)
    assert encoder.backbone.input.shape == (1, 3, 112, 112)
    expected = F.interpolate(image, (112, 112), mode="bilinear", align_corners=False, antialias=True)
    torch.testing.assert_close(encoder.backbone.input, expected)
    grad, = torch.autograd.grad(output[:, 0].sum(), image)
    assert grad.count_nonzero() == grad.numel()


def test_dino_antialias_subsample_has_dense_gradient(monkeypatch):
    from losses.perceptual import DINOv2PerceptualLoss

    class ToyDino(nn.Module):
        blocks = [None]

        def get_intermediate_layers(self, images, n):
            return [images.flatten(2).transpose(1, 2)]

    monkeypatch.setattr(torch.hub, "load", lambda *args: ToyDino())
    loss = DINOv2PerceptualLoss({0: 1.0}, criterion="mse", use_input_norm=False)
    image = torch.ones(1, 3, 512, 512, requires_grad=True)
    target = torch.zeros_like(image)
    grad, = torch.autograd.grad(loss(image, target), image)
    assert torch.isfinite(grad).all() and grad.count_nonzero() == grad.numel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_identity_affine_area_cuda_amp():
    device = torch.device("cuda")
    grid = make_arcface128_to_arcface112_grid(512, 1, device, max_scale=1.0)
    image = torch.rand(1, 3, 512, 512, device=device, requires_grad=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = ffhq_to_arcface_112(image, grid)
        loss = output.mean()
    assert output.dtype == torch.float32
    grad, = torch.autograd.grad(loss, image)
    assert torch.isfinite(grad).all()
    assert grad.count_nonzero().item() >= .76 * image.numel()
    torch.testing.assert_close(grad.sum(), torch.tensor(1.0, device=device))


@pytest.mark.parametrize("alignment", ["ffhq", "arcface"])
def test_adaptive_area_preserves_nonminifying_samples(alignment):
    maker = make_ffhq_to_arcface_112_grid if alignment == "ffhq" else make_arcface128_to_arcface112_grid
    v = torch.arange(128)
    checker = (((v[:, None] + v[None, :]) % 2).float() * 2 - 1)[None, None]
    image = checker.expand(3, -1, -1, -1).clone().requires_grad_()
    # Mixed batch: magnification, exact unity / nonminifying, genuine minification.
    scales = torch.tensor([.7, 1., 1.25] if alignment == "arcface" else [.8, 1., 1.25])
    theta = torch.eye(2, 3).expand(3, -1, -1).clone()
    theta[:, :2, :2] *= scales[:, None, None]
    base = transform_sampling_grid(maker(128, 3, DEVICE), theta)
    lattice = transform_sampling_grid(maker(128, 3, DEVICE, max_scale=1.25), theta)
    point = ffhq_to_arcface_112(image, base, padding_mode="reflection")
    area = ffhq_to_arcface_112(image, lattice, padding_mode="reflection")
    torch.testing.assert_close(area[:2], point[:2], atol=4e-5, rtol=0)
    assert area[2].square().mean() < point[2].square().mean()
    grad, = torch.autograd.grad(area.mean(), image)
    assert torch.isfinite(grad).all()


def test_geometry_direct_teacher_resolution_and_matching_reference():
    from misc.face_alignment import make_adaptive_area_grid
    trainer = Trainer.__new__(Trainer)
    trainer.geometry_augmentation_enabled = True
    trainer.geometry_loss_resolution = 224
    trainer.geometry_restore_samples = 3  # ceil(1.25 * 512 / 224)
    image = torch.randn(2, 3, 512, 512, requires_grad=True)
    theta = torch.eye(2, 3).expand(2, -1, -1).clone()
    trainer.geometry_reference_grid = make_adaptive_area_grid(theta[:1], (512, 512), (224, 224), 3).expand(2, -1, -1, -1)
    grid = trainer._make_geometry_restore_grid(theta, image)
    assert grid.shape == (2, 672, 672, 2)
    ref = trainer._geometry_reference(image.detach())
    got = trainer._restore_for_geometry_loss(image, (224, 224), grid)
    torch.testing.assert_close(got, ref)
    grad, = torch.autograd.grad(got.mean(), image)
    assert grad.count_nonzero() == grad.numel()
    # Same-resolution identity and translation must remain true point samples.
    trainer.geometry_loss_resolution = 128
    trainer.geometry_restore_samples = 2
    v = torch.arange(128)
    checker = (((v[:, None] + v[None, :]) % 2).float() * 2 - 1)[None, None].expand(2, 3, -1, -1)
    theta[1, 0, 2] = .125
    grid = trainer._make_geometry_restore_grid(theta, checker)
    result = trainer._restore_for_geometry_loss(checker, (128, 128), grid)
    point = F.grid_sample(checker, F.affine_grid(theta, checker.shape, align_corners=False), padding_mode="reflection", align_corners=False)
    torch.testing.assert_close(result, point, atol=4e-5, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_geometry_adaptive_cuda_fp16_backward():
    from misc.face_alignment import make_adaptive_area_grid, sample_affine_area
    device = torch.device("cuda")
    theta = torch.eye(2, 3, device=device).expand(2, -1, -1).clone()
    theta[1, :, :2] *= 1.25
    x = torch.rand(2, 3, 512, 512, device=device, dtype=torch.float16, requires_grad=True)
    with torch.autocast("cuda", dtype=torch.float16):
        grid = make_adaptive_area_grid(theta, (512, 512), (224, 224), 3)
        out = sample_affine_area(x, grid, (224, 224), padding_mode="reflection", adaptive=False)
        loss = out.mean() * 1024  # scaled FP16 training gradient
    assert grid.shape == (2, 672, 672, 2) and out.dtype == torch.float32
    grad, = torch.autograd.grad(loss, x)
    assert torch.isfinite(grad).all() and grad.count_nonzero() == grad.numel()
