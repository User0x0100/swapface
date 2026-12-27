"""Phase 1 regression tests: offline BiSeNet, QCFace IResNet merge, FrozenTeacherLoss, BlurredL1Loss, RetinaFace uint8, face_alignment."""

from __future__ import annotations

import gc
import pickle
import weakref
from unittest.mock import patch

import pytest
import torch
from torch import nn

from losses import BlurredL1Loss, DiscriminatorAdversarialLoss, FrozenTeacherLoss, GeneratorAdversarialLoss
from misc.face_alignment import affine_to_grid_theta, compute_similarity_transform, invert_grid_theta, restore_faces_to_original
from misc.models.face_mask.bisenet import BiSeNet
from misc.models.id_encoder.iresnet import iresnet100, qcface_iresnet100
from misc.models.retinaface.model import RetinaFace, _resize_and_pad_images


def test_bisenet_init_makes_no_network_calls_and_matches_keys() -> None:
    with (
        patch("torch.hub.load_state_dict_from_url", side_effect=AssertionError("must not download weights")),
        patch("torch.utils.model_zoo.load_url", side_effect=AssertionError("must not download weights")),
    ):
        model = BiSeNet(n_classes=19).eval()
    keys = set(model.state_dict())
    assert "cp.resnet.conv1.weight" in keys
    assert "cp.resnet.layer4.1.conv2.weight" in keys
    assert "cp.resnet.fc.weight" not in keys
    assert not any(k.startswith(("conv_out16.", "conv_out32.")) for k in keys)
    out = model(torch.randn(1, 3, 64, 64))
    assert out.shape == (1, 19, 8, 8)


def test_qcface_iresnet100_merges_into_iresnet_with_bn_eps() -> None:
    standard = iresnet100()
    qcface = qcface_iresnet100()
    assert set(standard.state_dict()) == set(qcface.state_dict())
    assert standard.bn1.eps == pytest.approx(1e-5)
    bn_modules = [m for m in qcface.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    assert len(bn_modules) > 10
    assert all(m.eps == pytest.approx(2e-5) for m in bn_modules)


def test_frozen_teacher_loss_stays_eval_on_train_call() -> None:
    class DummyLoss(FrozenTeacherLoss):
        def __init__(self) -> None:
            super().__init__()
            self.teacher = nn.Sequential(nn.BatchNorm2d(3), nn.Dropout(0.5))
            self._freeze_teacher(self.teacher)
            self.eval()

    loss = DummyLoss()
    loss.train(True)
    assert not loss.training
    assert not loss.teacher.training
    assert all(not p.requires_grad for p in loss.teacher.parameters())


def test_blurred_l1_loss_is_nn_module_with_non_persistent_kernel_buffer() -> None:
    loss = BlurredL1Loss(weight=2.0, resolution=32, reduction="mean", blur_divisor=32)
    assert isinstance(loss, nn.Module)
    assert "kernel" not in loss.state_dict()
    x = torch.randn(2, 3, 32, 32, requires_grad=True)
    y = torch.randn(2, 3, 32, 32)
    val = loss(x, y)
    assert val.ndim == 0 and torch.isfinite(val)
    val.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_blurred_l1_module_dtype_conversion(dtype: torch.dtype) -> None:
    loss = BlurredL1Loss(weight=1.0, resolution=16, blur_divisor=16).to(dtype=dtype)
    x = torch.linspace(-1, 1, 16 * 16).reshape(1, 1, 16, 16).to(dtype).requires_grad_()
    value = loss(x, torch.zeros_like(x))
    reference = BlurredL1Loss(weight=1.0, resolution=16, blur_divisor=16)
    expected = reference(x.detach().float(), torch.zeros_like(x, dtype=torch.float32))
    assert value.dtype == torch.float32
    torch.testing.assert_close(value, expected, rtol=1e-6, atol=1e-6)
    value.backward()
    assert x.grad is not None and x.grad.dtype == dtype and torch.isfinite(x.grad).all()

    # _apply() must clear cached device kernels and pickle must not serialize _device_kernels.
    loss.cpu()
    assert not loss._device_kernels
    restored = pickle.loads(pickle.dumps(loss))
    assert restored._device_kernels == {}
    if torch.cuda.is_available():
        cpu_loss = BlurredL1Loss(weight=1.0, resolution=16, blur_divisor=16)
        gx = torch.randn(1, 1, 16, 16, device="cuda")
        _ = cpu_loss(gx, gx)
        assert cpu_loss._device_kernels
        cpu_loss.cpu()
        assert not cpu_loss._device_kernels
        assert pickle.loads(pickle.dumps(cpu_loss))._device_kernels == {}


def test_adversarial_bce_works_on_cpu_without_hardcoded_cuda_autocast() -> None:
    fake = torch.randn(2, 1, requires_grad=True)
    real = torch.randn(2, 1)
    d_val = DiscriminatorAdversarialLoss("bce", reduction="mean")(fake, real)
    g_val = GeneratorAdversarialLoss("bce", reduction="mean")(fake)
    assert torch.isfinite(d_val) and torch.isfinite(g_val)


def test_retinaface_pickle_rebuilds_instance_cache() -> None:
    with (
        patch("misc.models.retinaface.model.hf_hub_download", return_value="unused"),
        patch("torch.load", return_value={}),
        patch.object(RetinaFace, "load_state_dict"),
    ):
        model = RetinaFace(use_mobilenet=True)
    priors = model._get_priors(64, 96)
    restored = pickle.loads(pickle.dumps(model))
    assert restored._cached_priors.cache_info().currsize == 0
    rebuilt = restored._get_priors(64, 96)
    torch.testing.assert_close(rebuilt, priors)
    assert restored._get_priors(64, 96) is rebuilt
    assert model._get_priors(64, 96) is priors

    # Verify instance cache holds no self-reference cycle (freed immediately without cyclic GC).
    ref = weakref.ref(model)
    was_gc_enabled = gc.isenabled()
    gc.disable()
    try:
        del model
        assert ref() is None
    finally:
        if was_gc_enabled:
            gc.enable()


def test_retinaface_resize_and_pad_handles_uint8_images() -> None:
    images = [torch.randint(0, 256, (3, 120, 160), dtype=torch.uint8), torch.randint(0, 256, (3, 80, 60), dtype=torch.uint8)]
    output, scales = _resize_and_pad_images(images, 64, 64)
    assert output.shape == (2, 3, 64, 64)
    assert output.is_floating_point()
    assert scales.dtype == torch.float32
    assert (scales > 0).all()
    assert scales[0].item() == pytest.approx(64 / 160)
    assert scales[1].item() == pytest.approx(64 / 80)


def test_face_alignment_singular_guards_and_non_mutating_restore() -> None:
    # Collinear / degenerate landmarks must not produce NaN/Inf.
    src = torch.zeros(2, 5, 2)
    dst = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [0.5, 0.5], [0.2, 1.0], [0.8, 1.0]]]).expand(2, -1, -1)
    affine = compute_similarity_transform(src, dst)
    assert torch.isfinite(affine).all()

    singular = torch.zeros(1, 2, 3)
    inv = invert_grid_theta(singular)
    assert torch.isfinite(inv).all()

    # Non-singular affine_to_grid_theta round-trips cleanly.
    valid_affine = torch.tensor([[[1.2, -0.1, 3.0], [0.1, 1.2, -2.0]]])
    theta = affine_to_grid_theta(valid_affine, (64, 64), 32)
    assert torch.isfinite(theta).all()

    # restore_faces_to_original must not mutate caller input by default.
    original = torch.randn(1, 3, 32, 32)
    original_copy = original.clone()
    faces = torch.ones(1, 3, 16, 16)
    id_theta = torch.tensor([[[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]]])
    restored = restore_faces_to_original(original, faces, id_theta, [1])
    torch.testing.assert_close(original, original_copy, atol=0, rtol=0)
    assert not torch.equal(restored, original)

    # Extreme scale must clamp in float before int32 cast rather than overflowing to INT32_MIN.
    extreme_theta = torch.tensor([[[1e10, 0.0, 0.0], [0.0, 1e10, 0.0]]])
    extreme_restored = restore_faces_to_original(torch.zeros(1, 3, 64, 64), torch.ones(1, 3, 16, 16), extreme_theta, [1])
    assert extreme_restored.max().item() > 0.99


def test_affine_inverse_preserves_pixel_translation_under_autocast() -> None:
    affine = torch.tensor([[[1., 0., -1234.5], [0., 1., -100.]]])
    expected = affine_to_grid_theta(affine, (1080, 1920), 256)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = affine_to_grid_theta(affine, (1080, 1920), 256)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_half_inverse_handles_small_and_singular_determinants() -> None:
    affine = torch.eye(2, 3, dtype=torch.float16).repeat(3, 1, 1)
    affine[0] *= 1e-4
    affine[1].zero_()
    affine[2, 1] = affine[2, 0]
    inverse = invert_grid_theta(affine)
    assert inverse.dtype == affine.dtype
    assert torch.isfinite(inverse).all()
    torch.testing.assert_close(inverse[0], invert_grid_theta(affine[:1].float())[0].half())
    assert torch.isfinite(affine_to_grid_theta(affine, (64, 64), 32)).all()
