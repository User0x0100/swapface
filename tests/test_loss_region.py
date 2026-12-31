"""Face-region supervision is a training property, not a generator property."""
import tomllib
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from losses import DiscriminatorAdversarialLoss, GeneratorAdversarialLoss, WeakFeatureMatchingLoss
from swapface.config import resolve_train_config
from swapface.train import FaceRegionBatchError, LossContext, Trainer, _compose_loss_region, _region_spatial_mean


def _raw_config():
    return tomllib.loads((Path(__file__).parents[1] / "experiments/train.toml").read_text())


@pytest.mark.parametrize("kind", ["inswapper", "dfm", "stylegan2", "hq"])
def test_region_config_is_opt_in_and_backend_independent(kind):
    raw = _raw_config()
    if kind == "hq":
        raw["hq"] = {"inswapper_checkpoint": "teacher.pth", "input_resolution": 128,
                     "img_resolution": raw["discriminator"]["img_resolution"]}
    elif kind != "inswapper":
        raw["generator"] = {"type": kind, "img_resolution": raw["discriminator"]["img_resolution"]}
        if kind == "stylegan2":
            raw["generator"]["mask_enabled"] = True
    baseline = resolve_train_config(raw)
    assert "region" not in baseline["loss"]
    raw["loss"]["region"] = {"mode": "full"}
    assert resolve_train_config(raw) == baseline
    raw["loss"]["region"]["mode"] = "face"
    enabled = resolve_train_config(raw)
    assert enabled["loss"]["region"] == {"mode": "face"}
    assert resolve_train_config(enabled) == enabled
    assert enabled["generator"] == baseline["generator"]
    assert enabled.get("hq") == baseline.get("hq")
    assert enabled["loss"].get("mask") == baseline["loss"].get("mask")
    for invalid in ({"mode": "other"}, {"mode": "face", "unsupported": True}):
        raw["loss"]["region"] = invalid
        with pytest.raises(ValueError):
            resolve_train_config(raw)


def test_composite_exact_context_and_gradients():
    fake = torch.tensor([[[[float("nan"), 0.5], [0.25, 0.5]]]], dtype=torch.bfloat16, requires_grad=True)
    target = torch.full((1, 1, 2, 2), -0.5, requires_grad=True)
    mask = torch.tensor([[[[0., 0.25], [0.5, 1.]]]], requires_grad=True)
    result = _compose_loss_region(fake, target, mask)
    torch.testing.assert_close(result, torch.tensor([[[[-.5, -.25], [-.125, .5]]]]))
    result.sum().backward()
    torch.testing.assert_close(fake.grad.float(), mask.detach())
    assert target.grad is None and mask.grad is None
    assert _compose_loss_region(fake, target, None) is fake


class _Parser(nn.Module):
    def __init__(self, labels):
        super().__init__()
        self.labels = iter(labels)
        self.register_buffer("face_part_indices", torch.tensor([1, 4]))
        self.last_input = None

    def predict_labels(self, image):
        assert not torch.is_grad_enabled()
        self.last_input = image.clone()
        return next(self.labels)


class _Dataset:
    def __init__(self, x):
        self.x = x
        self.calls = 0

    def next(self):
        self.calls += 1
        x = self.x
        return x, x, x, torch.eye(2, 3).expand(len(x), -1, -1), torch.ones(len(x), dtype=torch.bool), x


class _Occlusion:
    def __init__(self, visibility):
        self.visibility = visibility

    def apply(self, x, *, return_visibility=False):
        return (x + .1, self.visibility, self.visibility) if return_visibility else (x + .1, self.visibility)


def test_parsing_visibility_independent_from_id_and_mask_head():
    x = torch.zeros(2, 3, 8, 8)
    labels = torch.zeros(2, 8, 8, dtype=torch.long)
    labels[:, 1:7, 1:7] = 1
    labels[:, 3:5, 3:5] = 4  # ID-only exclusion must not affect other losses
    visibility = torch.ones(2, 1, 8, 8)
    visibility[:, :, 2:4, 2:4] = .25
    visibility[:, :, 5, 5] = 0
    trainer = Trainer.__new__(Trainer)
    trainer.loss_region_face = True
    trainer.dataset = _Dataset(x)
    trainer.face_parser = _Parser([labels])
    trainer.occlusion = _Occlusion(visibility)
    trainer.parsing_exclusion_indices = torch.tensor([4])
    trainer.enable_mask_loss = True
    result = trainer._next_training_batch()
    torch.testing.assert_close(trainer.face_parser.last_input, x)
    torch.testing.assert_close(result.dst, x + .1)
    assert not result.region_mask.requires_grad
    assert (result.region_mask[labels[:, None] == 0] == 0).all()
    assert result.region_mask[:, :, 5, 5].count_nonzero() == 0
    assert (result.region_mask[:, :, 3, 3] > 0).all()
    assert (result.gate[:, :, 3, 3] == 0).all()
    assert (result.gate[:, :, 2, 2] == 1).all()
    # The stylegan2 mask-head target retains its own previous semantics.
    expected = ((labels == 1) | (labels == 4)).unsqueeze(1).float() * visibility * (labels != 4).unsqueeze(1)
    torch.testing.assert_close(result.mask_teacher, expected)
    assert (result.region_mask[:, :, 2, 2] == .25).all()


class _UniqueDataset:
    def __init__(self, device="cpu", resolution=32):
        self.calls = 0
        self.device = device
        self.resolution = resolution

    def next(self):
        identifiers = torch.arange(2, device=self.device) + self.calls * 2
        self.calls += 1
        x = identifiers.float()[:, None, None, None].expand(-1, 3, self.resolution, self.resolution)
        theta = identifiers[:, None, None].float().expand(-1, 2, 3)
        same = identifiers % 2 == 0
        return x, x, x, theta, same, x


def _candidate_trainer(dataset, labels):
    trainer = Trainer.__new__(Trainer)
    trainer.loss_region_face = True
    trainer.device = torch.device(dataset.device)
    trainer.dataset = dataset
    trainer.face_parser = _Parser(labels).to(dataset.device)
    trainer.occlusion = None
    trainer.parsing_exclusion_indices = None
    trainer.enable_mask_loss = False
    return trainer


def _labels(resolution=32, device="cpu"):
    empty = torch.zeros(2, resolution, resolution, dtype=torch.long, device=device)
    valid = empty.clone()
    valid[:, resolution // 4:3 * resolution // 4, resolution // 4:3 * resolution // 4] = 1
    return empty, valid


def test_empty_and_tiny_regions_refill_without_duplicating_or_discarding_valid_rows():
    empty, valid = _labels()
    partial = valid.clone()
    partial[0].zero_()
    partial[0, 15, 15] = 1
    trainer = _candidate_trainer(_UniqueDataset(), [empty, partial, valid, valid])

    first = trainer._next_training_batch()
    assert trainer.dataset.calls == 3
    assert first.region_mask.shape == (2, 1, 32, 32)
    assert (first.region_mask.flatten(1).mean(1) >= .01).all()
    assert first.src[:, 0, 0, 0].tolist() == [3, 4]
    assert trainer._region_remainder.src[:, 0, 0, 0].tolist() == [5]
    assert (trainer._region_seen, trainer._region_rejected) == (6, 3)

    second = trainer._next_training_batch()
    assert trainer.dataset.calls == 4
    assert second.src[:, 0, 0, 0].tolist() == [5, 6]
    assert trainer._region_remainder.src[:, 0, 0, 0].tolist() == [7]
    assert (trainer._region_seen, trainer._region_rejected) == (8, 3)
    for result in (first, second):
        for field in ("dst", "canonical", "identity_faces"):
            torch.testing.assert_close(getattr(result, field), result.src)
        torch.testing.assert_close(result.theta_restore[:, 0, 0], result.src[:, 0, 0, 0])
        assert torch.equal(result.same_mask, result.src[:, 0, 0, 0].long() % 2 == 0)


@pytest.mark.parametrize("resolution", [128, 512])
def test_malformed_small_face_rejected_at_both_resolutions(resolution):
    empty, valid = _labels(resolution)
    tiny = empty.clone()
    tiny[:, 10:13, 10:13] = 1
    trainer = _candidate_trainer(_UniqueDataset(resolution=resolution), [tiny, valid])
    result = trainer._next_training_batch()
    assert trainer.dataset.calls == 2
    assert result.src[:, 0, 0, 0].tolist() == [2, 3]
    assert trainer._region_rejected == 2


def test_persistent_empty_regions_have_bounded_retry():
    empty, _ = _labels()
    trainer = _candidate_trainer(_UniqueDataset(), [empty] * 16)
    with pytest.raises(FaceRegionBatchError, match="Unable to fill a batch"):
        trainer._next_training_batch()
    assert trainer.dataset.calls == 16
    assert trainer._region_rejected == trainer._region_seen == 32


def test_sparse_candidates_reset_empty_retry_budget_when_progress_is_made():
    empty, valid = _labels()
    valid[0].zero_()
    trainer = _candidate_trainer(_UniqueDataset(), [empty] * 15 + [valid] + [empty] * 15 + [valid])
    result = trainer._next_training_batch()
    assert trainer.dataset.calls == 32
    assert result.src[:, 0, 0, 0].tolist() == [31, 63]
    assert (trainer._region_seen, trainer._region_rejected) == (64, 62)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA event required")
def test_cuda_prefetch_reads_validity_from_pinned_cpu_and_waits_only_if_late(monkeypatch):
    _, valid = _labels(device="cuda")
    trainer = _candidate_trainer(_UniqueDataset(device="cuda"), [valid] * 3)
    original_int = torch.Tensor.__int__
    original_bool = torch.Tensor.__bool__

    def check_int(t):
        assert not t.is_cuda, "CUDA scalar read"
        return original_int(t)

    def check_bool(t):
        assert not t.is_cuda, "CUDA scalar read"
        return original_bool(t)

    monkeypatch.setattr(torch.Tensor, "__int__", check_int)
    monkeypatch.setattr(torch.Tensor, "__bool__", check_bool)
    first = trainer._next_training_batch()
    assert trainer.dataset.calls == 1
    assert trainer._region_pending is None
    # Training calls this only after completing the current G/D update.
    trainer._prefetch_region_candidate()
    assert trainer.dataset.calls == 2
    pending = trainer._region_pending
    assert pending.valid.is_pinned() and pending.ready is not None
    assert trainer._region_prefetch_stream != torch.cuda.current_stream()
    # Simulate enough real G/D work having elapsed before the next iteration.
    pending.ready.synchronize()

    def unexpected_wait(*args, **kwargs):
        raise AssertionError("ready validation must not synchronize")
    monkeypatch.setattr(torch.cuda.Event, "synchronize", unexpected_wait)
    second = trainer._next_training_batch()
    assert trainer.dataset.calls == 2
    assert trainer._region_pending is None
    assert first.src[:, 0, 0, 0].cpu().tolist() == [0, 1]
    assert second.src[:, 0, 0, 0].cpu().tolist() == [2, 3]
    assert (trainer._region_seen, trainer._region_rejected) == (4, 0)
    trainer._close_region_prefetch()
    assert trainer._region_pending is None and trainer._region_prefetch_stream is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA DLPack required")
def test_external_candidate_storage_owned_before_cross_stream_handoff():
    import weakref

    class ExternalDataset(_UniqueDataset):
        def next(self):
            batch = tuple(torch.from_dlpack(x.contiguous()) for x in super().next())
            self.original_dst = weakref.ref(batch[1])
            return batch

    _, valid = _labels(device="cuda")
    trainer = _candidate_trainer(ExternalDataset(device="cuda"), [valid] * 2)
    trainer.occlusion = _Occlusion(torch.ones(2, 1, 32, 32, device="cuda"))
    first = trainer._next_training_batch()
    trainer._prefetch_region_candidate()
    pending = trainer._region_pending
    original_dst = trainer.dataset.original_dst()
    assert original_dst is not None
    assert any(x is original_dst for x in pending.external_inputs)
    assert pending.batch.dst is not original_dst
    assert all(not x.untyped_storage().resizable() for x in pending.external_inputs)
    assert all(x.untyped_storage().resizable() for x in pending.batch if x is not None)
    second = trainer._next_training_batch()
    # The first result remains independent from the externally owned source
    # and from the next producer allocation.
    assert first.src[:, 0, 0, 0].cpu().tolist() == [0, 1]
    assert second.src[:, 0, 0, 0].cpu().tolist() == [2, 3]
    torch.testing.assert_close(second.dst, second.src + .1)
    trainer._close_region_prefetch()


def test_strict_occlusion_masks_opaque_boundary_but_preserves_legacy_gate():
    from swapface.occlusion import OcclusionAugmentor

    x = torch.zeros(2, 3, 32, 32)
    augmentor = OcclusionAugmentor(1.0, "", torch.device("cpu"),
        mask_model=lambda images: torch.ones_like(images[:, :1]),
        size_range_pct=(50, 50), center_x_range_pct=(0, 0),
        center_y_range_pct=(0, 0), rotation_range_deg=(0, 0))
    augmentor.assets = torch.ones(1, 4, 16, 16)
    torch.manual_seed(91)
    old_out, old_gate = augmentor.apply(x)
    torch.manual_seed(91)
    out, gate, visibility = augmentor.apply(x, return_visibility=True)
    assert torch.equal(out, old_out) and torch.equal(gate, old_gate)
    opaque = out[:, :1] == 1
    assert opaque.any() and (gate[opaque] > 0).any()
    assert visibility[opaque].count_nonzero() == 0

    trainer = Trainer.__new__(Trainer)
    trainer.loss_region_face = True
    trainer.dataset = _Dataset(x)
    trainer.face_parser = _Parser([torch.ones(2, 32, 32, dtype=torch.long)])
    trainer.occlusion = augmentor
    trainer.parsing_exclusion_indices = None
    trainer.enable_mask_loss = True
    result = trainer._next_training_batch()
    assert result.region_mask[opaque].count_nonzero() == 0
    torch.testing.assert_close(result.mask_teacher, gate)
    fake = torch.zeros_like(out, requires_grad=True)
    _compose_loss_region(fake, result.dst, result.region_mask).sum().backward()
    assert fake.grad[opaque.expand_as(fake)].count_nonzero() == 0
    assert fake.grad[~opaque.expand_as(fake)].count_nonzero() > 0


class _Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.25))

    def forward(self, image, *args):
        score = image.flatten(1).sum(dim=1) * self.weight
        if len(args) == 2 and args[1]:
            return score, [F.avg_pool2d(image, 2) * self.weight]
        return score


class _SMIRK:
    @staticmethod
    def forward_components(image, canonical, **kwargs):
        return {"pose": (image - canonical).square().mean()}


def _loss_trainer():
    trainer = Trainer.__new__(Trainer)
    trainer.net_d = _Discriminator()
    trainer.train_d = trainer.net_d
    trainer.gan_loss = GeneratorAdversarialLoss(reduction="mean")
    trainer.wfm_loss = WeakFeatureMatchingLoss({0: 1.0})
    trainer.enable_wfm_loss = True
    trainer.enable_mask_loss = False
    trainer.enable_gaze_loss = trainer.enable_smirk_loss = True
    trainer.enable_vgg_loss = trainer.enable_l1_loss = True
    trainer.geometry_augmentation_enabled = False
    trainer.reconstruction_scope = "all"
    trainer.prepare_identity_encoder_faces = lambda image, theta=None: F.interpolate(image, size=(6, 6), mode="bilinear", align_corners=False)
    trainer.identity_embeddings_forward = lambda image: image.flatten(1)
    trainer.id_loss = lambda image, ref: (image - ref).square().mean()
    trainer.id_loss.min_similarity = None
    trainer.gaze_loss_forward = lambda image, canonical: (image - canonical).square().mean()
    trainer.smirk_loss = _SMIRK()
    trainer.smirk_loss_forward = trainer.smirk_loss.forward_components
    trainer.vgg_loss_forward = lambda image, ref: (F.avg_pool2d(image, 2) - F.avg_pool2d(ref, 2)).square().flatten(1).mean(1)
    trainer.l1_loss = lambda image, ref: (image - ref).abs()
    return trainer


@pytest.mark.parametrize("hq", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_every_rgb_loss_and_preview_has_exact_mask_gradient(hq, dtype, monkeypatch):
    torch.manual_seed(10)
    trainer = _loss_trainer()
    metrics = {}
    trainer.log = lambda name, value: metrics.update({name: value})
    target = torch.rand(2, 3, 8, 8) * 2 - 1
    fake = (torch.rand_like(target) * 3 - 1.5).to(dtype).requires_grad_()
    canonical = target
    mask = torch.zeros(2, 1, 8, 8)
    mask[:, :, 1:6, 1:6] = .25
    mask[:, :, 2:5, 2:5] = 1
    gate = torch.ones_like(mask)
    gate[:, :, 3, 3] = 0
    theta = torch.eye(2, 3).expand(2, -1, -1)
    same = torch.ones(2, dtype=torch.bool)
    source_id = torch.randn(2, 108)
    teacher = torch.rand(2, 3, 4, 4) * 2 - 1 if hq else None
    d_inputs = []
    trainer.net_d.register_forward_pre_hook(lambda _, args: d_inputs.append(args[0].detach()))
    total = trainer._generator_loss(fake, target, canonical, theta, same, source_id,
                                    None, gate, None, None, hq_input=teacher, region_mask=mask)
    d_fake, d_real = fake.detach().float() * mask, target * mask
    torch.testing.assert_close(d_inputs[0], d_fake)
    torch.testing.assert_close(d_inputs[1], d_real)
    outside = (mask == 0).expand_as(fake)
    names = {"gan_loss": "GAN GRAD", "wfm_loss": "WFM GRAD", "id_loss": "ID GRAD",
             "gaze_loss": "GAZE GRAD", "smirk_pose_loss": "SMIRK GRAD", "l1_loss": "L1 GRAD",
             "vgg_loss": "VGG GRAD"}
    if hq:
        names["hq_range_loss"] = "HQ_RANGE GRAD"
    assert set(metrics) == set(names)
    independent = {}
    for name in names:
        grad, = torch.autograd.grad(metrics[name], fake, retain_graph=True)
        assert torch.isfinite(grad).all()
        assert grad[outside].count_nonzero() == 0
        assert grad[~outside].count_nonzero() > 0, name
        independent[names[name]] = grad.float()
    assert independent["ID GRAD"][:, :, 3, 3].count_nonzero() == 0
    assert independent["GAN GRAD"][:, :, 3, 3].count_nonzero() > 0
    total_grad, = torch.autograd.grad(total, fake)
    assert total_grad[outside].count_nonzero() == 0
    # Preview differentiates each loss in FP32, regardless of training dtype.
    trainer.log = lambda *_: None
    captured = {}
    monkeypatch.setattr("swapface.train._format_sample_gradient_rows",
                        lambda rows, grads, **_: captured.update({key: g for (key, _), g in zip(rows, grads, strict=True)}))
    # Capture exact FP32 training gradients against the preview, and verify
    # BF16 training separately above rather than comparing quantized gradients.
    full_fake = fake.detach().float().requires_grad_()
    trainer.log = lambda name, value: metrics.update({name: value})
    trainer._generator_loss(full_fake, target, canonical, theta, same, source_id,
                            None, gate, None, None, hq_input=teacher, region_mask=mask)
    d_inputs.clear()
    trainer._sample_grad_maps(fake, target, canonical, theta, same, source_id, None,
                              gate, None, None, hq_input=teacher, region_mask=mask)
    for actual, expected in zip(d_inputs, (d_fake, d_real, d_fake), strict=True):
        torch.testing.assert_close(actual, expected)
    assert set(captured) == set(names.values())
    for name, label in names.items():
        grad, = torch.autograd.grad(metrics[name], full_fake, retain_graph=True)
        torch.testing.assert_close(captured[label], grad)
        assert captured[label][outside].count_nonzero() == 0


@pytest.mark.parametrize(
    "hq,geometry,reconstruction,expected_composites",
    [(False, False, False, 1), (True, False, True, 2),
     (False, False, True, 2), (False, True, True, 2), (True, True, True, 3)],
)
def test_generator_only_composes_context_when_consumed(
    hq, geometry, reconstruction, expected_composites, monkeypatch
):
    trainer = _loss_trainer()
    trainer.enable_gaze_loss = trainer.enable_smirk_loss = geometry
    trainer.enable_vgg_loss = trainer.enable_l1_loss = reconstruction
    trainer.log = lambda *_: None
    target = torch.rand(2, 3, 8, 8) * 2 - 1
    fake = torch.rand_like(target).requires_grad_()
    mask = torch.rand(2, 1, 8, 8)
    same = torch.ones(2, dtype=torch.bool)
    source_id = torch.randn(2, 108)
    teacher = torch.rand(2, 3, 4, 4) if hq else None
    calls = 0

    def compose(image, reference, mask):
        nonlocal calls
        calls += 1
        return _compose_loss_region(image, reference, mask)

    monkeypatch.setattr("swapface.train._compose_loss_region", compose)
    loss = trainer._generator_loss(
        fake, target, target, None, same, source_id, None, None, None, None,
        hq_input=teacher, region_mask=mask,
    )
    assert torch.isfinite(loss)
    # ID always consumes one composition. Geometry and non-HQ reconstruction
    # share another if enabled, while HQ reconstruction needs its clamped input.
    assert calls == expected_composites


def test_hq_partial_cells_reference_and_l1_area_normalization():
    trainer = Trainer.__new__(Trainer)
    trainer.reconstruction_scope = "all"
    trainer.l1_loss = lambda pred, ref: (pred - ref).abs()
    teacher = torch.full((1, 3, 2, 2), .25)
    background = torch.rand(1, 3, 4, 4) * 2 - 1
    mask = torch.zeros(1, 1, 4, 4)
    mask[:, :, 0, 0] = 1
    mask[:, :, 1, 0] = .5
    mask[:, :, 3, 3] = 1
    fake = F.interpolate(teacher, scale_factor=2, mode="nearest").requires_grad_()
    ctx = LossContext(background, background, None, torch.ones(1), torch.ones(1), None, None, None, None,
                      hq_input=teacher, region_mask=mask)
    comparison, reference, low_mask = trainer._reconstruction_inputs(fake, ctx)
    torch.testing.assert_close(comparison, reference, atol=1e-6, rtol=0)
    assert low_mask.sum() > 0 and low_mask.sum() < 1
    torch.testing.assert_close(trainer._compute_l1_loss(fake + .2, ctx), torch.tensor(.2))
    grad, = torch.autograd.grad(trainer._compute_l1_loss(fake + .2, ctx), fake)
    assert grad[(mask == 0).expand_as(grad)].count_nonzero() == 0
    # An area-normalized soft mask does not apply the fractional alpha twice.
    torch.testing.assert_close(_region_spatial_mean(mask.expand_as(fake), mask), torch.ones(1))


def test_discriminator_neutral_background_and_r1_effective_support():
    trainer = Trainer.__new__(Trainer)
    trainer.net_d = trainer.train_d = _Discriminator()
    trainer.r1_matmul_discriminator = None
    trainer.amp_dtype = None
    trainer.amp_enabled = False
    trainer.r1_gamma = 2
    trainer.r1_reg_step = 16
    trainer._is_r1_step = lambda: True
    trainer.d_loss = DiscriminatorAdversarialLoss(reduction="mean")
    metrics = {}
    trainer.log = lambda key, value, **kw: metrics.update({key: value})
    images = []
    trainer.net_d.register_forward_pre_hook(lambda model, args: images.append(args[0].detach().clone()))
    fake = torch.rand(2, 3, 4, 4, requires_grad=True)
    real = torch.rand_like(fake)
    mask = torch.zeros(2, 1, 4, 4)
    mask[:, :, :2, :2] = .5
    expected_fake, expected_real = fake.detach() * mask, real * mask
    with torch.no_grad():
        fake[..., -1, -1] = float("nan")
    loss = trainer._discriminator_loss(fake, real, mask)
    expected = (mask.square().flatten(1).sum(dim=1) * 3 * trainer.net_d.weight.square()).mean()
    torch.testing.assert_close(metrics["r1_loss_raw"], expected)
    torch.testing.assert_close(images[0], expected_fake)
    torch.testing.assert_close(images[1], expected_real)
    loss.backward()
    assert fake.grad is None and trainer.net_d.weight.grad is not None
    trainer._is_r1_step = lambda: False
    trainer._discriminator_loss(fake, real, mask)
    torch.testing.assert_close(images[-1], torch.cat((expected_fake, expected_real)))


@pytest.mark.parametrize("kind", ["inswapper", "dfm", "stylegan2"])
def test_masked_rgb_updates_actual_generator_backend(kind):
    from models.networks import Generator

    torch.manual_seed(42)
    cfg = dict(type=kind, img_resolution=16, base_ch=4, max_ch=8)
    if kind == "inswapper":
        cfg.update(latent_resolution=4, num_latent=1)
    elif kind == "dfm":
        cfg.update(bottleneck_resolution=4, bottleneck_channels=4, bottleneck_dim=16)
    else:
        cfg.update(start_resolution=4, channels=[8, 16], w_dim=16, mapping_layers=1)
    model = Generator(**cfg)
    trainer = _loss_trainer()
    trainer.log = lambda *_: None
    target = torch.rand(2, 3, 16, 16) * 2 - 1
    fake = model(target, F.normalize(torch.randn(2, 512), dim=1))
    fake.retain_grad()
    mask = torch.zeros(2, 1, 16, 16)
    mask[:, :, 4:12, 4:12] = 1
    theta = torch.eye(2, 3).expand(2, -1, -1)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    before = [p.detach().clone() for p in model.parameters()]
    loss = trainer._generator_loss(
        fake, target, target, theta, torch.ones(2, dtype=torch.bool),
        torch.rand(2, 108), None, None, None, None, region_mask=mask,
    )
    loss.backward()
    outside = (mask == 0).expand_as(fake)
    assert fake.grad[outside].count_nonzero() == 0
    assert fake.grad[~outside].count_nonzero() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert any(not torch.equal(p, old) for p, old in zip(model.parameters(), before, strict=True))
