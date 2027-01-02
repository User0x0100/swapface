"""DFM global attribute bottleneck, training and EMA export regression."""
import tomllib
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from torch.nn import functional as F

from models.generator import DFM, Generator
from models.generator.dfm import DFMResidual
from swapface.config import resolve_train_config, resolve_generator_config
from swapface.contracts import CHECKPOINT_VERSION
from swapface.export import export_swapface
from swapface.inference import load_generator
from swapface.train import Trainer, _canonical_generator_config


def tiny_config():
    return dict(type="dfm", img_resolution=16, bottleneck_resolution=4,
                bottleneck_channels=4, bottleneck_dim=16, base_ch=4, max_ch=8)


def test_dfm_configuration():
    raw = tomllib.loads((Path(__file__).parents[1] / "experiments/train.toml").read_text())
    raw["generator"] = dict(type="dfm", img_resolution=128)
    raw["discriminator"]["img_resolution"] = 128
    resolved = resolve_train_config(raw)
    assert resolve_train_config(resolved) == resolved
    assert resolved["generator"] == {
        "type": "dfm", "img_resolution": 128, "id_dim": 512,
        "bottleneck_resolution": 8, "bottleneck_channels": 64,
        "bottleneck_dim": 1024, "base_ch": 64, "max_ch": 256,
    }
    assert _canonical_generator_config(resolved["generator"]) == resolved["generator"]
    assert Generator(**resolved["generator"]).network_cfg == resolved["generator"]
    raw["generator"]["architecture"] = "classic"
    assert resolve_train_config(raw) == resolved
    raw["generator"]["architecture"] = "residual"
    residual = resolve_train_config(raw)["generator"]
    assert residual == resolved["generator"] | {"architecture": "residual"}
    model = Generator(**residual)
    assert model.network_cfg == residual
    assert not any(isinstance(m, torch.nn.SiLU) for m in model.modules())
    assert all(m.negative_slope == 0.2 for m in model.modules() if isinstance(m, torch.nn.LeakyReLU))
    for bad in (dict(architecture="unknown"), dict(skip_layers=[]), dict(num_latent=6), dict(img_resolution=12),
                dict(bottleneck_resolution=16), dict(bottleneck_resolution=3),
                dict(bottleneck_channels=9), dict(bottleneck_dim=0), dict(id_dim=256)):
        with pytest.raises(ValueError):
            resolve_generator_config({"generator": tiny_config() | bad})


def test_residual_dfm_image_and_condition_geometry():
    model = DFM(img_resolution=128, architecture="residual").eval()
    shapes = []
    hooks = [stage.register_forward_hook(lambda _m, _a, y: shapes.append(tuple(y.shape[1:])))
             for stage in [model.from_rgb, *model.encoder, *model.decoder]]
    with torch.inference_mode():
        target = torch.randn(1, 3, 128, 128)
        source = F.normalize(torch.randn(1, 512), dim=1)
        output = model(target, source)
    for hook in hooks:
        hook.remove()
    assert shapes == [(64, 64, 64), (128, 32, 32), (256, 16, 16), (256, 8, 8),
                      (256, 16, 16), (128, 32, 32), (64, 64, 64), (32, 128, 128)]
    assert model.condition_width == 4096 + 512 + 256 + 1024
    assert output.shape == target.shape and torch.isfinite(output).all()


@pytest.mark.parametrize(("seed_res", "img_res", "expected"), [
    (4, 64, [8, 16]), (16, 128, [32, 64]), (8, 32, [16]), (8, 16, []),
])
def test_residual_dfm_uses_mirrored_intermediate_scales(seed_res, img_res, expected):
    model = DFM(img_resolution=img_res, bottleneck_resolution=seed_res, bottleneck_channels=4,
                bottleneck_dim=16, base_ch=4, max_ch=8, architecture="residual")
    encoder = [model.from_rgb, *model.encoder]
    assert [img_res >> i for i, block in enumerate(encoder, 1)
            if isinstance(block[-1], DFMResidual)] == expected[::-1]
    assert [seed_res << i for i, stage in enumerate(model.decoder, 1)
            if stage.residual is not None] == expected
    assert [seed_res << i for i, width in enumerate(model.film_channels, 1) if width] == expected


@pytest.mark.parametrize("img_res", [8, 16])
def test_residual_bottleneck_gamma_initialization_and_gradients(img_res):
    model = Generator(**(tiny_config() | {"img_resolution": img_res, "bottleneck_dim": 13}), architecture="residual")
    core = model.core
    start = core.attribute_gamma_offset
    projection = core.identity_projection.to_seed
    assert start == core.bottleneck.width + 2 * sum(core.film_channels)
    assert core.condition_width == start + 13
    assert not projection.weight[start:].count_nonzero()
    assert not projection.bias[start:].count_nonzero()

    x = torch.randn(2, 3, img_res, img_res)
    ids = F.normalize(torch.randn(2, 512), dim=1)
    assert not core.identity_projection(ids)[:, start:].count_nonzero()
    output = model(x, ids)
    output.square().mean().backward()
    for param in (projection.weight, projection.bias):
        grad = param.grad[start:]
        assert grad.isfinite().all() and grad.count_nonzero() > 0
    with torch.no_grad():
        projection.bias[start:].fill_(0.5)
        assert not torch.allclose(model(x, ids), output)


def test_decoder_film_conditions_only_the_residual_branch_before_activation():
    model = DFM(img_resolution=16, bottleneck_resolution=4, bottleneck_channels=4,
                bottleneck_dim=16, base_ch=4, max_ch=8, architecture="residual")
    stage = model.decoder[0]
    x = torch.randn(2, stage.expand.in_channels, 4, 4)
    gamma, beta = torch.randn(2, 2, model.film_channels[0]).unbind()
    skip = F.leaky_relu(F.pixel_shuffle(stage.expand(x), 2), 0.2)
    h = stage.residual.conv1(skip) * gamma[:, :, None, None] + beta[:, :, None, None]
    expected = skip + stage.residual.conv2(F.leaky_relu(h, 0.2))
    torch.testing.assert_close(stage(x, torch.cat([gamma, beta], dim=1)), expected)


@pytest.mark.parametrize("architecture", ["classic", "residual"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dfm_initial_attribute_signal(architecture, seed):
    # Real 128px configuration, not just a shallow toy network. Use both
    # independent pixels and spatially correlated inputs in the valid RGB range.
    torch.manual_seed(seed)
    model = DFM(img_resolution=128, architecture=architecture)
    for size in (128, 16):
        target = torch.rand(2, 3, size, size) * 2 - 1
        if size != 128:
            target = F.interpolate(target, size=128, mode="bilinear", align_corners=False)
        ids = F.normalize(torch.randn(2, 512), dim=1)
        model.zero_grad()
        generated = model(target, ids)
        with torch.no_grad():
            attribute_delta = (generated - model(target.flip(0), ids)).abs().mean()
            identity_delta = (generated - model(target, ids.flip(0))).abs().mean()
            assert 1e-3 < attribute_delta < 1
            assert 1e-3 < identity_delta < 1
            assert 0.1 < attribute_delta / identity_delta < 10
            assert generated.square().mean().sqrt() < 1
        (generated - target).abs().mean().backward()
        grad = model.from_rgb[0].weight.grad
        assert torch.isfinite(grad).all() and grad.square().mean().sqrt() > 1e-7


@pytest.mark.parametrize("architecture", ["classic", "residual"])
@pytest.mark.parametrize("resolution", [128, 256, 512])
@pytest.mark.parametrize("seed", [0, 3, 8])
def test_dfm_initial_signal_across_depth_and_exposure(architecture, resolution, seed):
    if resolution > 128 and not torch.cuda.is_available():
        pytest.skip("Full-width high-resolution activation/gradient stress requires GPU")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    model = DFM(img_resolution=resolution, architecture=architecture).to(device)
    ids = F.normalize(torch.randn(2, 512, device=device), dim=1)
    texture = F.interpolate(torch.rand(2, 3, 8, 8, device=device) * 2 - 1,
                            size=resolution, mode="bilinear", align_corners=False)

    # At low contrast both input branches must remain effective, rather than
    # giving the decoder an essentially identity-only seed.
    with torch.no_grad():
        for target in (texture, texture * 0.3):
            output = model(target, ids)
            attribute_delta = (output - model(target.flip(0), ids)).abs().mean()
            identity_delta = (output - model(target, ids.flip(0))).abs().mean()
            assert attribute_delta > 1e-3 and identity_delta > 1e-3
            assert 0.08 < attribute_delta / identity_delta < 10

        # Valid RGB but near extreme exposure, including opposite brightness
        # within a single batch. Measure each sample independently.
        brightness = target.new_tensor([0.8, -0.8])[:, None, None, None]
        for offset in (0.8, -0.8, brightness):
            output = model(texture * 0.1 + offset, ids)
            assert torch.isfinite(output).all()
            assert output.square().mean((1, 2, 3)).sqrt().max() < 1
            assert (output.abs() > 1).float().mean() < 0.05

    for target in (texture * 0.3, texture * 0.1 + brightness):
        model.zero_grad(set_to_none=True)
        (model(target, ids) - target).abs().mean().backward()
        for param in (model.from_rgb[0].weight, model.identity_projection.to_seed.weight):
            assert param.grad is not None and torch.isfinite(param.grad).all()
            assert param.grad.square().mean().sqrt() > 1e-7


@pytest.mark.parametrize("architecture", ["classic", "residual"])
def test_dfm_training_and_fullgraph(architecture):
    torch.manual_seed(1)
    model = Generator(**tiny_config(), architecture=architecture)
    assert isinstance(model.core, DFM)
    target = torch.randn(2, 3, 16, 16, requires_grad=True)
    ids = F.normalize(torch.randn(2, 512), dim=1).requires_grad_()
    captured = []
    hook = model.core.bottleneck.to_attributes.register_forward_hook(
        lambda module, args, result: captured.append(result.detach().shape))
    trainer = Trainer.__new__(Trainer)
    trainer.hq_training = False
    trainer.mask_enabled = False
    trainer.train_g = model.core
    generated, resized, mask = trainer._generate_training(target, ids)
    hook.remove()
    assert captured == [torch.Size([2, 16])]
    assert generated.shape == target.shape and mask is None
    torch.testing.assert_close(target, resized)
    assert not torch.allclose(generated, model(target, ids.flip(0)))
    with pytest.raises(ValueError, match="Mask requires"):
        model(target, ids, return_mask=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    generated.square().mean().backward()
    for param in (*model.parameters(), target, ids):
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert torch.count_nonzero(param.grad) > 0
    old_weight = model.core.bottleneck.to_attributes[0].weight.detach().clone()
    optimizer.step()
    assert not torch.equal(old_weight, model.core.bottleneck.to_attributes[0].weight)
    model.eval()
    with torch.no_grad():
        expected = model(target.detach(), ids.detach())
        compiled = torch.compile(model.core, backend="eager", fullgraph=True, dynamic=False)
        torch.testing.assert_close(compiled(target.detach(), ids.detach()), expected)
        exported = torch.export.export(model, (target.detach(), ids.detach()), strict=True)
        torch.testing.assert_close(exported.module()(target.detach(), ids.detach()), expected)


@pytest.mark.parametrize("architecture", ["classic", "residual"])
def test_dfm_checkpoint_and_full_onnx(tmp_path, architecture):
    model = Generator(**tiny_config(), architecture=architecture).eval()
    if architecture == "residual":
        with torch.no_grad():
            model.core.identity_projection.to_seed.weight[model.core.attribute_gamma_offset:].normal_(std=0.1)
    path = tmp_path / "dfm.pth"
    torch.save({"version": CHECKPOINT_VERSION, "step": 5, "face_alignment": "ffhq",
                "net_g": {"network_cfg": model.network_cfg, "state_dict": model.state_dict()},
                "identity_encoders": {"generator": "BLENDFACE"}}, path)
    loaded, provider, step = load_generator(path)
    assert loaded.network_cfg == model.network_cfg and step == 5
    assert provider.name == "BLENDFACE"
    x, ids = torch.randn(1, 3, 16, 16), F.normalize(torch.randn(1, 512), dim=1)
    with torch.no_grad():
        expected = model(x, ids)
        torch.testing.assert_close(loaded(x, ids), expected, atol=0, rtol=0)
    onnx, _ = export_swapface(str(path), device="cpu", output_dir=str(tmp_path))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    actual = session.run(None, {"faces": x.permute(0, 2, 3, 1).numpy(), "identity": ids.numpy()})[0]
    # The existing NHWC export contract clamps input RGB, unlike the raw core.
    with torch.no_grad():
        expected_nhwc = model(x.clamp(-1, 1), ids).permute(0, 2, 3, 1)
    np.testing.assert_allclose(actual, expected_nhwc.numpy(), atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required by Trainer")
@pytest.mark.parametrize(("region_mode", "architecture"), [("full", "classic"), ("face", "classic"), ("face", "residual")])
def test_dfm_shared_trainer_checkpoint_resume(tmp_path, monkeypatch, region_mode, architecture):
    from swapface.experiment import config_sha256

    class Encoder(torch.nn.Module):
        def __init__(self, provider):
            super().__init__()

        def forward(self, faces):
            return F.normalize(faces.mean(dim=(2, 3)).repeat(1, 171)[:, :512], dim=1)

    class Loader:
        def __init__(self, *, device, batch_size, img_resolution, **kwargs):
            self.device, self.batch_size, self.resolution = device, batch_size, img_resolution

        def next(self):
            image = torch.rand(self.batch_size, 3, self.resolution, self.resolution, device=self.device) * 2 - 1
            theta = torch.eye(2, 3, device=self.device).expand(self.batch_size, -1, -1)
            same = torch.ones(self.batch_size, dtype=torch.bool, device=self.device)
            identity = F.interpolate(image, size=112, mode="bilinear", align_corners=False)
            return image, image, image, theta, same, identity

    monkeypatch.setattr("swapface.train.IDEncoder", Encoder)
    monkeypatch.setattr("losses.identity.IDEncoder", Encoder)
    monkeypatch.setattr("swapface.train.TrainingDataLoader", Loader)

    class Parser(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.register_buffer("face_part_indices", torch.tensor([1]))

        def predict_labels(self, x):
            labels = torch.zeros((len(x), *x.shape[-2:]), dtype=torch.long, device=x.device)
            labels[:, 4:-4, 4:-4] = 1
            return labels

    monkeypatch.setattr("swapface.train.FaceMasker", Parser)
    raw = tomllib.loads((Path(__file__).parents[1] / "experiments/train.toml").read_text())
    raw["generator"] = tiny_config() | {"img_resolution": 32, "architecture": architecture}
    raw["loss"]["region"] = {"mode": region_mode}
    raw["discriminator"] = {"type": "UNET", "img_resolution": 32, "base_ch": 4}
    raw["train"].update(batch_size=2, precision="fp32", compile_module=False,
                        log_interval=1, checkpoint_save_every=1, sample_save_every=1)
    for name in ("vgg", "gaze", "smirk", "wfm"):
        raw["loss"][name]["enable"] = False
    raw["data"].pop("occlusion", None)
    raw["data"]["augmentation"].update(rotation_range=[0., 0.], scale_factor_range=[1., 1.],
                                         tx_range=[0., 0.], ty_range=[0., 0.])
    config = resolve_train_config(raw)
    run = tmp_path / "run"
    run.mkdir()
    args = dict(run_dir=run, run_id="dfm-test", resolved_config_sha256=config_sha256(config))
    trainer = Trainer(config, **args)
    try:
        assert trainer.loss_region_face == (region_mode == "face")
        before = trainer.net_g.core.bottleneck.to_attributes[0].weight.detach().clone()
        save_sample = trainer._save_sample

        def stop(*args, **kwargs):
            save_sample(*args, **kwargs)
            trainer.request_stop()

        monkeypatch.setattr(trainer, "_save_sample", stop)
        with pytest.raises(KeyboardInterrupt):
            trainer.train()
        assert trainer.close_logs()
        assert trainer.completed_step == 1
        assert not torch.equal(before, trainer.net_g.core.bottleneck.to_attributes[0].weight)
        assert (run / "samples/step_000000001.png").is_file()
        ckpt_path = run / "checkpoints/step_000000001.pth"
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert checkpoint["net_g"]["network_cfg"] == config["generator"]
    finally:
        trainer.close_logs()

    resumed = Trainer(config, checkpoint_path=ckpt_path, **args)
    try:
        assert resumed.completed_step == 1
        for key, value in resumed.net_g.state_dict().items():
            torch.testing.assert_close(value.cpu(), checkpoint["training_state"]["net_g"][key])
    finally:
        resumed.close_logs()
