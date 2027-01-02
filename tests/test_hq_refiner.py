"""独立 HQRefiner 的配置、训练、检查点及导出回归。"""
import copy
import tomllib
from pathlib import Path

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from models.generator import Generator
from models.hq_refiner import HQRefiner
from swapface.config import resolve_train_config
from swapface.contracts import CHECKPOINT_VERSION
from swapface.experiment import config_sha256
from swapface.inference import load_generator, load_hq_refiner
from swapface.train import Trainer


def config(checkpoint):
    raw = tomllib.loads((Path(__file__).parents[1] / "experiments/train.toml").read_text())
    raw["train"].update(batch_size=2, precision="fp32",
                        compile_module=False, log_interval=1, checkpoint_save_every=1, sample_save_every=1)
    raw["hq"] = {"inswapper_checkpoint": str(checkpoint), "input_resolution": 16, "img_resolution": 32,
                 "bottleneck_resolution": 4, "base_ch": 4, "max_ch": 16}
    raw["discriminator"] = {"type": "UNET", "img_resolution": 32, "base_ch": 4}
    raw["data"]["sampling"]["same_prob"] = 1.0
    for key in ("vgg", "gaze", "smirk"):
        raw["loss"][key]["enable"] = False
    raw["data"]["augmentation"].update(rotation_range=[0., 0.], scale_factor_range=[1., 1.],
                                         tx_range=[0., 0.], ty_range=[0., 0.])
    return raw


def make_base(path, generator_type="inswapper", architecture="classic"):
    if generator_type == "dfm":
        model = Generator(type="dfm", architecture=architecture, img_resolution=16, bottleneck_resolution=4,
                          bottleneck_channels=4, bottleneck_dim=16, base_ch=4, max_ch=8)
    else:
        model = Generator(img_resolution=16, latent_resolution=4, base_ch=4, max_ch=8, num_latent=1)
    torch.save({"version": CHECKPOINT_VERSION, "step": 1, "face_alignment": "ffhq",
                "net_g": {"network_cfg": model.network_cfg, "state_dict": model.state_dict()},
                "identity_encoders": {"generator": "BLENDFACE"}}, path)
    return model


def test_config_and_independent_forward(tmp_path):
    raw = config(tmp_path / "base.pth")
    resolved = resolve_train_config(raw)
    assert resolve_train_config(resolved) == resolved
    model = HQRefiner(**{k: v for k, v in resolved["hq"].items() if k != "inswapper_checkpoint"})
    assert "id_dim" not in model.network_cfg
    assert "inswapper_checkpoint" not in model.network_cfg
    assert model.encoder[0][0].in_channels == 6
    assert not any(isinstance(m, nn.SiLU) for m in model.modules())
    assert all(m.negative_slope == 0.2 for m in model.modules() if isinstance(m, nn.LeakyReLU))
    assert resolved["generator"]["type"] == "inswapper"
    x = torch.randn(2, 3, 16, 16)
    target = torch.randn(2, 3, 24, 28)
    out = model(x, target)
    assert out.shape == (2, 3, 32, 32)
    # Fullgraph capture uses the same dual-RGB contract as the compiled training core.
    compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
    torch.testing.assert_close(compiled(x, target), out)
    out.mean().backward()
    assert all(p.grad is not None for p in model.parameters())
    with pytest.raises(ValueError):
        model(x, torch.randn(2, 512))
    with pytest.raises(ValueError):
        model(torch.randn(2, 3, 32, 32), target)
    for section, key, value in (("hq", "input_resolution", 32),
                                 ("hq", "id_dim", 512),
                                 ("hq", "inswapper_checkpoint", "")):
        invalid = copy.deepcopy(raw)
        invalid[section][key] = value
        with pytest.raises(ValueError):
            resolve_train_config(invalid)
    invalid = copy.deepcopy(raw)
    invalid["data"]["sampling"]["same_prob"] = .2
    assert resolve_train_config(invalid)["data"]["sampling"]["same_prob"] == .2
    invalid["loss"]["reconstruction"]["scope"] = "all"
    assert resolve_train_config(invalid)["loss"]["reconstruction"]["scope"] == "all"


def test_standalone_ema_and_onnx(tmp_path):
    import onnx
    from swapface.export import export_hq_refiner
    cfg = resolve_train_config(config(tmp_path / "does-not-exist.pth"))["hq"]
    model = HQRefiner(**{k: v for k, v in cfg.items() if k != "inswapper_checkpoint"}).eval()
    ckpt = tmp_path / "hq.pth"
    torch.save({"version": CHECKPOINT_VERSION, "step": 1, "face_alignment": "ffhq",
                "net_g": {"network_cfg": model.network_cfg, "state_dict": model.state_dict()}}, ckpt)
    loaded, step = load_hq_refiner(ckpt)
    x = torch.randn(1, 16, 16, 3) * 2
    original = torch.randn(1, 32, 32, 3)
    inputs = (x.permute(0, 3, 1, 2), original.permute(0, 3, 1, 2))
    with torch.no_grad():
        torch.testing.assert_close(loaded(*inputs), model(*inputs))
    assert step == 1
    with pytest.raises(ValueError, match="load_hq_refiner"):
        load_generator(ckpt)
    out = export_hq_refiner(str(ckpt), device="cpu", output_dir=str(tmp_path))
    graph = onnx.load(out)
    onnx.checker.check_model(graph)
    assert [v.name for v in graph.graph.input] == ["swapped_faces", "original_faces"]
    assert [v.name for v in graph.graph.output] == ["refined_faces"]
    assert not any("inswapper" in init.name for init in graph.graph.initializer)
    # Reference runtime verifies actual exported pixels without needing an NVIDIA driver.
    from onnx.reference import ReferenceEvaluator
    y = ReferenceEvaluator(graph).run(None, {"swapped_faces": x.numpy(), "original_faces": original.numpy()})[0]
    with torch.no_grad():
        expected = model(*inputs).permute(0, 2, 3, 1)
    torch.testing.assert_close(torch.from_numpy(y), expected, atol=1e-5, rtol=1e-4)


class SyntheticEncoder(nn.Module):
    def __init__(self, provider):
        super().__init__()

    def forward(self, faces):
        return F.normalize(faces.mean(dim=(2, 3)).repeat(1, 171)[:, :512], dim=1)


class SyntheticLoader:
    def __init__(self, *, device, batch_size, img_resolution, **kwargs):
        self.device, self.batch_size, self.resolution = device, batch_size, img_resolution

    def next(self):
        batch = torch.rand(self.batch_size, 3, self.resolution, self.resolution, device=self.device) * 2 - 1
        theta = torch.eye(2, 3, device=self.device).unsqueeze(0).expand(self.batch_size, -1, -1)
        same = torch.zeros(self.batch_size, dtype=torch.bool, device=self.device)
        identity = F.interpolate(batch, size=112, mode="bilinear", align_corners=False)
        return batch, batch, batch, theta, same, identity


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required by Trainer")
@pytest.mark.parametrize(("generator_type", "architecture"), [("inswapper", "classic"), ("dfm", "classic"), ("dfm", "residual")])
@pytest.mark.parametrize("region_mode", ["full", "face"])
def test_shared_trainer_updates_only_hq_and_resumes(tmp_path, monkeypatch, generator_type, architecture, region_mode):
    monkeypatch.setattr("swapface.train.IDEncoder", SyntheticEncoder)
    monkeypatch.setattr("losses.identity.IDEncoder", SyntheticEncoder)
    monkeypatch.setattr("swapface.train.TrainingDataLoader", SyntheticLoader)

    class Parser(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.register_buffer("face_part_indices", torch.tensor([1]))

        def predict_labels(self, x):
            labels = torch.zeros((len(x), *x.shape[-2:]), dtype=torch.long, device=x.device)
            labels[:, 4:-4, 4:-4] = 1
            return labels

    monkeypatch.setattr("swapface.train.FaceMasker", Parser)
    base_path = tmp_path / "base.pth"
    base = make_base(base_path, generator_type, architecture)
    class SyntheticVGG(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()

        def forward(self, x, target):
            assert x.shape == target.shape and x.shape[-2:] == (16, 16)
            return (x - target).square().flatten(1).mean(1)

    monkeypatch.setattr("swapface.train.VGGPerceptualLoss", SyntheticVGG)
    raw = config(base_path)
    raw["loss"]["region"] = {"mode": region_mode}
    raw["data"]["sampling"]["same_prob"] = 0.0
    raw["loss"]["vgg"]["enable"] = True
    raw["loss"]["l1"]["gaussian_blur"] = 8
    resolved = resolve_train_config(raw)
    run = tmp_path / "run"
    run.mkdir()
    trainer = Trainer(resolved, run_dir=run, run_id="test", resolved_config_sha256=config_sha256(resolved))
    try:
        assert trainer.loss_resolution == 16 and trainer.img_resolution == 32
        assert trainer.reconstruction_scope == "all"
        assert trainer.loss_region_face == (region_mode == "face")
        before = copy.deepcopy(trainer.net_g.state_dict())
        frozen = trainer.frozen_inswapper
        assert not frozen.training and all(not p.requires_grad for p in frozen.parameters())
        optim_param_ids = {id(p) for group in trainer.optim_g.param_groups for p in group["params"]}
        assert not (set(map(id, frozen.parameters())) & optim_param_ids)
        original_save_sample = trainer._save_sample

        def stop_after_sample(*args, **kwargs):
            original_save_sample(*args, **kwargs)
            trainer.request_stop()

        monkeypatch.setattr(trainer, "_save_sample", stop_after_sample)
        with pytest.raises(KeyboardInterrupt):
            trainer.train()
        assert trainer.close_logs()
        assert trainer.completed_step == 1
        assert any(not torch.equal(before[k], v) for k, v in trainer.net_g.state_dict().items())
        for key, value in frozen.state_dict().items():
            torch.testing.assert_close(value.cpu(), base.state_dict()[key], rtol=0, atol=0)
        assert all(p.grad is None for p in frozen.parameters())
        assert (run / "samples/step_000000001.png").is_file()
        path = run / "checkpoints/step_000000001.pth"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        from swapface.train import TRAINING_SEMANTICS_VERSION
        assert checkpoint["training_config"] == {"semantics_version": TRAINING_SEMANTICS_VERSION, "precision": "fp32"}
        assert isinstance(trainer.net_g, HQRefiner)
        assert isinstance(frozen, Generator)
        assert checkpoint["net_g"]["network_cfg"] == {"type": "hq_refiner", **{k: v for k, v in resolved["hq"].items() if k != "inswapper_checkpoint"}}
        assert set(checkpoint["identity_encoders"]) == {"identity_loss"}
        assert set(checkpoint["training_state"]["net_g"]) == set(trainer.net_g.state_dict())
        assert "inswapper_checkpoint" not in str(checkpoint["net_g"]["network_cfg"])
    finally:
        trainer.close_logs()
    resumed = Trainer(resolved, run_dir=run, checkpoint_path=path, run_id="test",
                      resolved_config_sha256=config_sha256(resolved))
    try:
        assert resumed.completed_step == 1
        for key, value in resumed.net_g.state_dict().items():
            torch.testing.assert_close(value.cpu(), checkpoint["training_state"]["net_g"][key])
    finally:
        resumed.close_logs()


    # 可跨 InSwapper/DFM 更换训练输入来源，HQ 权重完整继承。
    another_base = tmp_path / "another-base.pth"
    make_base(another_base, "dfm" if generator_type == "inswapper" else "inswapper")
    branched_config = resolve_train_config(config(another_base))
    branched_dir = tmp_path / "branched"
    branched_dir.mkdir()
    branched = Trainer(branched_config, run_dir=branched_dir, checkpoint_path=path, checkpoint_mode="branch",
                       reset_discriminator=True, start_step=0, run_id="new", resolved_config_sha256=config_sha256(branched_config))
    try:
        assert branched.completed_step == 0
        for key, value in branched.net_g.state_dict().items():
            torch.testing.assert_close(value.cpu(), checkpoint["training_state"]["net_g"][key])
    finally:
        branched.close_logs()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required by Trainer")
def test_hq_reference_sampling_and_visible_preview(tmp_path, monkeypatch):
    import swapface.train as train_module

    monkeypatch.setattr(train_module, "IDEncoder", SyntheticEncoder)
    monkeypatch.setattr("losses.identity.IDEncoder", SyntheticEncoder)
    monkeypatch.setattr(train_module, "TrainingDataLoader", SyntheticLoader)
    monkeypatch.setattr(train_module.L2CSNet, "INPUT_SIZE", 14)  # 32/14 == 512/224
    monkeypatch.setattr(train_module, "GazeLoss", lambda **kwargs: nn.MSELoss())
    base_path = tmp_path / "base.pth"
    make_base(base_path)
    raw = config(base_path)
    raw["loss"]["gaze"]["enable"] = True
    raw["data"]["augmentation"]["scale_factor_range"] = [.4, .4]
    resolved = resolve_train_config(raw)
    run = tmp_path / "run"
    run.mkdir()
    trainer = Trainer(resolved, run_dir=run, run_id="test", resolved_config_sha256=config_sha256(resolved))
    try:
        assert trainer.geometry_restore_samples == 1
        assert trainer.geometry_reference_grid.shape == (2, 42, 42, 2)
        v = torch.arange(32, device=trainer.device)
        checker = (((v[:, None] + v[None, :]) % 2).float() * 2 - 1)[None, None].expand(2, 3, -1, -1)
        ref = trainer._geometry_reference(checker)
        point = F.interpolate(checker, (14, 14), mode="bilinear", align_corners=False)
        assert ref.square().mean() < point.square().mean() * .01

        low = torch.full((2, 3, 16, 16), .2, device=trainer.device)
        low[:, :, :, ::2] = 1.4
        monkeypatch.setattr(trainer, "_hq_input", lambda *args: low)
        captured = {}
        original_row = train_module.render_sample_row_rgb

        def capture(images, label, nrow):
            if label == "HQ INPUT / LR":
                captured[label] = images.detach().clone()
            return original_row(images, label, nrow)

        monkeypatch.setattr(train_module, "render_sample_row_rgb", capture)
        batch = trainer._next_training_batch()
        trainer._save_sample(tuple(x[:1] for x in batch[:6]), batch[:6],
                             batch[6][:1] if batch[6] is not None else None, batch[6],
                             batch[7][:1] if batch[7] is not None else None, batch[7])
        expected = F.interpolate(low.clamp(-1, 1), (32, 32), mode="bilinear", align_corners=False)
        torch.testing.assert_close(captured["HQ INPUT / LR"], expected)
        assert not torch.allclose(F.interpolate(low, (32, 32), mode="bilinear", align_corners=False).clamp(-1, 1), expected)
    finally:
        trainer.close_logs()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_hq_loss_and_preview_use_correct_native_resolutions(monkeypatch, dtype):
    from losses.identity import IdentityLoss
    from swapface.occlusion import gate_identity_gradient

    torch.manual_seed(75)
    trainer = Trainer.__new__(Trainer)
    trainer.net_d = nn.Identity()
    trainer.train_d = trainer.net_d
    trainer.gan_loss = lambda score: 0.125 * score.mean()
    trainer.enable_wfm_loss = trainer.enable_mask_loss = False
    trainer.enable_gaze_loss = trainer.enable_smirk_loss = False
    trainer.enable_vgg_loss = trainer.enable_l1_loss = True
    trainer.geometry_augmentation_enabled = True
    trainer.reconstruction_scope = "all"
    trainer.reuse_generator_identity_for_source = True
    # Synthetic ID preprocessing uses its own resampling independently of L1/VGG.
    id_input_sizes = []
    def prepare(x, theta_restore=None):
        id_input_sizes.append(tuple(x.shape[-2:]))
        return F.interpolate(x.float(), size=(6, 6), mode="bilinear", align_corners=False)
    trainer.prepare_identity_encoder_faces = prepare
    trainer.identity_embeddings_forward = lambda x: x.flatten(1)

    # Use actual cosine criterion without loading a pretrained encoder.
    trainer.id_loss = IdentityLoss.__new__(IdentityLoss)
    nn.Module.__init__(trainer.id_loss)
    trainer.id_loss.min_similarity = None
    trainer.id_loss.weight = 2.0
    trainer.id_loss.reduction = "mean"
    trainer.vgg_loss_forward = lambda x, y: (x - y).square().flatten(1).mean(1)
    trainer.l1_loss = lambda x, y: (x - y).abs()
    metrics = {}
    trainer.log = lambda name, value: metrics.update({name: value})
    y = torch.randn(2, 3, 8, 8).to(dtype)
    x = torch.randn(2, 3, 4, 4, requires_grad=True).to(dtype)
    high = y.clone()  # copying original HR must not satisfy LR reconstruction
    same = torch.zeros(2, dtype=torch.bool)  # only cross-identity samples
    theta = torch.eye(2, 3).expand(2, -1, -1)
    gate = torch.ones(2, 1, 8, 8)
    gate[:, :, :2, :2] = 0
    reference = trainer._reference_identity(torch.zeros(2, 48), torch.zeros_like(x), x, theta)
    assert not reference.requires_grad
    torch.testing.assert_close(reference, F.interpolate(x.detach().float().clamp(-1., 1.), size=(6, 6), mode="bilinear", align_corners=False).flatten(1))
    assert id_input_sizes == [(4, 4)]
    # Compare the actual loss and per-branch preview gradients against independent math.
    fake = y.detach().float().requires_grad_(True)
    low = F.avg_pool2d(fake.clamp(-1., 1.), 2)
    native_id = F.interpolate(gate_identity_gradient(fake.clamp(-1., 1.), gate), size=(6, 6), mode="bilinear", align_corners=False)
    expected = {
        "gan_loss": 0.125 * fake.mean(),
        "id_loss": 2 * (1 - F.cosine_similarity(native_id.flatten(1), reference, dim=1)).mean(),
        "vgg_loss": (low - x.detach().float().clamp(-1., 1.)).square().mean(),
        "l1_loss": (low - x.detach().float().clamp(-1., 1.)).abs().mean(),
        "hq_range_loss": (fake.abs() - 1.).clamp_min(0.).mean(),
    }
    actual = trainer._generator_loss(fake, high, high, theta, same, reference,
                                     None, gate, None, None, hq_input=x)
    assert id_input_sizes == [(4, 4), (8, 8)]
    for name, value in expected.items():
        torch.testing.assert_close(metrics[name], value)
    torch.testing.assert_close(actual, sum(expected.values()))
    assert all(metrics[name].item() > 0 for name in ("id_loss", "vgg_loss", "l1_loss"))
    captured = {}
    def capture(rows, gradients, **kwargs):
        captured.update({name: grad for (name, _), grad in zip(rows, gradients, strict=True)})
        return rows
    monkeypatch.setattr("swapface.train._format_sample_gradient_rows", capture)
    with torch.no_grad():
        trainer._sample_grad_maps(y, high, high, theta, same, reference,
                                  None, gate, None, None, hq_input=x)
    assert id_input_sizes == [(4, 4), (8, 8), (8, 8)]
    for name, value in expected.items():
        grad, = torch.autograd.grad(value, fake, retain_graph=True)
        torch.testing.assert_close(captured[name.removesuffix("_loss").upper() + " GRAD"], grad)
        assert grad.shape == fake.shape
    assert captured["ID GRAD"][:, :, :2, :2].count_nonzero() == 0
    assert captured["L1 GRAD"][:, :, :2, :2].count_nonzero() > 0


@pytest.mark.parametrize("alignment", ["ffhq", "arcface"])
def test_hq_native_identity_alignment(alignment):
    from misc.face_alignment import (make_arcface128_to_arcface112_grid, make_ffhq_to_arcface_112_grid,
                                     arcface_to_identity_112, ffhq_to_arcface_112, transform_sampling_grid)
    trainer = Trainer.__new__(Trainer)
    trainer.face_alignment = alignment
    trainer.img_resolution, trainer.loss_resolution = 512, 128
    device = torch.device("cpu")
    make_grid = make_arcface128_to_arcface112_grid if alignment == "arcface" else make_ffhq_to_arcface_112_grid
    trainer.arcface_identity_grid = trainer.identity_encoder_grid = make_grid(512, 2, device, max_scale=1.25)
    trainer.hq_identity_reference_grid = make_grid(128, 2, device, max_scale=1.25)
    theta = torch.tensor([[[.9, 0., .04], [0., .9, -.03]]]).expand(2, -1, -1)
    for size in (512, 128):
        image = torch.rand(2, 3, size, size, requires_grad=True)
        grid = make_grid(size, 2, device, max_scale=1.25)
        expected = (arcface_to_identity_112(image, grid, theta) if alignment == "arcface" else
                    ffhq_to_arcface_112(image, transform_sampling_grid(grid, theta), padding_mode="reflection"))
        actual = trainer.prepare_identity_encoder_faces(image, theta)
        torch.testing.assert_close(actual, expected)
        assert actual.shape == (2, 3, 112, 112)
        actual.square().mean().backward()
        assert image.grad is not None and image.grad.abs().sum() > 0


@pytest.mark.parametrize("network_type", ["inswapper", "stylegan2", "hq_refiner"])
def test_antialias_preserves_training_semantics_version(network_type):
    from swapface.train import _require_training_config, TRAINING_SEMANTICS_VERSION
    assert TRAINING_SEMANTICS_VERSION == 25
    checkpoint = {"net_g": {"network_cfg": {"type": network_type}},
                  "training_config": {"semantics_version": 25, "precision": "fp32"}}
    assert _require_training_config(checkpoint) == checkpoint["training_config"]
    for other_version in (24, 26, 30, 31):
        checkpoint["training_config"]["semantics_version"] = other_version
        with pytest.raises(ValueError, match="训练语义版本不匹配"):
            _require_training_config(checkpoint)


def test_old_activation_checkpoint_rejected_for_hq(tmp_path):
    path = tmp_path / "old_hq.pth"
    make_hq(path)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["version"] = CHECKPOINT_VERSION - 1
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match=f"v{CHECKPOINT_VERSION} checkpoint"):
        load_hq_refiner(path)


def make_hq(path):
    model = HQRefiner(input_resolution=16, img_resolution=32, bottleneck_resolution=4, base_ch=4, max_ch=16).eval()
    torch.save({"version": CHECKPOINT_VERSION, "step": 7, "face_alignment": "ffhq",
                "net_g": {"network_cfg": model.network_cfg, "state_dict": model.state_dict()}}, path)
    return model


@pytest.mark.parametrize("nhwc", [True, False])
def test_combined_onnx_and_optional_inference(tmp_path, monkeypatch, nhwc):
    import onnx
    from swapface import swapper
    from swapface.export import build_parser, export_swapface
    from swapface.inference import HQPipeline
    base_path, hq_path = tmp_path / "base.pth", tmp_path / "hq.pth"
    base, hq = make_base(base_path).eval(), make_hq(hq_path)
    model = HQPipeline(base, hq).eval()
    faces = torch.rand(3, 3, 32, 32) * 2 - 1
    identity = F.normalize(torch.randn(1, 512), dim=1)
    with torch.no_grad():
        expected = model(faces, identity.expand(3, -1))
    args = build_parser().parse_args(["swapface", "--checkpoint", str(base_path), "--hq", str(hq_path)])
    assert args.hq_checkpoint == str(hq_path)
    fused_path, _ = export_swapface(str(base_path), hq_checkpoint=hq_path, nhwc=nhwc, device="cpu",
                                   batch_size=2, output_dir=str(tmp_path))
    graph = onnx.load(fused_path)
    onnx.checker.check_model(graph)
    shape = [2, 32, 32, 3] if nhwc else [2, 3, 32, 32]
    assert [d.dim_value for d in graph.graph.input[0].type.tensor_type.shape.dim] == shape
    assert [d.dim_value for d in graph.graph.output[0].type.tensor_type.shape.dim] == shape
    assert [x.name for x in graph.graph.input] == ["faces", "identity"]
    assert [x.name for x in graph.graph.output] == ["swapped_faces"]
    assert not any(node.op_type in {"SplitToSequence", "SequenceAt"} for node in graph.graph.node)
    assert {m.key: m.value for m in graph.metadata_props}["swapface.hq.enabled"] == "true"
    assert len(list(fused_path.parent.glob("*.onnx"))) == 1
    monkeypatch.setattr(swapper, "RetinaFace", lambda **kw: nn.Identity())
    monkeypatch.setattr(swapper, "IDEncoder", SyntheticEncoder)
    monkeypatch.setattr(swapper, "FaceMasker", lambda **kw: nn.Identity())
    native = swapper.SwapFace(str(base_path), device="cpu", hq_checkpoint=hq_path)
    assert native.generator_resolution == 16 and native.img_resolution == 32
    torch.testing.assert_close(native.swap_faces(faces, identity), expected)
    fused = swapper.SwapFace(str(fused_path), device="cpu")
    assert fused.has_fused_hq and fused.img_resolution == 32
    torch.testing.assert_close(fused.swap_faces(faces, identity), expected, atol=2e-5, rtol=2e-4)
    assert fused.swap_faces(faces[:0], identity).shape == (0, 3, 32, 32)
    with pytest.raises(ValueError, match="already contains HQRefiner"):
        swapper.SwapFace(str(fused_path), device="cpu", hq_checkpoint=hq_path)
    if nhwc:
        # Legacy base ONNX can also be optionally followed by a separate HQ checkpoint.
        legacy, _ = export_swapface(str(base_path), nhwc=True, device="cpu", batch_size=2,
                                   output_dir=str(tmp_path), file_prefix="legacy")
        original = swapper.SwapFace(str(legacy), device="cpu")
        assert original.img_resolution == 16
        attached = swapper.SwapFace(str(legacy), device="cpu", hq_checkpoint=hq_path)
        torch.testing.assert_close(attached.swap_faces(faces, identity), expected, atol=2e-5, rtol=2e-4)
        legacy_graph = onnx.load(legacy)
        assert not any(node.op_type in {"SplitToSequence", "SequenceAt"} for node in legacy_graph.graph.node)
        # Real CUDA-only ORT path, including fixed-batch tail and IOBinding.
        # SwapFace explicitly disables CPU EP fallback.
        import onnxruntime as ort
        if torch.cuda.is_available() and "CUDAExecutionProvider" in ort.get_available_providers():
            fused_cuda = swapper.SwapFace(str(fused_path), device="cuda")
            torch.testing.assert_close(fused_cuda.swap_faces(faces, identity).cpu(), expected,
                                       atol=1e-4, rtol=1e-3)
            legacy_cuda = swapper.SwapFace(str(legacy), device="cuda")
            low_faces = F.interpolate(faces, size=16, mode="bilinear", align_corners=False)
            with torch.no_grad():
                base_expected = base(low_faces, identity.expand(3, -1))
            torch.testing.assert_close(legacy_cuda.swap_faces(low_faces, identity).cpu(), base_expected,
                                       atol=1e-4, rtol=1e-3)
            attached_cuda = swapper.SwapFace(str(legacy), device="cuda", hq_checkpoint=hq_path)
            # Standalone HQ uses native BF16 on supported GPUs; fused ONNX above stays FP32.
            torch.testing.assert_close(attached_cuda.swap_faces(faces, identity).cpu(), expected,
                                       atol=5e-3 if attached_cuda.bf16 else 1e-4,
                                       rtol=5e-3 if attached_cuda.bf16 else 1e-3)


def test_split_client_combines_hq_but_keeps_identity_contract(tmp_path, monkeypatch):
    import json
    import onnxruntime as ort
    from swapface.split_export import export_split, _pair_identity
    from swapface.split_identity import build_split_models
    from swapface.inference import HQPipeline
    from misc.models.id_encoder import IDEncoderProvider
    base_path, hq_path = tmp_path / "base.pth", tmp_path / "hq.pth"
    make_base(base_path)
    base, provider, _ = load_generator(base_path)
    hq = make_hq(hq_path)
    encoder = SyntheticEncoder(provider).eval()
    monkeypatch.setattr("swapface.split_export.IDEncoder", lambda provider: encoder)
    server, client = build_split_models(base, encoder)
    contract = _pair_identity(base, encoder, provider=provider, generator_type="inswapper",
                              condition_width=client.condition_width, batch_size=1, layout="NHWC")
    client_path, server_path, _ = export_split(str(base_path), hq_checkpoint=hq_path, device="cpu",
                                               output_dir=str(tmp_path))
    manifest = json.loads((client_path.parent / "manifest.json").read_text())
    assert manifest["pair_id"] == contract["pair_id"]
    assert {p.name for p in client_path.parent.glob("*.onnx")} == {client_path.name, server_path.name}
    server_session = ort.InferenceSession(str(server_path), providers=["CPUExecutionProvider"])
    client_session = ort.InferenceSession(str(client_path), providers=["CPUExecutionProvider"])
    assert "swapface.hq.enabled" not in server_session.get_modelmeta().custom_metadata_map
    assert client_session.get_modelmeta().custom_metadata_map["swapface.hq.enabled"] == "true"
    assert client_session.get_inputs()[0].shape == [1, 32, 32, 3]
    assert client_session.get_outputs()[0].shape == [1, 32, 32, 3]
    try:
        import tensorrt as trt
    except ImportError:
        pass
    else:
        if torch.cuda.is_available():
            logger = trt.Logger(trt.Logger.ERROR)
            builder = trt.Builder(logger)
            network = builder.create_network(0)
            parser = trt.OnnxParser(network, logger)
            assert parser.parse_from_file(str(client_path)), [str(parser.get_error(i)) for i in range(parser.num_errors)]
    faces, id_faces = torch.rand(1,3,32,32)*2-1, torch.rand(1,3,112,112)*2-1
    with torch.no_grad():
        expected = HQPipeline(client, hq).eval()(faces, server(id_faces))
    condition = server_session.run(None, {"faces": id_faces.permute(0,2,3,1).contiguous().numpy()})[0]
    y = client_session.run(None, {"faces": faces.permute(0,2,3,1).contiguous().numpy(), "identity_condition": condition})[0]
    torch.testing.assert_close(torch.from_numpy(y).permute(0,3,1,2), expected, atol=2e-5, rtol=2e-4)


def test_hq_vgg_validates_low_resolution(tmp_path):
    raw = config(tmp_path / "base.pth")
    raw["loss"]["vgg"] = {"enable": True, "weights": {"pool5": 1.0}}
    with pytest.raises(ValueError, match="loss.vgg requires resolution >= 32, got 16"):
        resolve_train_config(raw)
    raw["loss"]["vgg"]["weights"] = {"relu5_4": 1.0}
    assert resolve_train_config(raw)["loss"]["vgg"]["enable"]
    raw["loss"]["vgg"]["weights"] = {"unknown": 1.0}
    with pytest.raises(ValueError, match="unknown VGG19"):
        resolve_train_config(raw)


def test_hq_visible_consistency_and_saturation_gradient():
    fake = torch.tensor([[[[1.4, .2], [1.4, .2]]]], requires_grad=True)
    low = torch.tensor([[[[.8]]]])
    assert F.interpolate(fake, size=(1, 1), mode="area").item() == pytest.approx(.8)
    visible = Trainer._hq_downsample(fake, low)
    assert visible.item() == pytest.approx(.6)
    loss = (visible - low).abs().mean()
    assert loss.item() == pytest.approx(.2)
    g, = torch.autograd.grad(Trainer._hq_range_loss(fake), fake)
    assert g[0, 0, 0, 0] > 0 and g[0, 0, 0, 1] == 0
    negative = (-fake.detach()).requires_grad_()
    g, = torch.autograd.grad(Trainer._hq_range_loss(negative), negative)
    assert g[0, 0, 0, 0] < 0
