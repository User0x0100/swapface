"""独立 HQRefiner 的配置、训练、检查点及导出回归。"""
import copy
import tomllib
from pathlib import Path

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from models.hq_refiner import HQRefiner
from models.networks import Generator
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


def make_base(path):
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
        same = torch.ones(self.batch_size, dtype=torch.bool, device=self.device)
        identity = F.interpolate(batch, size=112, mode="bilinear", align_corners=False)
        return batch, batch, batch, theta, same, identity


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required by Trainer")
def test_shared_trainer_updates_only_hq_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr("swapface.train.IDEncoder", SyntheticEncoder)
    monkeypatch.setattr("losses.identity.IDEncoder", SyntheticEncoder)
    monkeypatch.setattr("swapface.train.TrainingDataLoader", SyntheticLoader)
    base_path = tmp_path / "base.pth"
    base = make_base(base_path)
    resolved = resolve_train_config(config(base_path))
    run = tmp_path / "run"
    run.mkdir()
    trainer = Trainer(resolved, run_dir=run, run_id="test", resolved_config_sha256=config_sha256(resolved))
    try:
        before = copy.deepcopy(trainer.net_g.state_dict())
        frozen = trainer.frozen_inswapper
        assert not frozen.training and all(not p.requires_grad for p in frozen.parameters())
        assert not (set(map(id, frozen.parameters())) & set(map(id, trainer._train_g_params)))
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


    # 新的 InSwapper 可作为新的训练输入来源，HQ 权重完整继承，无原模型绑定。
    another_base = tmp_path / "another-base.pth"
    make_base(another_base)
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
