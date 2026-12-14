"""Compilation mode configuration and independent identity encoder execution."""

import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from losses.smirk import SMIRKMotionLoss
from swapface.config import resolve_train_config
from swapface.train import Trainer, _compile_training_callable


def test_compile_mode_is_forwarded_without_project_validation(monkeypatch):
    cfg = resolve_train_config({
        "train": {"precision": "fp32", "compile_mode": "custom-pytorch-mode"},
        "generator": {"img_resolution": 32, "latent_resolution": 8},
        "discriminator": {"img_resolution": 32},
        "data": {"src": [{"path": "unused"}], "dst": [{"path": "unused"}]},
    })
    assert cfg["train"]["compile_mode"] == "custom-pytorch-mode"

    calls = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: calls.append((fn, kwargs)) or fn)
    fn = lambda x: x
    assert _compile_training_callable(fn, cfg["train"]["compile_mode"]) is fn
    assert calls == [(fn, {"fullgraph": True, "dynamic": False, "mode": "custom-pytorch-mode"})]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm")
@pytest.mark.parametrize("same_provider", [True, False])
@pytest.mark.parametrize("compile_module", [True, False])
@pytest.mark.parametrize("enable_smirk", [True, False])
def test_trainer_keeps_independent_identity_encoders(tmp_path, monkeypatch, same_provider, compile_module, enable_smirk):
    created = []
    compiled = []

    class FakeEncoder(nn.Module):
        def __init__(self, provider):
            super().__init__()
            self.provider = provider
            self.weight = nn.Parameter(torch.ones(()))
            created.append(self)

        def forward(self, faces):
            rgb = faces.mean(dim=(2, 3)) * self.weight
            return F.normalize(F.pad(rgb, (0, 509)), dim=1)

    class FakeMotionEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones((), dtype=torch.float64), requires_grad=False)

        def forward(self, images):
            x = images.mean(dim=(2, 3)) * self.weight
            return {"pose_params": x, "expression_params": x, "jaw_params": x, "eyelid_params": x[:, :2]}

    class FakeDataset:
        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr("swapface.train.IDEncoder", FakeEncoder)
    monkeypatch.setattr("losses.identity.IDEncoder", FakeEncoder)
    monkeypatch.setattr("swapface.train.TrainingDataLoader", FakeDataset)
    monkeypatch.setattr("swapface.train.SMIRKMotionLoss", lambda **kwargs: SMIRKMotionLoss(encoder=FakeMotionEncoder(), **kwargs))
    monkeypatch.setattr("swapface.train.initialize_upfirdn2d", lambda: None)
    monkeypatch.setattr("swapface.train._compile_training_callable", lambda fn, mode: compiled.append((fn, mode)) or fn)

    cfg = resolve_train_config({
        "train": {"batch_size": 2, "device": "cuda", "precision": "fp32", "compile_module": compile_module, "compile_mode": "custom-pytorch-mode"},
        "identity": {"provider": "BLENDFACE"},
        "generator": {"img_resolution": 32, "latent_resolution": 8, "base_ch": 4, "max_ch": 8, "num_latent": 1},
        "discriminator": {"img_resolution": 32, "base_ch": 4, "max_ch": 8, "minibatch_std_group_size": 2},
        "loss": {
            "identity": {"provider": "BLENDFACE" if same_provider else "MS1MV3_ARCFACE_R50_FP16"},
            "l1": {"enable": False}, "vgg": {"enable": False}, "gaze": {"enable": False},
            "smirk": {"enable": enable_smirk}, "wfm": {"enable": False},
        },
        "data": {"src": [{"path": "unused_src"}], "dst": [{"path": "unused_dst"}], "loader": {"py_num_workers": 0}},
    })

    trainer = Trainer(cfg, run_dir=tmp_path / "training")
    try:
        assert trainer.id_loss.id_encoder is not trainer.generator_id_encoder
        assert trainer.identity_embeddings_forward is not trainer.generator_id_encoder_forward
        assert len(created) == 2
        assert len(compiled) == ((6 if enable_smirk else 4) if compile_module else 0)
        if enable_smirk:
            assert trainer.smirk_reference_forward == trainer.smirk_loss.encode_reference
            assert trainer.smirk_loss_forward == trainer.smirk_loss.forward_components
            assert all(p.dtype == torch.float32 for p in trainer.smirk_loss.parameters())
            if compile_module:
                assert (trainer.smirk_reference_forward, "custom-pytorch-mode") in compiled
                assert (trainer.smirk_loss_forward, "custom-pytorch-mode") in compiled
        else:
            assert not hasattr(trainer, "smirk_reference_forward")
            assert not hasattr(trainer, "smirk_loss_forward")
        assert all(mode == "custom-pytorch-mode" for _, mode in compiled)
        images = torch.randn(2, 3, 112, 112, device="cuda", requires_grad=True)
        trainer.identity_embeddings_forward(images)[:, 0].sum().backward()
        assert images.grad is not None and images.grad.abs().sum() > 0
        assert all(p.grad is None for p in trainer.id_loss.id_encoder.parameters())
    finally:
        trainer.log_writer.close()


def test_training_runtime_disables_reduced_precision_and_fast_math():
    # A separate process isolates process-wide backend settings and RNG state.
    subprocess.run([sys.executable, "-c", """
import torch
from torch._inductor import config
from swapface.train import _configure_training_runtime

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
config.use_fast_math = True
config.cuda.use_fast_math = True
config.cutlass.use_fast_math = True
config.rocm.use_fast_math = True
_configure_training_runtime()
assert torch.get_float32_matmul_precision() == "highest"
assert not torch.backends.cuda.matmul.allow_tf32
assert not torch.backends.cudnn.allow_tf32
assert not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
assert not torch.backends.cuda.matmul.allow_fp16_accumulation
assert not config.use_fast_math
assert not config.cuda.use_fast_math
assert not config.cutlass.use_fast_math
assert not config.rocm.use_fast_math
"""], check=True)
