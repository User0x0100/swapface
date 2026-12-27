"""Phase 4 regression tests: UNet parametrizations SN, losses modernization, ViT SDPA, L2CS ResNet, tools CLI & 4xx fail-fast."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torchvision.models.resnet import ResNet

from losses import DiscriminatorAdversarialLoss, GeneratorAdversarialLoss, VGGPerceptualLoss, get_vgg_layer_names
from losses.functional import charbonnier_loss
from misc.models import ImageInputRange
from misc.models.id_encoder.vit import Attention, plsc_face_vit_b, transface_s
from misc.models.l2cs.model import L2CSNet
from models.discriminator import UNetDiscriminatorSN
from swapface.checkpoint import TRAINING_SEMANTICS_VERSION, state_dict_shapes_match
from swapface.contracts import CHECKPOINT_VERSION
from swapface.export import build_parser as build_export_parser
from tools import download_datasets as downloader
from tools import postprocess_dataset as postprocess


def test_versions_preserved_at_pre_modification_values() -> None:
    assert CHECKPOINT_VERSION == 9
    assert TRAINING_SEMANTICS_VERSION == 25


def test_unet_discriminator_uses_parametrizations_spectral_norm() -> None:
    model = UNetDiscriminatorSN(num_in_ch=3, num_feat=8, skip_connection=True)
    keys = set(model.state_dict())
    assert "conv1.parametrizations.weight.original" in keys
    assert "conv1.weight_orig" not in keys
    x = torch.randn(2, 3, 32, 32, requires_grad=True)
    logits, feats = model(x, return_feats=True)
    assert logits.shape == (2, 1, 32, 32) and len(feats) == 4
    logits.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    # Legacy torch.nn.utils.spectral_norm state_dict must transparently migrate for both resume and branch.
    legacy_sd = {}
    for key, value in model.state_dict().items():
        legacy_key = (
            key.replace(".parametrizations.weight.original", ".weight_orig")
            .replace(".parametrizations.weight.0._u", ".weight_u")
            .replace(".parametrizations.weight.0._v", ".weight_v")
        )
        legacy_sd[legacy_key] = value.clone()
    assert "conv1.weight_orig" in legacy_sd
    reloaded = UNetDiscriminatorSN(num_in_ch=3, num_feat=8, skip_connection=True).eval()
    assert state_dict_shapes_match(reloaded, legacy_sd)
    reloaded.load_state_dict(legacy_sd, strict=True)
    model.eval()
    sample = torch.randn(2, 3, 32, 32)
    torch.testing.assert_close(reloaded(sample), model(sample), atol=1e-6, rtol=1e-6)


def test_vgg_dynamic_layer_names_match_all_variants() -> None:
    assert get_vgg_layer_names("vgg11")[:4] == ("conv1_1", "relu1_1", "pool1", "conv2_1")
    assert get_vgg_layer_names("vgg19")[-3:] == ("conv5_4", "relu5_4", "pool5")
    assert len(get_vgg_layer_names("vgg11")) == 21
    assert len(get_vgg_layer_names("vgg13")) == 25
    assert len(get_vgg_layer_names("vgg16")) == 31
    assert len(get_vgg_layer_names("vgg19")) == 37


def test_hq_cli_defaults_to_cpu_and_respects_device_override() -> None:
    parser = build_export_parser()
    args = ["hq-refiner", "--checkpoint", "hq.pth"]
    assert parser.parse_args(args).device == "cpu"
    assert parser.parse_args([*args, "--device", "cuda:1"]).device == "cuda:1"
    assert parser.parse_args(["id-encoder"]).device == "cuda"


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_vgg_charbonnier_reductions_and_gradient(reduction: str) -> None:
    with patch("losses.vgg.get_model") as get_model:
        get_model.return_value.features = torch.nn.Sequential(torch.nn.Identity())
        loss = VGGPerceptualLoss(
            {"conv1_1": 2.0}, criterion="charbonnier", reduction=reduction,
            use_input_norm=False, input_range=ImageInputRange.ZERO_TO_ONE,
        )
    x = torch.tensor([0.0, 0.5, 0.25, 1.0], dtype=torch.float16).reshape(2, 1, 1, 2).requires_grad_()
    target = torch.zeros_like(x)
    difference = (x.detach().float().square() + 1e-8).sqrt()
    torch.testing.assert_close(charbonnier_loss(x, target, "none"), difference)
    expected = {"none": difference.flatten(1).mean(1), "mean": difference.mean(), "sum": difference.sum()}
    result = loss(x, target)
    torch.testing.assert_close(result, 2.0 * expected[reduction])
    result.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.count_nonzero() == 3


def test_adversarial_softplus_matches_bce_with_logits() -> None:
    fake = torch.randn(4, 1, 8, 8)
    real = torch.randn(4, 1, 8, 8)
    actual_d = DiscriminatorAdversarialLoss("bce", reduction="none")(fake, real)
    expected_d = F.binary_cross_entropy_with_logits(real, torch.ones_like(real), reduction="none") + F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake), reduction="none")
    torch.testing.assert_close(actual_d, expected_d, atol=1e-6, rtol=1e-6)

    actual_g = GeneratorAdversarialLoss("bce", reduction="none")(fake)
    expected_g = F.binary_cross_entropy_with_logits(fake, torch.ones_like(fake), reduction="none")
    torch.testing.assert_close(actual_g, expected_g, atol=1e-6, rtol=1e-6)


def test_vit_sdpa_matches_eager_attention_and_checkpoint_keys() -> None:
    torch.manual_seed(0)
    attn = Attention(dim=64, num_heads=4, qkv_bias=True).eval()
    x = torch.randn(2, 16, 64)
    actual = attn(x)

    qkv = attn.qkv(x).reshape(2, 16, 3, 4, 16).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0].float(), qkv[1].float(), qkv[2].float()
    expected = attn.proj((((q @ k.transpose(-2, -1)) * attn.scale).softmax(dim=-1) @ v).transpose(1, 2).reshape(2, 16, 64))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    tf_s = transface_s()
    assert "mask_token" in tf_s.state_dict()
    assert "blocks.0.mlp.fc1.weight" in tf_s.state_dict()
    assert "senet.0.weight" in tf_s.state_dict()
    plsc = plsc_face_vit_b()
    assert plsc.senet is None


def test_l2cs_inherits_torchvision_resnet_without_fc_finetune() -> None:
    assert issubclass(L2CSNet, ResNet)
    assert ImageInputRange.MINUS_ONE_TO_ONE.to_zero_one(torch.tensor([-1.0, 1.0])).tolist() == [0.0, 1.0]
    assert ImageInputRange.ZERO_TO_ONE.to_zero_255(torch.tensor([0.0, 1.0])).tolist() == [0.0, 255.0]

    # Build a synthetic checkpoint including legacy fc_finetune keys and verify strict loading filters them.
    with (
        patch("misc.models.l2cs.model.hf_hub_download", return_value="unused"),
        patch("torch.load", return_value={}),
        patch.object(L2CSNet, "load_state_dict"),
    ):
        template = L2CSNet()
    state = template.state_dict()
    assert not any(k.startswith(("fc.", "fc_finetune.")) for k in state)
    checkpoint_with_legacy = {**state, "fc_finetune.weight": torch.zeros(3, 2048), "fc_finetune.bias": torch.zeros(3)}
    with (
        patch("misc.models.l2cs.model.hf_hub_download", return_value="unused"),
        patch("torch.load", return_value=checkpoint_with_legacy),
    ):
        model = L2CSNet().eval()
    pitch, yaw = model(torch.zeros(1, 3, 224, 224))
    assert pitch.shape == (1, 90) and yaw.shape == (1, 90)


def test_download_chunk_fails_fast_on_permanent_http_404(tmp_path: Path) -> None:
    part = tmp_path / "00000.part"
    calls = 0

    def fake_curl(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return 0, b"Not Found", 404, None

    with patch("tools.download_datasets._curl_range", side_effect=fake_curl), pytest.raises(RuntimeError, match="permanent HTTP 404"):
        downloader._download_chunk(
            url="https://example.invalid/missing",
            total_size=16,
            part_path=part,
            start=0,
            end=15,
            retries=0,  # Infinite retries configured, must still fail fast on 404!
            stop_event=threading.Event(),
            active_processes=set(),
            active_lock=threading.Lock(),
            lock_fd=0,
        )
    assert calls == 1


def test_postprocess_subcommands_cli(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    archive.write_bytes(b"")
    zip_args = postprocess.parse_args(["zip", str(archive), "--output", str(tmp_path / "out_z"), "--size", "128"])
    assert zip_args.format == "zip" and zip_args.size == 128
    postprocess.validate_args(zip_args)

    tar_file = tmp_path / "1.tar"
    tar_file.write_bytes(b"")
    vgg_args = postprocess.parse_args(["vggface2hq", str(tar_file), "--output", str(tmp_path / "out_v"), "--size", "512"])
    assert vgg_args.format == "vggface2hq" and vgg_args.size == 512
    postprocess.validate_args(vgg_args)

    parquet = tmp_path / "p.parquet"
    parquet.write_bytes(b"")
    ff_args = postprocess.parse_args(["fairface", str(parquet), "--output", str(tmp_path / "out_f"), "--batch-size", "32", "--mobilenet"])
    assert ff_args.format == "fairface" and ff_args.size == 112 and ff_args.batch_size == 32 and ff_args.mobilenet
    postprocess.validate_args(ff_args)

    bad_ff_args = postprocess.parse_args(["fairface", str(parquet), "--output", str(tmp_path / "out_bad"), "--size", "256"])
    with pytest.raises(ValueError, match="112"):
        postprocess.validate_args(bad_ff_args)


@pytest.mark.parametrize("script_rel", ["tools/profile_model.py", "tools/convert_plsc_face_vit.py"])
def test_tool_scripts_support_direct_execution(script_rel: str) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-B", "-E", str(repo_root / script_rel), "--help"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert "usage:" in result.stdout.lower()
