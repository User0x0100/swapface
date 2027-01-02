"""Phase 3 regression tests: PIL preview, SIGTERM graceful stop, train subcommands, r1_matmul guards, batch types."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from models.discriminator import UNetDiscriminatorSN
from models.fir import FIRBlur
from models.generator.inswapper import IDInject
from models.generator.stylegan2 import EqualConv2d
from swapface.dataloader_common import TrainingBatch
from swapface.preview import SAMPLE_LABEL_WIDTH, render_sample_row_rgb
from swapface.r1_matmul import make_r1_matmul_discriminator
from swapface.train import StepBatch, _run_with_signal_handling, build_parser


def test_render_sample_row_rgb_uses_pillow_without_cv2() -> None:
    images = torch.linspace(-1.0, 1.0, 2 * 3 * 16 * 16).reshape(2, 3, 16, 16)
    row = render_sample_row_rgb(images, "LINE 1\nLINE 2", nrow=2)
    assert row.dtype == np.uint8
    assert row.ndim == 3 and row.shape[2] == 3
    assert row.shape[1] > SAMPLE_LABEL_WIDTH

    script = (
        "import builtins\n"
        "real_import = builtins.__import__\n"
        "def guard(name, *a, **kw):\n"
        "    if name == 'cv2' or name.startswith('cv2.'):\n"
        "        raise ModuleNotFoundError(name)\n"
        "    return real_import(name, *a, **kw)\n"
        "builtins.__import__ = guard\n"
        "import torch\n"
        "from swapface.preview import render_sample_row_rgb\n"
        "out = render_sample_row_rgb(torch.zeros(1, 3, 16, 16), 'TEST', nrow=1)\n"
        "assert out.shape[2] == 3\n"
    )
    subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1], check=True, timeout=60)


def test_train_cli_subcommands_parse_cleanly() -> None:
    parser = build_parser()
    new_args = parser.parse_args(["new", "--config", "a.toml", "--name", "exp"])
    assert new_args.command == "new" and new_args.name == "exp"

    resume_args = parser.parse_args(["resume", "runs/r1", "--compile-mode", "default", "--compile-module", "false"])
    assert resume_args.command == "resume" and resume_args.compile_mode == "default"

    branch_args = parser.parse_args(["branch", "--from", "a.pth", "--config", "c.toml", "--reset-discriminator", "--step", "5"])
    assert branch_args.command == "branch" and branch_args.reset_discriminator and branch_args.step == 5

    recover_args = parser.parse_args(["recover", "runs/r1", "--checkpoint", "local.pth"])
    assert recover_args.command == "recover"


def test_train_cli_emits_info_on_first_signal(tmp_path, monkeypatch, caplog) -> None:
    import swapface.train as training

    class FakeTrainer:
        def __init__(self, *args, **kwargs):
            pass

        def train(self):
            signal.raise_signal(signal.SIGTERM)

        def request_stop(self):
            pass

        def close_logs(self):
            pass

    caplog.set_level(logging.INFO, logger=training.__name__)
    training._LOG.setLevel(logging.WARNING)
    monkeypatch.setattr(training, "_configure_training_runtime", lambda: None)
    monkeypatch.setattr(training, "Trainer", FakeTrainer)
    monkeypatch.setattr(sys, "argv", ["swapface.train", "new", "--runs-root", str(tmp_path)])
    training.main()
    assert "收到 SIGTERM" in caplog.text


def test_sigterm_triggers_graceful_stop_and_restores_handler() -> None:
    prev_term = signal.getsignal(signal.SIGTERM)
    stopped = False

    class FakeTrainer:
        def request_stop(self) -> None:
            nonlocal stopped
            stopped = True

        def train(self) -> None:
            os.kill(os.getpid(), signal.SIGTERM)
            assert stopped

    _run_with_signal_handling(FakeTrainer())  # type: ignore[arg-type]
    assert stopped
    assert signal.getsignal(signal.SIGTERM) == prev_term


def test_r1_matmul_rejects_grouped_or_non_zero_padding_conv() -> None:
    with pytest.raises(ValueError, match="groups=1"):
        make_r1_matmul_discriminator(nn.Conv2d(4, 4, 3, padding=1, groups=2))
    with pytest.raises(ValueError, match="padding_mode"):
        make_r1_matmul_discriminator(nn.Conv2d(4, 4, 3, padding=1, padding_mode="reflect"))
    with pytest.raises(ValueError, match="padding"):
        make_r1_matmul_discriminator(nn.Conv2d(4, 4, 3, padding="same"))


def test_r1_matmul_shares_buffers_including_spectral_norm() -> None:
    disc = UNetDiscriminatorSN(num_in_ch=3, num_feat=8, skip_connection=True)
    r1_disc = make_r1_matmul_discriminator(disc)
    for (name_a, buf_a), (name_b, buf_b) in zip(disc.named_buffers(), r1_disc.named_buffers(), strict=True):
        assert name_a == name_b
        assert buf_a is buf_b


def test_inference_import_does_not_pull_training_stack() -> None:
    script = (
        "import builtins\n"
        "blocked = ('pydantic', 'tensorboard', 'swapface.training_io', 'swapface.config', 'swapface.experiment')\n"
        "real_import = builtins.__import__\n"
        "def guard(name, *a, **kw):\n"
        "    if any(name == b or name.startswith(b + '.') for b in blocked):\n"
        "        raise ModuleNotFoundError(name)\n"
        "    return real_import(name, *a, **kw)\n"
        "builtins.__import__ = guard\n"
        "import swapface.inference\n"
    )
    subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1], check=True, timeout=60)


def test_id_inject_triggers_film_hooks_and_equal_conv_respects_blur_kernel() -> None:
    block = IDInject(channels=8, w_dim=16)
    fired: list[str] = []
    block.film0.register_forward_hook(lambda *_: fired.append("film0"))
    block.film1.register_forward_hook(lambda *_: fired.append("film1"))
    block(torch.randn(1, 8, 8, 8), torch.randn(1, 16))
    assert fired == ["film0", "film1"]

    conv = EqualConv2d(4, 4, 3, downsample=True, blur_kernel=(1, 2, 1))
    assert isinstance(conv.blur, FIRBlur)
    assert conv.blur.get_buffer("kernel").shape == (3, 3)


def test_batch_namedtuples_support_both_unpacking_and_attributes() -> None:
    tensors = [torch.zeros(1) for _ in range(6)]
    tb = TrainingBatch(*tensors)
    assert len(tb) == 6 and tb.src is tensors[0] and tb.identity_faces is tensors[5]
    sb = StepBatch(*tensors, None, None, None)
    assert len(sb) == 10 and sb.gate is None and sb.region_mask is None and sb.training_batch == tb
