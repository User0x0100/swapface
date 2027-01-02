"""训练配置日志格式化测试。"""

from __future__ import annotations

import copy
import logging
from pathlib import Path

import pytest

import swapface.train as training
from swapface.config import _MAX_INLINE_WIDTH, format_train_config, load_train_config, resolve_train_config


def test_format_train_config_default_toml() -> None:
    cfg = load_train_config(Path(__file__).parents[1] / "experiments/train.toml")
    snapshot = copy.deepcopy(cfg)

    rendered = format_train_config(cfg)

    assert cfg == snapshot
    assert "[train]" in rendered
    assert "[generator]" in rendered
    assert "[discriminator]" in rendered
    assert "[loss]" in rendered
    assert "[data]" in rendered
    # 模型配置排在可能很长的数据集列表之前
    assert rendered.index("[generator]") < rendered.index("[data]")
    assert rendered.index("[discriminator]") < rendered.index("[data]")
    # 判别器 type 置顶
    disc_block = rendered.split("[discriminator]\n", 1)[1].split("\n\n", 1)[0]
    assert disc_block.splitlines()[0].strip().startswith("type")
    # 启用/关闭的损失和 scheduler 状态清晰可见
    assert "wfm            : OFF" in rendered
    assert "r1             : ON  | interval=16, gamma=10.0" in rendered
    assert "generator     : none" in rendered
    # 数据集按序号单行展示且带总数
    assert "src (7):" in rendered
    assert "dst (3):" in rendered
    assert "1. /path/to/source_faces" in rendered
    assert "alignment=ffhq" in rendered
    assert "alignment=arcface" in rendered
    # 不含冗余 Python repr 语法与行尾空白
    assert "{'train':" not in rendered
    assert all(line == line.rstrip() for line in rendered.splitlines())


def test_format_train_config_rich_variants_and_wrapping() -> None:
    cfg = resolve_train_config(
        {
            "train": {"batch_size": 8, "precision": "bf16", "compile_module": False},
            "scheduler": {"generator": {"type": "cosine", "t_max": 50000, "min_lr_ratio": 0.05}},
            "loss": {
                "identity": {
                    "provider": "MS1MV3_ARCFACE_R50_FP16",
                    "weight": 10.0,
                    "exclude_parsing_labels": [4, 5, 11, 12, 13],
                    "min_similarity": 0.72,
                    "transition_width": 0.04,
                },
                "region": {"mode": "face"},
                "wfm": {"enable": True},
                "mask": {"weight": 1.0},
            },
            "generator": {"type": "stylegan2", "img_resolution": 512, "mask_enabled": True},
            "discriminator": {"type": "UNET", "base_ch": 64},
            "data": {
                "alignment": "arcface",
                "occlusion": {"prob": 0.25, "assets_dir": ""},
                "src": [
                    {"path": "/data/ffhq_512", "alignment": "ffhq", "adjustment": 0.0},
                    {"path": "/data/vggface2_hq", "alignment": "ffhq", "layout": "identity", "adjustment": 0.5},
                ],
                "dst": [
                    {"path": "/data/vggface2_hq", "alignment": "ffhq", "layout": "identity", "adjustment": 0.0},
                ],
            },
        }
    )

    rendered = format_train_config(cfg)

    assert "generator     : cosine | t_max=50000, min_lr_ratio=0.05" in rendered
    assert "discriminator : none" in rendered
    assert "r1             : OFF" in rendered
    assert "wfm            : ON  | weights={0: 0.5, 1: 1.0, 2: 1.0, 3: 1.0}" in rendered
    assert "region         : mode=face" in rendered
    assert "mask           : weight=1.0" in rendered
    assert 'assets_dir         : ""' in rendered
    assert "layout=identity" in rendered
    # 长 identity 行自动折行，单行不超过 120 字符
    loss_block = rendered.split("[loss]\n", 1)[1].split("\n\n", 1)[0]
    assert all(len(line) <= _MAX_INLINE_WIDTH for line in loss_block.splitlines())


def test_format_train_config_hq_and_extra_keys() -> None:
    cfg = resolve_train_config(
        {
            "train": {"batch_size": 8, "precision": "fp32"},
            "hq": {
                "inswapper_checkpoint": "/checkpoints/inswapper128.pth",
                "input_resolution": 128,
                "img_resolution": 512,
            },
            "data": {
                "src": [{"path": "/data/src"}],
                "dst": [{"path": "/data/dst"}],
            },
        }
    )
    cfg["custom_section"] = {
        "flag": True,
        "feature": {"enable": False, "mode": "experimental"},
        "note": "line1\nline2",
        "items": [{"name": "a", "value": 1}, {}],
    }

    rendered = format_train_config(cfg)

    assert rendered.index("[train]") < rendered.index("[hq]") < rendered.index("[generator]")
    assert "inswapper_checkpoint  : /checkpoints/inswapper128.pth" in rendered
    assert "[custom_section]" in rendered
    assert "flag    : true" in rendered
    # 非 loss 段的 enable=False 不应被折叠，完整保留其余字段
    assert "feature : enable=false, mode=experimental" in rendered
    assert "note    : 'line1\\nline2'" in rendered
    assert "1. name=a, value=1" in rendered
    assert "2. {}" in rendered


def test_format_train_config_edge_cases_outlier_path_and_exact_wrap_width() -> None:
    long_path = "/very/long/mounted/storage/path/for/datasets/high_resolution_faces_v2"
    assert len(long_path) > 60
    cfg = {
        "loss": {
            # 构造前两个 token 拼接后恰好为 120 字符，测试追加折行逗号后不会超过 120 字符
            "custom": {
                "alpha": "a" * 50,
                "beta": "b" * 46,
                "gamma": "tail",
            },
        },
        "data": {
            "src": [
                {"path": "/data/short_a", "alignment": "ffhq", "adjustment": 0.0},
                {"path": "/data/short_bb", "alignment": "arcface", "adjustment": 0.0},
                {"path": long_path, "alignment": "ffhq", "adjustment": 1.0},
            ],
        },
    }

    rendered = format_train_config(cfg)

    # 折行行尾逗号计入宽度上限，任何行都不超过 120 字符
    loss_lines = rendered.split("[loss]\n", 1)[1].split("\n\n", 1)[0].splitlines()
    assert len(loss_lines) >= 2
    assert all(len(line) <= _MAX_INLINE_WIDTH for line in loss_lines)

    # 单条超长路径不会把短路径拉宽到 60 列对齐
    src_lines = rendered.split("src (3):\n", 1)[1].splitlines()
    assert src_lines[0] == "    1. /data/short_a   alignment=ffhq     adjustment=0.0"
    assert src_lines[1] == "    2. /data/short_bb  alignment=arcface  adjustment=0.0"
    assert src_lines[2] == f"    3. {long_path}  alignment=ffhq     adjustment=1.0"


def test_trainer_init_logs_formatted_train_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    cfg = resolve_train_config(
        {
            "train": {"batch_size": 4, "precision": "fp32", "device": "cuda:0"},
            "data": {
                "src": [{"path": "/data/src"}],
                "dst": [{"path": "/data/dst"}],
            },
        }
    )

    class _StopAfterConfigLog(RuntimeError):
        pass

    monkeypatch.setattr(training.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        training.Trainer,
        "_resolve_initial_checkpoint",
        lambda self, **kwargs: (_ for _ in ()).throw(_StopAfterConfigLog()),
    )

    caplog.set_level(logging.INFO, logger=training.__name__)
    with pytest.raises(_StopAfterConfigLog):
        training.Trainer(cfg, run_dir=tmp_path)

    expected = f"训练配置:\n{format_train_config(cfg)}"
    assert any(record.getMessage() == expected for record in caplog.records)
