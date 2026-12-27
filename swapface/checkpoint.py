"""统一检查点信封校验、Branch 加载、Resume 与本地 Recovery 发布。"""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor

from models.discriminator.unet import UNetDiscriminatorSN, migrate_legacy_spectral_norm_state_dict

from .config import resolve_generator_config, resolve_train_config
from .contracts import CHECKPOINT_VERSION, Precision
from .contracts import load_checkpoint_envelope as load_checkpoint_envelope
from .experiment import RunPaths, load_resolved_config, recovery_destination, write_latest
from .training_io import remove_partial

# ArcFace 输入由两级缩放/仿射改为原图直接抗混叠采样，不能静默 resume 旧预处理状态。
TRAINING_SEMANTICS_VERSION = 25


def checkpoint_file_digest(path: Path) -> bytes:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").digest()


def require_training_config(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """严格校验当前 checkpoint 的训练运行时协议。"""
    training_config = checkpoint.get("training_config")
    if not isinstance(training_config, dict):
        raise TypeError("checkpoint.training_config 必须为 dict")

    expected_keys = {"semantics_version", "precision"}
    actual_keys = set(training_config)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        unknown = sorted(actual_keys - expected_keys)
        raise ValueError(f"checkpoint.training_config 不是当前协议：missing={missing}, unknown={unknown}")

    semantics_version = training_config["semantics_version"]
    if not isinstance(semantics_version, int) or isinstance(semantics_version, bool):
        raise TypeError("checkpoint.training_config.semantics_version 必须为 int")
    if semantics_version != TRAINING_SEMANTICS_VERSION:
        raise ValueError(f"训练语义版本不匹配：checkpoint={semantics_version}, current={TRAINING_SEMANTICS_VERSION}")

    precision = training_config["precision"]
    if not isinstance(precision, str):
        raise TypeError("checkpoint.training_config.precision 必须为 str")
    if precision not in {item.value for item in Precision}:
        raise ValueError(f"checkpoint.training_config.precision 无效：{precision!r}")

    return training_config


def validate_checkpoint_identity_providers(
    checkpoint: Mapping[str, Any],
    *,
    generator_provider: str | None,
    identity_loss_provider: str,
    checkpoint_mode: Literal["resume", "branch"],
) -> None:
    """Only an actual Resume needs to preserve the checkpoint's identity providers."""
    if checkpoint_mode != "resume":
        return
    providers = checkpoint["identity_encoders"]
    if generator_provider is not None and providers["generator"] != generator_provider:
        raise ValueError("checkpoint generator identity provider mismatch")
    if providers["identity_loss"] != identity_loss_provider:
        raise ValueError("checkpoint identity loss provider mismatch")


def branch_generator_state(checkpoint: Mapping[str, Any]) -> Mapping[str, Tensor]:
    """Prefer training weights; also accept exported/EMA-only or raw state dicts."""
    training = checkpoint.get("training_state")
    if isinstance(training, Mapping) and isinstance(training.get("net_g"), Mapping):
        return training["net_g"]
    generator = checkpoint.get("net_g")
    if isinstance(generator, Mapping) and isinstance(generator.get("state_dict"), Mapping):
        return generator["state_dict"]
    if checkpoint and all(isinstance(key, str) and isinstance(value, Tensor) for key, value in checkpoint.items()):
        return checkpoint
    raise ValueError("Branch checkpoint does not contain loadable Generator weights")


def branch_discriminator_state(checkpoint: Mapping[str, Any]) -> Mapping[str, Tensor] | None:
    discriminator = checkpoint.get("net_d")
    if isinstance(discriminator, Mapping) and isinstance(discriminator.get("state_dict"), Mapping):
        return discriminator["state_dict"]
    return None


def state_dict_shapes_match(model: torch.nn.Module, weights: Mapping[str, Tensor]) -> bool:
    """Check strict-load keys/shapes before copying any checkpoint tensors."""
    candidate = migrate_legacy_spectral_norm_state_dict(weights) if isinstance(model, UNetDiscriminatorSN) else weights
    expected = model.state_dict()
    return expected.keys() == candidate.keys() and all(
        isinstance(candidate[key], Tensor) and expected[key].shape == candidate[key].shape
        for key in expected
    )


def branch_checkpoint_step(checkpoint: Mapping[str, Any]) -> int:
    step = checkpoint.get("step", 0)
    return step if type(step) is int and step >= 0 else 0


def canonical_generator_config(config: Mapping[str, Any]) -> dict[str, Any]:
    if "type" not in config:
        raise ValueError("Generator checkpoint missing type")
    return resolve_generator_config({"generator": dict(config)})


def load_run_config(paths: RunPaths) -> dict[str, Any]:
    resolved = load_resolved_config(paths)
    if resolve_train_config(resolved) != resolved:
        raise ValueError("run resolved config is not canonical")
    return resolved


def load_branch_checkpoint(checkpoint_path: Path, *, reset_discriminator: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    """Branch uses actual state-dict loading rather than checkpoint metadata equality."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Branch checkpoint must be a state dictionary")
    branch_generator_state(checkpoint)
    run = checkpoint.get("run")
    run_info = run if isinstance(run, Mapping) else {}
    parent = {
        "run_id": run_info.get("id"),
        "checkpoint": checkpoint_path.name,
        "step": branch_checkpoint_step(checkpoint),
        "config_sha256": run_info.get("config_sha256"),
        "branch_mode": "inherit",
        "generator": "inherit",
        "discriminator": "reset" if reset_discriminator else "auto",
    }
    return dict(checkpoint), parent


def validate_recovery_payload(checkpoint: Any, *, run_id: str, allowed_hashes: tuple[str, ...]) -> None:
    if not isinstance(checkpoint, dict) or checkpoint.get("version") != CHECKPOINT_VERSION:
        raise ValueError("invalid recovery checkpoint version")
    info = checkpoint.get("run")
    if not isinstance(info, Mapping) or info.get("id") != run_id or info.get("config_sha256") not in allowed_hashes:
        raise ValueError("recovery checkpoint does not match run ID/config history")
    require_training_config(checkpoint)
    state = checkpoint.get("training_state")
    required = {"net_g", "optim_g", "optim_d", "scaler_g", "scaler_d", "lr_scheduler_g", "lr_scheduler_d"}
    if not isinstance(state, Mapping) or not required <= set(state):
        raise ValueError("recovery checkpoint missing full training state")
    if type(checkpoint.get("step")) is not int or checkpoint["step"] <= 0:
        raise ValueError("recovery checkpoint step must be positive")


def prepare_recovery_checkpoint(
    paths: RunPaths,
    source: Path,
    *,
    run_id: str,
    allowed_hashes: tuple[str, ...],
) -> tuple[dict[str, Any], bytes]:
    """仅接受完整、属于当前 Run 的恢复状态；不在校验阶段修改 latest。"""
    with source.open("rb") as handle:
        before = os.fstat(handle.fileno())
        checkpoint = torch.load(handle, map_location="cpu", weights_only=False)
        handle.seek(0)
        digest = hashlib.file_digest(handle, "sha256").digest()
        after = os.fstat(handle.fileno())
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError("recovery checkpoint changed while validating")
    validate_recovery_payload(checkpoint, run_id=run_id, allowed_hashes=allowed_hashes)
    destination = recovery_destination(paths, checkpoint.get("step"))
    if destination.exists() and checkpoint_file_digest(destination) != digest:
        raise FileExistsError(f"recovery destination contains a different checkpoint: {destination}")
    return checkpoint, digest


def publish_recovery_checkpoint(paths: RunPaths, source: Path, step: int, digest: bytes) -> Path:
    """在 Trainer 已成功恢复完整状态且持有 RunLock 后，原子发布完整文件及 latest。"""
    destination = recovery_destination(paths, step)
    if destination.exists():
        if checkpoint_file_digest(destination) != digest:
            raise FileExistsError(f"recovery destination contains a different checkpoint: {destination}")
    else:
        fd, name = tempfile.mkstemp(prefix=".recover-", suffix=".pth.tmp", dir=paths.checkpoints)
        temporary = Path(name)
        try:
            copied = hashlib.sha256()
            with os.fdopen(fd, "wb") as output, source.open("rb") as input_file:
                while chunk := input_file.read(4 * 1024 * 1024):
                    copied.update(chunk)
                    output.write(chunk)
            if copied.digest() != digest:
                raise ValueError("recovery checkpoint changed before publication")
            temporary.replace(destination)
        finally:
            remove_partial(temporary)
    write_latest(paths, destination)
    print(f"Recovered checkpoint: {destination}")
    return destination
