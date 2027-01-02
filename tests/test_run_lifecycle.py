"""Single-stage run creation, frozen config, latest, resume and branch integration."""

import copy
import json
import stat
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from swapface.config import load_train_config, resolve_train_config
from swapface.experiment import (
    RESOLVED_CONFIG_FORMAT_VERSION,
    RUN_CONFIG_FILE,
    RunLock,
    RunPaths,
    atomic_write_json,
    config_sha256,
    create_run,
    load_metadata,
    load_resolved_config,
    resolve_branch_target,
    resolve_resume_target,
    update_metadata,
    write_latest,
)
from swapface.train import _load_run_config


@pytest.fixture
def prepared_run(tmp_path: Path) -> tuple[RunPaths, dict]:
    source = tmp_path / "train.toml"
    original = Path(__file__).parents[1] / "experiments/train.toml"
    source.write_bytes(original.read_bytes())
    canonical = load_train_config(source)
    run = create_run(tmp_path / "runs", source, canonical, name="single-stage")
    return run, canonical


def test_run_freezes_source_and_canonical_config(prepared_run):
    paths, canonical = prepared_run
    assert paths.config.name == RUN_CONFIG_FILE
    assert paths.config.read_text() == (Path(__file__).parents[1] / "experiments/train.toml").read_text()
    assert load_resolved_config(paths) == canonical
    assert _load_run_config(paths) == canonical
    assert config_sha256(canonical) == load_metadata(paths)["config_sha256"]
    assert json.loads(paths.resolved_config.read_text())["format_version"] == RESOLVED_CONFIG_FORMAT_VERSION
    assert load_metadata(paths)["status"] == "created"
    assert {"checkpoints", "samples", "tensorboard"} <= {p.name for p in paths.root.iterdir()}
    update_metadata(paths, status="running")
    assert load_metadata(paths)["status"] == "running"
    update_metadata(paths, status="interrupted")
    assert load_metadata(paths)["status"] == "interrupted"


def test_run_config_hash_and_canonical_validation(prepared_run):
    paths, canonical = prepared_run
    changed = copy.deepcopy(canonical)
    changed["generator"]["skip_layers"] = [0]
    paths.resolved_config.write_text(json.dumps({"format_version": RESOLVED_CONFIG_FORMAT_VERSION, "config": changed}))
    with pytest.raises(ValueError, match="resolved config 已被修改"):
        load_resolved_config(paths)

    paths.resolved_config.write_text(json.dumps({"format_version": RESOLVED_CONFIG_FORMAT_VERSION, "config": canonical}))
    assert _load_run_config(paths) == canonical
    unc = copy.deepcopy(canonical)
    unc["generator"].pop("skip_layers")
    paths.resolved_config.write_text(json.dumps({"format_version": RESOLVED_CONFIG_FORMAT_VERSION, "config": unc}))
    metadata = load_metadata(paths)
    metadata["config_sha256"] = config_sha256(unc)
    paths.metadata.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="canonical"):
        _load_run_config(paths)


def test_run_ids_are_unique_and_parent_is_recorded(tmp_path):
    source = Path(__file__).parents[1] / "experiments/train.toml"
    canonical = load_train_config(source)
    with patch("swapface.experiment.datetime") as clock:
        clock.now.return_value = datetime(2026, 1, 15, 12, 0, 0)
        paths = create_run(tmp_path, source, canonical, name="single-stage")
        second = create_run(tmp_path, paths.config, canonical, name="single-stage", parent={"run_id": paths.root.name})
    assert second.root.name == f"{paths.root.name}-02"
    assert load_metadata(second)["parent"]["run_id"] == paths.root.name
    assert load_resolved_config(second) == canonical


def test_latest_resume_rejects_historical_checkpoint(prepared_run):
    paths, _ = prepared_run
    first = paths.checkpoints / "step_000000010.pth"
    second = paths.checkpoints / "step_000000020.pth"
    first.write_bytes(b"stub-checkpoint-one")
    second.write_bytes(b"stub-checkpoint-two")
    write_latest(paths, second)
    assert resolve_resume_target(paths.root) == (paths, second)
    assert resolve_resume_target(second) == (paths, second)
    assert resolve_branch_target(paths.root) == second
    assert resolve_branch_target(first) == first
    with pytest.raises(ValueError, match="latest"):
        resolve_resume_target(first)
    with pytest.raises(ValueError, match="resume checkpoint"):
        resolve_resume_target(paths.config)
    write_latest(paths, first)
    assert resolve_resume_target(paths.root) == (paths, second)
    with pytest.raises(ValueError, match="latest"):
        resolve_resume_target(first)
    assert resolve_branch_target(paths.root) == first


def test_missing_latest_checkpoint_fails_before_resume(prepared_run):
    paths, _ = prepared_run
    with pytest.raises(FileNotFoundError):
        resolve_resume_target(paths.root)
    missing = paths.checkpoints / "step_000000042.pth"
    write_latest(paths, missing)
    with pytest.raises(FileNotFoundError, match="latest checkpoint"):
        resolve_resume_target(paths.root)
    with pytest.raises(FileNotFoundError):
        resolve_branch_target(paths.root)


def test_run_lock_blocks_second_writer(prepared_run):
    paths, _ = prepared_run
    with RunLock(paths), pytest.raises(RuntimeError, match="占用"), RunLock(paths):
        pass
    with RunLock(paths):
        assert paths.root.joinpath(".run.lock").is_file()


def test_no_implicit_channel_field_and_generator_identity_dimension_stays_configurable():
    cfg = load_train_config(Path(__file__).parents[1] / "experiments/train.toml")
    assert "img_channels" not in cfg["generator"]
    assert "img_channels" not in cfg["discriminator"]
    cfg["generator"]["id_dim"] = 256  # Deliberately NOT restricted by config normalization.
    normalized = resolve_train_config(cfg)
    assert normalized["generator"]["id_dim"] == 256
    assert normalized == resolve_train_config(normalized)
    from models.generator import Generator

    with pytest.raises(TypeError, match="img_channels"):
        Generator(img_channels=4)
    for part in ("generator", "discriminator"):
        bad = copy.deepcopy(cfg)
        bad[part]["img_channels"] = 3
        with pytest.raises(ValueError, match="img_channels"):
            resolve_train_config(bad)


def test_resume_compile_options_persist_in_metadata_and_keep_config_toml_frozen(prepared_run):
    from swapface.experiment import update_run_train_options

    paths, canonical = prepared_run
    original_toml = paths.config.read_bytes()
    original_hash = config_sha256(canonical)
    changed = copy.deepcopy(canonical)
    changed['train'].update(compile_mode='reduce-overhead', compile_module=False)
    update_run_train_options(paths, changed, {'compile_mode': 'reduce-overhead', 'compile_module': False})

    assert paths.config.read_bytes() == original_toml
    assert load_resolved_config(paths) == changed
    assert load_metadata(paths)['prior_config_sha256'] == [original_hash]
    assert load_metadata(paths)['config_sha256'] == config_sha256(changed)
    assert load_metadata(paths)['train_overrides'] == {'compile_mode': 'reduce-overhead', 'compile_module': False}

    newer = copy.deepcopy(changed)
    newer['train']['compile_mode'] = 'default'
    update_run_train_options(paths, newer, {'compile_mode': 'default'})
    assert paths.config.read_bytes() == original_toml
    assert load_metadata(paths)['prior_config_sha256'] == [original_hash, config_sha256(changed)]
    assert load_metadata(paths)['train_overrides'] == {'compile_mode': 'default', 'compile_module': False}
    assert load_resolved_config(paths) == newer


def test_resume_compile_override_cli_persists_only_after_trainer_load(prepared_run, monkeypatch):
    import swapface.train as training

    paths, original = prepared_run
    checkpoint = paths.checkpoints / 'step_000000010.pth'
    checkpoint.write_bytes(b'test-checkpoint')
    write_latest(paths, checkpoint)
    original_hash = config_sha256(original)
    calls = []

    class FakeTrainer:
        def __init__(self, cfg, **kwargs):
            assert kwargs['checkpoint_path'] == checkpoint
            assert original_hash in kwargs['allowed_resume_config_hashes']
            assert kwargs['run_id'] == paths.root.name
            calls.append((cfg['train'].copy(), kwargs['resolved_config_sha256']))

        def train(self):
            pass

        def close_logs(self):
            pass

    monkeypatch.setattr(training, '_configure_training_runtime', lambda: None)
    monkeypatch.setattr(training, 'Trainer', FakeTrainer)
    monkeypatch.setattr(sys, 'argv', ['swapface.train', 'resume', str(paths.root),
                                    '--compile-mode', 'default', '--compile-module', 'false'])
    training.main()
    assert calls[-1][0]['compile_mode'] == 'default'
    assert calls[-1][0]['compile_module'] is False
    assert calls[-1][1] == load_metadata(paths)['config_sha256']
    assert load_metadata(paths)['train_overrides'] == {'compile_mode': 'default', 'compile_module': False}
    assert original_hash in load_metadata(paths)['prior_config_sha256']

    # A later resume without overrides must still accept a checkpoint with the original hash.
    monkeypatch.setattr(sys, 'argv', ['swapface.train', 'resume', str(paths.root)])
    training.main()
    assert calls[-1][0]['compile_mode'] == 'default'
    assert calls[-1][0]['compile_module'] is False
    assert len(load_metadata(paths)['prior_config_sha256']) == 1

    class FailedTrainer:
        def __init__(self, *_args, **_kwargs):
            raise ValueError('invalid checkpoint')

    monkeypatch.setattr(training, 'Trainer', FailedTrainer)
    before = (paths.config.read_bytes(), paths.resolved_config.read_bytes(), load_metadata(paths)['config_sha256'])
    monkeypatch.setattr(sys, 'argv', ['swapface.train', 'resume', str(paths.root), '--compile-mode', 'max-autotune'])
    with pytest.raises(ValueError, match='invalid checkpoint'):
        training.main()
    after = (paths.config.read_bytes(), paths.resolved_config.read_bytes(), load_metadata(paths)['config_sha256'])
    assert before == after


@pytest.mark.parametrize('args', [
    ['new', '--compile-module', 'true'],
    ['new', '--compile-mode', 'default'],
    ['branch', '--from', 'anything.pth', '--config', 'anything.toml', '--compile-module', 'false'],
])
def test_compile_overrides_rejected_outside_resume(monkeypatch, capsys, args):
    import swapface.train as training

    monkeypatch.setattr(training, '_configure_training_runtime', lambda: None)
    monkeypatch.setattr(sys, 'argv', ['swapface.train', *args])
    with pytest.raises(SystemExit) as exc:
        training.main()
    assert exc.value.code == 2
    assert 'unrecognized arguments' in capsys.readouterr().err


def recovery_payload(paths, resolved, step=20):
    import torch

    from swapface.contracts import CHECKPOINT_VERSION
    from swapface.train import TRAINING_SEMANTICS_VERSION

    return {
        "version": CHECKPOINT_VERSION,
        "step": step,
        "run": {"id": paths.root.name, "config_sha256": config_sha256(resolved)},
        "training_config": {"semantics_version": TRAINING_SEMANTICS_VERSION, "precision": "fp32"},
        "training_state": {
            "net_g": {"weight": torch.tensor([1.])},
            "optim_g": {"state": {"step": 20}},
            "optim_d": {"state": {"step": 20}},
            "scaler_g": None, "scaler_d": None, "lr_scheduler_g": None, "lr_scheduler_d": None,
        },
    }


def test_recovery_cli_publishes_only_after_resume_validation(prepared_run, monkeypatch, tmp_path):
    import torch

    import swapface.train as training
    from swapface.experiment import read_json

    paths, resolved = prepared_run
    recovery = tmp_path / "recovery.pth"
    checkpoint = recovery_payload(paths, resolved)
    torch.save(checkpoint, recovery)
    old = paths.checkpoints / "step_000000010.pth"
    old.write_bytes(b"old checkpoint")
    write_latest(paths, old)
    args = ["swapface.train", "recover", str(paths.root), "--checkpoint", str(recovery)]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(training, "_configure_training_runtime", lambda: None)

    class FailedTrainer:
        def __init__(self, cfg, **kwargs):
            assert kwargs["checkpoint_mode"] == "resume"
            assert kwargs["preloaded_checkpoint"]["training_state"]["optim_g"]["state"]["step"] == 20
            assert read_json(paths.latest)["checkpoint"] == old.name
            raise ValueError("resume validation failed")

    monkeypatch.setattr(training, "Trainer", FailedTrainer)
    with pytest.raises(ValueError, match="resume validation failed"):
        training.main()
    assert read_json(paths.latest)["checkpoint"] == old.name
    target = paths.checkpoints / "step_000000020.pth"
    assert not target.exists()

    class ValidTrainer:
        def __init__(self, cfg, **kwargs):
            assert kwargs["checkpoint_mode"] == "resume"
            assert kwargs["preloaded_checkpoint"]["training_state"]["optim_d"]["state"]["step"] == 20
            assert kwargs["run_id"] == paths.root.name

        def train(self):
            assert read_json(paths.latest)["checkpoint"] == target.name
            assert recovery.read_bytes() == target.read_bytes()

        def close_logs(self):
            return True

    monkeypatch.setattr(training, "Trainer", ValidTrainer)
    training.main()
    assert resolve_resume_target(paths.root) == (paths, target)
    # Publication is idempotent when retrying with the same immutable recovery file.
    training.main()
    assert recovery.read_bytes() == target.read_bytes()


@pytest.mark.parametrize("case", ["bad_id", "bad_hash", "old", "missing_state", "conflict"])
def test_recovery_rejects_invalid_or_older_checkpoint(prepared_run, tmp_path, case):
    import torch

    from swapface.experiment import read_json
    from swapface.train import _prepare_recovery_checkpoint

    paths, resolved = prepared_run
    old = paths.checkpoints / "step_000000010.pth"
    old.write_bytes(b"older")
    write_latest(paths, old)
    candidate = recovery_payload(paths, resolved, step=9 if case == "old" else 20)
    if case == "bad_id":
        candidate["run"]["id"] = "foreign"
    if case == "bad_hash":
        candidate["run"]["config_sha256"] = "foreign-hash"
    if case == "missing_state":
        del candidate["training_state"]["optim_d"]
    if case == "conflict":
        (paths.checkpoints / "step_000000020.pth").write_bytes(b"different")
    source = tmp_path / "recovery.pth"
    torch.save(candidate, source)
    with RunLock(paths), pytest.raises((ValueError, FileExistsError)):
        _prepare_recovery_checkpoint(paths, source, run_id=paths.root.name,
                                     allowed_hashes=(config_sha256(resolved),))
    assert read_json(paths.latest)["checkpoint"] == old.name


def test_recover_initial_checkpoint_and_reject_tampered_source(prepared_run, tmp_path):
    import torch

    from swapface.train import _prepare_recovery_checkpoint, _publish_recovery_checkpoint

    paths, resolved = prepared_run
    source = tmp_path / "recovery.pth"
    torch.save(recovery_payload(paths, resolved), source)
    with RunLock(paths):
        checkpoint, digest = _prepare_recovery_checkpoint(paths, source, run_id=paths.root.name, allowed_hashes=(config_sha256(resolved),))
        source.write_bytes(b"changed")
        with pytest.raises(ValueError, match="changed before publication"):
            _publish_recovery_checkpoint(paths, source, checkpoint["step"], digest)
        assert not paths.latest.exists()
        assert not list(paths.checkpoints.iterdir())
        # First checkpoint can also recover an invalid latest pointer.
        paths.latest.write_text("{invalid")
        torch.save(checkpoint, source)
        checkpoint, digest = _prepare_recovery_checkpoint(paths, source, run_id=paths.root.name, allowed_hashes=(config_sha256(resolved),))
        target = _publish_recovery_checkpoint(paths, source, checkpoint["step"], digest)
    assert resolve_resume_target(paths.root) == (paths, target)


@pytest.mark.parametrize("pointer", ["stale", "missing", "invalid"])
def test_normal_resume_repairs_latest_only_after_validation(prepared_run, monkeypatch, pointer):
    import torch

    import swapface.train as training
    from swapface.experiment import read_json

    paths, resolved = prepared_run
    old = paths.checkpoints / "step_000000010.pth"
    new = paths.checkpoints / "step_000000020.pth"
    torch.save(recovery_payload(paths, resolved, step=10), old)
    torch.save(recovery_payload(paths, resolved), new)
    if pointer == "stale":
        write_latest(paths, old)
    elif pointer == "invalid":
        paths.latest.write_text("{bad json")
    # Partial temporary files must never be selected.
    (paths.checkpoints / "step_000000030.pth.tmp").write_bytes(b"partial")
    before = paths.latest.read_bytes() if paths.latest.exists() else None

    def assert_unchanged():
        assert (paths.latest.read_bytes() if paths.latest.exists() else None) == before

    class FailedTrainer:
        def __init__(self, cfg, **kwargs):
            assert kwargs["checkpoint_path"] == new
            assert kwargs["preloaded_checkpoint"]["step"] == 20
            assert_unchanged()
            raise ValueError("invalid training state")

    monkeypatch.setattr(training, "_configure_training_runtime", lambda: None)
    monkeypatch.setattr(sys, "argv", ["swapface.train", "resume", str(paths.root)])
    monkeypatch.setattr(training, "Trainer", FailedTrainer)
    with pytest.raises(ValueError, match="invalid training state"):
        training.main()
    assert_unchanged()

    class ValidTrainer:
        def __init__(self, cfg, **kwargs):
            assert kwargs["preloaded_checkpoint"]["step"] == 20
            assert_unchanged()

        def train(self):
            assert read_json(paths.latest)["checkpoint"] == new.name

        def close_logs(self):
            return True

    monkeypatch.setattr(training, "Trainer", ValidTrainer)
    original = new.read_bytes()
    training.main()
    assert new.read_bytes() == original
    assert read_json(paths.latest)["checkpoint"] == new.name


@pytest.mark.parametrize("case", ["wrong_step", "foreign_run", "missing_state"])
def test_normal_resume_rejects_invalid_newer_checkpoint(prepared_run, monkeypatch, case):
    import torch

    import swapface.train as training
    from swapface.experiment import read_json

    paths, resolved = prepared_run
    old = paths.checkpoints / "step_000000010.pth"
    new = paths.checkpoints / "step_000000020.pth"
    old.write_bytes(b"old")
    write_latest(paths, old)
    payload = recovery_payload(paths, resolved)
    if case == "wrong_step":
        payload["step"] = 19
    elif case == "foreign_run":
        payload["run"]["id"] = "foreign"
    else:
        del payload["training_state"]["optim_d"]
    torch.save(payload, new)
    monkeypatch.setattr(training, "_configure_training_runtime", lambda: None)
    monkeypatch.setattr(sys, "argv", ["swapface.train", "resume", str(paths.root)])
    monkeypatch.setattr(training, "Trainer", lambda *a, **k: pytest.fail("invalid checkpoint reached Trainer"))
    with pytest.raises(ValueError):
        training.main()
    assert read_json(paths.latest)["checkpoint"] == old.name
    assert new.exists()


def test_failed_override_rolls_back_and_skips_exit_checkpoint(prepared_run, monkeypatch):
    import swapface.train as training

    paths, original = prepared_run
    checkpoint = paths.checkpoints / "step_000000010.pth"
    checkpoint.write_bytes(b"test-checkpoint")
    write_latest(paths, checkpoint)
    value = str(not original["train"]["compile_module"]).lower()
    monkeypatch.setattr(sys, "argv", ["swapface.train", "resume", str(paths.root), "--compile-module", value])
    with (
        patch.object(training, "_configure_training_runtime"),
        patch.object(training, "Trainer"),
        patch.object(training, "_save_exit_checkpoint") as save_exit,
        patch("swapface.experiment.update_metadata", side_effect=OSError("metadata unavailable")),
        pytest.raises(OSError, match="metadata unavailable"),
    ):
        training.main()
    save_exit.assert_not_called()
    assert load_resolved_config(paths) == original
    assert "train_overrides" not in load_metadata(paths)


@pytest.mark.parametrize("committed", [False, True])
def test_resume_recovers_interrupted_config_transaction(prepared_run, committed):
    from swapface import experiment

    paths, original = prepared_run
    changed = copy.deepcopy(original)
    updates = {"compile_module": not original["train"]["compile_module"]}
    changed["train"].update(updates)

    paths.resolved_config.chmod(0o600)

    def interrupt(*args, **kwargs):
        if committed:
            update_metadata(*args, **kwargs)
        raise KeyboardInterrupt

    with (
        patch.object(experiment, "update_metadata", side_effect=interrupt),
        patch.object(experiment, "_recover_config_update"),  # Simulate process death before cleanup.
        pytest.raises(KeyboardInterrupt),
    ):
        experiment.update_run_train_options(paths, changed, updates)
    journal = paths.root / ".config.rollback.json"
    assert stat.S_IMODE(journal.stat().st_mode) == 0o600
    with RunLock(paths):
        assert stat.S_IMODE(paths.resolved_config.stat().st_mode) == 0o600
        assert load_resolved_config(paths) == (changed if committed else original)
        assert load_metadata(paths).get("train_overrides", {}) == (updates if committed else {})
        assert not (paths.root / ".config.rollback.json").exists()


def test_pending_rollback_rejects_unrelated_config_edit(prepared_run):
    paths, original = prepared_run
    changed = copy.deepcopy(original)
    changed["train"]["compile_module"] = not original["train"]["compile_module"]
    journal = paths.root / ".config.rollback.json"
    journal.write_text(json.dumps({"previous": original, "new_hash": config_sha256(changed)}))
    changed["train"]["compile_mode"] = "unexpected"
    paths.resolved_config.write_text(json.dumps({"format_version": RESOLVED_CONFIG_FORMAT_VERSION, "config": changed}))
    with pytest.raises(ValueError, match="已被修改"), RunLock(paths):
        pytest.fail("unexpected config accepted")
    assert journal.exists()
    assert json.loads(paths.resolved_config.read_text())["config"] == changed


def test_new_run_file_respects_umask(tmp_path):
    target = tmp_path / "latest.json"
    script = """
import sys
from pathlib import Path
from swapface.experiment import atomic_write_json

atomic_write_json(Path(sys.argv[1]), {})
"""
    subprocess.run(
        [sys.executable, "-c", script, str(target)],
        cwd=Path(__file__).parents[1], umask=0o027, check=True,
    )
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


@pytest.mark.parametrize("mode", [0o600, 0o640, 0o664])
def test_atomic_update_preserves_permissions(prepared_run, mode):
    paths, _ = prepared_run
    paths.metadata.chmod(mode)
    update_metadata(paths, status="running")
    assert stat.S_IMODE(paths.metadata.stat().st_mode) == mode
    assert load_metadata(paths)["status"] == "running"


def test_atomic_permission_failure_leaves_original_intact(tmp_path):
    target = tmp_path / "metadata.json"
    target.write_text("{}")
    target.chmod(0o640)
    with patch("swapface.experiment.os.fchmod", side_effect=PermissionError), pytest.raises(PermissionError):
        atomic_write_json(target, {"status": "running"})
    assert target.read_text() == "{}"
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert list(tmp_path.iterdir()) == [target]
