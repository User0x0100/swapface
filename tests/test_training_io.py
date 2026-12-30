"""训练 I/O 故障隔离：不使用真实远端盘，注入 I/O 故障。"""
from __future__ import annotations

import errno
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
import torch

from swapface import training_io
from swapface.dataloader_common import read_pair_with_retry
from swapface.experiment import RunPaths, read_json
from swapface.training_io import TrainingIO, cpu_checkpoint_snapshot


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert predicate()


class Writer:
    def __init__(self, *_args, **_kwargs):
        self.records = []
        self.closed = False

    def add_scalar(self, key, value, step):
        self.records.append((key, value, step))

    def close(self):
        self.closed = True


def test_checkpoint_snapshot_immutable_and_preserves_metadata():
    live = torch.tensor([1.0, 2.0])
    state = OrderedDict(weight=live)
    state._metadata = {"": {"version": 1}}
    config = {"value": [1, 2]}
    checkpoint = {"step": 4, "net_g": {"state_dict": state, "network_cfg": config},
                  "training_state": {"optim_g": {"state": {0: {"exp_avg": live}}}}}
    snapshot = cpu_checkpoint_snapshot(checkpoint)
    live.add_(5)
    config["value"].append(3)
    state._metadata[""]["version"] = 9
    saved = snapshot["net_g"]["state_dict"]
    torch.testing.assert_close(saved["weight"], torch.tensor([1., 2.]))
    assert saved._metadata == {"": {"version": 1}}
    assert snapshot["net_g"]["network_cfg"] == {"value": [1, 2]}
    assert snapshot["training_state"]["optim_g"]["state"][0]["exp_avg"] is saved["weight"]
    assert saved["weight"].device.type == "cpu"


def test_checkpoint_slot_available_before_write_finishes(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original_save = torch.save

    def slow_save(snapshot, path):
        entered.set()
        assert release.wait(10)
        original_save(snapshot, path)

    monkeypatch.setattr(training_io.torch, "save", slow_save)
    io = TrainingIO(RunPaths.from_root(tmp_path / "run"))
    try:
        assert io.submit_checkpoint({"step": 1})
        assert entered.wait(5)
        assert io.wait_for_checkpoint_slot(timeout=0)
        assert io.submit_checkpoint({"step": 2})
        assert not io.wait_for_checkpoint_slot(timeout=0)
        release.set()
        assert io.wait_for_checkpoint_slot(timeout=5)
    finally:
        release.set()
        assert io.close(timeout=10)
    assert io.last_saved_step == 2
    assert not io.wait_for_checkpoint_slot(timeout=0)


def test_blocked_telemetry_does_not_block_checkpoint(tmp_path):
    entered, release = threading.Event(), threading.Event()

    class SlowWriter(Writer):
        def add_scalar(self, *args):
            entered.set()
            assert release.wait(10)
            super().add_scalar(*args)

    paths = RunPaths.from_root(tmp_path / "run")
    io = TrainingIO(paths, writer_factory=SlowWriter)
    try:
        assert io.submit_metrics(1, ("loss",), [1.0])
        assert entered.wait(5)
        # While external I/O is blocked, producer bounds its queue and skips overflow.
        for step in range(training_io.TELEMETRY_QUEUE_SIZE):
            assert io.submit_metrics(step, ("loss",), [1.0])
        assert not io.submit_metrics(100, ("loss",), [1.0])
        assert not io.submit_sample(100, np.zeros((4, 4, 3), dtype=np.uint8))
        assert io.submit_checkpoint({"step": 1, "weight": torch.ones(1)})
        wait_for(lambda: io.last_saved_step == 1)
        assert (paths.checkpoints / "step_000000001.pth").is_file()
    finally:
        release.set()
        assert io.close(timeout=10)


def test_writer_failure_reopens_and_sample_failure_skips(tmp_path, monkeypatch, caplog):
    writers = []
    failed = threading.Event()

    class BrokenWriter(Writer):
        def add_scalar(self, *args):
            raise OSError(errno.EIO, "simulated filesystem failure")

        def close(self):
            failed.set()
            raise OSError(errno.EIO, "close failed")

    def factory(*args, **kwargs):
        writer = BrokenWriter() if not writers else Writer()
        writers.append(writer)
        return writer

    def fail_save(*_args, **_kwargs):
        raise OSError(errno.EIO, "simulated sample save failure")

    io = TrainingIO(RunPaths.from_root(tmp_path / "run"), writer_factory=factory)
    monkeypatch.setattr(training_io, "save_sample_png", fail_save)
    try:
        assert io.submit_metrics(1, ("loss",), [1.0])
        assert failed.wait(5)
        # Reopen on subsequent metrics instead of reusing the poisoned writer.
        time.sleep(1.1)
        assert io.submit_sample(2, np.zeros((4, 4, 3), dtype=np.uint8))
        assert io.submit_metrics(2, ("loss",), [2.0])
        wait_for(lambda: len(writers) == 2 and bool(writers[1].records))
        assert writers[1].records == [("Loss/loss", 2., 2)]
        assert "跳过本次任务" in caplog.text
        assert not (io.paths.samples / "step_000000002.png").exists()
    finally:
        assert io.close(timeout=10)


def test_checkpoint_failure_fallback_and_retry(tmp_path, monkeypatch):
    paths = RunPaths.from_root(tmp_path / "run")
    original_save = torch.save
    calls = []
    fallback_dirs = []
    original_mkdtemp = training_io.tempfile.mkdtemp

    def mkdtemp(**kwargs):
        path = original_mkdtemp(dir=tmp_path, **kwargs)
        fallback_dirs.append(Path(path))
        return path

    def flaky_save(data, path, *args, **kwargs):
        path = Path(path)
        calls.append(path)
        if path.parent == paths.checkpoints:
            raise OSError(errno.EIO, "remote write failed")
        return original_save(data, path, *args, **kwargs)

    monkeypatch.setattr(training_io.tempfile, "mkdtemp", mkdtemp)
    monkeypatch.setattr(training_io.torch, "save", flaky_save)
    io = TrainingIO(paths)
    try:
        source = torch.tensor([3.])
        assert io.submit_checkpoint(cpu_checkpoint_snapshot({"step": 4, "weight": source}))
        source.add_(10)
        wait_for(lambda: io.last_saved_step == 4)
        assert read_json(paths.latest)["checkpoint"] == "step_000000004.pth"
        saved = torch.load(paths.checkpoints / "step_000000004.pth", map_location="cpu", weights_only=True)
        torch.testing.assert_close(saved["weight"], torch.tensor([3.]))
        assert len(calls) == 2  # initial write + local fallback, retry copies the immutable file
        assert len(fallback_dirs) == 1
        wait_for(lambda: not fallback_dirs[0].exists())
    finally:
        assert io.close(timeout=10)


def test_latest_retry_does_not_rewrite_checkpoint(tmp_path, monkeypatch):
    paths = RunPaths.from_root(tmp_path / "run")
    original_latest = training_io.write_latest
    original_save = torch.save
    writes, latest = [], []

    def flaky_latest(*args):
        latest.append(1)
        if len(latest) == 1:
            raise OSError(errno.EIO, "latest unavailable")
        original_latest(*args)

    def counted_save(data, path, *args, **kwargs):
        writes.append(path)
        return original_save(data, path, *args, **kwargs)

    monkeypatch.setattr(training_io, "write_latest", flaky_latest)
    monkeypatch.setattr(training_io.torch, "save", counted_save)
    io = TrainingIO(paths)
    try:
        assert io.submit_checkpoint({"step": 5, "weight": torch.zeros(1)})
        wait_for(lambda: len(latest) == 1)
        assert io.last_saved_step == 0
        assert (paths.checkpoints / "step_000000005.pth").exists()
        wait_for(lambda: io.last_saved_step == 5)
        assert read_json(paths.latest)["checkpoint"] == "step_000000005.pth"
        assert len(writes) == 1
    finally:
        assert io.close(timeout=10)


def test_read_pair_skips_failed_image_and_propagates_compute_error():
    class Sampler:
        def __init__(self):
            self.calls = 0

        def sample(self, rng):
            self.calls += 1
            return f"src{self.calls}", "dst", False, False

    sampler = Sampler()

    def read(src, dst, *args):
        if src == "src1":
            raise OSError(errno.EIO, "read failed")
        return src, dst

    assert read_pair_with_retry(sampler, None, read) == ("src2", "dst")

    def bad_compute(*args):
        raise RuntimeError("CUDA failure")

    with pytest.raises(RuntimeError, match="CUDA"):
        read_pair_with_retry(sampler, None, bad_compute)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP Trainer")
def test_training_continues_during_noncritical_io_failures(tmp_path, monkeypatch):
    from swapface.config import resolve_train_config
    from swapface.train import Trainer
    from torch import nn
    import torch.nn.functional as F

    class Encoder(nn.Module):
        def __init__(self, provider):
            super().__init__()

        def forward(self, x):
            return F.normalize(F.pad(x.mean((2, 3)), (0, 509)), dim=1)

    class Loader:
        def __init__(self, **kwargs):
            pass

        def next(self):
            x = torch.rand(2, 3, 32, 32, device="cuda") * 2 - 1
            theta = torch.eye(2, 3, device="cuda").unsqueeze(0).expand(2, -1, -1)
            return x, x, x, theta, torch.ones(2, device="cuda", dtype=torch.bool), F.interpolate(x, size=112)

    class BrokenWriter(Writer):
        def add_scalar(self, *args):
            raise OSError(errno.EIO, "simulated logging failure")

    def fail_save(*_args, **_kwargs):
        raise OSError(errno.EIO, "simulated sample save failure")

    monkeypatch.setattr("swapface.train.IDEncoder", Encoder)
    monkeypatch.setattr("losses.identity.IDEncoder", Encoder)
    monkeypatch.setattr("swapface.train.TrainingDataLoader", Loader)
    monkeypatch.setattr(training_io, "save_sample_png", fail_save)
    config = resolve_train_config({
        "train": {"precision": "fp32", "device": "cuda", "batch_size": 2, "compile_module": False,
                  "log_interval": 1, "checkpoint_save_every": 1, "sample_save_every": 1},
        "generator": {"img_resolution": 32, "latent_resolution": 8, "base_ch": 4, "max_ch": 8, "num_latent": 1},
        "discriminator": {"type": "UNET", "img_resolution": 32, "base_ch": 4},
        "loss": {"vgg": {"enable": False}, "gaze": {"enable": False}, "smirk": {"enable": False}},
        "data": {"src": [{"path": "unused"}], "dst": [{"path": "unused"}],
                 "augmentation": {"rotation_range": [0, 0], "scale_factor_range": [1, 1],
                                  "tx_range": [0, 0], "ty_range": [0, 0]}}
    })
    from swapface.experiment import create_run, config_sha256, RunLock
    source_config = Path(__file__).parents[1] / "experiments/train.toml"
    paths = create_run(tmp_path / "runs", source_config, config, name="io-recovery-test")
    config_digest = config_sha256(config)
    trainer = Trainer(config, run_dir=paths.root, run_id=paths.root.name, resolved_config_sha256=config_digest)
    trainer.io._writer_factory = BrokenWriter
    original_preview = trainer._save_sample

    def preview(*args, **kwargs):
        original_preview(*args, **kwargs)
        if trainer.completed_step >= 3:
            trainer.request_stop()

    monkeypatch.setattr(trainer, "_save_sample", preview)
    try:
        with pytest.raises(KeyboardInterrupt):
            trainer.train()
        assert trainer.completed_step == 3 and trainer.can_save_checkpoint
        assert trainer.save_ckpt(wait=True)
    finally:
        assert trainer.close_logs()
    checkpoint = torch.load(trainer.run_paths.checkpoints / "step_000000003.pth", weights_only=False)
    assert checkpoint["step"] == 3
    assert read_json(trainer.run_paths.latest)["checkpoint"] == "step_000000003.pth"
    # All optimizer states advanced by exactly three updates; no partial retries.
    for key in ("optim_g", "optim_d"):
        assert all(int(state["step"]) == 3 for state in checkpoint["training_state"][key]["state"].values())
    assert not list(trainer.run_paths.samples.glob("*.png"))

    # 同一完整状态的离线恢复文件：真实 Trainer Resume 保留优化器 step。
    from swapface.train import _prepare_recovery_checkpoint, _publish_recovery_checkpoint
    saved = paths.checkpoints / "step_000000003.pth"
    recovery = tmp_path / "recovery.pth"
    saved.rename(recovery)
    paths.latest.unlink()
    with RunLock(paths) as run_lock:
        restored, digest = _prepare_recovery_checkpoint(paths, recovery, run_id=paths.root.name,
                                                         allowed_hashes=(config_digest,))
        resumed = Trainer(config, run_dir=paths.root, run_id=paths.root.name,
                          resolved_config_sha256=config_digest, checkpoint_path=recovery,
                          preloaded_checkpoint=restored, run_lock=run_lock)
        try:
            _publish_recovery_checkpoint(paths, recovery, restored["step"], digest)
            assert resumed.completed_step == 3
            for optim in (resumed.optim_g, resumed.optim_d):
                assert all(int(state["step"]) == 3 for state in optim.state_dict()["state"].values())
        finally:
            assert resumed.close_logs()
    assert read_json(paths.latest)["checkpoint"] == saved.name

    # 普通 CLI Resume 也必须从已写入但 latest 尚未发布的真实 checkpoint 恢复。
    import sys
    import swapface.train as training
    earlier = min(p for p in paths.checkpoints.glob("step_*.pth") if p != saved)
    from swapface.experiment import write_latest
    write_latest(paths, earlier)
    before = saved.read_bytes()

    def assert_resumed(self):
        assert self.completed_step == 3
        for optim in (self.optim_g, self.optim_d):
            assert all(int(state["step"]) == 3 for state in optim.state_dict()["state"].values())
        assert read_json(paths.latest)["checkpoint"] == saved.name

    monkeypatch.setattr(training, "_configure_training_runtime", lambda: None)
    monkeypatch.setattr(Trainer, "train", assert_resumed)
    monkeypatch.setattr(sys, "argv", ["swapface.train", "resume", str(paths.root)])
    training.main()
    assert saved.read_bytes() == before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP Trainer")
@pytest.mark.parametrize("failure,region,checkpoint_interval", [
    ("read", "face", 100),
    ("empty", "face", 100),
    ("wrapped_read", "face", 100),
    ("wrapped_read", "face", 1),
    ("wrapped_read", "full", 100),
])
def test_face_region_failure_saves_completed_step_from_cli(tmp_path, monkeypatch, failure, region, checkpoint_interval):
    import sys
    from torch import nn
    import torch.nn.functional as F
    import swapface.train as training
    from swapface.config import resolve_train_config

    calls = []
    save_attempts = []
    original_save = training.Trainer.save_ckpt

    def track_save(trainer, **kwargs):
        save_attempts.append(trainer.completed_step)
        return original_save(trainer, **kwargs)

    monkeypatch.setattr(training.Trainer, "save_ckpt", track_save)
    if failure == "wrapped_read":
        from types import SimpleNamespace
        dali = pytest.importorskip("swapface.dataloader_dali")

        def worker_failure():
            try:
                raise OSError(errno.EIO, "next candidate read failed")
            except OSError as error:
                raise Exception("Exception traceback received from worker thread") from error

        backend = dali._DALITrainingDataLoader.__new__(dali._DALITrainingDataLoader)
        backend._iterator = SimpleNamespace(next=worker_failure)

    class Encoder(nn.Module):
        def __init__(self, provider):
            super().__init__()

        def forward(self, x):
            return F.normalize(F.pad(x.mean((2, 3)), (0, 509)), dim=1)

    class Loader:
        def __init__(self, **kwargs):
            pass

        def next(self):
            calls.append(len(calls) + 1)
            if failure in ("read", "wrapped_read") and len(calls) == 3:
                assert save_attempts == ([1] if checkpoint_interval == 1 else [])
                if failure == "wrapped_read":
                    backend.next()
                raise OSError(errno.EIO, "next candidate read failed")
            x = torch.rand(2, 3, 32, 32, device="cuda") * 2 - 1
            theta = torch.eye(2, 3, device="cuda").unsqueeze(0).expand(2, -1, -1)
            return x, x, x, theta, torch.ones(2, device="cuda", dtype=torch.bool), F.interpolate(x, size=112)

    class Parser(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.register_buffer("face_part_indices", torch.tensor([1]))

        def predict_labels(self, x):
            return torch.full((len(x), *x.shape[-2:]), int(len(calls) <= 2), dtype=torch.long, device=x.device)

    monkeypatch.setattr(training, "IDEncoder", Encoder)
    monkeypatch.setattr("losses.identity.IDEncoder", Encoder)
    monkeypatch.setattr(training, "TrainingDataLoader", Loader)
    monkeypatch.setattr(training, "FaceMasker", Parser)
    monkeypatch.setattr(training, "_configure_training_runtime", lambda: None)
    config = resolve_train_config({
        "train": {"precision": "fp32", "device": "cuda", "batch_size": 2, "compile_module": False,
                  "log_interval": 100, "checkpoint_save_every": checkpoint_interval, "sample_save_every": 100},
        "generator": {"img_resolution": 32, "latent_resolution": 8, "base_ch": 4, "max_ch": 8, "num_latent": 1},
        "discriminator": {"type": "UNET", "img_resolution": 32, "base_ch": 4},
        "loss": {"region": {"mode": region}, "r1": {"enable": False}, "vgg": {"enable": False},
                 "gaze": {"enable": False}, "smirk": {"enable": False}},
        "data": {"src": [{"path": "unused"}], "dst": [{"path": "unused"}],
                 "augmentation": {"rotation_range": [0, 0], "scale_factor_range": [1, 1],
                                  "tx_range": [0, 0], "ty_range": [0, 0]}}
    })
    monkeypatch.setattr(training, "load_train_config", lambda _: config)
    monkeypatch.setattr(sys, "argv", ["swapface.train", "new", "--runs-root", str(tmp_path)])
    error = training.FaceRegionBatchError if failure == "empty" else OSError
    with pytest.raises(error) as caught:
        training.main()
    if failure == "wrapped_read":
        assert type(caught.value.__cause__) is Exception
        assert isinstance(caught.value.__cause__.__cause__, OSError)

    paths = RunPaths.from_root(next(tmp_path.iterdir()))
    assert len(calls) == (2 + training.MAX_EMPTY_REGION_BATCHES if failure == "empty" else 3)
    assert read_json(paths.metadata)["status"] == "failed"
    checkpoint_name = read_json(paths.latest)["checkpoint"]
    assert checkpoint_name == "step_000000001.pth"
    checkpoint = torch.load(paths.checkpoints / checkpoint_name, weights_only=False)
    assert checkpoint["step"] == 1
    for key in ("optim_g", "optim_d"):
        state = checkpoint["training_state"][key]["state"]
        assert state and all(int(value["step"]) == 1 for value in state.values())


def test_shutdown_recovery_when_external_checkpoint_hangs(tmp_path, monkeypatch):
    paths = RunPaths.from_root(tmp_path / "run")
    entered, release = threading.Event(), threading.Event()
    original_save = torch.save
    recoveries = []
    original_recovery = training_io.persist_recovery_snapshot

    def slow_save(data, path, *args, **kwargs):
        if Path(path).parent == paths.checkpoints:
            entered.set()
            assert release.wait(5)
        return original_save(data, path, *args, **kwargs)

    def local_save(snapshot):
        path = original_recovery(snapshot)
        recoveries.append(path)
        return path

    monkeypatch.setattr(training_io.torch, "save", slow_save)
    monkeypatch.setattr(training_io, "persist_recovery_snapshot", local_save)
    io = TrainingIO(paths)
    try:
        assert io.submit_checkpoint({"step": 7, "weight": torch.ones(1)})
        assert entered.wait(5)
        assert io.submit_checkpoint({"step": 8, "weight": torch.full((1,), 8.)})
        assert not io.close(timeout=0.1)
        assert len(recoveries) == 1
        payload = torch.load(recoveries[0], weights_only=True)
        assert payload["step"] == 8
        assert not paths.latest.exists()
    finally:
        release.set()
        io._checkpoint_thread.join(5)
        for path in recoveries:
            path.unlink(missing_ok=True)
            path.parent.rmdir()
    assert not paths.latest.exists()


def test_one_pending_preview_even_when_backend_blocked(tmp_path, monkeypatch):
    release, entered = threading.Event(), threading.Event()
    def slow_write(*args):
        entered.set()
        release.wait(5)
        raise OSError(errno.EIO, "simulated slow write failure")
    monkeypatch.setattr(training_io, "save_sample_png", slow_write)
    io = TrainingIO(RunPaths.from_root(tmp_path))
    try:
        assert io.submit_sample(1, np.zeros((4, 4, 3), dtype=np.uint8))
        assert entered.wait(5)
        assert not io.can_submit_sample()
        assert not io.submit_sample(2, np.zeros((4, 4, 3), dtype=np.uint8))
    finally:
        release.set()
        assert io.close(timeout=5)


@pytest.mark.parametrize("shared_lock", [True, False])
def test_run_lock_retained_until_delayed_latest_writer_exits(tmp_path, monkeypatch, shared_lock):
    from contextlib import nullcontext
    from swapface.experiment import RunLock, write_latest

    paths = RunPaths.from_root(tmp_path / "run")
    paths.root.mkdir()
    entered, release = threading.Event(), threading.Event()
    recoveries = []

    def delayed_latest(*args):
        entered.set()
        assert release.wait(10)
        write_latest(*args)

    def recovery(snapshot):
        path = tmp_path / "recover.pth"
        torch.save(snapshot, path)
        recoveries.append(path)
        return path

    monkeypatch.setattr(training_io, "write_latest", delayed_latest)
    monkeypatch.setattr(training_io, "persist_recovery_snapshot", recovery)
    try:
        with (RunLock(paths) if shared_lock else nullcontext()) as lock:
            io = TrainingIO(paths, run_lock=lock)
            assert io.submit_checkpoint({"step": 1, "weight": torch.ones(1)})
            assert entered.wait(5)
            assert not io.close(timeout=0.05)
            assert io._checkpoint_thread.is_alive()
        # Old writer still owns the run even though close timed out.
        with pytest.raises(RuntimeError, match="占用"):
            with RunLock(paths):
                pass
        release.set()
        io._checkpoint_thread.join(5)
        assert not io._checkpoint_thread.is_alive()

        def acquire_and_publish():
            try:
                with RunLock(paths):
                    target = paths.checkpoints / "step_000000002.pth"
                    torch.save({"step": 2}, target)
                    write_latest(paths, target)
                return True
            except RuntimeError:
                return False

        wait_for(acquire_and_publish)
        assert read_json(paths.latest)["checkpoint"] == "step_000000002.pth"
        assert recoveries
    finally:
        release.set()


def test_checkpoint_conflict_preserves_existing_and_local_snapshot(tmp_path, monkeypatch):
    paths = RunPaths.from_root(tmp_path / "run")
    paths.checkpoints.mkdir(parents=True)
    existing = paths.checkpoints / "step_000000020.pth"
    torch.save({"step": 20, "weight": torch.tensor([123.])}, existing)
    from swapface.experiment import write_latest
    older = paths.checkpoints / "step_000000010.pth"
    torch.save({"step": 10}, older)
    write_latest(paths, older)
    recovery_path = tmp_path / "recovered.pth"

    def recover(snapshot):
        torch.save(snapshot, recovery_path)
        return recovery_path

    monkeypatch.setattr(training_io, "persist_recovery_snapshot", recover)
    io = TrainingIO(paths, saved_step=10)
    try:
        assert io.submit_checkpoint({"step": 20, "weight": torch.tensor([999.])})
        wait_for(lambda: not io._checkpoint_thread.is_alive())
        with pytest.raises(training_io.CheckpointConflictError, match="refusing overwrite"):
            io.checkpoint_stalled()
        assert not io.can_submit_checkpoint()
        assert not io.submit_checkpoint({"step": 21})
        assert read_json(paths.latest)["checkpoint"] == older.name
        assert torch.load(existing, weights_only=True)["weight"].item() == 123
        assert torch.load(recovery_path, weights_only=True)["weight"].item() == 999
    finally:
        assert not io.close(timeout=5)


def test_checkpoint_rename_ack_failure_retries_without_overwrite(tmp_path, monkeypatch):
    paths = RunPaths.from_root(tmp_path / "run")
    original_replace = Path.replace
    ack_failed = []
    recoveries = []
    original_recovery = training_io.persist_recovery_snapshot

    def flaky_replace(self, target):
        result = original_replace(self, target)
        if target.parent == paths.checkpoints and target.suffix == ".pth":
            ack_failed.append(1)
            raise OSError(errno.EIO, "rename succeeded but response lost")
        return result

    def recover(snapshot):
        path = original_recovery(snapshot)
        recoveries.append(path)
        return path

    monkeypatch.setattr(Path, "replace", flaky_replace)
    monkeypatch.setattr(training_io, "persist_recovery_snapshot", recover)
    io = TrainingIO(paths)
    try:
        assert io.submit_checkpoint({"step": 5, "weight": torch.tensor([7.])})
        wait_for(lambda: io.last_saved_step == 5)
        assert len(ack_failed) == 1
        assert read_json(paths.latest)["checkpoint"] == "step_000000005.pth"
        assert torch.load(paths.checkpoints / "step_000000005.pth", weights_only=True)["weight"].item() == 7
        wait_for(lambda: recoveries and not recoveries[0].exists())
    finally:
        assert io.close(timeout=5)
