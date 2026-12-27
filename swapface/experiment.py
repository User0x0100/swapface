"""训练 run 的目录、配置快照、latest 指针和恢复定位。"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import socket
import stat
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

RUN_CONFIG_FILE = "config.toml"
RUN_RESOLVED_CONFIG_FILE = "config.resolved.json"
RUN_METADATA_FILE = "metadata.json"
RUN_LATEST_FILE = "latest.json"
RESOLVED_CONFIG_FORMAT_VERSION = 3


@dataclass(frozen=True)
class RunPaths:
    root: Path
    checkpoints: Path
    samples: Path
    tensorboard: Path
    config: Path
    resolved_config: Path
    metadata: Path
    latest: Path

    @classmethod
    def from_root(cls, root: str | os.PathLike[str]) -> RunPaths:
        root_path = Path(root).resolve()
        return cls(
            root=root_path,
            checkpoints=root_path / "checkpoints",
            samples=root_path / "samples",
            tensorboard=root_path / "tensorboard",
            config=root_path / RUN_CONFIG_FILE,
            resolved_config=root_path / RUN_RESOLVED_CONFIG_FILE,
            metadata=root_path / RUN_METADATA_FILE,
            latest=root_path / RUN_LATEST_FILE,
        )


class RunLock:
    """避免两个训练进程同时写同一个 run。"""

    def __init__(self, paths: RunPaths):
        self.paths = paths
        self.path = paths.root / ".run.lock"
        self._file: Any | None = None
        self._writers: list[threading.Thread] = []

    def __enter__(self) -> Self:
        lock_file = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            lock_file.close()
            raise RuntimeError(f"run 已被另一个训练进程占用：{self.path.parent}") from exc
        try:
            lock_file.seek(0)
            lock_file.truncate()
            lock_file.write(f"pid={os.getpid()} hostname={socket.gethostname()}\n")
            lock_file.flush()
            _recover_config_update(self.paths)
        except BaseException:
            lock_file.close()
            raise
        self._file = lock_file
        return self

    def retain_for(self, *writers: threading.Thread) -> None:
        """注册可能在训练关闭超时后仍写入本 run 的 worker。"""
        if self._file is None:
            raise RuntimeError("RunLock must be held before registering writers")
        self._writers.extend(writers)

    @staticmethod
    def _release_after_writers(lock_file: Any, writers: list[threading.Thread]) -> None:
        try:
            for writer in writers:
                writer.join()
        finally:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            finally:
                lock_file.close()

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None) -> None:
        if self._file is None:
            return
        lock_file, self._file = self._file, None
        writers = [writer for writer in self._writers if writer.is_alive()]
        self._writers.clear()
        if writers:
            # 已经进入的系统调用无法从 Python 线程取消；关闭超时也不能放弃写入所有权。
            # 守护线程仅持有 fd、等待旧 worker 退出；进程结束时 OS 同样释放 fd。
            logging.getLogger(__name__).warning("run 后台写入尚未结束，保留 RunLock 直到 worker 退出：%s", self.path.parent)
            reaper = threading.Thread(target=self._release_after_writers, args=(lock_file, writers),
                                      name="run-lock-reaper", daemon=True)
            try:
                reaper.start()
            except BaseException:
                # 无法启动清理线程时宁可等待，也不能提前释放仍在使用的锁。
                self._release_after_writers(lock_file, writers)
                raise
        else:
            self._release_after_writers(lock_file, [])


def checkpoint_filename(step: int) -> str:
    return f"step_{step:09d}.pth"


def _atomic_write_text(path: Path, content: str, *, private: bool = False) -> None:
    if private:
        mode = 0o600
    else:
        try:
            info = path.lstat()
        except FileNotFoundError:
            mode = None
        else:
            mode = info.st_mode & 0o777 if stat.S_ISREG(info.st_mode) else None

    # 新文件交给内核应用 umask，避免在多线程训练中修改进程级 umask。
    tmp_path = path.with_name(f".{path.name}.{secrets.token_hex(12)}.tmp")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666 if mode is None else 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            if mode is not None:
                os.fchmod(handle.fileno(), mode)
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, data: Any, *, private: bool = False) -> None:
    _atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", private=private)


def config_sha256(config: dict[str, Any]) -> str:
    payload = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sanitize_name(name: str | None) -> str | None:
    if name is None:
        return None
    value = re.sub(r"[^0-9A-Za-z._-]+", "-", name.strip()).strip("-._")
    if not value:
        raise ValueError("--name 不能为空")
    return value[:80]


def create_run(
    runs_root: str | os.PathLike[str],
    source_config: str | os.PathLike[str],
    resolved_config: dict[str, Any],
    *,
    name: str | None,
    parent: dict[str, Any] | None = None,
) -> RunPaths:
    root = Path(runs_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    label = _sanitize_name(name)
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    base_id = f"{timestamp}_{label}" if label else timestamp

    run_id = base_id
    suffix = 2
    while True:
        paths = RunPaths.from_root(root / run_id)
        try:
            paths.root.mkdir()
            break
        except FileExistsError:
            run_id = f"{base_id}-{suffix:02d}"
            suffix += 1

    try:
        for directory in (paths.checkpoints, paths.samples, paths.tensorboard):
            directory.mkdir()
        source_path = Path(source_config).resolve()
        shutil.copyfile(source_path, paths.config)
        atomic_write_json(
            paths.resolved_config,
            {"format_version": RESOLVED_CONFIG_FORMAT_VERSION, "config": resolved_config},
        )
        now = _now_iso()
        atomic_write_json(
            paths.metadata,
            {
                "run_id": run_id,
                "status": "created",
                "created_at": now,
                "updated_at": now,
                "config_sha256": config_sha256(resolved_config),
                "parent": parent,
            },
        )
    except BaseException:
        shutil.rmtree(paths.root, ignore_errors=True)
        raise
    return paths


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_metadata(paths: RunPaths) -> dict[str, Any]:
    metadata = read_json(paths.metadata)
    if not isinstance(metadata, dict):
        raise TypeError(f"无效的 metadata：{paths.metadata}")
    return metadata


def load_resolved_config(paths: RunPaths) -> dict[str, Any]:
    document = read_json(paths.resolved_config)
    if document["format_version"] != RESOLVED_CONFIG_FORMAT_VERSION:
        raise ValueError(f"不支持的 resolved config：{paths.resolved_config}")
    config = document["config"]
    if config_sha256(config) != load_metadata(paths)["config_sha256"]:
        raise ValueError(f"run 的 resolved config 已被修改：{paths.resolved_config}")
    return config


def update_metadata(paths: RunPaths, **changes: Any) -> None:
    metadata = load_metadata(paths)
    metadata.update(changes)
    metadata["updated_at"] = _now_iso()
    atomic_write_json(paths.metadata, metadata)


def _sync_directory(root: Path) -> None:
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _recover_config_update(paths: RunPaths) -> None:
    """仅在持有 RunLock 时恢复。metadata 的哈希决定更新是否已提交。"""
    journal = paths.root / ".config.rollback.json"
    if not journal.exists():
        return
    pending = read_json(journal)
    committed = load_metadata(paths)["config_sha256"]
    current = read_json(paths.resolved_config)
    if current["format_version"] != RESOLVED_CONFIG_FORMAT_VERSION:
        raise ValueError(f"不支持的 resolved config：{paths.resolved_config}")
    actual = config_sha256(current["config"])
    if actual != committed:
        if actual != pending["new_hash"] or config_sha256(pending["previous"]) != committed:
            raise ValueError(f"run 的 resolved config 已被修改：{paths.resolved_config}")
        atomic_write_json(paths.resolved_config, {"format_version": RESOLVED_CONFIG_FORMAT_VERSION, "config": pending["previous"]})
    _sync_directory(paths.root)
    journal.unlink()


def update_run_train_options(paths: RunPaths, config: dict[str, Any], updates: dict[str, str | bool]) -> None:
    """Persist explicitly overridden resume options into metadata & resolved config without mutating frozen config.toml."""
    metadata = load_metadata(paths)
    old_hash = metadata["config_sha256"]
    new_hash = config_sha256(config)
    if old_hash == new_hash:
        return
    history = metadata.get("prior_config_sha256", [])
    if old_hash not in history:
        history = [*history, old_hash]
    overrides = dict(metadata.get("train_overrides", {}))
    overrides.update(updates)
    journal = paths.root / ".config.rollback.json"
    atomic_write_json(journal, {"previous": load_resolved_config(paths), "new_hash": new_hash}, private=True)
    _sync_directory(paths.root)
    try:
        atomic_write_json(paths.resolved_config, {"format_version": RESOLVED_CONFIG_FORMAT_VERSION, "config": config})
        _sync_directory(paths.root)
        update_metadata(paths, config_sha256=new_hash, prior_config_sha256=history, train_overrides=overrides)
    except BaseException:
        _recover_config_update(paths)
        raise
    _sync_directory(paths.root)
    journal.unlink()


def write_latest(paths: RunPaths, checkpoint: Path) -> None:
    atomic_write_json(paths.latest, {"checkpoint": checkpoint.name})


def _validate_run(paths: RunPaths) -> None:
    for path in (paths.config, paths.resolved_config, paths.metadata, paths.checkpoints):
        if not path.exists():
            raise ValueError(f"不是有效的训练 run：缺少 {path}")


def _checkpoint_from_latest(paths: RunPaths) -> Path:
    checkpoint = paths.checkpoints / read_json(paths.latest)["checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"latest checkpoint 不存在：{checkpoint}")
    return checkpoint


_CHECKPOINT_NAME_RE = re.compile(r"step_(\d+)\.pth")


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def checkpoint_step_from_name(name: str) -> int:
    match = _CHECKPOINT_NAME_RE.fullmatch(name)
    if match is None:
        raise ValueError(f"无效的 checkpoint 文件名：{name}")
    return int(match.group(1))


def latest_checkpoint_name(paths: RunPaths) -> str | None:
    """缺失/损坏的指针可修复；真实文件系统错误仍向上报告。"""
    try:
        name = read_json(paths.latest)["checkpoint"]
        checkpoint_step_from_name(name)
        return name
    except FileNotFoundError:
        return None
    except (KeyError, TypeError, ValueError):
        logging.getLogger(__name__).warning("latest 指针损坏，将检查正式 checkpoint 文件")
        return None


def _newest_checkpoint(paths: RunPaths) -> Path | None:
    # 避免 glob 吞掉目录扫描错误，不能在存储不可读时误判为旧 step。
    candidates = {}
    for candidate in paths.checkpoints.iterdir():
        match = _CHECKPOINT_NAME_RE.fullmatch(candidate.name)
        if match is None or not candidate.is_file():
            continue
        step = int(match.group(1))
        if step in candidates:
            raise ValueError(f"多个正式 checkpoint 使用同一步：{step}")
        candidates[step] = candidate
    return candidates[max(candidates)] if candidates else None


def recovery_destination(paths: RunPaths, step: int) -> Path:
    """恢复不能覆盖更新的 Run 状态；调用者必须持有 RunLock。"""
    if type(step) is not int or step <= 0:
        raise ValueError("recovery checkpoint step must be positive")
    _validate_run(paths)
    latest_name = latest_checkpoint_name(paths)
    if latest_name is not None and checkpoint_step_from_name(latest_name) > step:
        raise ValueError("recovery checkpoint is older than latest")
    newest = _newest_checkpoint(paths)
    if newest is not None and checkpoint_step_from_name(newest.name) > step:
        raise ValueError(f"recovery checkpoint is older than existing {newest.name}")
    return paths.checkpoints / checkpoint_filename(step)


def resolve_branch_target(target: str | os.PathLike[str]) -> Path:
    """目录使用标准 run 的 latest；显式 checkpoint 文件可直接作为 branch 来源。"""
    requested = Path(target).resolve()
    if requested.is_dir():
        paths = RunPaths.from_root(requested)
        _validate_run(paths)
        checkpoint = _checkpoint_from_latest(paths)
    elif requested.is_file():
        checkpoint = requested
    else:
        raise ValueError(f"无效的 branch checkpoint：{requested}")

    return checkpoint


def resolve_resume_paths(target: str | os.PathLike[str]) -> RunPaths:
    """先定位 run，不在取得 RunLock 前依赖可变的 latest 指针。"""
    requested = Path(target).resolve()
    if requested.is_dir():
        paths = RunPaths.from_root(requested)
    elif requested.is_file() and requested.parent.name == "checkpoints":
        paths = RunPaths.from_root(requested.parent.parent)
    else:
        raise ValueError(f"无效的 resume checkpoint：{requested}")
    _validate_run(paths)
    return paths


def resolve_resume_target(target: str | os.PathLike[str]) -> tuple[RunPaths, Path]:
    """选择最新正式文件，允许恢复已原子写入但尚未更新 latest 的 checkpoint。"""
    requested = Path(target).resolve()
    paths = resolve_resume_paths(requested)
    latest_name = latest_checkpoint_name(paths)
    newest = _newest_checkpoint(paths)
    if newest is None:
        raise FileNotFoundError(f"latest checkpoint 不存在：{paths.checkpoints}")
    if latest_name is not None:
        latest_step = checkpoint_step_from_name(latest_name)
        newest_step = checkpoint_step_from_name(newest.name)
        if latest_step > newest_step or (latest_step == newest_step and latest_name != newest.name):
            raise FileNotFoundError(f"latest checkpoint 不存在：{paths.checkpoints / latest_name}")
    if requested != paths.root and requested != newest:
        raise ValueError(f"resume 只能继续 latest checkpoint：{newest.name}；历史 checkpoint 请使用 branch --from")
    return paths, newest
