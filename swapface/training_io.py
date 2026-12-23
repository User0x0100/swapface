"""训练外围 I/O：日志/样本可以丢弃，检查点独立排队并重试。

训练线程只提交 CPU 数据；后台线程绝不访问活跃的模型、优化器或 CUDA。
"""
from __future__ import annotations

import copy
import filecmp
import logging
import queue
import shutil
import stat
import tempfile
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from .experiment import RunLock, RunPaths, update_metadata, write_latest

_LOG = logging.getLogger(__name__)
TELEMETRY_QUEUE_SIZE = 32
CHECKPOINT_RETRY_MAX_DELAY = 30.0
CHECKPOINT_STALL_SECONDS = 300.0
CLOSE_TIMEOUT_SECONDS = 120.0


def cpu_checkpoint_snapshot(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """在完整 step 边界冻结状态；保留 state_dict 的 OrderedDict 元信息。

    CUDA→CPU 拷贝必须完成后才允许下一次更新；后台只操作独立的 CPU 副本。
    用 deepcopy memo 避免先在 GPU 上复制一整份权重。
    """
    memo: dict[int, Any] = {}

    def collect(value: Any) -> None:
        if id(value) in memo:
            return
        if isinstance(value, torch.Tensor):
            memo[id(value)] = value.detach().to(device="cpu", copy=True)
        elif isinstance(value, Mapping):
            for item in value.values():
                collect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)

    collect(checkpoint)
    return copy.deepcopy(checkpoint, memo)


class CheckpointConflictError(FileExistsError):
    """同一步正式检查点已存在，不能覆盖。"""


def _publish_checkpoint_file(temporary: Path, target: Path) -> None:
    # 所有训练写入者持有同一 RunLock。仅在重复发布时比较字节，不增加正常写入的读取量。
    try:
        mode = target.lstat().st_mode
    except FileNotFoundError:
        temporary.replace(target)
        return
    if stat.S_ISREG(mode) and filecmp.cmp(temporary, target, shallow=False):
        # 例如远端 rename 已成功，但响应丢失；无需重新覆盖已完成的文件。
        _remove_partial(temporary)
        return
    raise CheckpointConflictError(f"checkpoint already exists, refusing overwrite: {target}")


def _remove_partial(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        _LOG.warning("无法清理临时文件 %s", path, exc_info=True)


def persist_recovery_snapshot(snapshot: dict[str, Any]) -> Path:
    """通用本地恢复文件，仅在正常目标不可用时写入，不改变 run/latest。"""
    target = Path(tempfile.mkdtemp(prefix="swapface-recovery-")) / f"step_{snapshot['step']:09d}.pth"
    temporary = target.with_suffix(".pth.tmp")
    try:
        torch.save(snapshot, temporary)
        temporary.replace(target)
    except BaseException:
        _remove_partial(temporary)
        try:
            target.parent.rmdir()
        except OSError:
            pass
        raise
    return target


class TrainingIO:
    """两个有界队列：低优先级 telemetry 与必须重试的 checkpoint 相互隔离。"""

    def __init__(self, paths: RunPaths, *, purge_step: int | None = None,
                 saved_step: int = 0, writer_factory=SummaryWriter, run_lock: RunLock | None = None) -> None:
        self.paths = paths
        self.purge_step = purge_step
        self._writer_factory = writer_factory
        self._telemetry: queue.Queue = queue.Queue(maxsize=TELEMETRY_QUEUE_SIZE)
        self._checkpoints: queue.Queue = queue.Queue(maxsize=1)
        self._sample_pending = threading.Event()
        self._closing = threading.Event()
        self._abort = threading.Event()
        self._warning_lock = threading.Lock()
        self._snapshot_lock = threading.Lock()
        self._latest_snapshot: dict[str, Any] | None = None
        self._local_recovery_step = 0
        self._warning_times: dict[str, float] = {}
        self.last_saved_step = saved_step
        self.last_requested_step = saved_step
        self.checkpoint_error_since: float | None = None
        self._checkpoint_conflict: CheckpointConflictError | None = None
        self._checkpoint_started_at: float | None = None
        self._telemetry_thread = threading.Thread(target=self._telemetry_loop, name="training-telemetry", daemon=True)
        self._checkpoint_thread = threading.Thread(target=self._checkpoint_loop, name="training-checkpoint", daemon=True)
        # CLI shares its existing RunLock; standalone Trainer/I/O users own one here.
        self._owned_lock: RunLock | None = None
        if run_lock is None:
            self.paths.root.mkdir(parents=True, exist_ok=True)
            self._owned_lock = RunLock(self.paths)
            run_lock = self._owned_lock.__enter__()
        try:
            run_lock.retain_for(self._telemetry_thread, self._checkpoint_thread)
            self._telemetry_thread.start()
            self._checkpoint_thread.start()
        except BaseException:
            self._abort.set()
            self._release_owned_lock()
            raise

    def _release_owned_lock(self) -> None:
        if self._owned_lock is not None:
            lock, self._owned_lock = self._owned_lock, None
            lock.__exit__(None, None, None)

    def warn(self, key: str, message: str, *args: Any) -> None:
        now = time.monotonic()
        with self._warning_lock:
            last = self._warning_times.get(key)
            if last is not None and now - last < 10.0:
                return
            self._warning_times[key] = now
        _LOG.warning(message, *args)

    def _submit_telemetry(self, kind: str, payload: Any) -> bool:
        if self._closing.is_set():
            return False
        try:
            self._telemetry.put_nowait((kind, payload))
            return True
        except queue.Full:
            self.warn(f"queue-{kind}", "训练 I/O 队列已满，跳过本次 %s；训练继续", kind)
            return False

    def submit_metrics(self, step: int, keys: tuple[str, ...], values: list[float]) -> bool:
        return self._submit_telemetry("metrics", (step, keys, values))

    def can_submit_sample(self) -> bool:
        return not self._closing.is_set() and not self._sample_pending.is_set() and not self._telemetry.full()

    def submit_sample(self, step: int, image: np.ndarray) -> bool:
        # 单张高清预览可能很大，不允许队列被大量样本占据。
        if not self.can_submit_sample():
            self.warn("queue-sample", "预览 I/O 忙，跳过 step=%d", step)
            return False
        self._sample_pending.set()
        if self._submit_telemetry("sample", (step, image)):
            return True
        self._sample_pending.clear()
        return False

    def submit_metadata(self, **changes: Any) -> bool:
        return self._submit_telemetry("metadata", changes)

    def can_submit_checkpoint(self) -> bool:
        return self._checkpoint_conflict is None and not self._closing.is_set() and not self._checkpoints.full()

    def submit_checkpoint(self, snapshot: dict[str, Any]) -> bool:
        step = snapshot["step"]
        if step <= self.last_requested_step:
            return True
        if self._closing.is_set() or self._checkpoint_conflict is not None:
            return False
        with self._snapshot_lock:
            try:
                self._checkpoints.put_nowait(snapshot)
            except queue.Full:
                self.warn("checkpoint-queue", "检查点队列忙，延后保存 step=%d；最近落盘 step=%d", step, self.last_saved_step)
                return False
            self.last_requested_step = step
            self._latest_snapshot = snapshot
        return True

    def _close_writer(self, writer: Any) -> None:
        if writer is not None:
            try:
                writer.close()
            except Exception as error:
                self.warn("writer-close", "TensorBoard 关闭异常（忽略）：%s", error)

    def _telemetry_loop(self) -> None:
        writer = None
        reopen_after = 0.0
        try:
            while not self._abort.is_set():
                try:
                    kind, item = self._telemetry.get(timeout=0.1)
                except queue.Empty:
                    if self._closing.is_set():
                        break
                    continue
                try:
                    if kind == "metrics":
                        step, keys, values = item
                        if writer is None:
                            if time.monotonic() < reopen_after:
                                continue
                            writer = self._writer_factory(self.paths.tensorboard, purge_step=self.purge_step)
                            # 只对 Resume 的首次有效 writer 使用 purge_step。
                            self.purge_step = None
                        for key, value in zip(keys, values, strict=True):
                            writer.add_scalar(f"Loss/{key}", value, step)
                    elif kind == "metadata":
                        update_metadata(self.paths, **item)
                    else:
                        step, image = item
                        self.paths.samples.mkdir(parents=True, exist_ok=True)
                        target = self.paths.samples / f"step_{step:09d}.png"
                        temporary = target.with_suffix(".tmp.png")
                        try:
                            if not cv2.imwrite(str(temporary), image, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                                raise OSError(f"cannot save sample {target}")
                            if not self._abort.is_set():
                                temporary.replace(target)
                        finally:
                            _remove_partial(temporary)
                except Exception as error:
                    self.warn(kind, "训练 %s I/O 失败，跳过本次任务：%s", kind, error)
                    if kind == "metrics":
                        # 异步 event writer 失败后异常会永久保留在旧实例，不能在原对象上重试。
                        self._close_writer(writer)
                        writer = None
                        reopen_after = time.monotonic() + 1.0
                finally:
                    if kind == "sample":
                        self._sample_pending.clear()
                    self._telemetry.task_done()
        finally:
            self._close_writer(writer)

    def _checkpoint_loop(self) -> None:
        while not self._abort.is_set():
            try:
                snapshot = self._checkpoints.get(timeout=0.1)
            except queue.Empty:
                if self._closing.is_set():
                    break
                continue
            step = snapshot["step"]
            target = self.paths.checkpoints / f"step_{step:09d}.pth"
            temporary = target.with_suffix(".pth.tmp")
            file_complete = False
            recovery: Path | None = None
            self._checkpoint_started_at = time.monotonic()
            delay = 1.0
            try:
                while not self._abort.is_set():
                    try:
                        if not file_complete:
                            self.paths.checkpoints.mkdir(parents=True, exist_ok=True)
                            if recovery is None:
                                torch.save(snapshot, temporary)
                            else:
                                shutil.copyfile(recovery, temporary)
                            if self._abort.is_set():
                                break
                            _publish_checkpoint_file(temporary, target)
                            file_complete = True
                        if self._abort.is_set():
                            break
                        # latest 更新失败时只重试指针，不重复序列化已完成的检查点。
                        write_latest(self.paths, target)
                        with self._snapshot_lock:
                            self.last_saved_step = step
                            if self._latest_snapshot is not None and self._latest_snapshot["step"] == step:
                                self._latest_snapshot = None
                        if self.checkpoint_error_since is not None:
                            _LOG.warning("检查点 I/O 恢复，已落盘 step=%d", step)
                        self.checkpoint_error_since = None
                        if recovery is not None:
                            _remove_partial(recovery)
                            try:
                                recovery.parent.rmdir()
                            except OSError:
                                pass
                        break
                    except Exception as error:
                        if isinstance(error, CheckpointConflictError):
                            self._checkpoint_conflict = error
                        if not file_complete:
                            _remove_partial(temporary)
                        if self.checkpoint_error_since is None:
                            self.checkpoint_error_since = time.monotonic()
                        # 通用故障回退：仅目标文件首次写失败才额外本地落盘。
                        # 已完成文件仅 latest 失败时不再重复序列化。
                        if not file_complete and recovery is None:
                            try:
                                recovery = persist_recovery_snapshot(snapshot)
                                with self._snapshot_lock:
                                    self._local_recovery_step = max(self._local_recovery_step, step)
                                    if self._latest_snapshot is not None and self._latest_snapshot["step"] == step:
                                        self._latest_snapshot = None
                                snapshot = None  # 本地有完整快照，不再保留大块 CPU 权重
                                _LOG.warning("检查点已保存在本地恢复文件 %s", recovery)
                            except Exception as fallback_error:
                                _LOG.warning("本地恢复快照保存失败：%s", fallback_error)
                        if isinstance(error, CheckpointConflictError):
                            _LOG.error("检查点 step=%d 冲突，保留原文件并停止训练：%s", step, error)
                            return
                        self.warn("checkpoint", "检查点 step=%d 写入失败，保留快照并重试：%s", step, error)
                        self._abort.wait(delay)
                        delay = min(delay * 2, CHECKPOINT_RETRY_MAX_DELAY)
            finally:
                if not file_complete:
                    _remove_partial(temporary)
                self._checkpoint_started_at = None
                self._checkpoints.task_done()

    def checkpoint_stalled(self) -> bool:
        if self._checkpoint_conflict is not None:
            raise self._checkpoint_conflict
        since = self.checkpoint_error_since or self._checkpoint_started_at
        return since is not None and time.monotonic() - since >= CHECKPOINT_STALL_SECONDS

    def close(self, *, timeout: float = CLOSE_TIMEOUT_SECONDS) -> bool:
        """有界等待关键检查点；可选 I/O 失败不阻塞退出，也不覆盖训练异常。"""
        try:
            self._closing.set()
            deadline = time.monotonic() + timeout
            self._checkpoint_thread.join(max(0.0, deadline - time.monotonic()))
            self._telemetry_thread.join(min(5.0, max(0.0, deadline - time.monotonic())))
            self._abort.set()
            complete = self.last_saved_step >= self.last_requested_step
            if not complete:
                _LOG.error("关闭时检查点尚未全部落盘：已保存 step=%d，请求 step=%d",
                           self.last_saved_step, self.last_requested_step)
                # 外部系统调用可能阻塞而不返回异常；退出时尽量保全最新内存快照。
                with self._snapshot_lock:
                    remaining = self._latest_snapshot
                    local_step = self._local_recovery_step
                if remaining is not None and remaining["step"] > local_step:
                    try:
                        path = persist_recovery_snapshot(remaining)
                        _LOG.warning("最新未发布检查点保存在本地恢复文件 %s", path)
                        with self._snapshot_lock:
                            self._local_recovery_step = remaining["step"]
                            self._latest_snapshot = None
                    except Exception:
                        _LOG.exception("退出时本地恢复快照保存失败")
            if self._telemetry_thread.is_alive():
                _LOG.warning("外围 I/O 关闭超时，放弃未完成的日志/预览")
            return complete
        finally:
            self._closing.set()
            self._abort.set()
            self._release_owned_lock()
