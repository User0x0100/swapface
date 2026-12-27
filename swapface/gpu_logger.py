"""基于 CUDA Event 与 pinned host memory 的零同步训练指标缓冲器。"""

from __future__ import annotations

from collections import deque
from typing import Any

import torch
from torch import Tensor

MAX_PENDING_LOG_COPIES = 16


class AsyncGPULogger:
    """将标量 loss 异步 D2H 拷贝至 pinned memory，避免训练热路径同步阻塞。"""

    def __init__(self, max_pending: int = MAX_PENDING_LOG_COPIES) -> None:
        self.max_pending = max_pending
        self.buffer: dict[str, Tensor] = {}
        self.pending: deque[tuple[Any, int, tuple[str, ...], Tensor]] = deque()

    @torch.no_grad()
    def record(self, key: str, value: Tensor) -> None:
        self.buffer[key] = value.detach().mean()

    def drain_ready(self, io_sink: Any, *, wait: bool = False) -> None:
        while self.pending:
            ready, step, keys, values = self.pending[0]
            if wait:
                ready.synchronize()
            elif not ready.query():
                break
            self.pending.popleft()
            io_sink.submit_metrics(step, keys, values.tolist())

    @torch.no_grad()
    def flush(self, step: int, io_sink: Any) -> None:
        if not self.buffer:
            return
        self.drain_ready(io_sink)
        if len(self.pending) >= self.max_pending:
            self.buffer.clear()
            io_sink.warn("gpu-logs", "待完成指标拷贝已满，跳过本次日志")
            return
        keys = tuple(self.buffer)
        values = torch.stack(tuple(self.buffer[key] for key in keys)).float()
        host_values = torch.empty(values.shape, dtype=values.dtype, pin_memory=True)
        host_values.copy_(values, non_blocking=True)
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(values.device))
        self.pending.append((ready, step, keys, host_values))
        self.buffer.clear()
