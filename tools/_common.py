"""工具脚本共用的文件锁与基础辅助。"""

from __future__ import annotations

import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def exclusive_file_lock(lock_path: Path, busy_message: str) -> Iterator[int]:
    """非阻塞独占文件锁，返回锁文件描述符供子进程继承。"""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(busy_message) from error
        try:
            yield lock_file.fileno()
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
