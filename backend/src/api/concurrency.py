import math
import time
from collections import Counter
from contextlib import contextmanager
from threading import Lock
from typing import Iterator

from fastapi import HTTPException


class RateLimiter:
    """Giới hạn số request mỗi phút theo khóa, đếm theo cửa sổ cố định 60 giây."""

    # shortcut: đếm trong bộ nhớ tiến trình, chuyển sang giới hạn ở reverse proxy khi chạy nhiều worker.
    def __init__(self, requests_per_minute: int) -> None:
        self._limit = requests_per_minute
        self._window_start = -math.inf
        self._counts: Counter[str] = Counter()
        self._lock = Lock()

    def check(self, key: str) -> None:
        with self._lock:
            now = time.monotonic()
            if now - self._window_start >= 60:
                self._window_start = now
                self._counts.clear()
            if self._counts[key] >= self._limit:
                retry_after = math.ceil(self._window_start + 60 - now)
                raise HTTPException(
                    429, "Bạn gửi quá nhiều câu hỏi, vui lòng thử lại sau.", {"Retry-After": str(retry_after)}
                )
            self._counts[key] += 1


class ConversationGuard:
    """Mỗi hội thoại chỉ xử lý một câu hỏi tại một thời điểm, để lịch sử không bị xen kẽ."""

    # shortcut: khóa trong bộ nhớ tiến trình, chuyển sang khóa Firestore khi chạy nhiều worker.
    def __init__(self) -> None:
        self._busy: set[str] = set()
        self._lock = Lock()

    @contextmanager
    def hold(self, conversation_id: str) -> Iterator[None]:
        with self._lock:
            if conversation_id in self._busy:
                raise HTTPException(409, "Câu hỏi trước vẫn đang được xử lý.")
            self._busy.add(conversation_id)
        try:
            yield
        finally:
            with self._lock:
                self._busy.discard(conversation_id)
