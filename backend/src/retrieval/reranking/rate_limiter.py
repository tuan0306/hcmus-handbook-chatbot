from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from threading import Lock

from .base import RerankerError

@dataclass(frozen=True, slots=True)
class RateLimiterConfig:
    requests_per_minute: int = 10
    rate_limit_buffer_seconds: float = 1.0

    def __post_init__(self) -> None:
        if self.requests_per_minute <= 0:
            raise ValueError("requests_per_minute phải lớn hơn 0")
        if self.rate_limit_buffer_seconds < 0:
            raise ValueError("rate_limit_buffer_seconds không được âm")


class CohereRateLimiter:
    """Quản lý rate limit window cho Cohere."""
    
    def __init__(self, config: RateLimiterConfig) -> None:
        self.config = config
        self._history: deque[float] = deque()
        self._lock = Lock()
        
    def wait_for_slot(self, max_wait_seconds: float | None = None) -> float:
        """Đợi cho đến khi có quota, trả về số ms đã chờ; báo lỗi ngay nếu phải chờ quá max_wait_seconds."""
        total_wait_ms = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                # Xóa các request cũ khỏi lịch sử
                while self._history and now - self._history[0] >= 60.0:
                    self._history.popleft()
                    
                if len(self._history) < self.config.requests_per_minute:
                    # Ghi nhận request mới
                    self._history.append(now)
                    return total_wait_ms
                    
                oldest = self._history[0]
                # Thời gian cần chờ = 60.0 - (hiện tại - cũ nhất) + buffer
                wait_time = 60.0 - (now - oldest) + self.config.rate_limit_buffer_seconds
                
            if max_wait_seconds is not None and total_wait_ms / 1000.0 + wait_time > max_wait_seconds:
                raise RerankerError(f"Hết quota Cohere, phải chờ {wait_time:.0f}s.")

            if wait_time > 0:
                time.sleep(wait_time)
                total_wait_ms += wait_time * 1000.0
