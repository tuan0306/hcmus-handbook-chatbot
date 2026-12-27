from contextlib import contextmanager
from threading import Lock
from typing import Iterator

from fastapi import HTTPException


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
