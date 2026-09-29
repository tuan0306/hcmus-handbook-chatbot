from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence


class RerankerError(RuntimeError):
    """Lỗi cơ sở cho các bộ xếp hạng lại."""


@dataclass(frozen=True, slots=True)
class RerankedItem:
    """Tham chiếu ứng viên sau xếp hạng lại, độc lập với nhà cung cấp."""

    index: int
    relevance_score: float


@dataclass(frozen=True, slots=True)
class RerankResult:
    """Kết quả trả về từ bộ xếp hạng lại."""
    items: tuple[RerankedItem, ...]


class Reranker(Protocol):
    """Hợp đồng tối thiểu được pipeline truy hồi/đánh giá sử dụng."""

    def rerank(
        self,
        *,
        query: str,
        documents: Sequence[str],
    ) -> RerankResult:
        """Trả về kết quả xếp hạng lại bao gồm danh sách ứng viên."""
        ...
