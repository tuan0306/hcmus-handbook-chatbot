from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

from qdrant_client import models

from src.retrieval.dense.dense_retriever import (
    RetrievedChunk,
    RetrievalFilters,
    normalize_query,
    map_search_hit,
)
from src.database.qdrant.vector_store import (
    DEFAULT_ALIAS_NAME,
    SearchHit,
)


DEFAULT_SPARSE_CANDIDATE_K = 30


class SparseRetrievalError(RuntimeError):
    """Lỗi vận hành của sparse-retrieval pipeline."""


class SparseRetrievalValidationError(SparseRetrievalError):
    """Input hoặc search result vi phạm sparse retrieval contract."""


class SparseSearchStore(Protocol):
    """Public search surface mà sparse retriever cần từ vector store."""

    def search_sparse(
        self,
        query_text: str,
        *,
        limit: int,
        query_filter: Optional[models.Filter],
        collection_name: Optional[str],
    ) -> tuple[SearchHit, ...]:
        """Tìm các sparse candidates qua Qdrant native BM25."""
        ...


@dataclass(frozen=True, slots=True)
class SparseRetrievalConfig:
    """Cấu hình bất biến của sparse retrieval."""

    candidate_k: int = DEFAULT_SPARSE_CANDIDATE_K
    collection_name: str = DEFAULT_ALIAS_NAME

    def __post_init__(self) -> None:
        """Xác nhận cấu hình trước khi tạo retriever."""
        
        if (
            isinstance(self.candidate_k, bool)
            or not isinstance(self.candidate_k, int)
            or self.candidate_k < 1
        ):
            raise SparseRetrievalValidationError("candidate_k phải là số nguyên dương.")

        if not isinstance(self.collection_name, str):
            raise SparseRetrievalValidationError("collection_name phải là string.")

        collection_name = self.collection_name.strip()
        if not collection_name:
            raise SparseRetrievalValidationError(
                "collection_name không được rỗng."
            )

        object.__setattr__(self, "collection_name", collection_name)


@dataclass(frozen=True, slots=True)
class SparseRetrievalResult:
    """Kết quả sparse retrieval cùng thống kê đủ cho evaluation trace."""

    query: str
    hits: tuple[RetrievedChunk, ...]
    raw_candidate_count: int
    duplicate_count: int

    @property
    def candidate_count(self) -> int:
        """Số candidates còn lại sau deduplicate."""
        return len(self.hits)


class SparseRetriever:
    """Sparse retrieval orchestration: nhận text, gọi native BM25 và map candidates."""

    def __init__(
        self,
        *,
        vector_store: SparseSearchStore,
        config: Optional[SparseRetrievalConfig] = None,
    ) -> None:
        """Khởi tạo retriever từ public sparse search contract."""
        
        if not callable(getattr(vector_store, "search_sparse", None)):
            raise SparseRetrievalValidationError(
                "vector_store phải cung cấp search_sparse()."
            )
            
        if config is not None and not isinstance(config, SparseRetrievalConfig):
            raise SparseRetrievalValidationError(
                "config phải là SparseRetrievalConfig hoặc None."
            )
            
        self._vector_store = vector_store
        self._config = config or SparseRetrievalConfig()

    @property
    def config(self) -> SparseRetrievalConfig:
        """Trả cấu hình retrieval bất biến hiện tại."""
        return self._config

    def retrieve(self,query: str,*,filters: Optional[RetrievalFilters] = None,) -> SparseRetrievalResult:
        """Chạy sparse retrieval qua native BM25 của Qdrant."""
        
        normalized_query = normalize_query(query)
        if filters is not None and not isinstance(filters, RetrievalFilters):
            raise SparseRetrievalValidationError("filters phải là RetrievalFilters hoặc None.")

        query_filter = filters.to_qdrant_filter() if filters else None
        
        try:
            raw_hits = self._vector_store.search_sparse(
                normalized_query,
                limit=self._config.candidate_k,
                query_filter=query_filter,
                collection_name=self._config.collection_name,
            )
        except Exception as exc:
            raise SparseRetrievalError(
                f"Sparse search thất bại: {exc}"
            ) from exc

        seen_ids: set[str] = set()
        mapped_hits: list[RetrievedChunk] = []
        for raw_hit in raw_hits:
            if not isinstance(raw_hit, SearchHit):
                raise SparseRetrievalValidationError(
                    "Vector store phải trả các phần tử SearchHit."
                )
            mapped = map_search_hit(raw_hit, rank=len(mapped_hits) + 1)
            if mapped.chunk_id in seen_ids:
                continue
                
            seen_ids.add(mapped.chunk_id)
            mapped_hits.append(mapped)

        raw_candidate_count = len(raw_hits)
        return SparseRetrievalResult(
            query=normalized_query,
            hits=tuple(mapped_hits),
            raw_candidate_count=raw_candidate_count,
            duplicate_count=raw_candidate_count - len(mapped_hits),
        )
