from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, Sequence
from qdrant_client import models
import numpy as np

from src.retrieval.dense.dense_retriever import (
    RetrievedChunk,
    RetrievalFilters,
    normalize_query,
    map_search_hit,
)
from src.embeddings.embeddings import (
    EmbeddingAdapter,
    EmbeddingBatchStats,
)
from src.database.qdrant.vector_store import (
    DEFAULT_ALIAS_NAME,
    SearchHit,
)


DEFAULT_HYBRID_LIMIT = 30
DEFAULT_HYBRID_DENSE_PREFETCH = 30
DEFAULT_HYBRID_SPARSE_PREFETCH = 20
DEFAULT_HYBRID_RRF_K = 3
DEFAULT_HYBRID_DENSE_RRF_WEIGHT = 1.0
DEFAULT_HYBRID_SPARSE_RRF_WEIGHT = 0.45


class HybridRetrievalError(RuntimeError):
    """Lỗi vận hành của hybrid-retrieval pipeline."""


class HybridRetrievalValidationError(HybridRetrievalError):
    """Input hoặc search result vi phạm hybrid retrieval contract."""


class HybridSearchStore(Protocol):
    """Public search surface mà hybrid retriever cần từ vector store."""

    def search_hybrid(
        self,
        *,
        dense_query_vector: Sequence[float],
        sparse_query_text: str,
        dense_limit: int = 30,
        sparse_limit: int = 30,
        limit: int = 30,
        rrf_k: int = 60,
        rrf_weights: Optional[tuple[float, float]] = None,
        query_filter: Optional[models.Filter] = None,
        collection_name: Optional[str] = None,
    ) -> tuple[SearchHit, ...]:
        """Tìm các hybrid candidates qua Qdrant native RRF."""
        ...


@dataclass(frozen=True, slots=True)
class HybridRetrievalConfig:
    """Production candidate S2: Vietnamese segmented BM25 + weighted native RRF."""

    dense_prefetch: int = DEFAULT_HYBRID_DENSE_PREFETCH
    sparse_prefetch: int = DEFAULT_HYBRID_SPARSE_PREFETCH
    candidate_k: int = DEFAULT_HYBRID_LIMIT
    rrf_k: int = DEFAULT_HYBRID_RRF_K
    dense_rrf_weight: float = DEFAULT_HYBRID_DENSE_RRF_WEIGHT
    sparse_rrf_weight: float = DEFAULT_HYBRID_SPARSE_RRF_WEIGHT
    collection_name: str = DEFAULT_ALIAS_NAME

    def __post_init__(self) -> None:
        """Xác nhận cấu hình trước khi tạo retriever."""
        for field in ("dense_prefetch", "sparse_prefetch", "candidate_k", "rrf_k"):
            val = getattr(self, field)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise HybridRetrievalValidationError(f"{field} phải là số nguyên dương.")

        for field in ("dense_rrf_weight", "sparse_rrf_weight"):
            val = getattr(self, field)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise HybridRetrievalValidationError(f"{field} phải là số thực hữu hạn lớn hơn 0.")
            val_float = float(val)
            if not np.isfinite(val_float) or val_float <= 0.0:
                raise HybridRetrievalValidationError(f"{field} phải là số thực hữu hạn lớn hơn 0.")

        if not isinstance(self.collection_name, str):
            raise HybridRetrievalValidationError("collection_name phải là string.")

        collection_name = self.collection_name.strip()
        if not collection_name:
            raise HybridRetrievalValidationError("collection_name không được rỗng.")

        object.__setattr__(self, "collection_name", collection_name)


@dataclass(frozen=True, slots=True)
class HybridRetrievalResult:
    """Kết quả hybrid retrieval."""

    query: str
    hits: tuple[RetrievedChunk, ...]
    embedding_stats: EmbeddingBatchStats
    raw_candidate_count: int
    duplicate_count: int

    @property
    def candidate_count(self) -> int:
        return len(self.hits)


class HybridRetriever:
    """A2 orchestration: normalize, embed, và search hybrid (Qdrant RRF)."""

    def __init__(
        self,
        *,
        embedding: EmbeddingAdapter,
        vector_store: HybridSearchStore,
        config: Optional[HybridRetrievalConfig] = None,
    ) -> None:
        """Khởi tạo retriever từ public contracts."""
        if not isinstance(embedding, EmbeddingAdapter):
            raise HybridRetrievalValidationError("embedding phải là EmbeddingAdapter.")
        if not callable(getattr(vector_store, "search_hybrid", None)):
            raise HybridRetrievalValidationError("vector_store phải cung cấp search_hybrid().")
            
        if config is not None and not isinstance(config, HybridRetrievalConfig):
            raise HybridRetrievalValidationError(
                "config phải là HybridRetrievalConfig hoặc None."
            )
        self._embedding = embedding
        self._vector_store = vector_store
        self._config = config or HybridRetrievalConfig()

    @property
    def config(self) -> HybridRetrievalConfig:
        return self._config

    def retrieve(self,query: str,*,filters: Optional[RetrievalFilters] = None,) -> HybridRetrievalResult:
        """Chạy hybrid retrieval (dense + sparse) với Qdrant server-side RRF."""
        normalized_query = normalize_query(query)
        if filters is not None and not isinstance(filters, RetrievalFilters):
            raise HybridRetrievalValidationError("filters phải là RetrievalFilters hoặc None.")

        # Embed query (Dense branch)
        try:
            embedding_batch = self._embedding.encode_queries([normalized_query])
        except Exception as exc:
            raise HybridRetrievalError(f"Không thể tạo query embedding: {exc}") from exc

        vectors = np.asarray(embedding_batch.vectors)
        if vectors.ndim != 2 or vectors.shape[0] != 1:
            raise HybridRetrievalValidationError("Embedding adapter phải trả đúng một vector.")
        if embedding_batch.stats.text_count != 1:
            raise HybridRetrievalValidationError("Embedding stats phải ghi nhận đúng một query.")
        if embedding_batch.stats.truncated_text_count:
            raise HybridRetrievalValidationError("Query embedding bị truncate.")

        # Hybrid Search
        query_filter = filters.to_qdrant_filter() if filters else None
        try:
            raw_hits = self._vector_store.search_hybrid(
                dense_query_vector=vectors[0],
                sparse_query_text=normalized_query,
                dense_limit=self._config.dense_prefetch,
                sparse_limit=self._config.sparse_prefetch,
                limit=self._config.candidate_k,
                rrf_k=self._config.rrf_k,
                rrf_weights=(float(self._config.dense_rrf_weight), float(self._config.sparse_rrf_weight)),
                query_filter=query_filter,
                collection_name=self._config.collection_name,
            )
        except Exception as exc:
            raise HybridRetrievalError(f"Hybrid search thất bại: {exc}") from exc

        # Map results
        seen_ids: set[str] = set()
        mapped_hits: list[RetrievedChunk] = []
        for raw_hit in raw_hits:
            if not isinstance(raw_hit, SearchHit):
                raise HybridRetrievalValidationError("Vector store phải trả các phần tử SearchHit.")
                
            mapped = map_search_hit(raw_hit, rank=len(mapped_hits) + 1)
            if mapped.chunk_id in seen_ids:
                continue
                
            seen_ids.add(mapped.chunk_id)
            mapped_hits.append(mapped)

        raw_candidate_count = len(raw_hits)
        return HybridRetrievalResult(
            query=normalized_query,
            hits=tuple(mapped_hits),
            embedding_stats=embedding_batch.stats,
            raw_candidate_count=raw_candidate_count,
            duplicate_count=raw_candidate_count - len(mapped_hits),
        )
