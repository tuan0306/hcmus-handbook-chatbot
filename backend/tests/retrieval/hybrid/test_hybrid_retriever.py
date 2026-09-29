"""Unit tests cho HybridRetriever."""

from __future__ import annotations

import uuid
from typing import Any, Mapping

import numpy as np
import pytest
from qdrant_client import models

from src.retrieval.dense.dense_retriever import (
    DenseRetrievalValidationError,
    RetrievalFilters,
)
from src.embeddings.embeddings import EmbeddingAdapter, EmbeddingBatch, EmbeddingBatchStats, EmbeddingModelSpec
from src.retrieval.hybrid.hybrid_retriever import (
    HybridRetriever,
    HybridRetrievalConfig,
    HybridRetrievalError,
    HybridRetrievalValidationError,
)
from src.database.qdrant.vector_store import SearchHit
from src.ingestion.zone_detector import ZoneType


DEFAULT_STATS = EmbeddingBatchStats(
    kind="query",
    text_count=1,
    dimension=2,
    elapsed_seconds=0.001,
    texts_per_second=1000.0,
    max_sequence_length=None,
    maximum_input_tokens=None,
    truncated_text_count=0,
    normalized=True,
)

TRUNCATED_STATS = EmbeddingBatchStats(
    kind="query",
    text_count=1,
    dimension=2,
    elapsed_seconds=0.001,
    texts_per_second=1000.0,
    max_sequence_length=None,
    maximum_input_tokens=None,
    truncated_text_count=1,
    normalized=True,
)

WRONG_COUNT_STATS = EmbeddingBatchStats(
    kind="query",
    text_count=2,
    dimension=2,
    elapsed_seconds=0.001,
    texts_per_second=1000.0,
    max_sequence_length=None,
    maximum_input_tokens=None,
    truncated_text_count=0,
    normalized=True,
)


class MockEmbeddingAdapter:
    def __init__(
        self,
        vectors: list[list[float]] | None = None,
        error: Exception | None = None,
        stats: EmbeddingBatchStats | None = None,
    ):
        self.vectors = vectors if vectors is not None else [[0.1, 0.2]]
        self.error = error
        self.stats = stats if stats is not None else DEFAULT_STATS
        self.last_queries: list[str] | None = None

    @property
    def spec(self) -> EmbeddingModelSpec:
        return EmbeddingModelSpec(model_name="mock-model")

    @property
    def dimension(self) -> int:
        return len(self.vectors[0]) if self.vectors else 2

    def encode_documents(self, texts: list[str]) -> EmbeddingBatch:
        raise NotImplementedError("mock không cần encode_documents")

    def encode_queries(self, queries: list[str]) -> EmbeddingBatch:
        if self.error:
            raise self.error
        self.last_queries = queries
        return EmbeddingBatch(vectors=np.array(self.vectors, dtype=np.float32), stats=self.stats)



class MockHybridStore:
    def __init__(self, hits: tuple[SearchHit, ...] = (), error: Exception | None = None):
        self.hits = hits
        self.error = error
        self.last_dense_query_vector: Any = None
        self.last_sparse_query_text: str | None = None
        self.last_dense_limit: int | None = None
        self.last_sparse_limit: int | None = None
        self.last_limit: int | None = None
        self.last_rrf_k: int | None = None
        self.last_rrf_weights: tuple[float, float] | None = None
        self.last_query_filter: models.Filter | None = None
        self.last_collection_name: str | None = None

    def search_hybrid(
        self,
        *,
        dense_query_vector: Any,
        sparse_query_text: str,
        dense_limit: int = 30,
        sparse_limit: int = 30,
        limit: int = 30,
        rrf_k: int = 60,
        rrf_weights: tuple[float, float] = (1.0, 1.0),
        query_filter: models.Filter | None = None,
        collection_name: str | None = None,
    ) -> tuple[SearchHit, ...]:
        if self.error:
            raise self.error
        self.last_dense_query_vector = dense_query_vector
        self.last_sparse_query_text = sparse_query_text
        self.last_dense_limit = dense_limit
        self.last_sparse_limit = sparse_limit
        self.last_limit = limit
        self.last_rrf_k = rrf_k
        self.last_rrf_weights = rrf_weights
        self.last_query_filter = query_filter
        self.last_collection_name = collection_name
        return self.hits


def _create_hit(
    point_id: str,
    score: float = 10.0,
    payload: Mapping[str, Any] | None = None,
) -> SearchHit:
    return SearchHit(
        point_id=point_id,
        score=score,
        payload=payload or {
            "content": "test content",
            "raw_content": "test raw",
            "zone": ZoneType.INTRO_ZONE.value,
            "page_numbers": [1],
            "chunk_index": 0,
            "is_table": False,
            "is_contact_card": False,
            "is_table_continuation": False,
            "table_columns": [],
            "char_count": 10,
            "token_estimate": 10,
        },
    )


class TestHybridRetrievalConfig:
    def test_invalid_int_fields(self) -> None:
        for field in ("dense_prefetch", "sparse_prefetch", "candidate_k", "rrf_k"):
            for bad_val in (0, -1, 1.5, True, False, "10", None):
                kwargs = {field: bad_val}
                with pytest.raises(HybridRetrievalValidationError, match=f"{field} phải là số nguyên dương"):
                    HybridRetrievalConfig(**kwargs)  # type: ignore

    def test_invalid_collection_name(self) -> None:
        for bad_name in ("", "   ", 123, None):
            with pytest.raises(HybridRetrievalValidationError):
                HybridRetrievalConfig(collection_name=bad_name)  # type: ignore

    def test_valid_config(self) -> None:
        config = HybridRetrievalConfig(
            dense_prefetch=40,
            sparse_prefetch=50,
            candidate_k=20,
            rrf_k=70,
            collection_name="test_col",
        )
        assert config.dense_prefetch == 40
        assert config.sparse_prefetch == 50
        assert config.candidate_k == 20
        assert config.rrf_k == 70
        assert config.collection_name == "test_col"


class TestHybridRetrieverConstructor:
    def test_invalid_embedding(self) -> None:
        with pytest.raises(HybridRetrievalValidationError, match="embedding phải là EmbeddingAdapter"):
            HybridRetriever(embedding="bad", vector_store=MockHybridStore())  # type: ignore

    def test_missing_search_hybrid(self) -> None:
        class BadStore:
            pass

        with pytest.raises(HybridRetrievalValidationError, match="vector_store phải cung cấp search_hybrid"):
            HybridRetriever(embedding=MockEmbeddingAdapter(), vector_store=BadStore())  # type: ignore

    def test_invalid_config_type(self) -> None:
        with pytest.raises(HybridRetrievalValidationError, match="config phải là HybridRetrievalConfig"):
            HybridRetriever(
                embedding=MockEmbeddingAdapter(),
                vector_store=MockHybridStore(),
                config="bad",  # type: ignore
            )

    def test_default_config(self) -> None:
        retriever = HybridRetriever(
            embedding=MockEmbeddingAdapter(),
            vector_store=MockHybridStore(),
            config=None,
        )
        assert isinstance(retriever.config, HybridRetrievalConfig)
        assert retriever.config.candidate_k == 30


class TestHybridRetrieverRetrieve:
    def test_empty_query_raises(self) -> None:
        retriever = HybridRetriever(embedding=MockEmbeddingAdapter(), vector_store=MockHybridStore())
        for bad_query in ("", "   "):
            with pytest.raises(DenseRetrievalValidationError, match="query không được rỗng"):
                retriever.retrieve(bad_query)

    def test_invalid_filters_raises(self) -> None:
        retriever = HybridRetriever(embedding=MockEmbeddingAdapter(), vector_store=MockHybridStore())
        with pytest.raises(HybridRetrievalValidationError, match="filters phải là RetrievalFilters"):
            retriever.retrieve("test query", filters="bad_filter")  # type: ignore

    def test_embedding_error_wrapped(self) -> None:
        embedding = MockEmbeddingAdapter(error=RuntimeError("embed fail"))
        retriever = HybridRetriever(embedding=embedding, vector_store=MockHybridStore())
        
        with pytest.raises(HybridRetrievalError, match="Không thể tạo query embedding: embed fail"):
            retriever.retrieve("test query")

    def test_embedding_shape_validation(self) -> None:
        store = MockHybridStore()

        # Trả về 2 vectors
        bad_embedding = MockEmbeddingAdapter(vectors=[[0.1], [0.2]])
        retriever = HybridRetriever(embedding=bad_embedding, vector_store=store)
        with pytest.raises(HybridRetrievalValidationError, match="Embedding adapter phải trả đúng một vector"):
            retriever.retrieve("test query")

        # Trả về text_count != 1
        bad_embedding = MockEmbeddingAdapter(stats=WRONG_COUNT_STATS)
        retriever = HybridRetriever(embedding=bad_embedding, vector_store=store)
        with pytest.raises(HybridRetrievalValidationError, match="Embedding stats phải ghi nhận đúng một query"):
            retriever.retrieve("test query")

        # Trả về truncated_text_count > 0
        bad_embedding = MockEmbeddingAdapter(stats=TRUNCATED_STATS)
        retriever = HybridRetriever(embedding=bad_embedding, vector_store=store)
        with pytest.raises(HybridRetrievalValidationError, match="Query embedding bị truncate"):
            retriever.retrieve("test query")

    def test_delegation_matches_config_and_inputs(self) -> None:
        embedding = MockEmbeddingAdapter(vectors=[[0.1, 0.2]])
        store = MockHybridStore()
        config = HybridRetrievalConfig(
            dense_prefetch=40,
            sparse_prefetch=50,
            candidate_k=25,
            rrf_k=65,
            collection_name="my_col",
        )
        retriever = HybridRetriever(embedding=embedding, vector_store=store, config=config)

        filters = RetrievalFilters(zones=[ZoneType.INTRO_ZONE])
        retriever.retrieve("   TEST  query  ", filters=filters)

        assert embedding.last_queries == ["TEST query"]
        np.testing.assert_allclose(store.last_dense_query_vector, [0.1, 0.2], rtol=1e-6)
        assert store.last_sparse_query_text == "TEST query"
        assert store.last_dense_limit == 40
        assert store.last_sparse_limit == 50
        assert store.last_limit == 25
        assert store.last_rrf_k == 65
        assert store.last_collection_name == "my_col"
        assert store.last_query_filter is not None
        assert len(store.last_query_filter.must) == 1

    def test_store_error_wrapped(self) -> None:
        store = MockHybridStore(error=RuntimeError("store failed"))
        retriever = HybridRetriever(embedding=MockEmbeddingAdapter(), vector_store=store)
        
        with pytest.raises(HybridRetrievalError, match="Hybrid search thất bại: store failed"):
            retriever.retrieve("test query")

    def test_mapping_and_ranks(self) -> None:
        id1 = str(uuid.uuid4())
        id2 = str(uuid.uuid4())
        store = MockHybridStore(hits=(_create_hit(id1), _create_hit(id2)))
        embedding = MockEmbeddingAdapter()
        retriever = HybridRetriever(embedding=embedding, vector_store=store)
        
        result = retriever.retrieve("test query")
        
        assert len(result.hits) == 2
        assert result.hits[0].chunk_id == id1
        assert result.hits[0].rank == 1
        assert result.hits[1].chunk_id == id2
        assert result.hits[1].rank == 2
        assert result.candidate_count == 2
        assert result.raw_candidate_count == 2
        assert result.duplicate_count == 0
        assert result.embedding_stats is embedding.stats

    def test_deduplication(self) -> None:
        id1 = str(uuid.uuid4())
        store = MockHybridStore(hits=(_create_hit(id1), _create_hit(id1)))
        retriever = HybridRetriever(embedding=MockEmbeddingAdapter(), vector_store=store)
        
        result = retriever.retrieve("test query")
        
        assert len(result.hits) == 1
        assert result.hits[0].chunk_id == id1
        assert result.candidate_count == 1
        assert result.raw_candidate_count == 2
        assert result.duplicate_count == 1

    def test_bad_hit_type_raises(self) -> None:
        store = MockHybridStore(hits=("not a hit",))  # type: ignore
        retriever = HybridRetriever(embedding=MockEmbeddingAdapter(), vector_store=store)
        
        with pytest.raises(HybridRetrievalValidationError, match="Vector store phải trả các phần tử SearchHit"):
            retriever.retrieve("test query")

    def test_filters_none(self) -> None:
        store = MockHybridStore()
        retriever = HybridRetriever(embedding=MockEmbeddingAdapter(), vector_store=store)
        
        retriever.retrieve("test query", filters=None)
        
        assert store.last_query_filter is None
