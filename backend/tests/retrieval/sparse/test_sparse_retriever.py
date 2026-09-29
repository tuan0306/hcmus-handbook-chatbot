"""Unit tests cho SparseRetriever."""

from __future__ import annotations

import uuid
from typing import Any, Mapping

import pytest
from qdrant_client import models

from src.retrieval.dense.dense_retriever import DenseRetrievalValidationError, RetrievalFilters
from src.retrieval.sparse.sparse_retriever import (
    SparseRetriever,
    SparseRetrievalConfig,
    SparseRetrievalError,
    SparseRetrievalValidationError,
)
from src.database.qdrant.vector_store import SearchHit
from src.ingestion.zone_detector import ZoneType


class MockSparseStore:
    def __init__(self, hits: tuple[SearchHit, ...] = (), error: Exception | None = None):
        self.hits = hits
        self.error = error
        self.last_query_text: str | None = None
        self.last_limit: int | None = None
        self.last_query_filter: models.Filter | None = None
        self.last_collection_name: str | None = None

    def search_sparse(
        self,
        query_text: str,
        *,
        limit: int,
        query_filter: models.Filter | None,
        collection_name: str | None,
    ) -> tuple[SearchHit, ...]:
        if self.error:
            raise self.error
        self.last_query_text = query_text
        self.last_limit = limit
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


class TestSparseRetrievalConfig:
    def test_invalid_candidate_k(self) -> None:
        for bad_k in (0, -1, 1.5, True, False, "10", None):
            with pytest.raises(SparseRetrievalValidationError, match="candidate_k phải là số nguyên dương"):
                SparseRetrievalConfig(candidate_k=bad_k)  # type: ignore

    def test_invalid_collection_name(self) -> None:
        for bad_name in ("", "   ", 123, None):
            with pytest.raises(SparseRetrievalValidationError):
                SparseRetrievalConfig(collection_name=bad_name)  # type: ignore

    def test_valid_config(self) -> None:
        config = SparseRetrievalConfig(candidate_k=1, collection_name="test_col")
        assert config.candidate_k == 1
        assert config.collection_name == "test_col"


class TestSparseRetrieverConstructor:
    def test_missing_search_sparse(self) -> None:
        class BadStore:
            pass

        with pytest.raises(SparseRetrievalValidationError, match="vector_store phải cung cấp search_sparse"):
            SparseRetriever(vector_store=BadStore())  # type: ignore

    def test_invalid_config_type(self) -> None:
        with pytest.raises(SparseRetrievalValidationError, match="config phải là SparseRetrievalConfig"):
            SparseRetriever(vector_store=MockSparseStore(), config="bad")  # type: ignore

    def test_default_config(self) -> None:
        retriever = SparseRetriever(vector_store=MockSparseStore(), config=None)
        assert isinstance(retriever.config, SparseRetrievalConfig)


class TestSparseRetrieverRetrieve:
    def test_empty_query_raises(self) -> None:
        retriever = SparseRetriever(vector_store=MockSparseStore())
        for bad_query in ("", "   "):
            with pytest.raises(DenseRetrievalValidationError, match="query không được rỗng"):
                retriever.retrieve(bad_query)

    def test_invalid_filters_raises(self) -> None:
        retriever = SparseRetriever(vector_store=MockSparseStore())
        with pytest.raises(SparseRetrievalValidationError, match="filters phải là RetrievalFilters"):
            retriever.retrieve("test query", filters="bad_filter")  # type: ignore

    def test_delegation_matches_config_and_inputs(self) -> None:
        store = MockSparseStore()
        config = SparseRetrievalConfig(candidate_k=15, collection_name="my_col")
        retriever = SparseRetriever(vector_store=store, config=config)

        filters = RetrievalFilters(zones=[ZoneType.INTRO_ZONE])
        retriever.retrieve("   TEST  query  ", filters=filters)

        assert store.last_query_text == "TEST query"
        assert store.last_limit == 15
        assert store.last_collection_name == "my_col"
        assert store.last_query_filter is not None
        assert len(store.last_query_filter.must) == 1

    def test_store_error_wrapped(self) -> None:
        store = MockSparseStore(error=RuntimeError("store failed"))
        retriever = SparseRetriever(vector_store=store)
        
        with pytest.raises(SparseRetrievalError, match="Sparse search thất bại: store failed"):
            retriever.retrieve("test query")

    def test_mapping_and_ranks(self) -> None:
        id1 = str(uuid.uuid4())
        id2 = str(uuid.uuid4())
        store = MockSparseStore(hits=(_create_hit(id1), _create_hit(id2)))
        retriever = SparseRetriever(vector_store=store)
        
        result = retriever.retrieve("test query")
        
        assert len(result.hits) == 2
        assert result.hits[0].chunk_id == id1
        assert result.hits[0].rank == 1
        assert result.hits[1].chunk_id == id2
        assert result.hits[1].rank == 2
        assert result.candidate_count == 2
        assert result.raw_candidate_count == 2
        assert result.duplicate_count == 0

    def test_deduplication(self) -> None:
        id1 = str(uuid.uuid4())
        store = MockSparseStore(hits=(_create_hit(id1), _create_hit(id1)))
        retriever = SparseRetriever(vector_store=store)
        
        result = retriever.retrieve("test query")
        
        assert len(result.hits) == 1
        assert result.hits[0].chunk_id == id1
        assert result.candidate_count == 1
        assert result.raw_candidate_count == 2
        assert result.duplicate_count == 1

    def test_bad_hit_type_raises(self) -> None:
        store = MockSparseStore(hits=("not a hit",))  # type: ignore
        retriever = SparseRetriever(vector_store=store)
        
        with pytest.raises(SparseRetrievalValidationError, match="Vector store phải trả các phần tử SearchHit"):
            retriever.retrieve("test query")

    def test_empty_result(self) -> None:
        store = MockSparseStore(hits=())
        retriever = SparseRetriever(vector_store=store)
        
        result = retriever.retrieve("test query")
        
        assert len(result.hits) == 0
        assert result.candidate_count == 0
        assert result.raw_candidate_count == 0
        assert result.duplicate_count == 0

    def test_filters_none(self) -> None:
        store = MockSparseStore()
        retriever = SparseRetriever(vector_store=store)
        
        retriever.retrieve("test query", filters=None)
        
        assert store.last_query_filter is None
