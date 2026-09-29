from __future__ import annotations

from dataclasses import FrozenInstanceError
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pytest
from qdrant_client import models

from src.ingestion.zone_detector import ZoneType
from src.retrieval.dense.dense_retriever import (
    DenseRetrievalConfig,
    DenseRetrievalError,
    DenseRetrievalValidationError,
    DenseRetriever,
    RetrievalFilters,
    RetrievedChunk,
)
from src.embeddings.embeddings import (
    EmbeddingBatch,
    EmbeddingBatchStats,
    EmbeddingModelSpec,
)
from src.database.qdrant.vector_store import (
    DEFAULT_ALIAS_NAME,
    PointValidationError,
    SearchHit,
    VectorStoreOperationError,
)


CHUNK_A = "13d00261-a249-530e-b6bf-e66f3a61aeaf"
CHUNK_B = "26837011-7f1e-5795-9c6a-d6ad1786ba31"
TABLE_GROUP = "88608c8b-304b-52f2-a5ed-0b80f1a56f55"


class FakeEmbeddingAdapter:
    """Embedding fake có lịch sử lời gọi và output cấu hình được."""

    def __init__(self) -> None:
        self._spec = EmbeddingModelSpec(
            model_name="test/query-encoder",
            revision="test-revision",
            normalize_embeddings=True,
            expected_dimension=3,
        )
        self.query_calls: list[tuple[str, ...]] = []
        self.error: Exception | None = None
        self.output = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    @property
    def spec(self) -> EmbeddingModelSpec:
        return self._spec

    @property
    def dimension(self) -> int:
        return 3

    def encode_queries(self, texts: Sequence[str]) -> EmbeddingBatch:
        normalized = tuple(texts)
        self.query_calls.append(normalized)
        if self.error is not None:
            raise self.error
        vectors = np.asarray(self.output, dtype=np.float32)
        dimension = vectors.shape[1] if vectors.ndim == 2 else 0
        return EmbeddingBatch(
            vectors=vectors,
            stats=EmbeddingBatchStats(
                kind="query",
                text_count=len(normalized),
                dimension=dimension,
                elapsed_seconds=0.001,
                texts_per_second=1000.0,
                max_sequence_length=512,
                maximum_input_tokens=12,
                truncated_text_count=0,
                normalized=True,
            ),
        )

    def encode_documents(self, texts: Sequence[str]) -> EmbeddingBatch:
        raise AssertionError("DenseRetriever không được embed document ở runtime.")


class FakeDenseVectorStore:
    """Vector-store fake chỉ triển khai surface search cần cho retriever."""

    def __init__(self) -> None:
        self.search_calls: list[dict[str, Any]] = []
        self.response: tuple[SearchHit, ...] = ()
        self.error: Exception | None = None

    def search_dense(
        self,
        query_vector: Sequence[float],
        *,
        limit: int,
        query_filter: models.Filter | None,
        score_threshold: float | None,
        with_vectors: bool,
        collection_name: str | None,
    ) -> tuple[SearchHit, ...]:
        self.search_calls.append(
            {
                "query_vector": tuple(query_vector),
                "limit": limit,
                "query_filter": query_filter,
                "score_threshold": score_threshold,
                "with_vectors": with_vectors,
                "collection_name": collection_name,
            }
        )
        if self.error is not None:
            raise self.error
        return self.response


def make_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "content": "[SỔ TAY] Nội dung kiểm tra",
        "raw_content": "Nội dung kiểm tra",
        "header_prefix": "[SỔ TAY]",
        "zone": ZoneType.POLICY_ZONE.value,
        "page_numbers": [14, 15],
        "doc_title": "SỔ TAY SINH VIÊN HCMUS",
        "chapter": "QUY CHẾ HỌC VỤ",
        "article": "Điều 15",
        "clause": "2",
        "point": None,
        "source_file": "STSV2025_ONLINE.pdf",
        "chunk_index": 42,
        "is_table": False,
        "is_contact_card": False,
        "table_group_id": None,
        "table_part_index": None,
        "table_part_count": None,
        "is_table_continuation": False,
        "table_title": None,
        "table_columns": [],
        "char_count": 30,
        "token_estimate": 8,
    }
    payload.update(overrides)
    return payload


def make_search_hit(
    *,
    point_id: str = CHUNK_A,
    score: float = 0.91,
    payload: Mapping[str, Any] | None = None,
) -> SearchHit:
    return SearchHit(
        point_id=point_id,
        score=score,
        payload=make_payload() if payload is None else payload,
    )


def make_retriever(
    *,
    config: DenseRetrievalConfig | None = None,
) -> tuple[DenseRetriever, FakeEmbeddingAdapter, FakeDenseVectorStore]:
    embedding = FakeEmbeddingAdapter()
    store = FakeDenseVectorStore()
    retriever = DenseRetriever(
        embedding=embedding,
        vector_store=store,
        config=config or DenseRetrievalConfig(candidate_k=30),
    )
    return retriever, embedding, store


def filter_conditions(
    query_filter: models.Filter,
) -> dict[str, models.FieldCondition]:
    conditions = query_filter.must or []
    assert all(isinstance(item, models.FieldCondition) for item in conditions)
    return {item.key: item for item in conditions}


class TestDenseRetrievalConfig:
    def test_defaults_target_production_alias(self) -> None:
        config = DenseRetrievalConfig()
        assert config.collection_name == DEFAULT_ALIAS_NAME
        assert config.candidate_k == 30
        assert config.score_threshold is None

    @pytest.mark.parametrize("candidate_k", [True, False, 0, -1, 1.5, "10"])
    def test_rejects_invalid_candidate_k(self, candidate_k: Any) -> None:
        with pytest.raises(DenseRetrievalValidationError, match="candidate_k"):
            DenseRetrievalConfig(candidate_k=candidate_k)

    @pytest.mark.parametrize(
        "score_threshold",
        [True, False, float("nan"), float("inf"), "0.5"],
    )
    def test_rejects_invalid_score_threshold(self, score_threshold: Any) -> None:
        with pytest.raises(DenseRetrievalValidationError, match="score_threshold"):
            DenseRetrievalConfig(score_threshold=score_threshold)

    def test_is_immutable(self) -> None:
        config = DenseRetrievalConfig()
        with pytest.raises(FrozenInstanceError):
            config.candidate_k = 50  # type: ignore[misc]


class TestRetrievalFilters:
    def test_normalizes_sequences_without_losing_meaning(self) -> None:
        filters = RetrievalFilters(
            zones=[ZoneType.POLICY_ZONE, ZoneType.POLICY_ZONE],
            page_numbers=[15, 14, 15],
            source_file="  STSV2025_ONLINE.pdf  ",
            is_table=False,
        )
        assert filters.zones == (ZoneType.POLICY_ZONE,)
        assert filters.page_numbers == (14, 15)
        assert filters.source_file == "STSV2025_ONLINE.pdf"

    @pytest.mark.parametrize("page_numbers", [[0], [-1], [True], [1.5]])
    def test_rejects_invalid_page_numbers(self, page_numbers: Any) -> None:
        with pytest.raises(DenseRetrievalValidationError, match="page_numbers"):
            RetrievalFilters(page_numbers=page_numbers)

    def test_rejects_empty_filters(self) -> None:
        with pytest.raises(DenseRetrievalValidationError, match="ít nhất"):
            RetrievalFilters()


class TestDenseRetrieverHappyPath:
    def test_normalizes_query_embeds_once_and_searches_alias(self) -> None:
        retriever, embedding, store = make_retriever()
        store.response = (make_search_hit(),)

        result = retriever.retrieve("  Điều\u00a0 15   quy định  4,5 điểm?  ")

        assert result.query == "Điều 15 quy định 4,5 điểm?"
        assert embedding.query_calls == [(result.query,)]
        assert len(store.search_calls) == 1
        call = store.search_calls[0]
        assert call["query_vector"] == (1.0, 0.0, 0.0)
        assert call["limit"] == 30
        assert call["query_filter"] is None
        assert call["score_threshold"] is None
        assert call["with_vectors"] is False
        assert call["collection_name"] == DEFAULT_ALIAS_NAME

    def test_maps_payload_to_typed_domain_result_with_provenance(self) -> None:
        retriever, _, store = make_retriever()
        store.response = (make_search_hit(),)

        result = retriever.retrieve("Điều 15 là gì?")

        assert result.candidate_count == 1
        assert result.embedding_stats.kind == "query"
        hit = result.hits[0]
        assert isinstance(hit, RetrievedChunk)
        assert hit.chunk_id == CHUNK_A
        assert hit.rank == 1
        assert hit.score == pytest.approx(0.91)
        assert hit.content == "[SỔ TAY] Nội dung kiểm tra"
        assert hit.raw_content == "Nội dung kiểm tra"
        assert hit.zone is ZoneType.POLICY_ZONE
        assert hit.page_numbers == (14, 15)
        assert hit.page_label == "14-15"
        assert hit.source_file == "STSV2025_ONLINE.pdf"
        assert hit.chunk_index == 42
        assert hit.article == "Điều 15"
        assert hit.payload["doc_title"] == "SỔ TAY SINH VIÊN HCMUS"

    def test_preserves_ranking_and_deduplicates_chunk_ids(self) -> None:
        retriever, _, store = make_retriever()
        store.response = (
            make_search_hit(point_id=CHUNK_A, score=0.95),
            make_search_hit(point_id=CHUNK_A, score=0.90),
            make_search_hit(point_id=CHUNK_B, score=0.80),
        )

        result = retriever.retrieve("quy chế học vụ")

        assert [hit.chunk_id for hit in result.hits] == [CHUNK_A, CHUNK_B]
        assert [hit.rank for hit in result.hits] == [1, 2]
        assert [hit.score for hit in result.hits] == pytest.approx([0.95, 0.80])
        assert result.raw_candidate_count == 3
        assert result.duplicate_count == 1

    def test_returns_empty_result_without_treating_it_as_error(self) -> None:
        retriever, _, store = make_retriever()
        store.response = ()

        result = retriever.retrieve("nội dung không tồn tại")

        assert result.hits == ()
        assert result.candidate_count == 0
        assert result.raw_candidate_count == 0

    def test_passes_score_threshold_from_config(self) -> None:
        retriever, _, store = make_retriever(
            config=DenseRetrievalConfig(
                candidate_k=20,
                score_threshold=0.35,
            )
        )

        retriever.retrieve("điểm rèn luyện")

        assert store.search_calls[0]["limit"] == 20
        assert store.search_calls[0]["score_threshold"] == pytest.approx(0.35)


class TestFilterMapping:
    def test_maps_explicit_filters_to_qdrant_filter(self) -> None:
        retriever, _, store = make_retriever()
        filters = RetrievalFilters(
            zones=(ZoneType.POLICY_ZONE,),
            page_numbers=(14, 15),
            source_file="STSV2025_ONLINE.pdf",
            is_table=False,
            is_contact_card=False,
            table_group_id=TABLE_GROUP,
        )

        retriever.retrieve("Điều 15", filters=filters)

        query_filter = store.search_calls[0]["query_filter"]
        assert isinstance(query_filter, models.Filter)
        conditions = filter_conditions(query_filter)
        assert set(conditions) == {
            "zone",
            "page_numbers",
            "source_file",
            "is_table",
            "is_contact_card",
            "table_group_id",
        }
        assert conditions["zone"].match == models.MatchAny(
            any=[ZoneType.POLICY_ZONE.value]
        )
        assert conditions["page_numbers"].match == models.MatchAny(any=[14, 15])
        assert conditions["source_file"].match == models.MatchValue(
            value="STSV2025_ONLINE.pdf"
        )
        assert conditions["is_table"].match == models.MatchValue(value=False)

    def test_baseline_does_not_create_implicit_intent_filter(self) -> None:
        retriever, _, store = make_retriever()

        retriever.retrieve("email của Phòng Đào tạo là gì?")

        assert store.search_calls[0]["query_filter"] is None


class TestInputAndEmbeddingValidation:
    @pytest.mark.parametrize("query", ["", "   ", "\u00a0\n\t"])
    def test_rejects_blank_query_without_calling_dependencies(self, query: str) -> None:
        retriever, embedding, store = make_retriever()
        with pytest.raises(DenseRetrievalValidationError, match="query"):
            retriever.retrieve(query)
        assert embedding.query_calls == []
        assert store.search_calls == []

    def test_rejects_non_string_query(self) -> None:
        retriever, _, _ = make_retriever()
        with pytest.raises(DenseRetrievalValidationError, match="query"):
            retriever.retrieve(123)  # type: ignore[arg-type]

    @pytest.mark.parametrize("row_count", [0, 2])
    def test_requires_exactly_one_vector_for_one_query(self, row_count: int) -> None:
        retriever, embedding, store = make_retriever()
        embedding.output = np.zeros((row_count, 3), dtype=np.float32)

        with pytest.raises(DenseRetrievalValidationError, match="một|1"):
            retriever.retrieve("học phí")

        assert store.search_calls == []

    def test_delegates_vector_validation_to_vector_store(self) -> None:
        retriever, embedding, store = make_retriever()
        embedding.output = np.array([[np.nan, 0.0, 1.0]], dtype=np.float32)
        root_error = PointValidationError("query_vector chứa NaN hoặc Inf")
        store.error = root_error

        with pytest.raises(DenseRetrievalError, match="Qdrant|vector") as caught:
            retriever.retrieve("học phí")

        delegated_vector = store.search_calls[0]["query_vector"]
        assert math.isnan(delegated_vector[0])
        assert delegated_vector[1:] == (0.0, 1.0)
        assert caught.value.__cause__ is root_error

    def test_rejects_truncated_query_embedding(self) -> None:
        retriever, embedding, _ = make_retriever()
        original_encode = embedding.encode_queries

        def truncated(texts: Sequence[str]) -> EmbeddingBatch:
            batch = original_encode(texts)
            return EmbeddingBatch(
                vectors=batch.vectors,
                stats=EmbeddingBatchStats(
                    kind="query",
                    text_count=1,
                    dimension=3,
                    elapsed_seconds=0.001,
                    texts_per_second=1000.0,
                    max_sequence_length=2,
                    maximum_input_tokens=5,
                    truncated_text_count=1,
                    normalized=True,
                ),
            )

        embedding.encode_queries = truncated  # type: ignore[method-assign]
        with pytest.raises(DenseRetrievalValidationError, match="truncate"):
            retriever.retrieve("một truy vấn dài")


class TestSearchHitValidation:
    @pytest.mark.parametrize(
        ("payload", "message"),
        [
            ({}, "content"),
            (make_payload(content=""), "content"),
            (make_payload(zone="UNKNOWN"), "zone"),
            (make_payload(page_numbers=[]), "page_numbers"),
            (make_payload(page_numbers=[0]), "page_numbers"),
            (make_payload(chunk_index=True), "chunk_index"),
            (make_payload(is_table="false"), "is_table"),
        ],
    )
    def test_rejects_malformed_payload(
        self,
        payload: Mapping[str, Any],
        message: str,
    ) -> None:
        retriever, _, store = make_retriever()
        store.response = (make_search_hit(payload=payload),)

        with pytest.raises(DenseRetrievalValidationError, match=message):
            retriever.retrieve("quy chế")

    @pytest.mark.parametrize("score", [float("nan"), float("inf"), "0.9"])
    def test_rejects_invalid_score(self, score: Any) -> None:
        retriever, _, store = make_retriever()
        store.response = (make_search_hit(score=score),)
        with pytest.raises(DenseRetrievalValidationError, match="score"):
            retriever.retrieve("quy chế")

    def test_rejects_invalid_chunk_id(self) -> None:
        retriever, _, store = make_retriever()
        store.response = (make_search_hit(point_id="not-a-uuid"),)
        with pytest.raises(DenseRetrievalValidationError, match="chunk_id"):
            retriever.retrieve("quy chế")

    def test_domain_result_is_immutable(self) -> None:
        retriever, _, store = make_retriever()
        store.response = (make_search_hit(),)
        hit = retriever.retrieve("quy chế").hits[0]
        with pytest.raises(FrozenInstanceError):
            hit.score = 0.0  # type: ignore[misc]


class TestFailureBoundary:
    def test_wraps_embedding_failure_and_preserves_cause(self) -> None:
        retriever, embedding, store = make_retriever()
        root_error = RuntimeError("model unavailable")
        embedding.error = root_error

        with pytest.raises(DenseRetrievalError, match="embedding") as caught:
            retriever.retrieve("học phí")

        assert caught.value.__cause__ is root_error
        assert store.search_calls == []

    def test_wraps_vector_store_failure_and_preserves_cause(self) -> None:
        retriever, _, store = make_retriever()
        root_error = VectorStoreOperationError("Qdrant timeout")
        store.error = root_error

        with pytest.raises(DenseRetrievalError, match="Qdrant|vector") as caught:
            retriever.retrieve("học phí")

        assert caught.value.__cause__ is root_error

    def test_does_not_swallow_programming_errors_from_result_mapping(self) -> None:
        retriever, _, store = make_retriever()
        store.response = (object(),)  # type: ignore[assignment]

        with pytest.raises(DenseRetrievalValidationError, match="SearchHit"):
            retriever.retrieve("học phí")
