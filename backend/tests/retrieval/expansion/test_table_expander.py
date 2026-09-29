from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from typing import Any

import pytest

from src.ingestion.zone_detector import ZoneType
from src.retrieval.dense.dense_retriever import (
    DenseRetrievalResult,
    RetrievedChunk,
)
from src.embeddings.embeddings import EmbeddingBatchStats
from src.retrieval.expansion.table_expander import (
    ExpansionSource,
    TableExpansionConfig,
    TableExpansionError,
    TableExpansionValidationError,
    TableSiblingExpander,
)
from src.database.qdrant.vector_store import (
    DEFAULT_ALIAS_NAME,
    SearchHit,
    VectorStoreOperationError,
)
from src.retrieval.hybrid.hybrid_retriever import HybridRetrievalResult


GROUP_A = "88608c8b-304b-52f2-a5ed-0b80f1a56f55"
GROUP_B = "9d18969f-daff-5ed2-bdd6-7aa60d7aaae1"

CHUNK_A1 = "13d00261-a249-530e-b6bf-e66f3a61aeaf"
CHUNK_A2 = "26837011-7f1e-5795-9c6a-d6ad1786ba31"
CHUNK_A3 = "71c9120c-ae45-53fd-9144-6b6aa0813f2d"
CHUNK_A4 = "5ea35bc8-a241-5f0a-9b1e-2a5951d0ac5b"
CHUNK_B1 = "8cedce1a-7393-5733-96f8-ead167a6ea1b"
CHUNK_B2 = "f0dfb4c5-6d49-5e37-b6ff-bb11d50a8b11"
BODY_CHUNK = "36a88223-ad1d-56ba-9a5a-d1ec578e5c2a"
CONTACT_CHUNK = "e670b2ab-c6f0-549c-b007-4261863a39e0"


class FakeTableSiblingStore:
    """Fake chỉ cung cấp public table-sibling lookup surface."""

    def __init__(self) -> None:
        self.responses: dict[str, tuple[SearchHit, ...]] = {}
        self.errors: dict[str, Exception] = {}
        self.calls: list[dict[str, Any]] = []

    def get_table_siblings(
        self,
        table_group_id: str,
        *,
        collection_name: str | None = None,
    ) -> tuple[SearchHit, ...]:
        self.calls.append(
            {
                "table_group_id": table_group_id,
                "collection_name": collection_name,
            }
        )
        error = self.errors.get(table_group_id)
        if error is not None:
            raise error
        return self.responses.get(table_group_id, ())


def make_embedding_stats() -> EmbeddingBatchStats:
    """Tạo embedding trace hợp lệ cho DenseRetrievalResult fixture."""
    return EmbeddingBatchStats(
        kind="query",
        text_count=1,
        dimension=1024,
        elapsed_seconds=0.03,
        texts_per_second=33.33,
        max_sequence_length=2048,
        maximum_input_tokens=20,
        truncated_text_count=0,
        normalized=True,
    )


def make_retrieved_chunk(
    *,
    chunk_id: str,
    rank: int,
    score: float,
    page: int,
    is_table: bool = False,
    is_contact_card: bool = False,
    table_group_id: str | None = None,
    table_part_index: int | None = None,
    table_part_count: int | None = None,
    content: str | None = None,
) -> RetrievedChunk:
    """Tạo typed dense hit mà không phụ thuộc model hoặc Qdrant."""
    resolved_content = content or f"Nội dung chunk {chunk_id}"
    payload = make_payload(
        content=resolved_content,
        raw_content=resolved_content,
        page=page,
        chunk_index=rank - 1,
        is_table=is_table,
        is_contact_card=is_contact_card,
        table_group_id=table_group_id,
        table_part_index=table_part_index,
        table_part_count=table_part_count,
    )
    return RetrievedChunk(
        chunk_id=chunk_id,
        rank=rank,
        score=score,
        content=resolved_content,
        raw_content=resolved_content,
        header_prefix="[QUY CHẾ]",
        zone=ZoneType.POLICY_ZONE,
        page_numbers=(page,),
        source_file="STSV2025_ONLINE.pdf",
        chunk_index=rank - 1,
        doc_title="SỔ TAY SINH VIÊN HCMUS",
        chapter="QUY CHẾ HỌC VỤ",
        article="Điều 15",
        clause="2",
        point="b",
        is_table=is_table,
        is_contact_card=is_contact_card,
        table_group_id=table_group_id,
        table_part_index=table_part_index,
        table_part_count=table_part_count,
        is_table_continuation=(
            is_table
            and table_part_index is not None
            and table_part_index > 1
        ),
        table_title="Điều 15" if is_table else None,
        table_columns=("Thang điểm", "Xếp loại") if is_table else (),
        char_count=len(resolved_content),
        token_estimate=max(1, len(resolved_content.split())),
        payload=payload,
    )


def make_payload(
    *,
    content: str,
    raw_content: str,
    page: int,
    chunk_index: int,
    is_table: bool,
    is_contact_card: bool,
    table_group_id: str | None,
    table_part_index: int | None,
    table_part_count: int | None,
) -> dict[str, Any]:
    """Tạo payload đúng Chunk/Qdrant contract hiện tại."""
    return {
        "content": content,
        "raw_content": raw_content,
        "header_prefix": "[QUY CHẾ]",
        "zone": ZoneType.POLICY_ZONE.value,
        "page_numbers": [page],
        "page_num": page,
        "page_start": page,
        "page_end": page,
        "page_label": str(page),
        "doc_title": "SỔ TAY SINH VIÊN HCMUS",
        "chapter": "QUY CHẾ HỌC VỤ",
        "article": "Điều 15",
        "clause": "2",
        "point": "b",
        "source_file": "STSV2025_ONLINE.pdf",
        "chunk_index": chunk_index,
        "is_table": is_table,
        "is_contact_card": is_contact_card,
        "table_group_id": table_group_id,
        "table_part_index": table_part_index,
        "table_part_count": table_part_count,
        "is_table_continuation": bool(
            is_table
            and table_part_index is not None
            and table_part_index > 1
        ),
        "table_title": "Điều 15" if is_table else None,
        "table_columns": (
            ["Thang điểm", "Xếp loại"] if is_table else []
        ),
        "char_count": len(content),
        "token_estimate": max(1, len(content.split())),
    }


def make_sibling_hit(
    *,
    chunk_id: str,
    group_id: str,
    part_index: int,
    part_count: int,
    page: int,
    content: str | None = None,
) -> SearchHit:
    """Tạo metadata lookup hit; score 0 không phải dense score."""
    resolved_content = content or f"Bảng part {part_index}"
    return SearchHit(
        point_id=chunk_id,
        score=0.0,
        payload=make_payload(
            content=resolved_content,
            raw_content=resolved_content,
            page=page,
            chunk_index=100 + part_index,
            is_table=True,
            is_contact_card=False,
            table_group_id=group_id,
            table_part_index=part_index,
            table_part_count=part_count,
        ),
    )


def make_base_result(
    hits: tuple[RetrievedChunk, ...],
    *,
    query: str = "Điểm trung bình 4,5 được xếp loại gì?",
) -> DenseRetrievalResult:
    """Tạo immutable A0 result làm input cho table expansion."""
    return DenseRetrievalResult(
        query=query,
        hits=hits,
        embedding_stats=make_embedding_stats(),
        raw_candidate_count=len(hits),
        duplicate_count=0,
    )


def make_expander(
    *,
    config: TableExpansionConfig | None = None,
) -> tuple[TableSiblingExpander, FakeTableSiblingStore]:
    """Tạo expander cùng fake store mặc định."""
    store = FakeTableSiblingStore()
    expander = TableSiblingExpander(
        vector_store=store,
        config=config or TableExpansionConfig(),
    )
    return expander, store


def table_seed(
    *,
    chunk_id: str = CHUNK_A1,
    rank: int = 1,
    score: float = 0.8,
    group_id: str = GROUP_A,
    part_index: int = 1,
    part_count: int = 2,
    page: int = 78,
) -> RetrievedChunk:
    """Tạo một dense table seed có logical group metadata."""
    return make_retrieved_chunk(
        chunk_id=chunk_id,
        rank=rank,
        score=score,
        page=page,
        is_table=True,
        table_group_id=group_id,
        table_part_index=part_index,
        table_part_count=part_count,
    )


def body_hit(
    *,
    chunk_id: str = BODY_CHUNK,
    rank: int = 2,
    score: float = 0.7,
) -> RetrievedChunk:
    """Tạo dense body candidate không được table-expand."""
    return make_retrieved_chunk(
        chunk_id=chunk_id,
        rank=rank,
        score=score,
        page=90,
    )


class TestTableExpansionConfig:
    def test_defaults_are_bounded_and_target_production_alias(self) -> None:
        config = TableExpansionConfig()
        assert config.max_seed_groups == 3
        assert config.max_siblings_per_group == 3
        assert config.max_total_candidates == 40
        assert config.collection_name == DEFAULT_ALIAS_NAME
        assert config.fail_open is True

    @pytest.mark.parametrize(
        "field_name,value",
        [
            ("max_seed_groups", True),
            ("max_seed_groups", 0),
            ("max_siblings_per_group", -1),
            ("max_total_candidates", 0),
            ("max_total_candidates", 1.5),
        ],
    )
    def test_rejects_invalid_limits(self, field_name: str, value: Any) -> None:
        values = {field_name: value}
        with pytest.raises(TableExpansionValidationError, match=field_name):
            TableExpansionConfig(**values)

    def test_rejects_empty_collection_name(self) -> None:
        with pytest.raises(TableExpansionValidationError, match="collection_name"):
            TableExpansionConfig(collection_name="   ")

    def test_is_immutable(self) -> None:
        config = TableExpansionConfig()
        with pytest.raises(FrozenInstanceError):
            config.max_seed_groups = 5  # type: ignore[misc]


class TestSeedSelection:
    def test_body_and_contact_hits_do_not_trigger_lookup(self) -> None:
        expander, store = make_expander()
        contact = make_retrieved_chunk(
            chunk_id=CONTACT_CHUNK,
            rank=2,
            score=0.6,
            page=9,
            is_contact_card=True,
        )
        dense = make_base_result((body_hit(rank=1), contact))

        result = expander.expand(dense)

        assert store.calls == []
        assert [item.chunk.chunk_id for item in result.candidates] == [
            BODY_CHUNK,
            CONTACT_CHUNK,
        ]
        assert all(item.source is ExpansionSource.BASE for item in result.candidates)
        assert result.stats.queried_group_count == 0

    def test_table_without_group_id_does_not_trigger_lookup(self) -> None:
        expander, store = make_expander()
        malformed_seed = replace(
            table_seed(),
            table_group_id=None,
            payload={**table_seed().payload, "table_group_id": None},
        )

        result = expander.expand(make_base_result((malformed_seed,)))

        assert store.calls == []
        assert result.candidates[0].source is ExpansionSource.BASE

    def test_same_group_is_queried_only_once(self) -> None:
        expander, store = make_expander()
        first = table_seed()
        second = table_seed(
            chunk_id=CHUNK_A2,
            rank=2,
            score=0.7,
            part_index=2,
            page=79,
        )
        store.responses[GROUP_A] = (
            make_sibling_hit(
                chunk_id=CHUNK_A1,
                group_id=GROUP_A,
                part_index=1,
                part_count=2,
                page=78,
            ),
            make_sibling_hit(
                chunk_id=CHUNK_A2,
                group_id=GROUP_A,
                part_index=2,
                part_count=2,
                page=79,
            ),
        )

        expander.expand(make_base_result((first, second)))

        assert store.calls == [
            {
                "table_group_id": GROUP_A,
                "collection_name": DEFAULT_ALIAS_NAME,
            }
        ]

    def test_only_highest_ranked_groups_are_expanded(self) -> None:
        config = TableExpansionConfig(max_seed_groups=1)
        expander, store = make_expander(config=config)
        first = table_seed()
        second = table_seed(
            chunk_id=CHUNK_B1,
            rank=2,
            score=0.75,
            group_id=GROUP_B,
            page=79,
        )

        expander.expand(make_base_result((first, second)))

        assert [call["table_group_id"] for call in store.calls] == [GROUP_A]


class TestExpansionAndProvenance:
    def test_inserts_new_sibling_immediately_after_earliest_seed(self) -> None:
        expander, store = make_expander()
        seed = table_seed()
        body = body_hit()
        store.responses[GROUP_A] = (
            make_sibling_hit(
                chunk_id=CHUNK_A1,
                group_id=GROUP_A,
                part_index=1,
                part_count=2,
                page=78,
            ),
            make_sibling_hit(
                chunk_id=CHUNK_A2,
                group_id=GROUP_A,
                part_index=2,
                part_count=2,
                page=79,
                content="Từ 4 đến cận 5: Yếu",
            ),
        )

        result = expander.expand(make_base_result((seed, body)))

        assert [item.chunk.chunk_id for item in result.candidates] == [
            CHUNK_A1,
            CHUNK_A2,
            BODY_CHUNK,
        ]
        sibling = result.candidates[1]
        assert sibling.source is ExpansionSource.TABLE_SIBLING
        assert sibling.final_rank == 2
        assert sibling.base_rank is None
        assert sibling.base_score is None
        assert sibling.seed_chunk_id == CHUNK_A1
        assert sibling.table_group_id == GROUP_A
        assert sibling.expansion_reason == "same_table_group"
        assert sibling.chunk.content == "Từ 4 đến cận 5: Yếu"

    def test_promotes_existing_dense_sibling_and_preserves_its_score(self) -> None:
        expander, store = make_expander()
        seed = table_seed()
        body = body_hit()
        existing_sibling = table_seed(
            chunk_id=CHUNK_A2,
            rank=3,
            score=0.42,
            part_index=2,
            page=79,
        )
        store.responses[GROUP_A] = (
            make_sibling_hit(
                chunk_id=CHUNK_A1,
                group_id=GROUP_A,
                part_index=1,
                part_count=2,
                page=78,
            ),
            make_sibling_hit(
                chunk_id=CHUNK_A2,
                group_id=GROUP_A,
                part_index=2,
                part_count=2,
                page=79,
            ),
        )

        result = expander.expand(
            make_base_result((seed, body, existing_sibling))
        )

        assert [item.chunk.chunk_id for item in result.candidates] == [
            CHUNK_A1,
            CHUNK_A2,
            BODY_CHUNK,
        ]
        promoted = result.candidates[1]
        assert promoted.source is ExpansionSource.BASE_AND_TABLE_SIBLING
        assert promoted.base_rank == 3
        assert promoted.base_score == pytest.approx(0.42)
        assert promoted.final_rank == 2
        assert result.stats.promoted_base_sibling_count == 1
        assert result.stats.duplicate_count == 1

    def test_seed_keeps_original_dense_provenance(self) -> None:
        expander, store = make_expander()
        seed = table_seed(score=0.81)
        store.responses[GROUP_A] = (
            make_sibling_hit(
                chunk_id=CHUNK_A1,
                group_id=GROUP_A,
                part_index=1,
                part_count=1,
                page=78,
            ),
        )

        result = expander.expand(make_base_result((seed,)))

        candidate = result.candidates[0]
        assert candidate.source is ExpansionSource.BASE
        assert candidate.base_rank == 1
        assert candidate.base_score == pytest.approx(0.81)
        assert candidate.seed_chunk_id is None
        assert candidate.final_rank == 1

    def test_output_has_unique_chunk_ids_and_contiguous_final_ranks(self) -> None:
        expander, store = make_expander()
        store.responses[GROUP_A] = (
            make_sibling_hit(
                chunk_id=CHUNK_A1,
                group_id=GROUP_A,
                part_index=1,
                part_count=2,
                page=78,
            ),
            make_sibling_hit(
                chunk_id=CHUNK_A2,
                group_id=GROUP_A,
                part_index=2,
                part_count=2,
                page=79,
            ),
            make_sibling_hit(
                chunk_id=CHUNK_A2,
                group_id=GROUP_A,
                part_index=2,
                part_count=2,
                page=79,
            ),
        )

        result = expander.expand(make_base_result((table_seed(), body_hit())))

        ids = [item.chunk.chunk_id for item in result.candidates]
        assert len(ids) == len(set(ids))
        assert [item.final_rank for item in result.candidates] == list(
            range(1, len(result.candidates) + 1)
        )


class TestBudgets:
    def test_sibling_budget_prefers_nearest_parts_to_seed(self) -> None:
        config = TableExpansionConfig(max_siblings_per_group=2)
        expander, store = make_expander(config=config)
        seed = table_seed(
            chunk_id=CHUNK_A2,
            part_index=2,
            part_count=4,
            page=79,
        )
        store.responses[GROUP_A] = (
            make_sibling_hit(
                chunk_id=CHUNK_A1,
                group_id=GROUP_A,
                part_index=1,
                part_count=4,
                page=78,
            ),
            make_sibling_hit(
                chunk_id=CHUNK_A2,
                group_id=GROUP_A,
                part_index=2,
                part_count=4,
                page=79,
            ),
            make_sibling_hit(
                chunk_id=CHUNK_A3,
                group_id=GROUP_A,
                part_index=3,
                part_count=4,
                page=80,
            ),
            make_sibling_hit(
                chunk_id=CHUNK_A4,
                group_id=GROUP_A,
                part_index=4,
                part_count=4,
                page=81,
            ),
        )

        result = expander.expand(make_base_result((seed,)))

        assert [item.chunk.chunk_id for item in result.candidates] == [
            CHUNK_A2,
            CHUNK_A1,
            CHUNK_A3,
        ]
        assert result.stats.added_sibling_count == 2
        assert result.stats.skipped_by_sibling_budget == 1

    def test_total_candidate_budget_is_hard_limit(self) -> None:
        config = TableExpansionConfig(max_total_candidates=2)
        expander, store = make_expander(config=config)
        store.responses[GROUP_A] = (
            make_sibling_hit(
                chunk_id=CHUNK_A1,
                group_id=GROUP_A,
                part_index=1,
                part_count=3,
                page=78,
            ),
            make_sibling_hit(
                chunk_id=CHUNK_A2,
                group_id=GROUP_A,
                part_index=2,
                part_count=3,
                page=79,
            ),
            make_sibling_hit(
                chunk_id=CHUNK_A3,
                group_id=GROUP_A,
                part_index=3,
                part_count=3,
                page=80,
            ),
        )

        result = expander.expand(make_base_result((table_seed(), body_hit())))

        assert len(result.candidates) == 2
        assert result.stats.skipped_by_total_budget >= 1

    def test_base_candidates_are_not_dropped_when_budget_is_too_small(self) -> None:
        config = TableExpansionConfig(max_total_candidates=1)
        expander, _ = make_expander(config=config)
        dense = make_base_result((table_seed(), body_hit()))

        with pytest.raises(TableExpansionValidationError, match="base|budget"):
            expander.expand(dense)


class TestFailurePolicy:
    def test_fail_open_preserves_dense_results_and_records_failed_group(self) -> None:
        expander, store = make_expander(
            config=TableExpansionConfig(fail_open=True)
        )
        dense = make_base_result((table_seed(), body_hit()))
        root_error = VectorStoreOperationError("Qdrant timeout")
        store.errors[GROUP_A] = root_error

        result = expander.expand(dense)

        assert [item.chunk.chunk_id for item in result.candidates] == [
            CHUNK_A1,
            BODY_CHUNK,
        ]
        assert result.stats.failed_group_ids == (GROUP_A,)
        assert result.stats.failed_group_count == 1
        assert result.stats.added_sibling_count == 0

    def test_fail_closed_wraps_store_error_and_preserves_cause(self) -> None:
        expander, store = make_expander(
            config=TableExpansionConfig(fail_open=False)
        )
        root_error = VectorStoreOperationError("Qdrant timeout")
        store.errors[GROUP_A] = root_error

        with pytest.raises(TableExpansionError, match="sibling|table") as caught:
            expander.expand(make_base_result((table_seed(),)))

        assert caught.value.__cause__ is root_error

    def test_malformed_sibling_group_fails_closed(self) -> None:
        expander, store = make_expander(
            config=TableExpansionConfig(fail_open=False)
        )
        store.responses[GROUP_A] = (
            make_sibling_hit(
                chunk_id=CHUNK_B1,
                group_id=GROUP_B,
                part_index=1,
                part_count=1,
                page=79,
            ),
        )

        with pytest.raises(TableExpansionValidationError, match="table_group_id"):
            expander.expand(make_base_result((table_seed(),)))


class TestResultContract:
    def test_keeps_original_dense_result_for_a0_a1_comparison(self) -> None:
        expander, _ = make_expander()
        dense = make_base_result((body_hit(rank=1),))

        result = expander.expand(dense)

        assert result.base_result is dense
        assert result.query == dense.query
        assert result.base_candidate_count == 1
        assert result.expanded_candidate_count == 1
        assert result.stats.elapsed_seconds >= 0.0

    def test_result_and_candidates_are_immutable(self) -> None:
        expander, _ = make_expander()
        result = expander.expand(make_base_result((body_hit(rank=1),)))

        with pytest.raises(FrozenInstanceError):
            result.query = "changed"  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            result.candidates[0].final_rank = 10  # type: ignore[misc]

    def test_rejects_invalid_result_input(self) -> None:
        expander, _ = make_expander()
        with pytest.raises(TableExpansionValidationError, match="BaseRetrievalResult protocol"):
            expander.expand(object())  # type: ignore[arg-type]

    def test_accepts_hybrid_retrieval_result(self) -> None:
        expander, store = make_expander()

        # Tạo HybridRetrievalResult với table seed
        hits = (
            table_seed(rank=1, group_id=GROUP_A, part_index=1, part_count=2),
            body_hit(rank=2),
        )
        hybrid = HybridRetrievalResult(
            query="test hybrid table",
            hits=hits,
            embedding_stats=make_embedding_stats(),
            raw_candidate_count=2,
            duplicate_count=0,
        )

        # Trả về sibling
        sibling_payload = make_payload(
            content="Sibling",
            raw_content="Sibling",
            page=1,
            chunk_index=3,
            is_table=True,
            is_contact_card=False,
            table_group_id=GROUP_A,
            table_part_index=2,
            table_part_count=2,
        )
        store.responses[GROUP_A] = (
            SearchHit(point_id=CHUNK_A2, score=0.0, payload=sibling_payload),
        )

        result = expander.expand(hybrid)

        assert result.base_result is hybrid
        assert result.expanded_candidate_count == 3

        # Verify rank sequence and provenance
        ranks = [c.final_rank for c in result.candidates]
        assert ranks == [1, 2, 3]

        # Chunk 1 (Table A) -> Chunk 2 (Table A Sibling) -> Chunk 3 (Body)
        assert result.candidates[0].source == ExpansionSource.BASE
        assert result.candidates[1].source == ExpansionSource.TABLE_SIBLING
        assert result.candidates[1].chunk.chunk_id == CHUNK_A2
        assert result.candidates[2].source == ExpansionSource.BASE
        assert result.candidates[2].chunk.chunk_id == BODY_CHUNK


class TestAblationFlags:
    """Kiểm thử các rule P1-P3 từ plan.md (bước 8.3)."""

    @pytest.fixture
    def setup_ablation(self):
        """Setup 2 table seeds (GROUP_A = target, GROUP_B = non-target)."""
        store = FakeTableSiblingStore()

        chunk_b3_id = "33333333-3333-3333-3333-333333333333"
        chunk_b4_id = "44444444-4444-4444-4444-444444444444"
        chunk_b5_id = "55555555-5555-5555-5555-555555555555"

        hits = (
            table_seed(chunk_id=CHUNK_A1, rank=1, group_id=GROUP_A, part_index=1, part_count=2),
            table_seed(chunk_id=CHUNK_B1, rank=2, group_id=GROUP_B, part_index=1, part_count=5),
            table_seed(chunk_id=CHUNK_B2, rank=3, group_id=GROUP_B, part_index=2, part_count=5), # base sibling of B (distance 1)
            table_seed(chunk_id=chunk_b3_id, rank=4, group_id=GROUP_B, part_index=3, part_count=5), # base sibling of B (distance 2)
            body_hit(rank=5),
        )
        base_result = make_base_result(hits)

        # Sibling A (added)
        store.responses[GROUP_A] = (
            make_sibling_hit(chunk_id=CHUNK_A2, group_id=GROUP_A, part_index=2, part_count=2, page=1),
        )

        # Sibling B
        # Raw siblings: B2 (base, dist 1), B3 (base, dist 2), B4 (added, dist 3), B5 (added, dist 4)
        store.responses[GROUP_B] = (
            make_sibling_hit(chunk_id=CHUNK_B2, group_id=GROUP_B, part_index=2, part_count=5, page=1),
            make_sibling_hit(chunk_id=chunk_b3_id, group_id=GROUP_B, part_index=3, part_count=5, page=1),
            make_sibling_hit(chunk_id=chunk_b4_id, group_id=GROUP_B, part_index=4, part_count=5, page=1),
            make_sibling_hit(chunk_id=chunk_b5_id, group_id=GROUP_B, part_index=5, part_count=5, page=1),
        )
        return store, base_result, chunk_b3_id, chunk_b4_id, chunk_b5_id

    def test_p0_baseline_expands_all(self, setup_ablation):
        store, base_result, chunk_b3_id, chunk_b4_id, chunk_b5_id = setup_ablation
        # P0: mọi flag = True, limit = 2
        config = TableExpansionConfig(
            max_siblings_per_group=2,
            expand_target_seeds=True,
            expand_non_target_seeds=True,
            promote_non_target_base_siblings=True,
            add_non_target_new_siblings=True,
        )
        expander = TableSiblingExpander(vector_store=store, config=config)
        result = expander.expand(base_result, target_group_ids={GROUP_A})

        # Target (A) expander: adds A2
        # Non-Target (B) expander: promotes B2, B3 (budget 2, so B4, B5 are skipped)
        # Expected ranks: A1, A2, B1, B2, B3, body
        assert result.expanded_candidate_count == 6
        assert result.candidates[1].chunk.chunk_id == CHUNK_A2
        assert result.candidates[3].chunk.chunk_id == CHUNK_B2
        assert result.candidates[4].chunk.chunk_id == chunk_b3_id

    def test_p1_no_non_target_expansion(self, setup_ablation):
        store, base_result, chunk_b3_id, chunk_b4_id, chunk_b5_id = setup_ablation
        config = TableExpansionConfig(
            max_siblings_per_group=2,
            expand_target_seeds=True,
            expand_non_target_seeds=False, # P1
            promote_non_target_base_siblings=True,
            add_non_target_new_siblings=True,
        )
        expander = TableSiblingExpander(vector_store=store, config=config)
        result = expander.expand(base_result, target_group_ids={GROUP_A})

        # Non-target (B) is NOT expanded at all
        # Expected ranks: A1, A2, B1, B2 (base), B3 (base), body
        assert result.expanded_candidate_count == 6
        assert result.candidates[1].chunk.chunk_id == CHUNK_A2
        assert result.candidates[2].chunk.chunk_id == CHUNK_B1
        assert result.candidates[3].chunk.chunk_id == CHUNK_B2
        assert result.candidates[3].source == ExpansionSource.BASE
        assert result.candidates[4].chunk.chunk_id == chunk_b3_id
        assert result.candidates[4].source == ExpansionSource.BASE

    def test_p2_no_non_target_base_promotion(self, setup_ablation):
        store, base_result, chunk_b3_id, chunk_b4_id, chunk_b5_id = setup_ablation
        config = TableExpansionConfig(
            max_siblings_per_group=2,
            expand_target_seeds=True,
            expand_non_target_seeds=True,
            promote_non_target_base_siblings=False, # P2
            add_non_target_new_siblings=True,
        )
        expander = TableSiblingExpander(vector_store=store, config=config)
        result = expander.expand(base_result, target_group_ids={GROUP_A})

        # B expands: B2 and B3 (base) are NOT promoted. B4 and B5 (added) are selected to fill the quota of 2!
        # Ranks: A1, A2, B1, B4 (added), B5 (added), B2 (base), B3 (base), body
        assert result.expanded_candidate_count == 8
        assert result.candidates[1].chunk.chunk_id == CHUNK_A2
        assert result.candidates[2].chunk.chunk_id == CHUNK_B1
        assert result.candidates[3].chunk.chunk_id == chunk_b4_id
        assert result.candidates[3].source == ExpansionSource.TABLE_SIBLING
        assert result.candidates[4].chunk.chunk_id == chunk_b5_id
        assert result.candidates[4].source == ExpansionSource.TABLE_SIBLING
        assert result.candidates[5].chunk.chunk_id == CHUNK_B2
        assert result.candidates[5].source == ExpansionSource.BASE
        assert result.candidates[6].chunk.chunk_id == chunk_b3_id
        assert result.candidates[6].source == ExpansionSource.BASE

    def test_p3_no_non_target_added_siblings(self, setup_ablation):
        store, base_result, chunk_b3_id, chunk_b4_id, chunk_b5_id = setup_ablation
        config = TableExpansionConfig(
            max_siblings_per_group=2,
            expand_target_seeds=True,
            expand_non_target_seeds=True,
            promote_non_target_base_siblings=True,
            add_non_target_new_siblings=False, # P3
        )
        expander = TableSiblingExpander(vector_store=store, config=config)
        result = expander.expand(base_result, target_group_ids={GROUP_A})

        # B expands: B2 and B3 (base) are promoted. B4 and B5 are skipped (since added is False, but also budget is 2).
        assert result.expanded_candidate_count == 6
        assert result.candidates[1].chunk.chunk_id == CHUNK_A2
        assert result.candidates[2].chunk.chunk_id == CHUNK_B1
        assert result.candidates[3].chunk.chunk_id == CHUNK_B2
        assert result.candidates[3].source == ExpansionSource.BASE_AND_TABLE_SIBLING
        assert result.candidates[4].chunk.chunk_id == chunk_b3_id
        assert result.candidates[4].source == ExpansionSource.BASE_AND_TABLE_SIBLING


