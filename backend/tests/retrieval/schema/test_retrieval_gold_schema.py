from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest
from pydantic import ValidationError

import src.retrieval.evaluation_schema as schema
from src.retrieval.evaluation_schema import (
    APPROVED_CATEGORY_QUOTAS,
    GOLD_SCHEMA_VERSION,
    GOLD_SET_ID,
    GoldDataset,
    GoldProvenance,
    GoldQuery,
    GoldValidationError,
    gold_provenance_to_json,
    gold_query_to_json,
    load_corpus_records,
    load_gold_dataset,
    load_gold_provenance,
    load_gold_queries_jsonl,
    validate_gold_dataset_against_corpus,
)


UTC_NOW = datetime(2026, 9, 1, 8, 30, tzinfo=timezone.utc)
SHA_A = "a" * 64
SHA_B = "b" * 64

CATEGORY_PREFIX = {
    "body": "body",
    "contact": "contact",
    "table_one_page": "table-sp",
    "table_multi_page": "table-mp",
    "body_cross_page": "cross-page",
    "ambiguous": "ambiguous",
    "negative": "negative",
}

CATEGORY_INTENT = {
    "body": "policy",
    "contact": "contact",
    "table_one_page": "table_lookup",
    "table_multi_page": "table_lookup",
    "body_cross_page": "policy",
    "ambiguous": "policy",
    "negative": "out_of_scope",
}


def uuid_for(index: int) -> UUID:
    return UUID(int=index)


def make_query(
    *,
    category: str = "body",
    index: int = 1,
    **overrides: Any,
) -> GoldQuery:
    is_negative = category == "negative"
    values: dict[str, Any] = {
        "query_id": f"{CATEGORY_PREFIX[category]}-{index:03d}",
        "question": f"Question {index}?",
        "category": category,
        "difficulty": "easy",
        "intent": CATEGORY_INTENT[category],
        "query_features": (),
        "relevant_chunk_ids": () if is_negative else (uuid_for(index),),
        "supporting_chunk_ids": (),
        "acceptable_alternative_chunk_ids": (),
        "relevant_pages": () if is_negative else (index,),
        "relevant_table_group_ids": (),
        "expected_answer_facts": () if is_negative else (f"Fact {index}",),
        "must_match_tokens": (),
        "is_answerable": not is_negative,
        "negative_reason": "out_of_scope" if is_negative else None,
        "source_reviewed": False,
        "reviewer": None,
        "review_timestamp": None,
        "notes": "Negative query rationale" if is_negative else None,
    }
    if category == "ambiguous":
        values["notes"] = "The question intentionally has multiple interpretations."
    values.update(overrides)
    return GoldQuery(**values)


def make_provenance(*, query_count: int = 1, **overrides: Any) -> GoldProvenance:
    values: dict[str, Any] = {
        "gold_set_version": "1.0.0",
        "corpus_schema_version": "1.0.0",
        "corpus_ingestion_version": "1.0.0",
        "corpus_chunks_sha256": SHA_A,
        "source_sha256": SHA_B,
        "query_count": query_count,
        "created_at": UTC_NOW,
        "updated_at": UTC_NOW,
    }
    values.update(overrides)
    return GoldProvenance(**values)


def assert_validation_error(*, match: str, **query_overrides: Any) -> None:
    with pytest.raises(ValidationError, match=match):
        make_query(**query_overrides)


class TestGoldQuery:
    def test_accepts_minimal_positive_query(self) -> None:
        query = make_query()

        assert query.query_id == "body-001"
        assert query.relevant_chunk_ids == (uuid_for(1),)
        assert query.is_answerable is True

    def test_accepts_minimal_negative_query(self) -> None:
        query = make_query(category="negative")

        assert query.is_answerable is False
        assert query.negative_reason == "out_of_scope"
        assert query.relevant_chunk_ids == ()

    @pytest.mark.parametrize(
        ("category", "query_id"),
        [
            ("body", "contact-001"),
            ("contact", "body-001"),
            ("table_multi_page", "table-sp-001"),
        ],
    )
    def test_rejects_query_id_prefix_that_disagrees_with_category(
        self,
        category: str,
        query_id: str,
    ) -> None:
        assert_validation_error(
            match="Prefix query_id",
            category=category,
            query_id=query_id,
        )

    def test_rejects_malformed_query_id(self) -> None:
        assert_validation_error(match="query_id", query_id="body-1")

    def test_rejects_intent_that_is_invalid_for_category(self) -> None:
        assert_validation_error(match="intent", intent="contact")

    @pytest.mark.parametrize(
        "field",
        [
            "query_features",
            "relevant_chunk_ids",
            "supporting_chunk_ids",
            "acceptable_alternative_chunk_ids",
            "relevant_table_group_ids",
        ],
    )
    def test_rejects_duplicate_values_in_unique_tuple_fields(self, field: str) -> None:
        duplicate = "numeric" if field == "query_features" else uuid_for(50)
        assert_validation_error(match="trùng", **{field: (duplicate, duplicate)})

    @pytest.mark.parametrize("pages", [(2, 1), (1, 1), (0,), (-1,), (True,)])
    def test_rejects_invalid_relevant_pages(self, pages: tuple[Any, ...]) -> None:
        assert_validation_error(match="relevant_pages", relevant_pages=pages)

    def test_rejects_overlap_between_evidence_sets(self) -> None:
        chunk_id = uuid_for(1)
        assert_validation_error(
            match="overlap",
            relevant_chunk_ids=(chunk_id,),
            supporting_chunk_ids=(chunk_id,),
        )

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [
            ("relevant_chunk_ids", (), "relevant_chunk_ids"),
            ("relevant_pages", (), "relevant_pages"),
            ("expected_answer_facts", (), "expected_answer_facts"),
        ],
    )
    def test_positive_query_requires_answer_evidence(
        self,
        field: str,
        value: tuple[Any, ...],
        message: str,
    ) -> None:
        assert_validation_error(match=message, **{field: value})

    def test_positive_query_rejects_negative_reason(self) -> None:
        assert_validation_error(match="negative_reason", negative_reason="not_in_corpus")

    @pytest.mark.parametrize(
        "overrides",
        [
            {"negative_reason": None},
            {"relevant_chunk_ids": (uuid_for(10),)},
            {"supporting_chunk_ids": (uuid_for(10),)},
            {"relevant_pages": (1,)},
            {"expected_answer_facts": ("Unexpected fact",)},
            {"must_match_tokens": ("unexpected",)},
        ],
    )
    def test_negative_query_rejects_inconsistent_answer_data(
        self,
        overrides: dict[str, Any],
    ) -> None:
        with pytest.raises(ValidationError):
            make_query(category="negative", **overrides)

    def test_ambiguous_query_requires_notes(self) -> None:
        assert_validation_error(match="notes", category="ambiguous", notes=None)

    def test_alternative_evidence_requires_notes(self) -> None:
        assert_validation_error(
            match="notes",
            acceptable_alternative_chunk_ids=(uuid_for(99),),
        )

    def test_reviewed_query_requires_reviewer_and_timestamp(self) -> None:
        assert_validation_error(match="reviewer", source_reviewed=True)

        assert_validation_error(
            match="review_timestamp",
            source_reviewed=True,
            reviewer="Reviewer",
        )

    def test_unreviewed_query_rejects_review_metadata(self) -> None:
        assert_validation_error(match="reviewer/review_timestamp", reviewer="Reviewer")

    def test_normalizes_optional_text_and_utc_datetime(self) -> None:
        timestamp = datetime(2026, 9, 1, 15, 30, tzinfo=timezone(timedelta(hours=7)))
        query = make_query(
            source_reviewed=True,
            reviewer="  Reviewer  ",
            review_timestamp=timestamp,
            notes="   ",
        )

        assert query.reviewer == "Reviewer"
        assert query.notes is None
        assert query.review_timestamp == UTC_NOW

    def test_rejects_naive_review_timestamp_and_extra_fields(self) -> None:
        assert_validation_error(
            match="timezone",
            source_reviewed=True,
            reviewer="Reviewer",
            review_timestamp=datetime(2026, 9, 1),
        )
        assert_validation_error(match="Extra inputs", unexpected=True)


class TestGoldProvenanceAndDataset:
    def test_provenance_defaults_and_serialization(self) -> None:
        provenance = make_provenance()
        payload = json.loads(gold_provenance_to_json(provenance))

        assert provenance.gold_set_id == GOLD_SET_ID
        assert provenance.gold_schema_version == GOLD_SCHEMA_VERSION
        assert payload["corpus_chunks_sha256"] == SHA_A

    def test_provenance_rejects_invalid_hash_and_time_order(self) -> None:
        with pytest.raises(ValidationError, match="SHA-256"):
            make_provenance(corpus_chunks_sha256="invalid")

        with pytest.raises(ValidationError, match="updated_at"):
            make_provenance(updated_at=UTC_NOW - timedelta(seconds=1))

    @pytest.mark.parametrize("status", ["reviewed", "approved"])
    def test_reviewed_provenance_requires_review_metadata(self, status: str) -> None:
        with pytest.raises(ValidationError, match="reviewer"):
            make_provenance(review_status=status)

        with pytest.raises(ValidationError, match="review_timestamp"):
            make_provenance(review_status=status, reviewer="Reviewer")

    def test_dataset_rejects_query_count_mismatch_and_duplicate_ids(self) -> None:
        query = make_query()

        with pytest.raises(ValidationError, match="query_count"):
            GoldDataset(provenance=make_provenance(query_count=2), queries=(query,))

        with pytest.raises(ValidationError, match="query_id"):
            GoldDataset(provenance=make_provenance(query_count=2), queries=(query, query))

    def test_reviewed_dataset_rejects_unreviewed_query(self) -> None:
        provenance = make_provenance(
            review_status="reviewed",
            reviewer="Reviewer",
            review_timestamp=UTC_NOW,
        )

        with pytest.raises(ValidationError, match="record chưa review"):
            GoldDataset(provenance=provenance, queries=(make_query(),))

    def test_approved_dataset_enforces_exact_category_quotas(self) -> None:
        query = make_query(
            source_reviewed=True,
            reviewer="Reviewer",
            review_timestamp=UTC_NOW,
        )
        provenance = make_provenance(
            query_count=1,
            review_status="approved",
            reviewer="Reviewer",
            review_timestamp=UTC_NOW,
        )

        with pytest.raises(ValidationError, match="Approved quota"):
            GoldDataset(provenance=provenance, queries=(query,))

    def test_approved_dataset_accepts_exact_category_quotas(self) -> None:
        queries: list[GoldQuery] = []
        uuid_index = 1
        for category, count in APPROVED_CATEGORY_QUOTAS.items():
            for category_index in range(1, count + 1):
                queries.append(
                    make_query(
                        category=category,
                        index=category_index,
                        relevant_chunk_ids=(uuid_for(uuid_index),)
                        if category != "negative"
                        else (),
                        source_reviewed=True,
                        reviewer="Reviewer",
                        review_timestamp=UTC_NOW,
                    )
                )
                uuid_index += 1

        provenance = make_provenance(
            query_count=len(queries),
            review_status="approved",
            reviewer="Reviewer",
            review_timestamp=UTC_NOW,
        )
        dataset = GoldDataset(provenance=provenance, queries=tuple(queries))

        assert len(dataset.queries) == sum(APPROVED_CATEGORY_QUOTAS.values())
        assert dataset.coverage().category_counts == APPROVED_CATEGORY_QUOTAS

    def test_coverage_aggregates_all_dimensions(self) -> None:
        group_id = uuid_for(500)
        queries = (
            make_query(query_features=("numeric",), relevant_table_group_ids=(group_id,)),
            make_query(category="negative", index=2),
        )
        dataset = GoldDataset(provenance=make_provenance(query_count=2), queries=queries)

        coverage = dataset.coverage()
        assert coverage.total_queries == 2
        assert coverage.answerable_count == 1
        assert coverage.negative_count == 1
        assert coverage.feature_counts == {"numeric": 1}
        assert coverage.table_group_query_counts == {str(group_id): 1}


class TestGoldFileIO:
    def test_query_json_round_trip(self) -> None:
        query = make_query(query_features=("numeric", "paraphrase"))

        restored = GoldQuery.model_validate_json(gold_query_to_json(query))

        assert restored == query

    def test_loads_provenance_and_jsonl_dataset(self, tmp_path: Path) -> None:
        query = make_query()
        metadata_path = tmp_path / "retrieval_gold.meta.json"
        queries_path = tmp_path / "retrieval_gold.jsonl"
        metadata_path.write_text(
            gold_provenance_to_json(make_provenance()),
            encoding="utf-8",
        )
        queries_path.write_text(gold_query_to_json(query) + "\n", encoding="utf-8")

        dataset = load_gold_dataset(
            metadata_path=metadata_path,
            queries_path=queries_path,
        )

        assert dataset.queries == (query,)
        assert load_gold_provenance(metadata_path) == dataset.provenance

    def test_jsonl_loader_reports_line_numbers_for_all_bad_rows(self, tmp_path: Path) -> None:
        path = tmp_path / "retrieval_gold.jsonl"
        path.write_text("\n{}\nnot-json\n", encoding="utf-8")

        with pytest.raises(GoldValidationError) as exc_info:
            load_gold_queries_jsonl(path)

        message = str(exc_info.value)
        assert "1" in message
        assert "2" in message
        assert "3" in message
        assert len(exc_info.value.errors) >= 3

    @pytest.mark.parametrize(
        "loader",
        [load_gold_provenance, load_gold_queries_jsonl, load_corpus_records],
    )
    def test_loaders_reject_missing_files(self, tmp_path: Path, loader: Any) -> None:
        with pytest.raises(FileNotFoundError):
            loader(tmp_path / "missing.json")

    def test_corpus_loader_rejects_invalid_and_duplicate_chunk_ids(
        self,
        tmp_path: Path,
    ) -> None:
        chunk_id = str(uuid_for(1))
        path = tmp_path / "chunks.jsonl"
        rows = [
            {"chunk_id": "invalid"},
            {"chunk_id": chunk_id},
            {"chunk_id": chunk_id},
        ]
        path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n",
            encoding="utf-8",
        )

        with pytest.raises(GoldValidationError) as exc_info:
            load_corpus_records(path)

        assert len(exc_info.value.errors) == 2


class TestCorpusValidation:
    def test_validates_query_evidence_against_corpus(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        chunk_id = uuid_for(1)
        chunks_path = tmp_path / "processed_chunks.jsonl"
        record = {
            "chunk_id": str(chunk_id),
            "content": "The student must submit the application before Friday.",
            "page_numbers": [1],
            "is_table": False,
            "is_contact_card": False,
            "table_group_id": None,
        }
        chunks_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        chunks_hash = schema.sha256_file(chunks_path)
        provenance = make_provenance(corpus_chunks_sha256=chunks_hash)
        dataset = GoldDataset(
            provenance=provenance,
            queries=(make_query(must_match_tokens=("Friday",)),),
        )
        manifest = SimpleNamespace(
            schema_version=provenance.corpus_schema_version,
            ingestion_version=provenance.corpus_ingestion_version,
            chunks_sha256=chunks_hash,
            source_sha256=provenance.source_sha256,
        )
        monkeypatch.setattr(schema, "load_ingestion_manifest", lambda _: manifest)

        coverage = validate_gold_dataset_against_corpus(
            dataset=dataset,
            manifest_path=tmp_path / "manifest.json",
            chunks_path=chunks_path,
        )

        assert coverage.total_queries == 1

    def test_reports_missing_chunk_page_and_token_mismatches(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        chunks_path = tmp_path / "processed_chunks.jsonl"
        chunks_path.write_text(
            json.dumps(
                {
                    "chunk_id": str(uuid_for(2)),
                    "content": "Unrelated content",
                    "page_numbers": [2],
                    "is_table": False,
                    "is_contact_card": False,
                    "table_group_id": None,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        chunks_hash = schema.sha256_file(chunks_path)
        provenance = make_provenance(corpus_chunks_sha256=chunks_hash)
        query = make_query(
            relevant_chunk_ids=(uuid_for(2), uuid_for(99)),
            must_match_tokens=("required-token",),
        )
        dataset = GoldDataset(provenance=provenance, queries=(query,))
        manifest = SimpleNamespace(
            schema_version=provenance.corpus_schema_version,
            ingestion_version=provenance.corpus_ingestion_version,
            chunks_sha256=chunks_hash,
            source_sha256=provenance.source_sha256,
        )
        monkeypatch.setattr(schema, "load_ingestion_manifest", lambda _: manifest)

        with pytest.raises(GoldValidationError) as exc_info:
            validate_gold_dataset_against_corpus(
                dataset=dataset,
                manifest_path=tmp_path / "manifest.json",
                chunks_path=chunks_path,
            )

        message = str(exc_info.value)
        assert "chunk" in message
        assert "relevant_pages" in message
        assert "must_match_tokens" in message


@pytest.mark.integration
def test_real_gold_batch_matches_locked_corpus() -> None:
    """Guard the reviewed 60-query gold set against corpus drift."""

    project_root = Path(__file__).resolve().parents[4]
    evaluation_dir = project_root / "data" / "evaluation"
    processed_dir = project_root / "data" / "processed"

    dataset = load_gold_dataset(
        metadata_path=evaluation_dir / "retrieval_gold.meta.json",
        queries_path=evaluation_dir / "retrieval_gold.jsonl",
    )
    coverage = validate_gold_dataset_against_corpus(
        dataset=dataset,
        manifest_path=processed_dir / "ingestion_manifest.json",
        chunks_path=processed_dir / "processed_chunks.jsonl",
    )

    assert dataset.provenance.review_status == "approved"
    assert coverage.total_queries == 60
    assert coverage.category_counts == {
        "ambiguous": 4,
        "body": 20,
        "body_cross_page": 6,
        "contact": 10,
        "negative": 4,
        "table_multi_page": 8,
        "table_one_page": 8,
    }
