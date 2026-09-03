from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence
from uuid import UUID

from pydantic import ValidationError

# When a script is executed by path, Python adds ``backend/scripts`` rather
# than ``backend`` to sys.path. Bootstrap the application root before importing
# the ``src`` package so the documented ``python scripts/...`` command works.
BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.retrieval.evaluation_schema import (
    APPROVED_CATEGORY_QUOTAS,
    GoldCoverage,
    GoldDataset,
    GoldQuery,
    GoldValidationError,
    load_corpus_records,
    load_gold_dataset,
    validate_gold_dataset_against_corpus,
)

DEFAULT_METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "retrieval_gold.meta.json"
)

DEFAULT_QUERIES_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "retrieval_gold.jsonl"
)

DEFAULT_MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ingestion_manifest.json"
)

DEFAULT_CHUNKS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "processed_chunks.jsonl"
)

CATEGORY_ORDER = (
    "body",
    "contact",
    "table_one_page",
    "table_multi_page",
    "body_cross_page",
    "ambiguous",
    "negative",
)

EVIDENCE_FIELDS = (
    ("Relevant evidence", "relevant_chunk_ids"),
    ("Supporting evidence", "supporting_chunk_ids"),
    (
        "Acceptable alternative evidence",
        "acceptable_alternative_chunk_ids",
    ),
)

HIERARCHY_FIELDS = (
    "doc_title",
    "chapter",
    "article",
    "clause",
    "point",
)

@dataclass(frozen=True)
class ReviewIssue:
    severity: str
    message: str
    query_id: str | None = None

    def render(self) -> str:
        prefix = f"[{self.severity}]"

        if self.query_id:
            return f"{prefix} [{self.query_id}] {self.message}"

        return f"{prefix} {self.message}"


@dataclass(frozen=True)
class CorpusIndex:
    by_id: Mapping[str, dict[str, Any]]
    by_position: tuple[dict[str, Any], ...]
    position_by_id: Mapping[str, int]
    table_groups: Mapping[str, tuple[dict[str, Any], ...]]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate, inspect and summarize the retrieval gold set "
            "against the locked ingestion corpus."
        )
    )

    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument(
        "--validate",
        action="store_true",
        help=(
            "Validate metadata, JSONL records, corpus provenance, "
            "evidence IDs and review invariants."
        ),
    )

    mode.add_argument(
        "--coverage",
        action="store_true",
        help=(
            "Print coverage by category, difficulty, feature, page, "
            "zone, document and chunk type."
        ),
    )

    mode.add_argument(
        "--query-id",
        metavar="QUERY_ID",
        help=(
            "Inspect one gold query together with evidence, table "
            "siblings and neighbouring chunks."
        ),
    )

    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help=(
            "Path to retrieval_gold.meta.json "
            f"(default: {DEFAULT_METADATA_PATH})"
        ),
    )

    parser.add_argument(
        "--queries",
        type=Path,
        default=DEFAULT_QUERIES_PATH,
        help=(
            "Path to retrieval_gold.jsonl "
            f"(default: {DEFAULT_QUERIES_PATH})"
        ),
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=(
            "Path to ingestion_manifest.json "
            f"(default: {DEFAULT_MANIFEST_PATH})"
        ),
    )

    parser.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
        help=(
            "Path to processed_chunks.jsonl "
            f"(default: {DEFAULT_CHUNKS_PATH})"
        ),
    )

    parser.add_argument(
        "--max-content-chars",
        type=int,
        default=4_000,
        help=(
            "Maximum raw-content characters shown for each chunk. "
            "Use 0 to show the complete content."
        ),
    )

    parser.add_argument(
        "--neighbour-radius",
        type=int,
        default=1,
        help=(
            "Number of corpus chunks shown before and after each "
            "evidence chunk."
        ),
    )

    parser.add_argument(
        "--strict-warnings",
        action="store_true",
        help="Return a non-zero exit code when review warnings exist.",
    )

    return parser


# Loading and indexing

def load_review_context(
    *,
    metadata_path: Path,
    queries_path: Path,
    manifest_path: Path,
    chunks_path: Path,
) -> tuple[GoldDataset, CorpusIndex, GoldCoverage]:
    dataset = load_gold_dataset(
        metadata_path=metadata_path,
        queries_path=queries_path,
    )

    coverage = validate_gold_dataset_against_corpus(
        dataset=dataset,
        manifest_path=manifest_path,
        chunks_path=chunks_path,
    )

    corpus_records = load_corpus_records(chunks_path)
    corpus_index = build_corpus_index(corpus_records)

    return dataset, corpus_index, coverage


def build_corpus_index(records: Mapping[str, dict[str, Any]],) -> CorpusIndex:
    by_position = tuple(
        sorted(
            records.values(),
            key=lambda record: (
                _safe_int(record.get("chunk_index"), default=sys.maxsize),
                str(record.get("chunk_id", "")),
            ),
        )
    )

    position_by_id = {
        str(record["chunk_id"]): position
        for position, record in enumerate(by_position)
    }

    mutable_table_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for record in by_position:
        group_id = record.get("table_group_id")

        if group_id:
            mutable_table_groups[str(group_id)].append(record)

    table_groups = {
        group_id: tuple(
            sorted(
                group_records,
                key=lambda record: (
                    _safe_int(
                        record.get("table_part_index"),
                        default=sys.maxsize,
                    ),
                    _safe_int(
                        record.get("chunk_index"),
                        default=sys.maxsize,
                    ),
                ),
            )
        )
        for group_id, group_records in mutable_table_groups.items()
    }

    return CorpusIndex(
        by_id=records,
        by_position=by_position,
        position_by_id=position_by_id,
        table_groups=table_groups,
    )


# Validation

def collect_review_issues(
    *,
    dataset: GoldDataset,
    corpus: CorpusIndex,
) -> tuple[ReviewIssue, ...]:
    issues: list[ReviewIssue] = []

    _check_duplicate_questions(dataset, issues)
    _check_query_review_notes(dataset, issues)
    _check_query_features(dataset, issues)
    _check_corpus_distribution(dataset, corpus, issues)
    _check_short_evidence(dataset, corpus, issues)
    _check_approved_dataset(dataset, issues)

    return tuple(issues)


def _check_duplicate_questions(
    dataset: GoldDataset,
    issues: list[ReviewIssue],
) -> None:
    normalized_to_ids: dict[str, list[str]] = defaultdict(list)

    for query in dataset.queries:
        normalized = normalize_question(query.question)
        normalized_to_ids[normalized].append(query.query_id)

    for normalized, query_ids in sorted(normalized_to_ids.items()):
        if normalized and len(query_ids) > 1:
            issues.append(
                ReviewIssue(
                    severity="ERROR",
                    message=(
                        "Normalized question is duplicated by queries: "
                        f"{query_ids}"
                    ),
                )
            )


def _check_query_review_notes(
    dataset: GoldDataset,
    issues: list[ReviewIssue],
) -> None:
    for query in dataset.queries:
        if query.source_reviewed and not query.notes:
            issues.append(
                ReviewIssue(
                    severity="WARNING",
                    query_id=query.query_id,
                    message=(
                        "Reviewed query has no notes explaining the "
                        "evidence decision."
                    ),
                )
            )

        if (
            query.category == "body_cross_page"
            and "cross_page" not in query.query_features
        ):
            issues.append(
                ReviewIssue(
                    severity="WARNING",
                    query_id=query.query_id,
                    message=(
                        "body_cross_page query should normally include "
                        "the cross_page feature."
                    ),
                )
            )

        if (
            query.category in {"table_one_page", "table_multi_page"}
            and "table_header_required" not in query.query_features
        ):
            issues.append(
                ReviewIssue(
                    severity="WARNING",
                    query_id=query.query_id,
                    message=(
                        "Table query does not declare whether table "
                        "header context is required."
                    ),
                )
            )

        if (
            query.category == "contact"
            and not query.must_match_tokens
        ):
            issues.append(
                ReviewIssue(
                    severity="WARNING",
                    query_id=query.query_id,
                    message=(
                        "Contact query has no must_match_tokens for an "
                        "email, phone number, room or exact identifier."
                    ),
                )
            )


def _check_query_features(
    dataset: GoldDataset,
    issues: list[ReviewIssue],
) -> None:
    body_queries = [
        query
        for query in dataset.queries
        if query.category == "body"
    ]

    body_paraphrases = sum(
        "paraphrase" in query.query_features
        for query in body_queries
    )

    body_numeric = sum(
        "numeric" in query.query_features
        for query in body_queries
    )

    if len(body_queries) >= APPROVED_CATEGORY_QUOTAS["body"]:
        if body_paraphrases < 8:
            issues.append(
                ReviewIssue(
                    severity="WARNING",
                    message=(
                        "Body coverage contains fewer than 8 "
                        f"paraphrase queries: actual={body_paraphrases}"
                    ),
                )
            )

        if body_numeric < 6:
            issues.append(
                ReviewIssue(
                    severity="WARNING",
                    message=(
                        "Body coverage contains fewer than 6 numeric "
                        f"queries: actual={body_numeric}"
                    ),
                )
            )


def _check_corpus_distribution(
    dataset: GoldDataset,
    corpus: CorpusIndex,
    issues: list[ReviewIssue],
) -> None:
    if not dataset.queries:
        return

    page_counts: Counter[int] = Counter()
    document_counts: Counter[str] = Counter()
    zone_counts: Counter[str] = Counter()

    for query in dataset.queries:
        evidence = resolve_query_records(query, corpus)

        page_counts.update(query.relevant_pages)

        documents = {
            display_value(record.get("doc_title"))
            for record in evidence
        }
        zones = {
            display_value(record.get("zone"))
            for record in evidence
        }

        document_counts.update(documents)
        zone_counts.update(zones)

    answerable_count = sum(
        query.is_answerable
        for query in dataset.queries
    )

    if answerable_count == 0:
        return

    if dataset.provenance.review_status == "approved":
        required_zones = {"INTRO_ZONE", "POLICY_ZONE"}
        missing_zones = sorted(required_zones.difference(zone_counts))

        if missing_zones:
            issues.append(
                ReviewIssue(
                    severity="ERROR",
                    message=(
                        "Approved gold set does not cover required "
                        f"zones: {missing_zones}"
                    ),
                )
            )

    concentration_limit = max(5, round(answerable_count * 0.35))

    for page, count in page_counts.most_common():
        if count > concentration_limit:
            issues.append(
                ReviewIssue(
                    severity="WARNING",
                    message=(
                        f"Page {page} is referenced by {count} queries; "
                        "review possible coverage concentration."
                    ),
                )
            )

    for document, count in document_counts.most_common():
        if count > concentration_limit:
            issues.append(
                ReviewIssue(
                    severity="WARNING",
                    message=(
                        f"Document {document!r} contributes to {count} "
                        "queries; review possible coverage concentration."
                    ),
                )
            )


def _check_short_evidence(
    dataset: GoldDataset,
    corpus: CorpusIndex,
    issues: list[ReviewIssue],
) -> None:
    for query in dataset.queries:
        relevant_records = [
            corpus.by_id.get(str(chunk_id))
            for chunk_id in query.relevant_chunk_ids
        ]

        for record in relevant_records:
            if record is None:
                continue

            raw_content = str(record.get("raw_content", "")).strip()

            if (
                len(raw_content) < 20
                and "short_chunk_warning" not in query.query_features
            ):
                issues.append(
                    ReviewIssue(
                        severity="WARNING",
                        query_id=query.query_id,
                        message=(
                            "Relevant evidence contains fewer than 20 "
                            "characters but query is not marked with "
                            "short_chunk_warning."
                        ),
                    )
                )


def _check_approved_dataset(
    dataset: GoldDataset,
    issues: list[ReviewIssue],
) -> None:
    if dataset.provenance.review_status != "approved":
        return

    if len(dataset.queries) != sum(APPROVED_CATEGORY_QUOTAS.values()):
        issues.append(
            ReviewIssue(
                severity="ERROR",
                message=(
                    "Approved dataset does not contain exactly "
                    f"{sum(APPROVED_CATEGORY_QUOTAS.values())} queries."
                ),
            )
        )

    for query in dataset.queries:
        if not query.source_reviewed:
            issues.append(
                ReviewIssue(
                    severity="ERROR",
                    query_id=query.query_id,
                    message="Approved dataset contains an unreviewed query.",
                )
            )


# ---------------------------------------------------------------------------
# Query inspection
# ---------------------------------------------------------------------------


def inspect_query(
    *,
    query_id: str,
    dataset: GoldDataset,
    corpus: CorpusIndex,
    neighbour_radius: int,
    max_content_chars: int,
) -> bool:
    query = next(
        (
            candidate
            for candidate in dataset.queries
            if candidate.query_id == query_id
        ),
        None,
    )

    if query is None:
        available = ", ".join(
            item.query_id
            for item in dataset.queries[:10]
        )

        print(
            f"Query not found: {query_id}",
            file=sys.stderr,
        )

        if available:
            print(
                f"First available IDs: {available}",
                file=sys.stderr,
            )

        return False

    print_heading(f"QUERY {query.query_id}")

    print_key_value("Question", query.question)
    print_key_value("Category", query.category)
    print_key_value("Difficulty", query.difficulty)
    print_key_value("Intent", query.intent)
    print_key_value("Answerable", query.is_answerable)
    print_key_value("Features", join_values(query.query_features))
    print_key_value("Relevant pages", join_values(query.relevant_pages))
    print_key_value(
        "Table group IDs",
        join_values(query.relevant_table_group_ids),
    )
    print_key_value(
        "Negative reason",
        query.negative_reason or "-",
    )
    print_key_value("Source reviewed", query.source_reviewed)
    print_key_value("Reviewer", query.reviewer or "-")
    print_key_value(
        "Review timestamp",
        query.review_timestamp.isoformat()
        if query.review_timestamp
        else "-",
    )
    print_key_value("Notes", query.notes or "-")

    print_sequence(
        "Expected answer facts",
        query.expected_answer_facts,
    )
    print_sequence(
        "Must-match tokens",
        query.must_match_tokens,
    )

    displayed_chunk_ids: set[str] = set()

    for title, field_name in EVIDENCE_FIELDS:
        chunk_ids: Sequence[UUID] = getattr(query, field_name)

        print_heading(title, level=2)

        if not chunk_ids:
            print("(none)")
            continue

        for chunk_id in chunk_ids:
            normalized_id = str(chunk_id)
            record = corpus.by_id.get(normalized_id)

            if record is None:
                print(f"[MISSING] {normalized_id}")
                continue

            displayed_chunk_ids.add(normalized_id)

            render_chunk(
                record,
                max_content_chars=max_content_chars,
                label=field_name,
            )

    render_table_siblings(
        query=query,
        corpus=corpus,
        displayed_chunk_ids=displayed_chunk_ids,
        max_content_chars=max_content_chars,
    )

    render_neighbours(
        query=query,
        corpus=corpus,
        radius=neighbour_radius,
        excluded_ids=displayed_chunk_ids,
        max_content_chars=max_content_chars,
    )

    return True


def render_table_siblings(
    *,
    query: GoldQuery,
    corpus: CorpusIndex,
    displayed_chunk_ids: set[str],
    max_content_chars: int,
) -> None:
    group_ids = {
        str(group_id)
        for group_id in query.relevant_table_group_ids
    }

    for chunk_id in (
        *query.relevant_chunk_ids,
        *query.supporting_chunk_ids,
        *query.acceptable_alternative_chunk_ids,
    ):
        record = corpus.by_id.get(str(chunk_id))

        if record and record.get("table_group_id"):
            group_ids.add(str(record["table_group_id"]))

    if not group_ids:
        return

    print_heading("TABLE SIBLINGS", level=2)

    sibling_found = False

    for group_id in sorted(group_ids):
        records = corpus.table_groups.get(group_id, ())

        print(f"Table group: {group_id}")

        if not records:
            print("  [MISSING TABLE GROUP]")
            continue

        for record in records:
            chunk_id = str(record["chunk_id"])

            if chunk_id in displayed_chunk_ids:
                continue

            sibling_found = True
            displayed_chunk_ids.add(chunk_id)

            render_chunk(
                record,
                max_content_chars=max_content_chars,
                label="table_sibling",
            )

    if not sibling_found:
        print("(all table siblings are already displayed)")


def render_neighbours(
    *,
    query: GoldQuery,
    corpus: CorpusIndex,
    radius: int,
    excluded_ids: set[str],
    max_content_chars: int,
) -> None:
    if radius <= 0:
        return

    evidence_ids = {
        str(chunk_id)
        for chunk_id in (
            *query.relevant_chunk_ids,
            *query.supporting_chunk_ids,
            *query.acceptable_alternative_chunk_ids,
        )
    }

    neighbour_positions: set[int] = set()

    for chunk_id in evidence_ids:
        position = corpus.position_by_id.get(chunk_id)

        if position is None:
            continue

        start = max(0, position - radius)
        end = min(
            len(corpus.by_position),
            position + radius + 1,
        )

        neighbour_positions.update(range(start, end))

    neighbour_records = [
        corpus.by_position[position]
        for position in sorted(neighbour_positions)
        if str(corpus.by_position[position]["chunk_id"])
        not in excluded_ids
    ]

    print_heading(
        f"NEIGHBOURING CHUNKS (radius={radius})",
        level=2,
    )

    if not neighbour_records:
        print("(none)")
        return

    for record in neighbour_records:
        render_chunk(
            record,
            max_content_chars=max_content_chars,
            label="neighbour",
        )


def render_chunk(
    record: Mapping[str, Any],
    *,
    max_content_chars: int,
    label: str,
) -> None:
    print("-" * 88)

    print_key_value("Role", label)
    print_key_value("Chunk ID", record.get("chunk_id"))
    print_key_value("Chunk index", record.get("chunk_index"))
    print_key_value(
        "Pages",
        join_values(record.get("page_numbers", [])),
    )
    print_key_value("Zone", record.get("zone"))
    print_key_value(
        "Chunk type",
        classify_chunk(record),
    )

    hierarchy = build_hierarchy(record)
    print_key_value("Hierarchy", hierarchy or "-")

    if record.get("is_table"):
        print_key_value(
            "Table group ID",
            record.get("table_group_id") or "-",
        )
        print_key_value(
            "Table part",
            format_table_part(record),
        )
        print_key_value(
            "Table title",
            record.get("table_title") or "-",
        )
        print_key_value(
            "Table columns",
            join_values(record.get("table_columns", [])),
        )

    print_key_value(
        "Header prefix",
        record.get("header_prefix") or "-",
    )

    content = str(
        record.get("raw_content")
        or record.get("content")
        or ""
    )

    print("Raw content:")
    print(indent_text(truncate_text(content, max_content_chars), "  "))


# Coverage reporting

def print_coverage_report(
    *,
    dataset: GoldDataset,
    corpus: CorpusIndex,
    coverage: GoldCoverage,
    issues: Sequence[ReviewIssue],
) -> None:
    print_heading("RETRIEVAL GOLD-SET COVERAGE")

    provenance = dataset.provenance

    print_key_value("Gold set ID", provenance.gold_set_id)
    print_key_value("Gold set version", provenance.gold_set_version)
    print_key_value("Gold schema version", provenance.gold_schema_version)
    print_key_value("Review status", provenance.review_status)
    print_key_value("Reviewer", provenance.reviewer or "-")
    print_key_value("Query count", coverage.total_queries)
    print_key_value("Answerable", coverage.answerable_count)
    print_key_value("Negative", coverage.negative_count)
    print_key_value("Reviewed", coverage.reviewed_count)
    print_key_value(
        "Corpus chunks SHA-256",
        provenance.corpus_chunks_sha256,
    )
    print_key_value("Source SHA-256", provenance.source_sha256)

    print_counter_section(
        "CATEGORY COVERAGE",
        coverage.category_counts,
        expected=APPROVED_CATEGORY_QUOTAS,
        preferred_order=CATEGORY_ORDER,
    )

    print_counter_section(
        "DIFFICULTY COVERAGE",
        coverage.difficulty_counts,
    )

    print_counter_section(
        "INTENT COVERAGE",
        coverage.intent_counts,
    )

    print_counter_section(
        "FEATURE COVERAGE",
        coverage.feature_counts,
    )

    print_counter_section(
        "MULTI-PAGE TABLE GROUP COVERAGE",
        coverage.table_group_query_counts,
    )

    evidence_records_by_query = {
        query.query_id: resolve_query_records(query, corpus)
        for query in dataset.queries
    }

    zone_counts: Counter[str] = Counter()
    document_counts: Counter[str] = Counter()
    article_counts: Counter[str] = Counter()
    page_counts: Counter[int] = Counter()
    chunk_type_counts: Counter[str] = Counter()

    for query in dataset.queries:
        records = evidence_records_by_query[query.query_id]

        page_counts.update(query.relevant_pages)

        zone_counts.update(
            {
                display_value(record.get("zone"))
                for record in records
            }
        )

        document_counts.update(
            {
                display_value(record.get("doc_title"))
                for record in records
            }
        )

        article_counts.update(
            {
                display_value(record.get("article"))
                for record in records
                if record.get("article")
            }
        )

        chunk_type_counts.update(
            classify_chunk(record)
            for record in records
        )

    print_counter_section(
        "ZONE COVERAGE",
        zone_counts,
    )

    print_counter_section(
        "CHUNK-TYPE COVERAGE",
        chunk_type_counts,
    )

    print_counter_section(
        "DOCUMENT COVERAGE",
        document_counts,
    )

    print_counter_section(
        "ARTICLE COVERAGE",
        article_counts,
    )

    print_counter_section(
        "PAGE COVERAGE",
        page_counts,
    )

    print_issue_summary(issues)


def print_counter_section(
    title: str,
    counts: Mapping[Any, int],
    *,
    expected: Mapping[Any, int] | None = None,
    preferred_order: Sequence[Any] | None = None,
) -> None:
    print_heading(title, level=2)

    keys: list[Any] = []

    if preferred_order:
        keys.extend(
            key
            for key in preferred_order
            if key in counts or (expected and key in expected)
        )

    keys.extend(
        key
        for key in counts
        if key not in keys
    )

    if expected:
        keys.extend(
            key
            for key in expected
            if key not in keys
        )

    if not keys:
        print("(none)")
        return

    label_width = max(
        12,
        max(len(str(key)) for key in keys),
    )

    if expected:
        print(
            f"{'Value':<{label_width}}  "
            f"{'Actual':>8}  "
            f"{'Expected':>8}  "
            f"{'Delta':>8}"
        )
        print("-" * (label_width + 30))

        for key in keys:
            actual = counts.get(key, 0)
            target = expected.get(key, 0)
            delta = actual - target

            print(
                f"{str(key):<{label_width}}  "
                f"{actual:>8}  "
                f"{target:>8}  "
                f"{delta:>+8}"
            )
    else:
        print(f"{'Value':<{label_width}}  {'Count':>8}")
        print("-" * (label_width + 10))

        for key in sorted(
            keys,
            key=lambda item: (-counts.get(item, 0), str(item)),
        ):
            print(
                f"{str(key):<{label_width}}  "
                f"{counts.get(key, 0):>8}"
            )


# Shared helpers

def resolve_query_records(
    query: GoldQuery,
    corpus: CorpusIndex,
) -> tuple[dict[str, Any], ...]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()

    for chunk_id in (
        *query.relevant_chunk_ids,
        *query.supporting_chunk_ids,
        *query.acceptable_alternative_chunk_ids,
    ):
        normalized_id = str(chunk_id)

        if normalized_id in seen:
            continue

        record = corpus.by_id.get(normalized_id)

        if record is not None:
            records.append(record)
            seen.add(normalized_id)

    return tuple(records)


def normalize_question(value: str) -> str:
    return " ".join(value.casefold().split()).strip(" ?.!,:;")


def classify_chunk(record: Mapping[str, Any]) -> str:
    if record.get("is_table"):
        return "table"

    if record.get("is_contact_card"):
        return "contact"

    pages = record.get("page_numbers", [])

    if isinstance(pages, list) and len(pages) > 1:
        return "body_cross_page"

    return "body"


def build_hierarchy(record: Mapping[str, Any]) -> str:
    values: list[str] = []

    for field_name in HIERARCHY_FIELDS:
        value = record.get(field_name)

        if value is None:
            continue

        normalized = str(value).strip()

        if normalized:
            values.append(normalized)

    return " > ".join(values)


def format_table_part(record: Mapping[str, Any]) -> str:
    part_index = record.get("table_part_index")
    part_count = record.get("table_part_count")

    if part_index is None:
        return "-"

    if part_count is None:
        return str(part_index)

    return f"{part_index}/{part_count}"


def truncate_text(value: str, max_chars: int) -> str:
    normalized = value.strip()

    if max_chars <= 0 or len(normalized) <= max_chars:
        return normalized

    omitted = len(normalized) - max_chars

    return (
        normalized[:max_chars].rstrip()
        + f"\n... [{omitted} characters omitted]"
    )


def indent_text(value: str, prefix: str) -> str:
    if not value:
        return prefix + "(empty)"

    return "\n".join(
        prefix + line
        for line in value.splitlines()
    )


def join_values(values: Iterable[Any]) -> str:
    rendered = [str(value) for value in values]
    return ", ".join(rendered) if rendered else "-"


def display_value(value: Any) -> str:
    if value is None:
        return "(none)"

    normalized = str(value).strip()
    return normalized or "(empty)"


def _safe_int(value: Any, *, default: int) -> int:
    if isinstance(value, bool):
        return default

    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def print_heading(title: str, *, level: int = 1) -> None:
    if level == 1:
        separator = "="
    else:
        separator = "-"

    width = max(20, min(100, len(title) + 8))

    print()
    print(separator * width)
    print(title)
    print(separator * width)


def print_key_value(label: str, value: Any) -> None:
    print(f"{label:<22}: {value}")


def print_sequence(
    title: str,
    values: Sequence[Any],
) -> None:
    print(f"{title}:")

    if not values:
        print("  (none)")
        return

    for index, value in enumerate(values, start=1):
        print(f"  {index}. {value}")


def print_issue_summary(
    issues: Sequence[ReviewIssue],
) -> None:
    print_heading("REVIEW ISSUES", level=2)

    if not issues:
        print("No additional review issues detected.")
        return

    severity_order = {
        "ERROR": 0,
        "WARNING": 1,
        "INFO": 2,
    }

    ordered = sorted(
        issues,
        key=lambda issue: (
            severity_order.get(issue.severity, 99),
            issue.query_id or "",
            issue.message,
        ),
    )

    for issue in ordered:
        print(issue.render())

    counts = Counter(issue.severity for issue in ordered)

    print()
    print(
        "Summary: "
        f"errors={counts.get('ERROR', 0)}, "
        f"warnings={counts.get('WARNING', 0)}, "
        f"info={counts.get('INFO', 0)}"
    )


def ensure_valid_cli_values(args: argparse.Namespace) -> None:
    if args.max_content_chars < 0:
        raise ValueError(
            "--max-content-chars must be greater than or equal to 0"
        )

    if args.neighbour_radius < 0:
        raise ValueError(
            "--neighbour-radius must be greater than or equal to 0"
        )


# Command execution


def run_validate(args: argparse.Namespace) -> int:
    dataset, corpus, coverage = load_review_context(
        metadata_path=args.metadata,
        queries_path=args.queries,
        manifest_path=args.manifest,
        chunks_path=args.chunks,
    )

    issues = collect_review_issues(
        dataset=dataset,
        corpus=corpus,
    )

    print_heading("RETRIEVAL GOLD-SET VALIDATION")
    print("Schema validation              : PASS")
    print("Metadata and corpus provenance : PASS")
    print("Evidence existence             : PASS")
    print("Evidence page consistency      : PASS")
    print("Category/chunk consistency     : PASS")
    print("Must-match token validation    : PASS")
    print(f"Queries validated              : {len(dataset.queries)}")
    print(f"Review status                  : {dataset.provenance.review_status}")
    print(f"Reviewed queries               : {coverage.reviewed_count}")

    print_issue_summary(issues)

    error_count = sum(
        issue.severity == "ERROR"
        for issue in issues
    )

    warning_count = sum(
        issue.severity == "WARNING"
        for issue in issues
    )

    if error_count:
        return 1

    if args.strict_warnings and warning_count:
        return 2

    print()
    print("VALIDATION PASSED")
    return 0


def run_coverage(args: argparse.Namespace) -> int:
    dataset, corpus, coverage = load_review_context(
        metadata_path=args.metadata,
        queries_path=args.queries,
        manifest_path=args.manifest,
        chunks_path=args.chunks,
    )

    issues = collect_review_issues(
        dataset=dataset,
        corpus=corpus,
    )

    print_coverage_report(
        dataset=dataset,
        corpus=corpus,
        coverage=coverage,
        issues=issues,
    )

    error_count = sum(
        issue.severity == "ERROR"
        for issue in issues
    )

    warning_count = sum(
        issue.severity == "WARNING"
        for issue in issues
    )

    if error_count:
        return 1

    if args.strict_warnings and warning_count:
        return 2

    return 0


def run_query_inspection(args: argparse.Namespace) -> int:
    dataset, corpus, _ = load_review_context(
        metadata_path=args.metadata,
        queries_path=args.queries,
        manifest_path=args.manifest,
        chunks_path=args.chunks,
    )

    found = inspect_query(
        query_id=args.query_id,
        dataset=dataset,
        corpus=corpus,
        neighbour_radius=args.neighbour_radius,
        max_content_chars=args.max_content_chars,
    )

    return 0 if found else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        ensure_valid_cli_values(args)

        if args.validate:
            return run_validate(args)

        if args.coverage:
            return run_coverage(args)

        if args.query_id:
            return run_query_inspection(args)

        parser.error("A command mode is required.")
        return 2

    except KeyboardInterrupt:
        print(
            "\nReview interrupted by user.",
            file=sys.stderr,
        )
        return 130

    except FileNotFoundError as exc:
        print(
            f"FILE ERROR: {exc}",
            file=sys.stderr,
        )
        return 1

    except PermissionError as exc:
        print(
            f"PERMISSION ERROR: {exc}",
            file=sys.stderr,
        )
        return 1

    except GoldValidationError as exc:
        print(
            str(exc),
            file=sys.stderr,
        )
        return 1

    except ValidationError as exc:
        print(
            "Pydantic validation failed:",
            file=sys.stderr,
        )

        for error in exc.errors(
            include_url=False,
            include_input=False,
        ):
            print(
                f"  - {error}",
                file=sys.stderr,
            )

        return 1

    except json.JSONDecodeError as exc:
        print(
            "JSON ERROR: "
            f"{exc.msg}, line={exc.lineno}, column={exc.colno}",
            file=sys.stderr,
        )
        return 1

    except (OSError, ValueError) as exc:
        print(
            f"ERROR: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
