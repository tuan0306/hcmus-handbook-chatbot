"""Đánh giá A1 table-sibling expansion trên cùng một lần chạy A0 dense retrieval."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

from dotenv import load_dotenv


for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
SCRIPTS_ROOT = Path(__file__).resolve().parent

for import_root in (BACKEND_ROOT, SCRIPTS_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

load_dotenv(BACKEND_ROOT / ".env", override=False)

from evaluate_dense_parity import (  # noqa: E402
    DEFAULT_K_VALUES,
    EXPECTED_CORPUS_COUNT,
    QueryEvaluation,
    RankedHit,
    atomic_write_json,
    atomic_write_jsonl,
    evaluate_query,
    grouped_metrics,
    load_json_object,
    locked_embedding_spec,
    percentile,
    query_evaluation_to_dict,
    utc_now,
)
from evaluate_dense_retriever import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    DEFAULT_BUILD_REPORT,
    DEFAULT_CANDIDATE_K,
    DEFAULT_CHUNKS,
    DEFAULT_GOLD_METADATA,
    DEFAULT_GOLD_QUERIES,
    DEFAULT_MANIFEST,
    DEFAULT_PARITY_REPORT,
    DEFAULT_SOURCE,
    DEFAULT_VALIDATION_REPORT,
    DenseRuntimeArtifactError,
    DenseRuntimeConfigurationError,
    latency_breakdown,
    safe_url,
    to_ranked_hits,
    validate_locked_dataset,
    validate_reference_artifacts,
)
from src.retrieval.config import (  # noqa: E402
    load_ingestion_manifest,
    sha256_file,
    validate_corpus_against_manifest,
)
from src.retrieval.dense.dense_retriever import (  # noqa: E402
    DenseRetrievalConfig,
    DenseRetriever,
)
from src.embeddings.embeddings import (  # noqa: E402
    SentenceTransformerEmbeddingAdapter,
)
from src.retrieval.evaluation_schema import (  # noqa: E402
    GoldDataset,
    GoldQuery,
    load_gold_dataset,
    validate_gold_dataset_against_corpus,
)
from src.retrieval.expansion.table_expander import (  # noqa: E402
    ExpandedCandidate,
    ExpansionSource,
    TableExpansionConfig,
    TableExpansionResult,
    TableSiblingExpander,
)
from src.database.qdrant.vector_store import (  # noqa: E402
    CollectionContract,
    DEFAULT_ALIAS_NAME,
    QdrantConnectionConfig,
    QdrantVectorStore,
)


REPORT_SCHEMA_VERSION = "1.0.0"
REPORT_NAME = "hcmus-handbook-table-expansion-a1"
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"
DEFAULT_A0_REPORT = EVALUATION_DIR / "dense_retrieval_a0.json"
DEFAULT_OUTPUT = EVALUATION_DIR / "table_expansion_a1.json"
DEFAULT_FAILURES_OUTPUT = EVALUATION_DIR / "table_expansion_a1_failures.jsonl"

DEFAULT_MAX_SEED_GROUPS = 3
DEFAULT_MAX_SIBLINGS_PER_GROUP = 3
DEFAULT_MAX_TOTAL_CANDIDATES = 40
DEFAULT_METRIC_TOLERANCE = 1e-12
TARGET_TABLE_QUERY_ID = "table-mp-002"
REGRESSION_GUARD_CATEGORIES = ("body", "body_cross_page", "contact")


class TableExpansionEvaluationError(RuntimeError):
    """Base exception của A1 đánh giá Table Expansion."""


class TableExpansionGateError(TableExpansionEvaluationError):
    """A1 không đạt quality gate đã khai báo."""


def parse_args() -> argparse.Namespace:
    """Khai báo CLI cho preflight, A0/A1 comparison và artifact output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument(
        "--validation-report", type=Path, default=DEFAULT_VALIDATION_REPORT
    )
    parser.add_argument("--build-report", type=Path, default=DEFAULT_BUILD_REPORT)
    parser.add_argument("--parity-report", type=Path, default=DEFAULT_PARITY_REPORT)
    parser.add_argument("--a0-report", type=Path, default=DEFAULT_A0_REPORT)
    parser.add_argument("--gold-metadata", type=Path, default=DEFAULT_GOLD_METADATA)
    parser.add_argument("--gold-queries", type=Path, default=DEFAULT_GOLD_QUERIES)

    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL"))
    parser.add_argument(
        "--qdrant-api-key", default=os.getenv("QDRANT_API_KEY") or None
    )
    parser.add_argument(
        "--qdrant-timeout",
        type=float,
        default=float(os.getenv("QDRANT_TIMEOUT", "30")),
    )
    parser.add_argument("--prefer-grpc", action="store_true")
    parser.add_argument("--collection-alias", default=DEFAULT_ALIAS_NAME)

    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K)
    parser.add_argument("--score-threshold", type=float, default=None)
    parser.add_argument("--max-seed-groups", type=int, default=DEFAULT_MAX_SEED_GROUPS)
    parser.add_argument(
        "--max-siblings-per-group",
        type=int,
        default=DEFAULT_MAX_SIBLINGS_PER_GROUP,
    )
    parser.add_argument(
        "--max-total-candidates",
        type=int,
        default=DEFAULT_MAX_TOTAL_CANDIDATES,
    )
    parser.add_argument(
        "--fail-closed",
        action="store_true",
        help="Dừng ngay nếu một table-group lookup thất bại.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--skip-warmup", action="store_true")

    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--failures-output", type=Path, default=DEFAULT_FAILURES_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate artifact/config nhưng không load model hoặc gọi Qdrant.",
    )
    parser.add_argument(
        "--allow-gate-failure",
        action="store_true",
        help="Ghi report và trả exit code 0 dù A1 quality gate không đạt.",
    )
    return parser.parse_args()


def _positive_int(value: object, *, option: str) -> int:
    """Validate một CLI expansion budget là số nguyên dương."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise DenseRuntimeConfigurationError(f"{option} phải là số nguyên dương.")
    return value


def validate_args(args: argparse.Namespace) -> None:
    """Fail fast với CLI values không hợp lệ hoặc output dễ bị ghi đè."""
    if not args.dry_run and (
        not isinstance(args.qdrant_url, str) or not args.qdrant_url.strip()
    ):
        raise DenseRuntimeConfigurationError(
            "Thiếu QDRANT_URL trong backend/.env hoặc --qdrant-url."
        )
    _positive_int(args.candidate_k, option="--candidate-k")
    _positive_int(args.batch_size, option="--batch-size")
    _positive_int(args.max_seed_groups, option="--max-seed-groups")
    _positive_int(
        args.max_siblings_per_group, option="--max-siblings-per-group"
    )
    _positive_int(args.max_total_candidates, option="--max-total-candidates")
    if args.candidate_k < max(DEFAULT_K_VALUES):
        raise DenseRuntimeConfigurationError(
            f"--candidate-k phải >= {max(DEFAULT_K_VALUES)} để tính đủ metrics."
        )
    if args.max_total_candidates < args.candidate_k:
        raise DenseRuntimeConfigurationError(
            "--max-total-candidates không được nhỏ hơn --candidate-k."
        )
    if not math.isfinite(args.qdrant_timeout) or args.qdrant_timeout <= 0:
        raise DenseRuntimeConfigurationError(
            "--qdrant-timeout phải là số hữu hạn lớn hơn 0."
        )
    if args.score_threshold is not None and not math.isfinite(args.score_threshold):
        raise DenseRuntimeConfigurationError(
            "--score-threshold phải là số hữu hạn hoặc bỏ trống."
        )
    if not isinstance(args.collection_alias, str) or not args.collection_alias.strip():
        raise DenseRuntimeConfigurationError("--collection-alias không được rỗng.")
    if args.device is not None:
        if not isinstance(args.device, str) or not args.device.strip():
            raise DenseRuntimeConfigurationError(
                "--device phải là string không rỗng hoặc bỏ trống."
            )
        args.device = args.device.strip()
    if args.output.resolve() == args.failures_output.resolve():
        raise DenseRuntimeConfigurationError(
            "Report JSON và failures JSONL không được cùng đường dẫn."
        )
    if not args.dry_run and not args.overwrite:
        existing = [
            str(path.resolve())
            for path in (args.output, args.failures_output)
            if path.exists()
        ]
        if existing:
            raise DenseRuntimeConfigurationError(
                f"Output đã tồn tại: {existing}; dùng --overwrite để thay thế."
            )


def _validate_a0_reference(
    report: Mapping[str, Any],
    *,
    contract: CollectionContract,
    corpus_sha256: str,
) -> None:
    """Xác nhận A0 reference thuộc đúng corpus và physical collection hiện tại."""
    if report.get("status") != "passed":
        raise DenseRuntimeArtifactError("A0 report chưa có status=passed.")
    corpus = report.get("corpus")
    qdrant = report.get("qdrant")
    if not isinstance(corpus, Mapping) or not isinstance(qdrant, Mapping):
        raise DenseRuntimeArtifactError("A0 report thiếu corpus/qdrant metadata.")
    if corpus.get("corpus_sha256") != corpus_sha256:
        raise DenseRuntimeArtifactError("A0 report lệch corpus SHA-256.")
    if qdrant.get("alias_target") != contract.collection_name:
        raise DenseRuntimeArtifactError("A0 report lệch physical collection.")


def _expanded_ranked_hits(result: TableExpansionResult) -> tuple[RankedHit, ...]:
    """Chuyển A1 candidates sang metric input chung của evaluator."""
    return tuple(
        RankedHit(
            chunk_id=candidate.chunk.chunk_id,
            score=(
                candidate.dense_score
                if candidate.dense_score is not None
                else candidate.chunk.score
            ),
            table_group_id=candidate.chunk.table_group_id,
        )
        for candidate in result.candidates
    )


def _candidate_trace(candidate: ExpandedCandidate) -> dict[str, Any]:
    """Serialize provenance tối thiểu cần để audit một expanded candidate."""
    return {
        "chunk_id": candidate.chunk.chunk_id,
        "final_rank": candidate.final_rank,
        "dense_rank": candidate.dense_rank,
        "dense_score": candidate.dense_score,
        "source": candidate.source.value,
        "seed_chunk_id": candidate.seed_chunk_id,
        "table_group_id": candidate.table_group_id,
        "table_part_index": candidate.chunk.table_part_index,
        "page_numbers": list(candidate.chunk.page_numbers),
    }


def _expansion_trace(
    result: TableExpansionResult,
    *,
    dense_evaluation: QueryEvaluation,
    expanded_evaluation: QueryEvaluation,
) -> dict[str, Any]:
    """Tạo per-query trace tách A0 rank, A1 rank và expansion statistics."""
    stats = asdict(result.stats)
    stats["elapsed_ms"] = stats.pop("elapsed_seconds") * 1000.0
    return {
        "dense_primary_rank": dense_evaluation.primary_rank,
        "expanded_primary_rank": expanded_evaluation.primary_rank,
        "primary_rank_delta": _rank_delta(
            dense_evaluation.primary_rank, expanded_evaluation.primary_rank
        ),
        "base_candidate_count": result.base_candidate_count,
        "expanded_candidate_count": result.expanded_candidate_count,
        "candidate_inflation": (
            result.expanded_candidate_count - result.base_candidate_count
        ),
        "candidate_inflation_ratio": (
            result.expanded_candidate_count / result.base_candidate_count
            if result.base_candidate_count
            else 1.0
        ),
        "expansion": stats,
        "expanded_candidates": [
            _candidate_trace(candidate) for candidate in result.candidates
        ],
    }


def _rank_delta(before: int | None, after: int | None) -> int | None:
    """Tính số bậc được cải thiện; None nếu một phía không có rank."""
    if before is None or after is None:
        return None
    return before - after


def _metric_delta(
    baseline: Mapping[str, Any], expanded: Mapping[str, Any]
) -> dict[str, Any]:
    """Tính A1-A0 cho các quality metrics số dùng trong báo cáo."""
    keys = (
        "recall_at_1",
        "recall_at_3",
        "recall_at_5",
        "recall_at_10",
        "acceptable_hit_at_10",
        "mrr_at_10",
        "ndcg_at_10",
        "table_group_hit_at_10",
        "positive_zero_hit_at_10_rate",
    )
    return {
        key: float(expanded[key]) - float(baseline[key])
        for key in keys
        if key in baseline and key in expanded
    }


def _comparison_metrics(
    baseline: Mapping[str, Any], expanded: Mapping[str, Any]
) -> dict[str, Any]:
    """Ghép A0, A1 và delta theo overall/category mà không đổi metric logic."""
    comparison: dict[str, Any] = {
        "overall": {
            "a0": baseline["overall"],
            "a1": expanded["overall"],
            "delta": _metric_delta(baseline["overall"], expanded["overall"]),
        },
        "by_category": {},
    }
    baseline_categories = baseline.get("by_category", {})
    expanded_categories = expanded.get("by_category", {})
    for category in sorted(set(baseline_categories) | set(expanded_categories)):
        before = baseline_categories.get(category)
        after = expanded_categories.get(category)
        if not isinstance(before, Mapping) or not isinstance(after, Mapping):
            continue
        comparison["by_category"][category] = {
            "a0": before,
            "a1": after,
            "delta": _metric_delta(before, after),
        }
    return comparison


def _expansion_summary(
    results: Sequence[TableExpansionResult],
) -> dict[str, Any]:
    """Tổng hợp expansion volume, failure và latency cho toàn gold set."""
    elapsed_ms = [result.stats.elapsed_seconds * 1000.0 for result in results]
    inflation = [
        result.expanded_candidate_count - result.base_candidate_count
        for result in results
    ]
    return {
        "query_count": len(results),
        "query_with_seed_count": sum(bool(r.stats.seed_group_count) for r in results),
        "seed_group_count": sum(r.stats.seed_group_count for r in results),
        "queried_group_count": sum(r.stats.queried_group_count for r in results),
        "added_sibling_count": sum(r.stats.added_sibling_count for r in results),
        "promoted_dense_sibling_count": sum(
            r.stats.promoted_dense_sibling_count for r in results
        ),
        "duplicate_count": sum(r.stats.duplicate_count for r in results),
        "failed_group_count": sum(r.stats.failed_group_count for r in results),
        "failed_group_ids": sorted(
            {group_id for r in results for group_id in r.stats.failed_group_ids}
        ),
        "skipped_by_sibling_budget": sum(
            r.stats.skipped_by_sibling_budget for r in results
        ),
        "skipped_by_total_budget": sum(
            r.stats.skipped_by_total_budget for r in results
        ),
        "candidate_inflation": {
            "total": sum(inflation),
            "mean": sum(inflation) / len(inflation) if inflation else 0.0,
            "maximum": max(inflation) if inflation else 0,
        },
        "latency_ms": {
            "count": len(elapsed_ms),
            "mean": sum(elapsed_ms) / len(elapsed_ms) if elapsed_ms else 0.0,
            "p50": percentile(elapsed_ms, 50),
            "p95": percentile(elapsed_ms, 95),
            "maximum": max(elapsed_ms) if elapsed_ms else None,
        },
    }


def _contribution_summary(
    queries: Sequence[GoldQuery],
    dense: Sequence[QueryEvaluation],
    expanded: Sequence[QueryEvaluation],
) -> dict[str, Any]:
    """Đếm query được cứu, được cải thiện, giữ nguyên hoặc bị regression."""
    rescued: list[str] = []
    improved: list[str] = []
    unchanged: list[str] = []
    regressed: list[str] = []
    for query, before, after in zip(queries, dense, expanded, strict=True):
        if not query.is_answerable:
            unchanged.append(query.query_id)
            continue
        before_rank = before.primary_rank
        after_rank = after.primary_rank
        if (before_rank is None or before_rank > 10) and (
            after_rank is not None and after_rank <= 10
        ):
            rescued.append(query.query_id)
        if after_rank is not None and (before_rank is None or after_rank < before_rank):
            improved.append(query.query_id)
        elif before_rank is not None and (after_rank is None or after_rank > before_rank):
            regressed.append(query.query_id)
        else:
            unchanged.append(query.query_id)
    return {
        "rescued_at_10_count": len(rescued),
        "rescued_at_10_query_ids": rescued,
        "improved_rank_count": len(improved),
        "improved_rank_query_ids": improved,
        "unchanged_rank_count": len(unchanged),
        "unchanged_rank_query_ids": unchanged,
        "regressed_rank_count": len(regressed),
        "regressed_rank_query_ids": regressed,
    }


def _find_evaluation(
    query_id: str,
    queries: Sequence[GoldQuery],
    evaluations: Sequence[QueryEvaluation],
) -> QueryEvaluation | None:
    """Tìm evaluation theo query id trong hai sequence song song."""
    return next(
        (
            evaluation
            for query, evaluation in zip(queries, evaluations, strict=True)
            if query.query_id == query_id
        ),
        None,
    )


def evaluate_gate(
    *,
    queries: Sequence[GoldQuery],
    dense_evaluations: Sequence[QueryEvaluation],
    expanded_evaluations: Sequence[QueryEvaluation],
    dense_metrics: Mapping[str, Any],
    expanded_metrics: Mapping[str, Any],
    expansion_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Áp quality gate A1: cứu table miss và không làm giảm Recall@10 trọng yếu."""
    dense_overall = dense_metrics["overall"]
    expanded_overall = expanded_metrics["overall"]
    dense_categories = dense_metrics["by_category"]
    expanded_categories = expanded_metrics["by_category"]
    target_before = _find_evaluation(
        TARGET_TABLE_QUERY_ID, queries, dense_evaluations
    )
    target_after = _find_evaluation(
        TARGET_TABLE_QUERY_ID, queries, expanded_evaluations
    )
    if target_before is None or target_after is None:
        raise DenseRuntimeArtifactError(
            f"Gold set thiếu target query {TARGET_TABLE_QUERY_ID!r}."
        )

    checks: dict[str, bool] = {
        "overall_recall_at_10_not_regressed": (
            float(expanded_overall["recall_at_10"]) + DEFAULT_METRIC_TOLERANCE
            >= float(dense_overall["recall_at_10"])
        ),
        "table_multi_page_recall_at_10_improved": (
            float(expanded_categories["table_multi_page"]["recall_at_10"])
            > float(dense_categories["table_multi_page"]["recall_at_10"])
            + DEFAULT_METRIC_TOLERANCE
        ),
        "table_group_hit_at_10_not_regressed": (
            float(expanded_overall["table_group_hit_at_10"])
            + DEFAULT_METRIC_TOLERANCE
            >= float(dense_overall["table_group_hit_at_10"])
        ),
        f"{TARGET_TABLE_QUERY_ID}_rescued_at_10": (
            (target_before.primary_rank is None or target_before.primary_rank > 10)
            and target_after.primary_rank is not None
            and target_after.primary_rank <= 10
        ),
        "no_table_lookup_failures": int(expansion_summary["failed_group_count"]) == 0,
    }
    for category in REGRESSION_GUARD_CATEGORIES:
        checks[f"{category}_recall_at_10_not_regressed"] = (
            float(expanded_categories[category]["recall_at_10"])
            + DEFAULT_METRIC_TOLERANCE
            >= float(dense_categories[category]["recall_at_10"])
        )
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "target_query": {
            "query_id": TARGET_TABLE_QUERY_ID,
            "dense_primary_rank": target_before.primary_rank,
            "expanded_primary_rank": target_after.primary_rank,
        },
    }


def _failure_record(
    *,
    query: GoldQuery,
    dense_evaluation: QueryEvaluation,
    expanded_evaluation: QueryEvaluation,
    trace: Mapping[str, Any],
) -> dict[str, Any]:
    """Tạo row audit cho A1 miss, regression hoặc lookup failure."""
    failed_groups = trace["expansion"]["failed_group_ids"]
    return {
        "query_id": query.query_id,
        "question": query.question,
        "category": query.category,
        "difficulty": query.difficulty,
        "intent": query.intent,
        "is_answerable": query.is_answerable,
        "expected_primary_ids": [str(value) for value in query.relevant_chunk_ids],
        "expected_alternative_ids": [
            str(value) for value in query.acceptable_alternative_chunk_ids
        ],
        "expected_table_group_ids": [
            str(value) for value in query.relevant_table_group_ids
        ],
        "reason": {
            "missed_at_10": query.is_answerable
            and (
                expanded_evaluation.primary_rank is None
                or expanded_evaluation.primary_rank > 10
            ),
            "rank_regressed": (
                dense_evaluation.primary_rank is not None
                and (
                    expanded_evaluation.primary_rank is None
                    or expanded_evaluation.primary_rank
                    > dense_evaluation.primary_rank
                )
            ),
            "lookup_failed": bool(failed_groups),
        },
        "a0": query_evaluation_to_dict(dense_evaluation),
        "a1": query_evaluation_to_dict(expanded_evaluation),
        "trace": dict(trace),
    }


def _preflight(
    args: argparse.Namespace,
) -> tuple[GoldDataset, Any, Any, CollectionContract, Mapping[str, Any]]:
    """Validate corpus, gold set và artifact truy hồi đã khóa trước runtime."""
    manifest = load_ingestion_manifest(args.manifest)
    validate_corpus_against_manifest(
        manifest=manifest,
        source_path=args.source,
        chunks_path=args.chunks,
        validation_report_path=args.validation_report,
        dependency_lock_path=None,
    )
    if manifest.chunk_count != EXPECTED_CORPUS_COUNT:
        raise DenseRuntimeArtifactError(
            f"Corpus phải có đúng {EXPECTED_CORPUS_COUNT} chunks."
        )
    dataset = load_gold_dataset(
        metadata_path=args.gold_metadata,
        queries_path=args.gold_queries,
    )
    validate_gold_dataset_against_corpus(
        dataset=dataset,
        manifest_path=args.manifest,
        chunks_path=args.chunks,
    )
    validate_locked_dataset(dataset)

    spec = locked_embedding_spec()
    if args.local_files_only:
        spec = replace(spec, local_files_only=True)
    contract = CollectionContract.from_manifest_and_embedding(
        manifest=manifest,
        embedding_spec=spec,
    )
    build_report = load_json_object(args.build_report, label="vector index build report")
    parity_report = load_json_object(
        args.parity_report, label="dense parity reference report"
    )
    validate_reference_artifacts(
        build_report=build_report,
        parity_report=parity_report,
        contract=contract,
        chunks_sha256=manifest.chunks_sha256,
    )
    a0_report = load_json_object(args.a0_report, label="A0 runtime report")
    _validate_a0_reference(
        a0_report,
        contract=contract,
        corpus_sha256=manifest.chunks_sha256,
    )
    return dataset, manifest, spec, contract, a0_report


def run(args: argparse.Namespace) -> dict[str, Any] | None:
    """Chạy A0 một lần/query, áp A1, so sánh metrics và ghi artifacts."""
    dataset, manifest, spec, contract, a0_reference = _preflight(args)
    positive_count, negative_count = validate_locked_dataset(dataset)
    alias = args.collection_alias.strip()

    print("Preflight PASS")
    print(f"Corpus       : {manifest.chunk_count} chunks")
    print(f"Gold queries : {len(dataset.queries)}")
    print(f"Alias        : {alias}")
    print(f"Physical     : {contract.collection_name}")
    print(f"Model        : {spec.model_name}@{spec.revision}")
    print(
        "Expansion    : "
        f"groups={args.max_seed_groups}, "
        f"siblings/group={args.max_siblings_per_group}, "
        f"total={args.max_total_candidates}"
    )
    if args.dry_run:
        print("Dry run PASS; chưa load model, gọi Qdrant hoặc ghi report.")
        return None

    store = QdrantVectorStore(
        contract=contract,
        connection=QdrantConnectionConfig(
            url=args.qdrant_url,
            api_key=args.qdrant_api_key,
            timeout_seconds=args.qdrant_timeout,
            prefer_grpc=args.prefer_grpc,
        ),
    )
    alias_target = store.resolve_alias(alias)
    if alias_target != contract.collection_name:
        raise DenseRuntimeArtifactError(
            "Production alias trỏ sai physical collection: "
            f"expected={contract.collection_name!r}, actual={alias_target!r}."
        )
    store.assert_collection_contract()
    actual_count = store.count(exact=True, collection_name=alias)
    if actual_count != manifest.chunk_count:
        raise DenseRuntimeArtifactError(
            "Qdrant point count sai qua alias: "
            f"expected={manifest.chunk_count}, actual={actual_count}."
        )

    embedding = SentenceTransformerEmbeddingAdapter(
        spec=spec,
        device=args.device,
        batch_size=args.batch_size,
        show_progress_bar=False,
    )
    retriever = DenseRetriever(
        embedding=embedding,
        vector_store=store,
        config=DenseRetrievalConfig(
            candidate_k=args.candidate_k,
            score_threshold=args.score_threshold,
            collection_name=alias,
        ),
    )
    expander = TableSiblingExpander(
        vector_store=store,
        config=TableExpansionConfig(
            max_seed_groups=args.max_seed_groups,
            max_siblings_per_group=args.max_siblings_per_group,
            max_total_candidates=args.max_total_candidates,
            collection_name=alias,
            fail_open=not args.fail_closed,
        ),
    )
    if not args.skip_warmup:
        print("Warm-up      : loading model và chạy query đầu tiên...")
        retriever.retrieve(dataset.queries[0].question)

    dense_evaluations: list[QueryEvaluation] = []
    expanded_evaluations: list[QueryEvaluation] = []
    expansion_results: list[TableExpansionResult] = []
    dense_latency_traces: list[dict[str, Any]] = []
    per_query: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for index, query in enumerate(dataset.queries, start=1):
        started = perf_counter()
        dense_result = retriever.retrieve(query.question)
        dense_latency_ms = (perf_counter() - started) * 1000.0
        expanded_result = expander.expand(dense_result)
        total_latency_ms = dense_latency_ms + expanded_result.stats.elapsed_seconds * 1000.0

        dense_evaluation = evaluate_query(
            query=query,
            hits=to_ranked_hits(dense_result),
            latency_ms=dense_latency_ms,
        )
        expanded_evaluation = evaluate_query(
            query=query,
            hits=_expanded_ranked_hits(expanded_result),
            latency_ms=total_latency_ms,
        )
        trace = _expansion_trace(
            expanded_result,
            dense_evaluation=dense_evaluation,
            expanded_evaluation=expanded_evaluation,
        )
        embedding_ms = dense_result.embedding_stats.elapsed_seconds * 1000.0
        dense_latency_traces.append(
            {
                "embedding_latency_ms": embedding_ms,
                "retrieval_after_embedding_ms": max(
                    0.0, dense_latency_ms - embedding_ms
                ),
                "total_latency_ms": dense_latency_ms,
            }
        )
        dense_evaluations.append(dense_evaluation)
        expanded_evaluations.append(expanded_evaluation)
        expansion_results.append(expanded_result)
        per_query.append(
            {
                "query_id": query.query_id,
                "category": query.category,
                "a0": query_evaluation_to_dict(dense_evaluation),
                "a1": query_evaluation_to_dict(expanded_evaluation),
                "trace": trace,
            }
        )

        missed = query.is_answerable and (
            expanded_evaluation.primary_rank is None
            or expanded_evaluation.primary_rank > 10
        )
        regressed = (
            dense_evaluation.primary_rank is not None
            and (
                expanded_evaluation.primary_rank is None
                or expanded_evaluation.primary_rank > dense_evaluation.primary_rank
            )
        )
        if missed or regressed or expanded_result.stats.failed_group_count:
            failures.append(
                _failure_record(
                    query=query,
                    dense_evaluation=dense_evaluation,
                    expanded_evaluation=expanded_evaluation,
                    trace=trace,
                )
            )

        print(
            f"[{index:02d}/{len(dataset.queries)}] {query.query_id}: "
            f"rank={dense_evaluation.primary_rank}->{expanded_evaluation.primary_rank}, "
            f"candidates={dense_result.candidate_count}"
            f"->{expanded_result.expanded_candidate_count}, "
            f"expand={expanded_result.stats.elapsed_seconds * 1000.0:.2f}ms"
        )

    dense_metrics = grouped_metrics(dense_evaluations)
    expanded_metrics = grouped_metrics(expanded_evaluations)
    expansion = _expansion_summary(expansion_results)
    contribution = _contribution_summary(
        dataset.queries, dense_evaluations, expanded_evaluations
    )
    gate = evaluate_gate(
        queries=dataset.queries,
        dense_evaluations=dense_evaluations,
        expanded_evaluations=expanded_evaluations,
        dense_metrics=dense_metrics,
        expanded_metrics=expanded_metrics,
        expansion_summary=expansion,
    )

    report = {
        "report_name": REPORT_NAME,
        "schema_version": REPORT_SCHEMA_VERSION,
        "status": "passed" if gate["passed"] else "failed",
        "created_at": utc_now(),
        "configuration": {
            "candidate_k": args.candidate_k,
            "k_values": list(DEFAULT_K_VALUES),
            "score_threshold": args.score_threshold,
            "max_seed_groups": args.max_seed_groups,
            "max_siblings_per_group": args.max_siblings_per_group,
            "max_total_candidates": args.max_total_candidates,
            "fail_open": not args.fail_closed,
            "collection_alias": alias,
            "qdrant_url": safe_url(args.qdrant_url),
            "prefer_grpc": args.prefer_grpc,
            "device": args.device,
            "batch_size": args.batch_size,
            "local_files_only": args.local_files_only,
            "warmup_enabled": not args.skip_warmup,
        },
        "corpus": {
            "chunk_count": manifest.chunk_count,
            "corpus_sha256": manifest.chunks_sha256,
            "source_sha256": manifest.source_sha256,
            "chunks_file_sha256": sha256_file(args.chunks),
        },
        "gold_set": {
            "gold_set_id": dataset.provenance.gold_set_id,
            "gold_set_version": dataset.provenance.gold_set_version,
            "query_count": len(dataset.queries),
            "positive_query_count": positive_count,
            "negative_query_count": negative_count,
            "metadata_sha256": sha256_file(args.gold_metadata),
            "queries_sha256": sha256_file(args.gold_queries),
        },
        "embedding": {
            "model_name": spec.model_name,
            "model_revision": spec.revision,
            "embedding_fingerprint": spec.fingerprint,
            "dimension": spec.expected_dimension,
            "normalized": spec.normalize_embeddings,
        },
        "qdrant": {
            "alias": alias,
            "alias_target": alias_target,
            "point_count": actual_count,
            "build_report_sha256": sha256_file(args.build_report),
            "parity_report_sha256": sha256_file(args.parity_report),
        },
        "references": {
            "a0_report": str(args.a0_report.resolve()),
            "a0_report_sha256": sha256_file(args.a0_report),
            "a0_report_status": a0_reference.get("status"),
        },
        "metrics": {
            "a0": dense_metrics,
            "a1": expanded_metrics,
            "comparison": _comparison_metrics(dense_metrics, expanded_metrics),
        },
        "dense_latency_breakdown": latency_breakdown(dense_latency_traces),
        "expansion_summary": expansion,
        "contribution": contribution,
        "gate": gate,
        "failures": {
            "count": len(failures),
            "path": str(args.failures_output.resolve()),
        },
        "per_query": per_query,
    }
    atomic_write_json(args.output, report)
    atomic_write_jsonl(args.failures_output, failures)

    before = dense_metrics["overall"]
    after = expanded_metrics["overall"]
    table_before = dense_metrics["by_category"]["table_multi_page"]
    table_after = expanded_metrics["by_category"]["table_multi_page"]
    print()
    print("Table expansion A1 evaluation hoàn tất")
    print(
        f"Overall R@10 : {before['recall_at_10']:.4f}"
        f" -> {after['recall_at_10']:.4f}"
    )
    print(
        f"Table MP R@10: {table_before['recall_at_10']:.4f}"
        f" -> {table_after['recall_at_10']:.4f}"
    )
    print(f"Rescued @10  : {contribution['rescued_at_10_query_ids']}")
    print(f"Expansion p95: {expansion['latency_ms']['p95']:.2f}ms")
    print(f"A1 gate      : {'PASS' if gate['passed'] else 'FAIL'}")
    print(f"Report       : {args.output.resolve()}")
    print(f"Failures     : {args.failures_output.resolve()}")

    if not gate["passed"] and not args.allow_gate_failure:
        failed_checks = [name for name, passed in gate["checks"].items() if not passed]
        raise TableExpansionGateError(
            f"P4.3/A1 quality gate không đạt: {failed_checks}."
        )
    return report


def main() -> int:
    """Chạy CLI và chuyển exception thành process exit code ổn định."""
    args = parse_args()
    try:
        validate_args(args)
        run(args)
    except KeyboardInterrupt:
        print("ERROR: Đã hủy bởi người dùng.", file=sys.stderr)
        return 130
    except TableExpansionGateError as exc:
        print(f"GATE FAILED: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
