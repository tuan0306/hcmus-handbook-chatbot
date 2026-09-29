"""Đánh giá runtime DenseRetriever A0 trên approved retrieval gold set."""

from __future__ import annotations

import argparse
from dataclasses import replace
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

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

from evaluate_dense_parity import (
    DEFAULT_K_VALUES,
    EXPECTED_CORPUS_COUNT,
    EXPECTED_NEGATIVE_QUERY_COUNT,
    EXPECTED_POSITIVE_QUERY_COUNT,
    EXPECTED_QUERY_COUNT,
    RankedHit,
    QueryEvaluation,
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
from src.retrieval.config import (
    load_ingestion_manifest,
    sha256_file,
    validate_corpus_against_manifest,
)
from src.retrieval.dense.dense_retriever import (
    DenseRetrievalConfig,
    DenseRetriever,
)
from src.embeddings.embeddings import (
    SentenceTransformerEmbeddingAdapter,
)
from src.retrieval.evaluation_schema import (
    GoldDataset,
    GoldQuery,
    load_gold_dataset,
    validate_gold_dataset_against_corpus,
)
from src.database.qdrant.vector_store import (
    CollectionContract,
    DEFAULT_ALIAS_NAME,
    QdrantConnectionConfig,
    QdrantVectorStore,
)


REPORT_SCHEMA_VERSION = "1.0.0"
REPORT_NAME = "hcmus-handbook-dense-retriever-a0"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"

DEFAULT_MANIFEST = PROCESSED_DIR / "ingestion_manifest.json"
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "raw" / "STSV2025_ONLINE.pdf"
DEFAULT_CHUNKS = PROCESSED_DIR / "processed_chunks.jsonl"
DEFAULT_VALIDATION_REPORT = PROCESSED_DIR / "chunk_stats.json"
DEFAULT_BUILD_REPORT = PROCESSED_DIR / "vector_index_build.json"
DEFAULT_PARITY_REPORT = EVALUATION_DIR / "dense_parity_report.json"
DEFAULT_GOLD_METADATA = EVALUATION_DIR / "retrieval_gold.meta.json"
DEFAULT_GOLD_QUERIES = EVALUATION_DIR / "retrieval_gold.jsonl"
DEFAULT_OUTPUT = EVALUATION_DIR / "dense_retrieval_a0.json"
DEFAULT_FAILURES_OUTPUT = EVALUATION_DIR / "dense_retrieval_a0_failures.jsonl"

DEFAULT_CANDIDATE_K = 30
DEFAULT_BATCH_SIZE = 1
DEFAULT_METRIC_TOLERANCE = 1e-12


class DenseRuntimeEvaluationError(RuntimeError):
    """Base exception của đánh giá runtime dense."""


class DenseRuntimeConfigurationError(DenseRuntimeEvaluationError):
    """CLI hoặc runtime configuration không hợp lệ."""


class DenseRuntimeArtifactError(DenseRuntimeEvaluationError):
    """Corpus, gold set hoặc reference artifact không đúng contract."""


class DenseRuntimeGateError(DenseRuntimeEvaluationError):
    """Runtime A0 không đạt quality gate đã khóa."""


def parse_args() -> argparse.Namespace:
    """Khai báo CLI cho preflight, runtime evaluation và artifact output."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument(
        "--validation-report",
        type=Path,
        default=DEFAULT_VALIDATION_REPORT,
    )
    parser.add_argument("--build-report", type=Path, default=DEFAULT_BUILD_REPORT)
    parser.add_argument("--parity-report", type=Path, default=DEFAULT_PARITY_REPORT)
    parser.add_argument("--gold-metadata", type=Path, default=DEFAULT_GOLD_METADATA)
    parser.add_argument("--gold-queries", type=Path, default=DEFAULT_GOLD_QUERIES)

    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL"))
    parser.add_argument(
        "--qdrant-api-key",
        default=os.getenv("QDRANT_API_KEY") or None,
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
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--skip-warmup", action="store_true")

    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--failures-output",
        type=Path,
        default=DEFAULT_FAILURES_OUTPUT,
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate artifact/config nhưng không load model hoặc gọi Qdrant.",
    )
    parser.add_argument(
        "--allow-gate-failure",
        action="store_true",
        help="Ghi report và trả exit code 0 dù quality gate không đạt.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Fail fast với CLI values nguy hiểm hoặc không nhất quán."""
    if not args.dry_run and (
        not isinstance(args.qdrant_url, str) or not args.qdrant_url.strip()
    ):
        raise DenseRuntimeConfigurationError(
            "Thiếu QDRANT_URL trong backend/.env hoặc --qdrant-url."
        )
    if (
        isinstance(args.candidate_k, bool)
        or not isinstance(args.candidate_k, int)
        or args.candidate_k < max(DEFAULT_K_VALUES)
    ):
        raise DenseRuntimeConfigurationError(
            f"--candidate-k phải là số nguyên >= {max(DEFAULT_K_VALUES)}."
        )
    if (
        isinstance(args.batch_size, bool)
        or not isinstance(args.batch_size, int)
        or args.batch_size < 1
    ):
        raise DenseRuntimeConfigurationError(
            "--batch-size phải là số nguyên dương."
        )
    if not math.isfinite(args.qdrant_timeout) or args.qdrant_timeout <= 0:
        raise DenseRuntimeConfigurationError(
            "--qdrant-timeout phải là số hữu hạn lớn hơn 0."
        )
    if args.score_threshold is not None and not math.isfinite(
        args.score_threshold
    ):
        raise DenseRuntimeConfigurationError(
            "--score-threshold phải là số hữu hạn hoặc bỏ trống."
        )
    if not isinstance(args.collection_alias, str) or not args.collection_alias.strip():
        raise DenseRuntimeConfigurationError(
            "--collection-alias không được rỗng."
        )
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


def safe_url(value: str) -> str:
    """Loại user-info/query/fragment khỏi Qdrant URL trong report."""

    parsed = urlparse(value)
    host = parsed.hostname or ""
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    return parsed._replace(netloc=host, query="", fragment="").geturl()


def validate_locked_dataset(dataset: GoldDataset) -> tuple[int, int]:
    """Xác nhận gold dataset đúng approved baseline 60-query hiện tại."""

    if dataset.provenance.review_status != "approved":
        raise DenseRuntimeArtifactError(
            "Gold set phải có review_status=approved."
        )
    if len(dataset.queries) != EXPECTED_QUERY_COUNT:
        raise DenseRuntimeArtifactError(
            f"Gold set phải có đúng {EXPECTED_QUERY_COUNT} queries."
        )
    positive_count = sum(query.is_answerable for query in dataset.queries)
    negative_count = len(dataset.queries) - positive_count
    if positive_count != EXPECTED_POSITIVE_QUERY_COUNT:
        raise DenseRuntimeArtifactError(
            "Positive query count không khớp locked baseline."
        )
    if negative_count != EXPECTED_NEGATIVE_QUERY_COUNT:
        raise DenseRuntimeArtifactError(
            "Negative query count không khớp locked baseline."
        )
    return positive_count, negative_count


def validate_reference_artifacts(
    *,
    build_report: Mapping[str, Any],
    parity_report: Mapping[str, Any],
    contract: CollectionContract,
    chunks_sha256: str,
) -> None:
    """Khóa runtime evaluation vào index và parity artifact đã verify."""
    if build_report.get("status") != "verified":
        raise DenseRuntimeArtifactError(
            "Vector index build report chưa có status=verified."
        )
    if build_report.get("corpus_sha256") != chunks_sha256:
        raise DenseRuntimeArtifactError(
            "Vector index build report lệch corpus SHA-256."
        )
    if build_report.get("collection_name") != contract.collection_name:
        raise DenseRuntimeArtifactError(
            "Build report lệch deterministic collection contract."
        )
    if parity_report.get("status") != "passed":
        raise DenseRuntimeArtifactError(
            "Dense parity reference report chưa có status=passed."
        )
    qdrant = parity_report.get("qdrant")
    if not isinstance(qdrant, Mapping):
        raise DenseRuntimeArtifactError(
            "Dense parity report thiếu qdrant metadata."
        )
    if qdrant.get("collection_name") != contract.collection_name:
        raise DenseRuntimeArtifactError(
            "Dense parity report lệch deterministic collection."
        )


def to_ranked_hits(result: Any) -> tuple[RankedHit, ...]:
    """Chuyển domain RetrievedChunk sang metric input đã có sẵn."""
    return tuple(
        RankedHit(
            chunk_id=hit.chunk_id,
            score=hit.score,
            table_group_id=hit.table_group_id,
        )
        for hit in result.hits
    )


def evaluate_one_query(
    *,
    retriever: DenseRetriever,
    query: GoldQuery,
) -> tuple[QueryEvaluation, dict[str, Any]]:
    """Chạy runtime retriever và tái sử dụng parity metric evaluator."""

    started = perf_counter()
    result = retriever.retrieve(query.question)
    total_latency_ms = (perf_counter() - started) * 1000.0
    embedding_latency_ms = result.embedding_stats.elapsed_seconds * 1000.0
    retrieval_after_embedding_ms = max(0.0,total_latency_ms - embedding_latency_ms,)
    evaluation = evaluate_query(
        query=query,
        hits=to_ranked_hits(result),
        latency_ms=total_latency_ms,
    )
    trace = {
        "normalized_query": result.query,
        "raw_candidate_count": result.raw_candidate_count,
        "candidate_count": result.candidate_count,
        "duplicate_count": result.duplicate_count,
        "embedding_latency_ms": embedding_latency_ms,
        "retrieval_after_embedding_ms": retrieval_after_embedding_ms,
        "total_latency_ms": total_latency_ms,
        "maximum_input_tokens": result.embedding_stats.maximum_input_tokens,
        "truncated_text_count": result.embedding_stats.truncated_text_count,
    }
    return evaluation, trace


def latency_breakdown(traces: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Tổng hợp latency từng stage bằng percentile helper hiện hữu."""

    report: dict[str, Any] = {}
    for key in (
        "embedding_latency_ms",
        "retrieval_after_embedding_ms",
        "total_latency_ms",
    ):
        values = [float(trace[key]) for trace in traces]
        report[key] = {
            "count": len(values),
            "mean": sum(values) / len(values) if values else 0.0,
            "p50": percentile(values, 50),
            "p95": percentile(values, 95),
            "maximum": max(values) if values else None,
        }
    return report


def evaluate_runtime_gate(
    *,
    runtime_metrics: Mapping[str, Any],
    reference_report: Mapping[str, Any],
) -> dict[str, Any]:
    """So sánh A0 runtime với Qdrant dense parity baseline đã khóa."""

    reference_metrics = reference_report.get("qdrant_dense")
    if not isinstance(reference_metrics, Mapping):
        raise DenseRuntimeArtifactError(
            "Dense parity report thiếu qdrant_dense metrics."
        )
    runtime_overall = runtime_metrics.get("overall")
    reference_overall = reference_metrics.get("overall")
    if not isinstance(runtime_overall, Mapping) or not isinstance(reference_overall,Mapping,):
        raise DenseRuntimeArtifactError(
            "Runtime/reference report thiếu overall metrics."
        )

    checks = {
        "recall_at_5_not_below_reference": (
            float(runtime_overall["recall_at_5"])+ DEFAULT_METRIC_TOLERANCE>= float(reference_overall["recall_at_5"])
        ),
        "recall_at_10_not_below_reference": (
            float(runtime_overall["recall_at_10"])+ DEFAULT_METRIC_TOLERANCE>= float(reference_overall["recall_at_10"])
        ),
        "mrr_at_10_not_below_reference": (
            float(runtime_overall["mrr_at_10"])
            + DEFAULT_METRIC_TOLERANCE
            >= float(reference_overall["mrr_at_10"])
        ),
        "ndcg_at_10_not_below_reference": (
            float(runtime_overall["ndcg_at_10"])
            + DEFAULT_METRIC_TOLERANCE
            >= float(reference_overall["ndcg_at_10"])
        ),
        "table_group_hit_at_10_not_below_reference": (
            float(runtime_overall["table_group_hit_at_10"])
            + DEFAULT_METRIC_TOLERANCE
            >= float(reference_overall["table_group_hit_at_10"])
        ),
    }
    return {"passed": all(checks.values()), "checks": checks}


def failure_record(
    *,
    query: GoldQuery,
    evaluation: QueryEvaluation,
    trace: Mapping[str, Any],
) -> dict[str, Any]:
    """Tạo failure row đủ evidence để review retrieval miss."""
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
        "evaluation": query_evaluation_to_dict(evaluation),
        "trace": dict(trace),
    }


def run(args: argparse.Namespace) -> dict[str, Any] | None:
    """Validate artifacts, chạy 60 queries và ghi A0 report một cách nguyên tử."""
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
    positive_count, negative_count = validate_locked_dataset(dataset)

    spec = locked_embedding_spec()
    if args.local_files_only:
        spec = replace(spec, local_files_only=True)
    contract = CollectionContract.from_manifest_and_embedding(
        manifest=manifest,
        embedding_spec=spec,
    )
    build_report = load_json_object(
        args.build_report,
        label="vector index build report",
    )
    parity_report = load_json_object(
        args.parity_report,
        label="dense parity reference report",
    )
    validate_reference_artifacts(
        build_report=build_report,
        parity_report=parity_report,
        contract=contract,
        chunks_sha256=manifest.chunks_sha256,
    )

    alias = args.collection_alias.strip()
    print("Preflight PASS")
    print(f"Corpus       : {manifest.chunk_count} chunks")
    print(f"Gold queries : {len(dataset.queries)}")
    print(f"Alias        : {alias}")
    print(f"Physical     : {contract.collection_name}")
    print(f"Model        : {spec.model_name}@{spec.revision}")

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
    if alias_target is None:
        raise DenseRuntimeArtifactError(
            f"Qdrant alias không tồn tại: {alias!r}."
        )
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

    if not args.skip_warmup:
        print("Warm-up      : loading model và chạy query đầu tiên...")
        retriever.retrieve(dataset.queries[0].question)

    evaluations: list[QueryEvaluation] = []
    traces: list[dict[str, Any]] = []
    per_query: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for index, query in enumerate(dataset.queries, start=1):
        evaluation, trace = evaluate_one_query(
            retriever=retriever,
            query=query,
        )
        evaluations.append(evaluation)
        traces.append(trace)
        row = query_evaluation_to_dict(evaluation)
        row["trace"] = trace
        per_query.append(row)

        missed = query.is_answerable and (
            evaluation.primary_rank is None or evaluation.primary_rank > 10
        )
        if missed:
            failures.append(
                failure_record(
                    query=query,
                    evaluation=evaluation,
                    trace=trace,
                )
            )

        print(
            f"[{index:02d}/{len(dataset.queries)}] {query.query_id}: "
            f"rank={evaluation.primary_rank}, "
            f"candidates={trace['candidate_count']}, "
            f"latency={evaluation.latency_ms:.2f}ms"
        )

    metrics = grouped_metrics(evaluations)
    gate = evaluate_runtime_gate(
        runtime_metrics=metrics,
        reference_report=parity_report,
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
        "metrics": metrics,
        "latency_breakdown": latency_breakdown(traces),
        "gate": gate,
        "failures": {
            "count": len(failures),
            "path": str(args.failures_output.resolve()),
        },
        "per_query": per_query,
    }

    atomic_write_json(args.output, report)
    atomic_write_jsonl(args.failures_output, failures)

    overall = metrics["overall"]
    print()
    print("DenseRetriever A0 evaluation hoàn tất")
    print(f"Recall@5     : {overall['recall_at_5']:.4f}")
    print(f"Recall@10    : {overall['recall_at_10']:.4f}")
    print(f"MRR@10       : {overall['mrr_at_10']:.4f}")
    print(f"nDCG@10      : {overall['ndcg_at_10']:.4f}")
    print(f"Table hit@10 : {overall['table_group_hit_at_10']:.4f}")
    print(f"Runtime gate : {'PASS' if gate['passed'] else 'FAIL'}")
    print(f"Report       : {args.output.resolve()}")
    print(f"Failures     : {args.failures_output.resolve()}")

    if not gate["passed"] and not args.allow_gate_failure:
        failed_checks = [
            name for name, passed in gate["checks"].items() if not passed
        ]
        raise DenseRuntimeGateError(
            f"P4.1/A0 runtime gate không đạt: {failed_checks}."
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
    except DenseRuntimeGateError as exc:
        print(f"GATE FAILED: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
