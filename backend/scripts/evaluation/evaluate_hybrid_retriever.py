"""Đánh giá A2 hybrid retrieval (Qdrant native BM25 + RRF) trên approved retrieval gold set."""

from __future__ import annotations

import argparse
import math
import os
from collections import defaultdict
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

from dotenv import load_dotenv

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent
SCRIPTS_ROOT = Path(__file__).resolve().parent

for import_root in (BACKEND_ROOT, SCRIPTS_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

load_dotenv(BACKEND_ROOT / ".env", override=False)

from evaluate_dense_parity import (
    DEFAULT_BUILD_REPORT,
    DEFAULT_CHUNKS,
    DEFAULT_GOLD_METADATA,
    DEFAULT_GOLD_QUERIES,
    DEFAULT_K_VALUES,
    DEFAULT_MANIFEST,
    DEFAULT_SOURCE,
    DEFAULT_VALIDATION_REPORT,
    EXPECTED_CORPUS_COUNT,
    EXPECTED_QUERY_COUNT,
    QueryEvaluation,
    RankedHit,
    atomic_write_json,
    atomic_write_jsonl,
    evaluate_query,
    grouped_metrics,
    load_embedding_artifact,
    load_json_object,
    locked_embedding_spec,
    percentile,
    query_evaluation_to_dict,
    utc_now,
)
from evaluate_dense_retriever import (
    safe_url,
    validate_locked_dataset,
)
from src.retrieval.sparse.bm25 import Bm25Spec
from src.retrieval.config import (
    load_ingestion_manifest,
    sha256_file,
    validate_corpus_against_manifest,
)
from src.retrieval.evaluation_schema import (
    load_gold_dataset,
    validate_gold_dataset_against_corpus,
)
from src.database.qdrant.vector_store import (
    CollectionContract,
    QdrantConnectionConfig,
    QdrantVectorStore,
    SearchHit,
)

REPORT_SCHEMA_VERSION = "1.0.0"
REPORT_NAME = "hcmus-handbook-hybrid-retrieval-a2"
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"

DEFAULT_QUERY_VECTORS = EVALUATION_DIR / "query_embeddings.npz"
DEFAULT_QUERY_METADATA = EVALUATION_DIR / "query_embeddings.meta.json"
DEFAULT_OUTPUT = EVALUATION_DIR / "hybrid_retrieval_a2.json"
DEFAULT_FAILURES_OUTPUT = EVALUATION_DIR / "hybrid_retrieval_a2_failures.jsonl"
DEFAULT_A0_REPORT = EVALUATION_DIR / "dense_retrieval_a0.json"

DEFAULT_DENSE_PREFETCH = 30
DEFAULT_SPARSE_PREFETCH = 30
DEFAULT_CANDIDATE_K = 30
DEFAULT_RRF_K = 60
DEFAULT_METRIC_TOLERANCE = 1e-12

class HybridEvaluationError(RuntimeError):
    """Ngoại lệ cơ sở cho đánh giá hybrid."""

class HybridConfigurationError(HybridEvaluationError):
    """CLI config error."""

class HybridArtifactError(HybridEvaluationError):
    """Artifact validation error."""

class HybridGateError(HybridEvaluationError):
    """Gate failure error."""

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--validation-report", type=Path, default=DEFAULT_VALIDATION_REPORT)
    parser.add_argument("--build-report", type=Path, default=DEFAULT_BUILD_REPORT)
    parser.add_argument("--gold-metadata", type=Path, default=DEFAULT_GOLD_METADATA)
    parser.add_argument("--gold-queries", type=Path, default=DEFAULT_GOLD_QUERIES)
    parser.add_argument("--query-vectors", type=Path, default=DEFAULT_QUERY_VECTORS)
    parser.add_argument("--query-metadata", type=Path, default=DEFAULT_QUERY_METADATA)
    parser.add_argument("--a0-report", type=Path, default=DEFAULT_A0_REPORT)

    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL"))
    parser.add_argument("--qdrant-api-key", default=os.getenv("QDRANT_API_KEY") or None)
    parser.add_argument("--qdrant-timeout", type=float, default=float(os.getenv("QDRANT_TIMEOUT", "60.0")))
    parser.add_argument("--cloud-inference", action="store_true", help="Bắt buộc True khi dùng Qdrant Cloud")

    parser.add_argument("--dense-prefetch", type=int, default=DEFAULT_DENSE_PREFETCH)
    parser.add_argument("--sparse-prefetch", type=int, default=DEFAULT_SPARSE_PREFETCH)
    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K)
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    parser.add_argument("--dense-rrf-weight", type=float, default=1.0)
    parser.add_argument("--sparse-rrf-weight", type=float, default=1.0)
    parser.add_argument("--sparse-preprocessor", choices=["none", "vietnamese-segmented"], default="none")
    parser.add_argument(
        "--verify-local-rrf-parity",
        action="store_true",
        help=(
            "So local RRF oracle voi server RRF. Chi dung cho deterministic "
            "integration diagnostic; benchmark Cloud mac dinh dung server result."
        ),
    )

    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--failures-output", type=Path, default=DEFAULT_FAILURES_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-gate-failure", action="store_true")
    return parser.parse_args()

def validate_args(args: argparse.Namespace) -> None:
    if not args.dry_run and (not isinstance(args.qdrant_url, str) or not args.qdrant_url.strip()):
        raise HybridConfigurationError("Thiếu QDRANT_URL. Hãy định nghĩa trong .env hoặc --qdrant-url.")
    
    for k_val in ("dense_prefetch", "sparse_prefetch"):
        val = getattr(args, k_val)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise HybridConfigurationError(f"--{k_val.replace('_', '-')} phải là số nguyên không âm.")
            
    if args.dense_prefetch == 0 and args.sparse_prefetch == 0:
        raise HybridConfigurationError("dense_prefetch và sparse_prefetch không thể đồng thời bằng 0.")

    for k_val in ("candidate_k", "rrf_k"):
        val = getattr(args, k_val)
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise HybridConfigurationError(f"--{k_val.replace('_', '-')} phải là số nguyên dương.")

    for k_val in ("dense_rrf_weight", "sparse_rrf_weight"):
        val = getattr(args, k_val)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise HybridConfigurationError(f"--{k_val.replace('_', '-')} phải là số thực hữu hạn lớn hơn 0.")
        val_float = float(val)
        if not math.isfinite(val_float) or val_float <= 0.0:
            raise HybridConfigurationError(f"--{k_val.replace('_', '-')} phải là số thực hữu hạn lớn hơn 0.")

    if not math.isfinite(args.qdrant_timeout) or args.qdrant_timeout <= 0:
        raise HybridConfigurationError("--qdrant-timeout phải > 0.")
    if args.output.resolve() == args.failures_output.resolve():
        raise HybridConfigurationError("Output JSON và failures JSONL không được trùng.")
    if not args.dry_run and not args.overwrite:
        existing = [str(path.resolve()) for path in (args.output, args.failures_output) if path.exists()]
        if existing:
            raise HybridConfigurationError(f"Output đã tồn tại: {existing}. Dùng --overwrite.")

def local_rrf(
    dense_hits: Sequence[SearchHit], 
    sparse_hits: Sequence[SearchHit], 
    rrf_k: int,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
) -> list[SearchHit]:
    """Tính RRF score logic hệt như Qdrant."""
    scores: dict[str, float] = defaultdict(float)
    payloads: dict[str, Mapping[str, Any]] = {}
    
    for rank, hit in enumerate(dense_hits, start=1):
        scores[hit.point_id] += dense_weight / (rrf_k + rank)
        payloads[hit.point_id] = hit.payload
        
    for rank, hit in enumerate(sparse_hits, start=1):
        scores[hit.point_id] += sparse_weight / (rrf_k + rank)
        payloads.setdefault(hit.point_id, hit.payload)
            
    # Sắp xếp theo score (giảm dần). Nếu hòa score, sắp xếp theo point_id để deterministic
    sorted_points = sorted(scores.keys(), key=lambda k: (-scores[k], k))
    
    return [SearchHit(point_id=k, score=scores[k], payload=payloads[k]) for k in sorted_points]

def check_local_rrf_parity(
    local_hits: Sequence[SearchHit],
    server_hits: Sequence[SearchHit],
    limit: int,
) -> None:
    """Kiểm tra parity RRF, cho phép Qdrant tie-break khác ở cutoff tie."""
    local_top = list(local_hits[:limit])
    server_top = list(server_hits[:limit])

    if len(local_top) != len(server_top):
        raise HybridArtifactError(
            f"Local RRF count ({len(local_top)}) khác server RRF count ({len(server_top)})."
        )

    score_tolerance = 1e-6

    # Score tại từng rank phải tương đương; đây là kiểm tra fusion quan trọng nhất.
    for index, (local_hit, server_hit) in enumerate(
        zip(local_top, server_top, strict=True),
        start=1,
    ):
        if abs(local_hit.score - server_hit.score) > score_tolerance:
            raise HybridArtifactError(
                "RRF score mismatch "
                f"tại rank {index}: local={local_hit.score}, server={server_hit.score}"
            )

    local_ids = {hit.point_id for hit in local_top}
    server_ids = {hit.point_id for hit in server_top}

    if local_ids == server_ids:
        return

    # Chỉ cho phép khác biệt ở nhóm có score bằng score cutoff.
    local_cutoff = local_top[-1].score
    server_cutoff = server_top[-1].score

    if abs(local_cutoff - server_cutoff) > score_tolerance:
        raise HybridArtifactError(
            "RRF cutoff score mismatch: "
            f"local={local_cutoff}, server={server_cutoff}"
        )

    local_non_tie_ids = {
        hit.point_id
        for hit in local_top
        if abs(hit.score - local_cutoff) > score_tolerance
    }
    server_non_tie_ids = {
        hit.point_id
        for hit in server_top
        if abs(hit.score - server_cutoff) > score_tolerance
    }

    if local_non_tie_ids != server_non_tie_ids:
        raise HybridArtifactError(
            "RRF candidate mismatch ngoài cutoff tie: "
            f"local_only={sorted(local_non_tie_ids - server_non_tie_ids)}, "
            f"server_only={sorted(server_non_tie_ids - local_non_tie_ids)}"
        )


def hybrid_latency_breakdown(traces: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for key in ("dense_only_latency_ms", "sparse_only_latency_ms", "hybrid_latency_ms"):
        values = [float(trace[key]) for trace in traces if key in trace and trace[key] is not None]
        if values:
            report[key] = {
                "count": len(values),
                "mean": sum(values) / len(values),
                "p50": percentile(values, 50),
                "p95": percentile(values, 95),
                "maximum": max(values),
            }
        else:
            report[key] = {"count": 0}
    return report

def to_ranked_hits(hits: Sequence[SearchHit]) -> tuple[RankedHit, ...]:
    return tuple(
        RankedHit(
            chunk_id=hit.point_id,
            score=hit.score,
            table_group_id=hit.payload.get("table_group_id"),
        )
        for hit in hits
    )

def evaluate_runtime_gate(
    *,
    dense_prefetch: int,
    sparse_prefetch: int,
    dense_metrics: Mapping[str, Any] | None,
    sparse_metrics: Mapping[str, Any] | None,
    hybrid_metrics: Mapping[str, Any] | None,
    a0_metrics: Mapping[str, Any],
    query_count: int,
) -> dict[str, Any]:
    # Nếu D0 hoặc S0 (ablation study), bypass gate hybrid
    if dense_prefetch == 0 or sparse_prefetch == 0:
        return {"passed": True, "checks": {"is_ablation": True}}

    if not hybrid_metrics or not dense_metrics or not sparse_metrics:
        raise HybridArtifactError("Đánh giá hybrid yêu cầu tất cả các metrics phải khả dụng.")

    hybrid_overall = hybrid_metrics.get("overall")
    a0_overall = a0_metrics.get("overall")
    dense_overall = dense_metrics.get("overall")
    sparse_overall = sparse_metrics.get("overall")

    if not isinstance(hybrid_overall, Mapping) or not isinstance(a0_overall, Mapping) or not isinstance(dense_overall, Mapping):
        raise HybridArtifactError("Thiếu overall metrics trong report.")

    if dense_overall.get("query_count") != query_count or sparse_overall.get("query_count") != query_count:
        raise HybridGateError("Dense/Sparse branch không đo đủ số lượng query.")

    checks = {
        "hybrid_recall_at_10_not_below_a0": (
            float(hybrid_overall["recall_at_10"]) + DEFAULT_METRIC_TOLERANCE >= float(a0_overall["recall_at_10"])
        ),
        "hybrid_mrr_at_10_not_below_a0": (
            float(hybrid_overall["mrr_at_10"]) + DEFAULT_METRIC_TOLERANCE >= float(a0_overall["mrr_at_10"])
        ),
        "hybrid_ndcg_at_10_not_below_a0": (
            float(hybrid_overall["ndcg_at_10"]) + DEFAULT_METRIC_TOLERANCE >= float(a0_overall["ndcg_at_10"])
        ),
        "table_group_hit_at_10_not_below_a0": (
            float(hybrid_overall["table_group_hit_at_10"]) + DEFAULT_METRIC_TOLERANCE >= float(a0_overall["table_group_hit_at_10"])
        ),
        "dense_parity_with_a0": (
            abs(float(dense_overall["recall_at_10"]) - float(a0_overall["recall_at_10"])) <= DEFAULT_METRIC_TOLERANCE and
            abs(float(dense_overall["mrr_at_10"]) - float(a0_overall["mrr_at_10"])) <= DEFAULT_METRIC_TOLERANCE
        )
    }

    no_regression = True
    for category, a0_cat in a0_metrics.get("by_category", {}).items():
        hybrid_cat = hybrid_metrics.get("by_category", {}).get(category)
        if not hybrid_cat:
            raise HybridGateError(f"Category '{category}' có trong A0 nhưng thiếu trong hybrid_metrics.")
        if float(hybrid_cat["recall_at_10"]) + DEFAULT_METRIC_TOLERANCE < float(a0_cat["recall_at_10"]):
            no_regression = False
            break
    checks["no_category_regression_vs_a0"] = no_regression

    return {"passed": all(checks.values()), "checks": checks}

def run(args: argparse.Namespace) -> dict[str, Any] | None:
    # 1. Preflight
    manifest = load_ingestion_manifest(args.manifest)
    validate_corpus_against_manifest(
        manifest=manifest,
        source_path=args.source,
        chunks_path=args.chunks,
        validation_report_path=args.validation_report,
        dependency_lock_path=None,
    )
    if manifest.chunk_count != EXPECTED_CORPUS_COUNT:
        raise HybridArtifactError(f"Corpus phải có đúng {EXPECTED_CORPUS_COUNT} chunks.")

    build_report = load_json_object(args.build_report, label="vector index build report")
    if build_report.get("status") != "verified":
        raise HybridArtifactError("Vector index build report chưa có status=verified.")
    if build_report.get("mode") != "hybrid":
        raise HybridArtifactError("Vector index phải là hybrid.")
    if build_report.get("corpus_sha256") != manifest.chunks_sha256:
        raise HybridArtifactError("Build report lệch corpus SHA-256.")

    bm25_spec = None
    if getattr(args, "sparse_preprocessor", "none") == "vietnamese-segmented":
        from src.retrieval.sparse.vietnamese_preprocessor import VietnameseSegmentationSpec
        bm25_spec = Bm25Spec.vietnamese_segmented(VietnameseSegmentationSpec())
    else:
        bm25_spec = Bm25Spec()

    if build_report.get("bm25_config", {}).get("fingerprint") != bm25_spec.fingerprint:
        raise HybridArtifactError(f"Build report lệch BM25 fingerprint (có mismatch preprocessor?). Expected: {bm25_spec.fingerprint}")

    dataset = load_gold_dataset(metadata_path=args.gold_metadata, queries_path=args.gold_queries)
    validate_gold_dataset_against_corpus(dataset=dataset, manifest_path=args.manifest, chunks_path=args.chunks)
    positive_count, negative_count = validate_locked_dataset(dataset)

    spec = locked_embedding_spec()
    contract = CollectionContract.from_manifest_and_embedding(
        manifest=manifest,
        embedding_spec=spec,
        bm25_spec=bm25_spec,
    )
    if build_report.get("collection_name") != contract.collection_name:
        raise HybridArtifactError("Build report lệch deterministic collection contract.")

    query_artifact = load_embedding_artifact(
        vectors_path=args.query_vectors,
        metadata_path=args.query_metadata,
        id_field="query_ids",
        expected_rows=len(dataset.queries),
        corpus_sha256=manifest.chunks_sha256,
        source_sha256=manifest.source_sha256,
        label="query",
    )
    
    artifact_ids = set(query_artifact.ids)
    gold_ids = {q.query_id for q in dataset.queries}
    if artifact_ids != gold_ids:
        missing = gold_ids - artifact_ids
        extra = artifact_ids - gold_ids
        raise HybridArtifactError(f"Query IDs mismatch. Missing: {list(missing)[:5]}, Extra: {list(extra)[:5]}")
        
    query_id_to_vector = {
        qid: vector for qid, vector in zip(query_artifact.ids, query_artifact.vectors)
    }

    a0_report = load_json_object(args.a0_report, label="A0 dense report")
    a0_metrics = a0_report.get("metrics")
    if not isinstance(a0_metrics, Mapping):
        raise HybridArtifactError("A0 report thiếu metrics.")

    print("Preflight PASS")
    print(f"Corpus       : {manifest.chunk_count} chunks")
    print(f"Gold queries : {len(dataset.queries)}")
    print(f"Physical     : {contract.collection_name}")
    print(f"Model        : {spec.model_name}@{spec.revision}")
    print(f"BM25         : {bm25_spec.fingerprint}")

    if args.dry_run:
        print("Dry run PASS; chưa gọi Qdrant hoặc ghi report.")
        return None

    store = QdrantVectorStore(
        contract=contract,
        connection=QdrantConnectionConfig(
            url=args.qdrant_url,
            api_key=args.qdrant_api_key,
            timeout_seconds=args.qdrant_timeout,
            cloud_inference=args.cloud_inference,
        ),
    )
    
    actual_count = store.count(exact=True, collection_name=contract.collection_name)
    if actual_count != manifest.chunk_count:
        raise HybridArtifactError(
            f"Qdrant point count sai: expected={manifest.chunk_count}, actual={actual_count}."
        )

    # Preflight: Capability Check cho Weighted RRF
    is_hybrid_run = (args.dense_prefetch > 0 and args.sparse_prefetch > 0)
    if is_hybrid_run and (args.dense_rrf_weight != 1.0 or args.sparse_rrf_weight != 1.0):
        print("[Preflight] Kiểm tra Qdrant Server có hỗ trợ Weighted RRF không...")
        test_query = dataset.queries[0]
        test_dense_vector = query_id_to_vector[test_query.query_id]
        
        # Test 1: Equal weights
        hits_equal = store.search_hybrid(
            dense_query_vector=test_dense_vector,
            sparse_query_text=test_query.question,
            dense_limit=3,
            sparse_limit=3,
            limit=1,
            rrf_k=args.rrf_k,
            rrf_weights=(1.0, 1.0),
            collection_name=contract.collection_name
        )
        # Test 2: Target weights
        hits_weighted = store.search_hybrid(
            dense_query_vector=test_dense_vector,
            sparse_query_text=test_query.question,
            dense_limit=3,
            sparse_limit=3,
            limit=1,
            rrf_k=args.rrf_k,
            rrf_weights=(args.dense_rrf_weight, args.sparse_rrf_weight),
            collection_name=contract.collection_name
        )
        
        if hits_equal and hits_weighted:
            # Nếu điểm giống y hệt, Server đang bỏ qua weights
            if abs(hits_equal[0].score - hits_weighted[0].score) < 1e-6:
                raise HybridConfigurationError(
                    "Qdrant Server hiện tại không hỗ trợ hoặc bỏ qua tham số Weighted RRF. "
                    "Vui lòng set rrf-weight=1.0 cho cả Dense và Sparse, hoặc nâng cấp cluster."
                )
        print("[Preflight] Qdrant Server có hỗ trợ Weighted RRF (Passed).")

    # 2 & 3. Candidate & Trace Collection
    print(f"\n[Candidate] Đang chạy đánh giá (Dense={args.dense_prefetch}, Sparse={args.sparse_prefetch})...")
    evaluations_dense: list[QueryEvaluation] = []
    evaluations_sparse: list[QueryEvaluation] = []
    evaluations_hybrid: list[QueryEvaluation] = []
    traces: list[dict[str, Any]] = []
    per_query: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    a0_per_query = {row["query_id"]: row for row in a0_report.get("per_query", [])}

    for index, query in enumerate(dataset.queries, start=1):
        dense_vector = query_id_to_vector[query.query_id]
        
        dense_hits: tuple[SearchHit, ...] = ()
        dense_latency_ms: float | None = None
        if args.dense_prefetch > 0:
            started = perf_counter()
            dense_hits = store.search_dense(
                query_vector=dense_vector,
                limit=args.candidate_k,
                collection_name=contract.collection_name,
            )
            dense_latency_ms = (perf_counter() - started) * 1000.0
            if dense_latency_ms < 0:
                raise HybridArtifactError("Dense latency bị âm.")
            dense_ranked = to_ranked_hits(dense_hits)
            evaluations_dense.append(evaluate_query(query=query, hits=dense_ranked, latency_ms=dense_latency_ms))

        sparse_hits: tuple[SearchHit, ...] = ()
        sparse_latency_ms: float | None = None
        if args.sparse_prefetch > 0:
            started = perf_counter()
            sparse_hits = store.search_sparse(
                query_text=query.question,
                limit=args.candidate_k,
                collection_name=contract.collection_name,
            )
            sparse_latency_ms = (perf_counter() - started) * 1000.0
            if sparse_latency_ms < 0:
                raise HybridArtifactError("Sparse latency bị âm.")
            sparse_ranked = to_ranked_hits(sparse_hits)
            evaluations_sparse.append(evaluate_query(query=query, hits=sparse_ranked, latency_ms=sparse_latency_ms))

        hybrid_hits: tuple[SearchHit, ...] = ()
        hybrid_latency_ms: float | None = None
        hybrid_evaluation: QueryEvaluation | None = None
        
        is_hybrid_run = args.dense_prefetch > 0 and args.sparse_prefetch > 0
        if is_hybrid_run:
            started = perf_counter()
            hybrid_hits = store.search_hybrid(
                dense_query_vector=dense_vector,
                sparse_query_text=query.question,
                dense_limit=args.dense_prefetch,
                sparse_limit=args.sparse_prefetch,
                limit=args.candidate_k,
                rrf_k=args.rrf_k,
                rrf_weights=(args.dense_rrf_weight, args.sparse_rrf_weight),
                collection_name=contract.collection_name,
            )
            hybrid_latency_ms = (perf_counter() - started) * 1000.0
            if hybrid_latency_ms < 0:
                raise HybridArtifactError("Hybrid latency bị âm.")
            hybrid_ranked = to_ranked_hits(hybrid_hits)
            hybrid_evaluation = evaluate_query(query=query, hits=hybrid_ranked, latency_ms=hybrid_latency_ms)
            evaluations_hybrid.append(hybrid_evaluation)
            
            if args.verify_local_rrf_parity:
                # Hai query standalone co the khong co candidate/rank trung khop voi
                # prefetch noi bo cua Qdrant Cloud. Vi vay parity nay chi la
                # deterministic integration diagnostic, khong phai quality gate A2.
                local_rrf_hits = local_rrf(
                    dense_hits=dense_hits[:args.dense_prefetch],
                    sparse_hits=sparse_hits[:args.sparse_prefetch],
                    rrf_k=args.rrf_k,
                    dense_weight=args.dense_rrf_weight,
                    sparse_weight=args.sparse_rrf_weight,
                )
                check_local_rrf_parity(
                    local_rrf_hits,
                    hybrid_hits,
                    limit=args.candidate_k,
                )

        # Traces construction
        dense_trace = [{"chunk_id": hit.point_id, "rank": r, "raw_cosine_score": hit.score} for r, hit in enumerate(dense_hits, 1)]
        sparse_trace = [{"chunk_id": hit.point_id, "rank": r, "raw_bm25_score": hit.score} for r, hit in enumerate(sparse_hits, 1)]
        
        # fusion_input uses exact prefetch
        fusion_dense_ids = {hit.point_id for hit in dense_hits[:args.dense_prefetch]}
        fusion_sparse_ids = {hit.point_id for hit in sparse_hits[:args.sparse_prefetch]}
        
        server_rrf_final = []
        for r, hit in enumerate(hybrid_hits, 1):
            matched = []
            if hit.point_id in fusion_dense_ids:
                matched.append("dense")
            if hit.point_id in fusion_sparse_ids:
                matched.append("sparse")
            if not matched:
                matched.append("unknown")
            
            server_rrf_final.append({
                "chunk_id": hit.point_id,
                "final_rank": r,
                "rrf_score": hit.score,
                "matched_branches": matched
            })

        a0_acc_rank = a0_per_query.get(query.query_id, {}).get("acceptable_rank")
        hybrid_acc_rank = hybrid_evaluation.acceptable_rank if hybrid_evaluation else None

        status = "unchanged"
        if query.is_answerable and is_hybrid_run:
            dense_miss = a0_acc_rank is None or a0_acc_rank > 10
            hybrid_hit = hybrid_acc_rank is not None and hybrid_acc_rank <= 10
            hybrid_miss = hybrid_acc_rank is None or hybrid_acc_rank > 10
            
            if dense_miss and hybrid_hit:
                status = "rescued"
            elif (a0_acc_rank is not None and a0_acc_rank <= 10) and hybrid_miss:
                status = "regressed"
            elif a0_acc_rank is not None and hybrid_acc_rank is not None:
                 if hybrid_acc_rank > a0_acc_rank:
                     status = "regressed"
                 elif hybrid_acc_rank < a0_acc_rank:
                     status = "improved"
                
        trace = {
            "dense_only_latency_ms": dense_latency_ms,
            "sparse_only_latency_ms": sparse_latency_ms,
            "hybrid_latency_ms": hybrid_latency_ms,
            "branches": {
                "dense": dense_trace,
                "sparse": sparse_trace,
                "server_rrf_final": server_rrf_final,
            },
            "ranks": {
                "a0_primary_rank": a0_per_query.get(query.query_id, {}).get("primary_rank"),
                "a0_acceptable_rank": a0_acc_rank,
                "a0_table_group_rank": a0_per_query.get(query.query_id, {}).get("table_group_rank"),
                "sparse_primary_rank": evaluations_sparse[-1].primary_rank if evaluations_sparse else None,
                "sparse_acceptable_rank": evaluations_sparse[-1].acceptable_rank if evaluations_sparse else None,
                "sparse_table_group_rank": evaluations_sparse[-1].table_group_rank if evaluations_sparse else None,
                "hybrid_primary_rank": hybrid_evaluation.primary_rank if hybrid_evaluation else None,
                "hybrid_acceptable_rank": hybrid_acc_rank,
                "hybrid_table_group_rank": hybrid_evaluation.table_group_rank if hybrid_evaluation else None,
            },
            "status": status
        }
        traces.append(trace)

        if hybrid_evaluation:
            row = query_evaluation_to_dict(hybrid_evaluation)
            row["trace"] = trace
            per_query.append(row)

        missed = query.is_answerable and is_hybrid_run and (hybrid_acc_rank is None or hybrid_acc_rank > 10)
        regressed = query.is_answerable and is_hybrid_run and status == "regressed"

        if missed or regressed:
            # RRF Score of the accepted hit (hybrid_hits[hybrid_acc_rank - 1])
            actual_rrf_score = hybrid_hits[hybrid_acc_rank - 1].score if hybrid_acc_rank else None
            
            failure = {
                "query_id": query.query_id,
                "question": query.question,
                "category": query.category,
                "difficulty": query.difficulty,
                "intent": query.intent,
                "is_answerable": query.is_answerable,
                "expected_primary_ids": [str(v) for v in query.relevant_chunk_ids],
                "expected_alternative_ids": [str(v) for v in query.acceptable_alternative_chunk_ids],
                "expected_table_group_ids": [str(v) for v in query.relevant_table_group_ids],
                "hybrid_evaluation": {
                    "rank": hybrid_evaluation.primary_rank,
                    "acceptable_rank": hybrid_acc_rank,
                    "rrf_score": actual_rrf_score,
                    "reciprocal_rank": row.get("reciprocal_rank"),
                    "retrieved_ids": [hit.point_id for hit in hybrid_hits],
                },
                "a0_acceptable_rank": a0_acc_rank,
                "sparse_acceptable_rank": evaluations_sparse[-1].acceptable_rank if evaluations_sparse else None,
                "status": status,
            }
            if a0_acc_rank is not None and a0_acc_rank <= 10:
                failure["rescued_by"] = "dense"
            elif evaluations_sparse and evaluations_sparse[-1].acceptable_rank is not None and evaluations_sparse[-1].acceptable_rank <= 10:
                failure["rescued_by"] = "sparse"
            else:
                failure["rescued_by"] = "neither"
                
            failures.append(failure)

        # Diagnostic log
        log_parts = [f"[{index:02d}/{len(dataset.queries)}] {query.query_id}:"]
        if is_hybrid_run:
            log_parts.append(f"hybrid_rank={hybrid_acc_rank}")
            log_parts.append(f"dense_rank={a0_acc_rank}")
            log_parts.append(f"status={status}")
        else:
            if args.dense_prefetch > 0:
                log_parts.append(f"dense_rank={evaluations_dense[-1].acceptable_rank}")
            if args.sparse_prefetch > 0:
                log_parts.append(f"sparse_rank={evaluations_sparse[-1].acceptable_rank}")
                
        latencies = []
        if dense_latency_ms is not None: latencies.append(f"D:{dense_latency_ms:.0f}ms")
        if sparse_latency_ms is not None: latencies.append(f"S:{sparse_latency_ms:.0f}ms")
        if hybrid_latency_ms is not None: latencies.append(f"H:{hybrid_latency_ms:.0f}ms")
        log_parts.append(" | ".join(latencies))
        
        print(" ".join(log_parts))

    dense_metrics = grouped_metrics(evaluations_dense) if evaluations_dense else None
    sparse_metrics = grouped_metrics(evaluations_sparse) if evaluations_sparse else None
    hybrid_metrics = grouped_metrics(evaluations_hybrid) if evaluations_hybrid else None

    # 4. Gate evaluation và report
    gate = evaluate_runtime_gate(
        dense_prefetch=args.dense_prefetch,
        sparse_prefetch=args.sparse_prefetch,
        dense_metrics=dense_metrics,
        sparse_metrics=sparse_metrics,
        hybrid_metrics=hybrid_metrics,
        a0_metrics=a0_metrics,
        query_count=len(dataset.queries)
    )
    
    report = {
        "report_name": REPORT_NAME,
        "schema_version": REPORT_SCHEMA_VERSION,
        "status": "passed" if gate["passed"] else "failed",
        "created_at": utc_now(),
        "configuration": {
            "dense_prefetch": args.dense_prefetch,
            "sparse_prefetch": args.sparse_prefetch,
            "candidate_k": args.candidate_k,
            "rrf_k": args.rrf_k,
            "dense_rrf_weight": args.dense_rrf_weight,
            "sparse_rrf_weight": args.sparse_rrf_weight,
            "verify_local_rrf_parity": args.verify_local_rrf_parity,
            "collection_name": contract.collection_name,
            "cloud_inference": args.cloud_inference,
            "qdrant_url": safe_url(args.qdrant_url),
        },
        "corpus": {
            "chunk_count": manifest.chunk_count,
            "corpus_sha256": manifest.chunks_sha256,
        },
        "gold_set": {
            "gold_set_id": dataset.provenance.gold_set_id,
            "query_count": len(dataset.queries),
            "positive_count": positive_count,
            "negative_count": negative_count,
            "metadata_sha256": sha256_file(args.gold_metadata),
            "queries_sha256": sha256_file(args.gold_queries),
        },
        "embedding": {
            "model_name": spec.model_name,
            "revision": spec.revision,
            "fingerprint": spec.fingerprint,
            "dimension": spec.expected_dimension,
            "query_vectors_sha256": sha256_file(args.query_vectors),
        },
        "bm25": {
            "vector_name": bm25_spec.vector_name,
            "model_name": bm25_spec.model_name,
            "fingerprint": bm25_spec.fingerprint,
        },
        "qdrant": {
            "physical_collection": contract.collection_name,
            "point_count": actual_count,
            "build_report_sha256": sha256_file(args.build_report),
        },
        "dense_only": dense_metrics["overall"] if dense_metrics else None,
        "sparse_only": sparse_metrics["overall"] if sparse_metrics else None,
        "metrics": hybrid_metrics,
        "latency_breakdown": hybrid_latency_breakdown(traces),
        "gate": gate,
        "failures": {
            "count": len(failures),
            "path": str(args.failures_output.resolve()),
        },
        "per_query": per_query,
    }

    atomic_write_json(args.output, report)
    atomic_write_jsonl(args.failures_output, failures)

    print("\nHybrid Retriever A2 evaluation hoàn tất")
    if hybrid_metrics:
        overall = hybrid_metrics["overall"]
        print(f"Recall@5     : {overall['recall_at_5']:.4f}")
        print(f"Recall@10    : {overall['recall_at_10']:.4f}")
        print(f"MRR@10       : {overall['mrr_at_10']:.4f}")
        print(f"nDCG@10      : {overall['ndcg_at_10']:.4f}")
        print(f"Table hit@10 : {overall['table_group_hit_at_10']:.4f}")
    print(f"Runtime gate : {'PASS' if gate['passed'] else 'FAIL'}")
    print(f"Report       : {args.output.resolve()}")
    print(f"Failures     : {args.failures_output.resolve()}")

    if not gate["passed"] and not args.allow_gate_failure:
        failed_checks = [name for name, passed in gate["checks"].items() if not passed]
        raise HybridGateError(f"P4.1/A2 runtime gate không đạt: {failed_checks}.")
    return report

def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
        run(args)
    except KeyboardInterrupt:
        print("ERROR: Đã hủy bởi người dùng.", file=sys.stderr)
        return 130
    except HybridGateError as exc:
        print(f"GATE FAILED: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
