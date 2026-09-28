"""Đánh giá A3 integrated (Hybrid + Table Expansion) trên approved retrieval gold set."""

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

BACKEND_ROOT = Path(__file__).resolve().parents[1]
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
from src.retrieval.bm25 import Bm25Spec
from src.retrieval.evaluation_schema import (
    load_gold_dataset,
    validate_gold_dataset_against_corpus,
)
from src.retrieval.config import (
    load_ingestion_manifest,
    sha256_file,
    validate_corpus_against_manifest,
)
from src.retrieval.hybrid_retriever import HybridRetrievalResult, HybridRetrievalConfig
from src.retrieval.dense_retriever import map_search_hit
from src.retrieval.embeddings import EmbeddingBatchStats
from src.retrieval.table_expander import (
    TableSiblingExpander,
    TableExpansionConfig,
    TableExpansionResult,
)
from src.retrieval.vector_store import (
    CollectionContract,
    QdrantConnectionConfig,
    QdrantVectorStore,
    SearchHit,
)

REPORT_SCHEMA_VERSION = "1.0.0"
REPORT_NAME = "hcmus-handbook-integrated-a3"
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"

DEFAULT_QUERY_VECTORS = EVALUATION_DIR / "query_embeddings.npz"
DEFAULT_QUERY_METADATA = EVALUATION_DIR / "query_embeddings.meta.json"
DEFAULT_OUTPUT = EVALUATION_DIR / "integrated_a3.json"
DEFAULT_FAILURES_OUTPUT = EVALUATION_DIR / "integrated_a3_failures.jsonl"
DEFAULT_A0_REPORT = EVALUATION_DIR / "dense_retrieval_a0.json"

DEFAULT_METRIC_TOLERANCE = 1e-12

class IntegratedA3EvaluationError(RuntimeError):
    """Base exception cho A3 evaluation."""

class IntegratedA3ConfigurationError(IntegratedA3EvaluationError):
    """CLI config error."""

class IntegratedA3ArtifactError(IntegratedA3EvaluationError):
    """Artifact validation error."""

class IntegratedA3GateError(IntegratedA3EvaluationError):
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

    hybrid_cfg = HybridRetrievalConfig()
    exp_cfg = TableExpansionConfig()
    
    parser.add_argument("--dense-prefetch", type=int, default=hybrid_cfg.dense_prefetch)
    parser.add_argument("--sparse-prefetch", type=int, default=hybrid_cfg.sparse_prefetch)
    parser.add_argument("--candidate-k", type=int, default=hybrid_cfg.candidate_k)
    parser.add_argument("--rrf-k", type=int, default=hybrid_cfg.rrf_k)
    parser.add_argument("--dense-rrf-weight", type=float, default=hybrid_cfg.dense_rrf_weight)
    parser.add_argument("--sparse-rrf-weight", type=float, default=hybrid_cfg.sparse_rrf_weight)
    parser.add_argument("--sparse-preprocessor", choices=["none", "vietnamese-segmented"], default="vietnamese-segmented")
    parser.add_argument("--max-seed-groups", type=int, default=exp_cfg.max_seed_groups)
    parser.add_argument("--max-siblings-per-group", type=int, default=exp_cfg.max_siblings_per_group)
    parser.add_argument("--max-total-candidates", type=int, default=exp_cfg.max_total_candidates)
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
        raise IntegratedA3ConfigurationError("Thiếu QDRANT_URL. Hãy định nghĩa trong .env hoặc --qdrant-url.")
    
    for k_val in ("dense_prefetch", "sparse_prefetch"):
        val = getattr(args, k_val)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise IntegratedA3ConfigurationError(f"--{k_val.replace('_', '-')} phải là số nguyên không âm.")
            
    if args.dense_prefetch == 0 and args.sparse_prefetch == 0:
        raise IntegratedA3ConfigurationError("dense_prefetch và sparse_prefetch không thể đồng thời bằng 0.")

    for k_val in ("candidate_k", "rrf_k"):
        val = getattr(args, k_val)
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise IntegratedA3ConfigurationError(f"--{k_val.replace('_', '-')} phải là số nguyên dương.")

    for k_val in ("dense_rrf_weight", "sparse_rrf_weight"):
        val = getattr(args, k_val)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise IntegratedA3ConfigurationError(f"--{k_val.replace('_', '-')} phải là số thực hữu hạn lớn hơn 0.")
        val_float = float(val)
        if not math.isfinite(val_float) or val_float <= 0.0:
            raise IntegratedA3ConfigurationError(f"--{k_val.replace('_', '-')} phải là số thực hữu hạn lớn hơn 0.")

    if not math.isfinite(args.qdrant_timeout) or args.qdrant_timeout <= 0:
        raise IntegratedA3ConfigurationError("--qdrant-timeout phải > 0.")
    if args.output.resolve() == args.failures_output.resolve():
        raise IntegratedA3ConfigurationError("Output JSON và failures JSONL không được trùng.")
    if not args.dry_run and not args.overwrite:
        existing = [str(path.resolve()) for path in (args.output, args.failures_output) if path.exists()]
        if existing:
            raise IntegratedA3ConfigurationError(f"Output đã tồn tại: {existing}. Dùng --overwrite.")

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
        raise IntegratedA3ArtifactError(
            f"Local RRF count ({len(local_top)}) khác server RRF count ({len(server_top)})."
        )

    score_tolerance = 1e-6

    # Score tại từng rank phải tương đương; đây là kiểm tra fusion quan trọng nhất.
    for index, (local_hit, server_hit) in enumerate(
        zip(local_top, server_top, strict=True),
        start=1,
    ):
        if abs(local_hit.score - server_hit.score) > score_tolerance:
            raise IntegratedA3ArtifactError(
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
        raise IntegratedA3ArtifactError(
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
        raise IntegratedA3ArtifactError(
            "RRF candidate mismatch ngoài cutoff tie: "
            f"local_only={sorted(local_non_tie_ids - server_non_tie_ids)}, "
            f"server_only={sorted(server_non_tie_ids - local_non_tie_ids)}"
        )


def hybrid_latency_breakdown(traces: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for key in (
        "dense_only_latency_ms", 
        "sparse_only_latency_ms", 
        "hybrid_retrieval_latency_ms", 
        "expansion_latency_ms", 
        "a3_total_latency_ms"
    ):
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
    s2_metrics: Mapping[str, Any] | None,
    a3_metrics: Mapping[str, Any] | None,
    a0_metrics: Mapping[str, Any],
    query_count: int,
) -> dict[str, Any]:
    # Nếu D0 hoặc S0 (ablation study), bypass gate hybrid
    if dense_prefetch == 0 or sparse_prefetch == 0:
        return {"passed": True, "checks": {"is_ablation": True}}

    if not s2_metrics or not a3_metrics or not dense_metrics or not sparse_metrics:
        raise IntegratedA3ArtifactError("Đánh giá A3 yêu cầu tất cả các metrics phải khả dụng.")

    s2_overall = s2_metrics.get("overall")
    a3_overall = a3_metrics.get("overall")
    a0_overall = a0_metrics.get("overall")
    dense_overall = dense_metrics.get("overall")
    sparse_overall = sparse_metrics.get("overall")

    if not isinstance(s2_overall, Mapping) or not isinstance(a3_overall, Mapping) or not isinstance(a0_overall, Mapping) or not isinstance(dense_overall, Mapping):
        raise IntegratedA3ArtifactError("Thiếu overall metrics trong report.")

    if dense_overall.get("query_count") != query_count or sparse_overall.get("query_count") != query_count:
        raise IntegratedA3GateError("Dense/Sparse branch không đo đủ số lượng query.")

    checks = {
        "a3_recall_at_10_not_below_s2": (
            float(a3_overall["recall_at_10"]) + DEFAULT_METRIC_TOLERANCE >= float(s2_overall["recall_at_10"])
        ),
        "a3_mrr_at_10_not_below_s2": (
            float(a3_overall["mrr_at_10"]) + DEFAULT_METRIC_TOLERANCE >= float(s2_overall["mrr_at_10"])
        ),
        "a3_ndcg_at_10_not_below_s2": (
            float(a3_overall["ndcg_at_10"]) + DEFAULT_METRIC_TOLERANCE >= float(s2_overall["ndcg_at_10"])
        ),
        "table_group_hit_at_10_not_below_s2": (
            float(a3_overall["table_group_hit_at_10"]) + DEFAULT_METRIC_TOLERANCE >= float(s2_overall["table_group_hit_at_10"])
        ),
        "dense_parity_with_a0": (
            abs(float(dense_overall["recall_at_10"]) - float(a0_overall["recall_at_10"])) <= DEFAULT_METRIC_TOLERANCE and
            abs(float(dense_overall["mrr_at_10"]) - float(a0_overall["mrr_at_10"])) <= DEFAULT_METRIC_TOLERANCE
        )
    }

    no_regression = True
    for category, s2_cat in s2_metrics.get("by_category", {}).items():
        a3_cat = a3_metrics.get("by_category", {}).get(category)
        if not a3_cat:
            raise IntegratedA3GateError(f"Category '{category}' có trong S2 nhưng thiếu trong a3_metrics.")
        if float(a3_cat["recall_at_10"]) + DEFAULT_METRIC_TOLERANCE < float(s2_cat["recall_at_10"]):
            no_regression = False
            break
    checks["no_category_regression_vs_s2"] = no_regression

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
        raise IntegratedA3ArtifactError(f"Corpus phải có đúng {EXPECTED_CORPUS_COUNT} chunks.")

    build_report = load_json_object(args.build_report, label="vector index build report")
    if build_report.get("status") != "verified":
        raise IntegratedA3ArtifactError("Vector index build report chưa có status=verified.")
    if build_report.get("mode") != "hybrid":
        raise IntegratedA3ArtifactError("Vector index phải là hybrid.")
    if build_report.get("corpus_sha256") != manifest.chunks_sha256:
        raise IntegratedA3ArtifactError("Build report lệch corpus SHA-256.")

    bm25_spec = None
    if getattr(args, "sparse_preprocessor", "none") == "vietnamese-segmented":
        from src.retrieval.vietnamese_sparse_preprocessor import VietnameseSegmentationSpec
        bm25_spec = Bm25Spec.vietnamese_segmented(VietnameseSegmentationSpec())
    else:
        bm25_spec = Bm25Spec()

    if build_report.get("bm25_config", {}).get("fingerprint") != bm25_spec.fingerprint:
        raise IntegratedA3ArtifactError(f"Build report lệch BM25 fingerprint (có mismatch preprocessor?). Expected: {bm25_spec.fingerprint}")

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
        raise IntegratedA3ArtifactError("Build report lệch deterministic collection contract.")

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
        raise IntegratedA3ArtifactError(f"Query IDs mismatch. Missing: {list(missing)[:5]}, Extra: {list(extra)[:5]}")
        
    query_id_to_vector = {
        qid: vector for qid, vector in zip(query_artifact.ids, query_artifact.vectors)
    }

    a0_report = load_json_object(args.a0_report, label="A0 dense report")
    a0_metrics = a0_report.get("metrics")
    if not isinstance(a0_metrics, Mapping):
        raise IntegratedA3ArtifactError("A0 report thiếu metrics.")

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
        raise IntegratedA3ArtifactError(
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
                raise IntegratedA3ConfigurationError(
                    "Qdrant Server hiện tại không hỗ trợ hoặc bỏ qua tham số Weighted RRF. "
                    "Vui lòng set rrf-weight=1.0 cho cả Dense và Sparse, hoặc nâng cấp cluster."
                )
        print("[Preflight] Qdrant Server có hỗ trợ Weighted RRF (Passed).")

    expander = TableSiblingExpander(
        vector_store=store,
        config=TableExpansionConfig(
            max_seed_groups=args.max_seed_groups,
            max_siblings_per_group=args.max_siblings_per_group,
            max_total_candidates=args.max_total_candidates,
            collection_name=contract.collection_name,
            fail_open=True,
        ),
    )

    # 2 & 3. Candidate & Trace Collection
    print(f"\n[Candidate] Đang chạy đánh giá (Dense={args.dense_prefetch}, Sparse={args.sparse_prefetch})...")
    evaluations_dense: list[QueryEvaluation] = []
    evaluations_sparse: list[QueryEvaluation] = []
    evaluations_hybrid: list[QueryEvaluation] = []
    evaluations_expanded: list[QueryEvaluation] = []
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
                raise IntegratedA3ArtifactError("Dense latency bị âm.")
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
                raise IntegratedA3ArtifactError("Sparse latency bị âm.")
            sparse_ranked = to_ranked_hits(sparse_hits)
            evaluations_sparse.append(evaluate_query(query=query, hits=sparse_ranked, latency_ms=sparse_latency_ms))

        hybrid_hits: tuple[SearchHit, ...] = ()
        hybrid_latency_ms: float | None = None
        hybrid_evaluation: QueryEvaluation | None = None
        
        expanded_result: TableExpansionResult | None = None
        expanded_latency_ms: float | None = None
        expanded_evaluation: QueryEvaluation | None = None
        expanded_ranked: tuple[RankedHit, ...] = ()
        expanded_trace: dict[str, Any] = {}
        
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
                raise IntegratedA3ArtifactError("Hybrid latency bị âm.")
            hybrid_ranked = to_ranked_hits(hybrid_hits)
            hybrid_evaluation = evaluate_query(query=query, hits=hybrid_ranked, latency_ms=hybrid_latency_ms)
            evaluations_hybrid.append(hybrid_evaluation)
            
            # --- A3 Expansion ---
            exp_started = perf_counter()
            hybrid_chunks = tuple(map_search_hit(hit, rank=r) for r, hit in enumerate(hybrid_hits, 1))
            hybrid_result = HybridRetrievalResult(
                query=query.question,
                hits=hybrid_chunks,
                # Query embedding đã được precompute trong artifact, nên evaluator
                # không có runtime encode stats thực tế. Tạo stats tối thiểu hợp lệ
                # để thỏa result contract; các field timing/throughput được đánh dấu 0.
                embedding_stats=EmbeddingBatchStats(
                    kind="query",
                    text_count=1,
                    dimension=len(dense_vector),
                    elapsed_seconds=0.0,
                    texts_per_second=0.0,
                    max_sequence_length=None,
                    maximum_input_tokens=None,
                    truncated_text_count=0,
                    normalized=True,
                ),
                raw_candidate_count=len(hybrid_hits),
                duplicate_count=0
            )
            expanded_result = expander.expand(hybrid_result)
            expanded_latency_ms = (perf_counter() - exp_started) * 1000.0
            
            expanded_ranked = to_ranked_hits([
                SearchHit(
                    point_id=c.chunk.chunk_id,
                    score=c.chunk.score,
                    payload=c.chunk.payload,
                )
                for c in expanded_result.candidates
            ])
            expanded_evaluation = evaluate_query(
                query=query,
                hits=expanded_ranked,
                latency_ms=hybrid_latency_ms + expanded_latency_ms
            )
            evaluations_expanded.append(expanded_evaluation)
            expanded_trace = {
                "base_candidate_count": expanded_result.base_candidate_count,
                "expanded_candidate_count": expanded_result.expanded_candidate_count,
                "inflation": expanded_result.expanded_candidate_count - expanded_result.base_candidate_count,
                "seed_groups": expanded_result.stats.seed_group_count,
                "seed_chunk_ids": expanded_result.stats.seed_chunk_ids,
                "seed_group_ids": expanded_result.stats.seed_group_ids,
                "queried_group_count": expanded_result.stats.queried_group_count,
                "added_siblings": expanded_result.stats.added_sibling_count,
                "promoted_base_sibling_count": expanded_result.stats.promoted_base_sibling_count,
                "duplicate_count": expanded_result.stats.duplicate_count,
                "skipped_by_sibling_budget": expanded_result.stats.skipped_by_sibling_budget,
                "skipped_by_total_budget": expanded_result.stats.skipped_by_total_budget,
                "failed_group_count": expanded_result.stats.failed_group_count,
                "failed_group_ids": expanded_result.stats.failed_group_ids,
                "expansion_latency_ms": expanded_latency_ms
            }

        # Traces construction
        dense_trace = [{"chunk_id": hit.point_id, "rank": r, "raw_cosine_score": hit.score} for r, hit in enumerate(dense_hits, 1)]
        sparse_trace = [{"chunk_id": hit.point_id, "rank": r, "raw_bm25_score": hit.score} for r, hit in enumerate(sparse_hits, 1)]
        
        server_rrf_final = []
        for r, hit in enumerate(hybrid_hits, 1):
            server_rrf_final.append({
                "chunk_id": hit.point_id,
                "final_rank": r,
                "rrf_score": hit.score
            })

        a0_acc_rank = a0_per_query.get(query.query_id, {}).get("acceptable_rank")
        s2_acc_rank = hybrid_evaluation.acceptable_rank if hybrid_evaluation else None
        a3_acc_rank = expanded_evaluation.acceptable_rank if expanded_evaluation else None

        status = "A3 unchanged"
        if query.is_answerable and is_hybrid_run:
            s2_miss = s2_acc_rank is None or s2_acc_rank > 10
            a3_miss = a3_acc_rank is None or a3_acc_rank > 10
            
            if s2_miss and not a3_miss:
                status = "A3 rescued from S2"
            elif (not s2_miss) and a3_miss:
                status = "A3 regressed from S2"
            elif not s2_miss and not a3_miss:
                 if a3_acc_rank > s2_acc_rank:
                     status = "A3 regressed from S2"
                 elif a3_acc_rank < s2_acc_rank:
                     status = "A3 improved over S2"
                 else:
                     status = "S2 already hit"
                
        trace = {
            "dense_only_latency_ms": dense_latency_ms,
            "sparse_only_latency_ms": sparse_latency_ms,
            "hybrid_retrieval_latency_ms": hybrid_latency_ms,
            "expansion_latency_ms": expanded_latency_ms,
            "a3_total_latency_ms": (hybrid_latency_ms + expanded_latency_ms) if hybrid_latency_ms is not None and expanded_latency_ms is not None else None,
            "branches": {
                "dense": dense_trace,
                "sparse": sparse_trace,
                "server_rrf_final": server_rrf_final,
                "expansion": expanded_trace,
            },
            "ranks": {
                "a0_primary_rank": a0_per_query.get(query.query_id, {}).get("primary_rank"),
                "a0_acceptable_rank": a0_acc_rank,
                "a0_table_group_rank": a0_per_query.get(query.query_id, {}).get("table_group_rank"),
                "s2_primary_rank": hybrid_evaluation.primary_rank if hybrid_evaluation else None,
                "s2_acceptable_rank": s2_acc_rank,
                "s2_table_group_rank": hybrid_evaluation.table_group_rank if hybrid_evaluation else None,
                "a3_primary_rank": expanded_evaluation.primary_rank if expanded_evaluation else None,
                "a3_acceptable_rank": a3_acc_rank,
                "a3_table_group_rank": expanded_evaluation.table_group_rank if expanded_evaluation else None,
            },
            "status": status
        }
        traces.append(trace)

        if expanded_evaluation:
            row = query_evaluation_to_dict(expanded_evaluation)
            row["s2"] = query_evaluation_to_dict(hybrid_evaluation) if hybrid_evaluation else None
            row["trace"] = trace
            per_query.append(row)
        elif hybrid_evaluation:
            row = query_evaluation_to_dict(hybrid_evaluation)
            row["trace"] = trace
            per_query.append(row)

        missed = query.is_answerable and is_hybrid_run and (a3_acc_rank is None or a3_acc_rank > 10)
        regressed = query.is_answerable and is_hybrid_run and status == "A3 regressed from S2"

        if missed or regressed:
            failure = {
                "query_id": query.query_id,
                "question": query.question,
                "category": query.category,
                "is_answerable": query.is_answerable,
                "expected_primary_ids": [str(v) for v in query.relevant_chunk_ids],
                "expected_alternative_ids": [str(v) for v in query.acceptable_alternative_chunk_ids],
                "expected_table_group_ids": [str(v) for v in query.relevant_table_group_ids],
                "a0_acceptable_rank": a0_acc_rank,
                "s2_acceptable_rank": s2_acc_rank,
                "a3_acceptable_rank": a3_acc_rank,
                "s2_retrieved_ids": [hit.point_id for hit in hybrid_hits] if hybrid_hits else [],
                "a3_retrieved_ids": [hit.chunk_id for hit in expanded_ranked] if expanded_ranked else [],
                "expansion_stats": expanded_trace if expanded_result else {},
                "status": status,
                "rescued_by": status,
            }
                
            failures.append(failure)

        # Diagnostic log
        log_parts = [f"[{index:02d}/{len(dataset.queries)}] {query.query_id}:"]
        if is_hybrid_run:
            log_parts.append(f"s2_rank={s2_acc_rank}")
            log_parts.append(f"a3_rank={a3_acc_rank}")
            log_parts.append(f"status={status}")
        else:
            if args.dense_prefetch > 0:
                log_parts.append(f"dense_rank={evaluations_dense[-1].acceptable_rank}")
                
        latencies = []
        if dense_latency_ms is not None: latencies.append(f"D:{dense_latency_ms:.0f}ms")
        if hybrid_latency_ms is not None: latencies.append(f"H:{hybrid_latency_ms:.0f}ms")
        if expanded_latency_ms is not None: latencies.append(f"E:{expanded_latency_ms:.0f}ms")
        log_parts.append(" | ".join(latencies))
        
        print(" ".join(log_parts))

    dense_metrics = grouped_metrics(evaluations_dense) if evaluations_dense else None
    sparse_metrics = grouped_metrics(evaluations_sparse) if evaluations_sparse else None
    hybrid_metrics = grouped_metrics(evaluations_hybrid) if evaluations_hybrid else None
    expanded_metrics = grouped_metrics(evaluations_expanded) if evaluations_expanded else None

    # 4. Gate evaluation và report
    gate = evaluate_runtime_gate(
        dense_prefetch=args.dense_prefetch,
        sparse_prefetch=args.sparse_prefetch,
        dense_metrics=dense_metrics,
        sparse_metrics=sparse_metrics,
        s2_metrics=hybrid_metrics,
        a3_metrics=expanded_metrics,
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
        "s2_metrics": hybrid_metrics,
        "a3_metrics": expanded_metrics,
        "latency_breakdown": hybrid_latency_breakdown(traces),
        "gate": gate,
        "failures": {
            "count": len(failures),
            "path": str(args.failures_output.resolve()),
        },
        "per_query": per_query,
    }

    total_failed_groups = sum(
        t["branches"].get("expansion", {}).get("failed_group_count", 0) for t in traces
    )
    if total_failed_groups > 0:
        print(f"\nWARNING: Có {total_failed_groups} failed table group lookups. A3 benchmark bị degradation/incomplete expansion!", file=sys.stderr)

    atomic_write_json(args.output, report)
    atomic_write_jsonl(args.failures_output, failures)

    print(f"\nIntegrated A3 evaluation hoàn tất")
    if expanded_metrics:
        overall = expanded_metrics["overall"]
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
        raise IntegratedA3GateError(f"P4.2/A3 runtime gate không đạt: {failed_checks}.")
    return report

def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
        run(args)
    except KeyboardInterrupt:
        print("ERROR: Đã hủy bởi người dùng.", file=sys.stderr)
        return 130
    except IntegratedA3GateError as exc:
        print(f"GATE FAILED: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
