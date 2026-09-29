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
from src.retrieval.sparse.bm25 import Bm25Spec
from src.retrieval.evaluation_schema import (
    load_gold_dataset,
    validate_gold_dataset_against_corpus,
)
from src.retrieval.config import (
    load_ingestion_manifest,
    sha256_file,
    validate_corpus_against_manifest,
)
from src.retrieval.hybrid.hybrid_retriever import HybridRetrievalResult, HybridRetrievalConfig
from src.retrieval.dense.dense_retriever import map_search_hit
from src.embeddings.embeddings import EmbeddingBatchStats
from src.retrieval.expansion.table_expander import (
    TableSiblingExpander,
    TableExpansionConfig,
    TableExpansionResult,
    ExpansionSource,
)
from src.retrieval.reranking.cohere_reranker import (
    CohereReranker,
    CohereRerankerConfig,
)
from src.database.qdrant.vector_store import (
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
    """Ngoại lệ cơ sở cho đánh giá A3."""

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
        "--ablation-variant",
        choices=["p0", "p1", "p2", "p3"],
        default="p0",
        help="Chọn biến thể ablation cho Table Expansion (P0-P3)."
    )
    parser.add_argument(
        "--cohere-rerank",
        action="store_true",
        help="Bật Cohere Rerank có chọn lọc; bỏ qua table-sp/table-mp để giữ kết quả P1/table expansion."
    )
    parser.add_argument(
        "--cohere-rerank-all",
        action="store_true",
        help="Bật Cohere Rerank cho mọi query answerable, kể cả table; chỉ dùng cho ablation/đối chiếu."
    )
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
    parser.add_argument("--smoke-test", action="store_true", help="Chạy một query đầu tiên để smoke test")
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
        
    if (args.cohere_rerank or args.cohere_rerank_all) and args.ablation_variant != "p1":
        raise IntegratedA3ConfigurationError("Cohere rerank chỉ được chạy trên P1.")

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
        "dense_only_latency_ms", 
        "sparse_only_latency_ms", 
        "hybrid_retrieval_latency_ms",
        "expansion_latency_ms", 
        "p1_latency_ms",
        "cohere_stage_latency_ms",
        "p1_rr_total_latency_ms",
        "cohere_api_latency_ms",
        "rate_limit_wait_ms",
        "retry_wait_ms",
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
    baseline_metrics: Mapping[str, Any] | None,
    candidate_metrics: Mapping[str, Any] | None,
    a0_metrics: Mapping[str, Any],
    query_count: int,
) -> dict[str, Any]:
    # Nếu D0 hoặc S0 (ablation study), bypass gate hybrid
    if dense_prefetch == 0 or sparse_prefetch == 0:
        return {"passed": True, "checks": {"is_ablation": True}}

    if not baseline_metrics or not candidate_metrics or not dense_metrics or not sparse_metrics:
        raise IntegratedA3ArtifactError("Đánh giá yêu cầu tất cả các metrics phải khả dụng.")

    baseline_overall = baseline_metrics.get("overall")
    candidate_overall = candidate_metrics.get("overall")
    a0_overall = a0_metrics.get("overall")
    dense_overall = dense_metrics.get("overall")
    sparse_overall = sparse_metrics.get("overall")

    if not isinstance(baseline_overall, Mapping) or not isinstance(candidate_overall, Mapping) or not isinstance(a0_overall, Mapping) or not isinstance(dense_overall, Mapping):
        raise IntegratedA3ArtifactError("Thiếu overall metrics trong report.")

    if dense_overall.get("query_count") != query_count or sparse_overall.get("query_count") != query_count:
        raise IntegratedA3GateError("Dense/Sparse branch không đo đủ số lượng query.")

    checks = {
        "candidate_recall_at_10_not_below_baseline": (
            float(candidate_overall["recall_at_10"]) + DEFAULT_METRIC_TOLERANCE >= float(baseline_overall["recall_at_10"])
        ),
        "candidate_mrr_at_10_not_below_baseline": (
            float(candidate_overall["mrr_at_10"]) + DEFAULT_METRIC_TOLERANCE >= float(baseline_overall["mrr_at_10"])
        ),
        "candidate_ndcg_at_10_not_below_baseline": (
            float(candidate_overall["ndcg_at_10"]) + DEFAULT_METRIC_TOLERANCE >= float(baseline_overall["ndcg_at_10"])
        ),
        "candidate_table_group_hit_at_10_not_below_baseline": (
            float(candidate_overall["table_group_hit_at_10"]) + DEFAULT_METRIC_TOLERANCE >= float(baseline_overall["table_group_hit_at_10"])
        ),
        "dense_parity_with_a0": (
            abs(float(dense_overall["recall_at_10"]) - float(a0_overall["recall_at_10"])) <= DEFAULT_METRIC_TOLERANCE and
            abs(float(dense_overall["mrr_at_10"]) - float(a0_overall["mrr_at_10"])) <= DEFAULT_METRIC_TOLERANCE
        )
    }

    no_regression = True
    for category, baseline_cat in baseline_metrics.get("by_category", {}).items():
        candidate_cat = candidate_metrics.get("by_category", {}).get(category)
        if not candidate_cat:
            raise IntegratedA3GateError(f"Category '{category}' có trong baseline nhưng thiếu trong candidate_metrics.")
        if float(candidate_cat["recall_at_10"]) + DEFAULT_METRIC_TOLERANCE < float(baseline_cat["recall_at_10"]):
            no_regression = False
            break
    checks["no_category_regression_vs_baseline"] = no_regression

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
        from src.retrieval.sparse.vietnamese_preprocessor import VietnameseSegmentationSpec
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

    expand_target_seeds = True
    expand_non_target_seeds = True
    promote_non_target_base_siblings = True
    add_non_target_new_siblings = True
    
    if args.ablation_variant == "p1":
        expand_non_target_seeds = False
    elif args.ablation_variant == "p2":
        promote_non_target_base_siblings = False
    elif args.ablation_variant == "p3":
        add_non_target_new_siblings = False

    cohere_reranker = None
    if args.cohere_rerank and args.cohere_rerank_all:
        raise IntegratedA3ConfigurationError("--cohere-rerank và --cohere-rerank-all không thể dùng đồng thời.")

    use_cohere = args.cohere_rerank or args.cohere_rerank_all
    if use_cohere:
        cohere_reranker = CohereReranker(
            config=CohereRerankerConfig.from_environment(
                api_key_env="COHERE_API_KEY",
                top_n=None
            )
        )

    expander = TableSiblingExpander(
        vector_store=store,
        config=TableExpansionConfig(
            max_seed_groups=args.max_seed_groups,
            max_siblings_per_group=args.max_siblings_per_group,
            max_total_candidates=args.max_total_candidates,
            collection_name=contract.collection_name,
            fail_open=True,
            expand_target_seeds=expand_target_seeds,
            expand_non_target_seeds=expand_non_target_seeds,
            promote_non_target_base_siblings=promote_non_target_base_siblings,
            add_non_target_new_siblings=add_non_target_new_siblings,
        ),
    )

    # 2 & 3. Candidate & Trace Collection
    print(f"\n[Candidate] Đang chạy đánh giá (Dense={args.dense_prefetch}, Sparse={args.sparse_prefetch})...")
    evaluations_dense: list[QueryEvaluation] = []
    evaluations_sparse: list[QueryEvaluation] = []
    evaluations_hybrid: list[QueryEvaluation] = []
    evaluations_expanded: list[QueryEvaluation] = []
    evaluations_cohere: list[QueryEvaluation] = []
    evaluations_selective_rr: list[QueryEvaluation] = []
    traces: list[dict[str, Any]] = []
    per_query: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    a0_per_query = {row["query_id"]: row for row in a0_report.get("per_query", [])}
    
    queries_to_run = dataset.queries[:1] if args.smoke_test else dataset.queries

    for index, query in enumerate(queries_to_run, start=1):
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
            
            # Pass target_group_ids for ablation
            target_group_ids = {str(gid) for gid in query.relevant_table_group_ids}
            expanded_result = expander.expand(hybrid_result, target_group_ids=target_group_ids)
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
            
            cohere_evaluation = None
            cohere_stage_latency_ms = None
            cohere_ranked = None
            cohere_ranking_trace = None
            cohere_api_latency_ms = None
            rate_limit_wait_ms = None
            retry_wait_ms = None
            retry_count = None
            cohere_error_message = None
            cohere_should_run = (
                use_cohere
                and expanded_result.candidates
                and query.is_answerable
                and (args.cohere_rerank_all or query.category not in ("table_one_page", "table_multi_page"))
            )
            if cohere_should_run:
                rr_started = perf_counter()
                docs = [c.chunk.content for c in expanded_result.candidates]
                try:
                    rerank_result = cohere_reranker.rerank(
                        query=query.question,
                        documents=docs,
                    )
                    cohere_api_latency_ms = rerank_result.cohere_api_latency_ms
                    rate_limit_wait_ms = rerank_result.rate_limit_wait_ms
                    retry_wait_ms = rerank_result.retry_wait_ms
                    retry_count = rerank_result.retry_count
                    
                    reranked_hits = []
                    cohere_ranking_trace = []
                    for rerank_rank, item in enumerate(rerank_result.items, 1):
                        orig_cand = expanded_result.candidates[item.index]
                        reranked_hits.append(SearchHit(
                            point_id=orig_cand.chunk.chunk_id,
                            score=item.relevance_score,
                            payload=orig_cand.chunk.payload,
                        ))
                        cohere_ranking_trace.append({
                            "cohere_rank": rerank_rank,
                            "chunk_id": orig_cand.chunk.chunk_id,
                            "source_p1_rank": item.index + 1,
                            "relevance_score": item.relevance_score
                        })
                    
                    p1_ids = [c.chunk.chunk_id for c in expanded_result.candidates]
                    co_out_ids = [h.point_id for h in reranked_hits]
                    if set(p1_ids) != set(co_out_ids) or len(p1_ids) != len(co_out_ids):
                        raise IntegratedA3EvaluationError(f"Candidate conservation failed for query {query.query_id}")
                    if len(p1_ids) != len(set(p1_ids)):
                        raise IntegratedA3EvaluationError(f"Duplicate P1 candidates detected for query {query.query_id}")
                    if len(co_out_ids) != len(set(co_out_ids)):
                        raise IntegratedA3EvaluationError(f"Duplicate Cohere output candidates detected for query {query.query_id}")

                    cohere_ranked = to_ranked_hits(reranked_hits)
                    cohere_stage_latency_ms = (perf_counter() - rr_started) * 1000.0
                    cohere_evaluation = evaluate_query(
                        query=query,
                        hits=cohere_ranked,
                        latency_ms=hybrid_latency_ms + expanded_latency_ms + cohere_stage_latency_ms
                    )
                except Exception as e:
                    cohere_stage_latency_ms = (perf_counter() - rr_started) * 1000.0
                    print(f"Cohere API Error: {e}", file=sys.stderr)
                    if hasattr(e, "rate_limit_wait_ms"):
                        rate_limit_wait_ms = getattr(e, "rate_limit_wait_ms", None)
                        retry_wait_ms = getattr(e, "retry_wait_ms", None)
                        retry_count = getattr(e, "retry_count", None)
                    cohere_error_message = str(e)
                    cohere_evaluation = None
                
                if cohere_evaluation is not None:
                    evaluations_cohere.append(cohere_evaluation)
            elif use_cohere:
                # Cohere được bỏ qua cho table query ở chế độ selective hoặc khi P1 không có candidate.
                cohere_stage_latency_ms = 0.0
                cohere_evaluation = None
                if (
                    query.is_answerable
                    and query.category in ("table_one_page", "table_multi_page")
                    and not args.cohere_rerank_all
                ):
                    cohere_status = "skipped_table"

                    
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
        cohere_acc_rank = cohere_evaluation.acceptable_rank if cohere_evaluation else None

        status = "A3 unchanged"
        # Giữ trạng thái skip của table query xuyên suốt block đánh giá.
        if (
            use_cohere
            and query.is_answerable
            and query.category in ("table_one_page", "table_multi_page")
            and not args.cohere_rerank_all
        ):
            cohere_status = "skipped_table"
        else:
            cohere_status = "unchanged"
        
        if not query.is_answerable:
            status = "A3 not applicable - negative query"
            cohere_status = "not_applicable"
        elif is_hybrid_run:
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
                     
            if use_cohere and query.is_answerable:
                if cohere_status == "skipped_table":
                    pass
                elif not expanded_result.candidates:
                    cohere_status = "not_applicable"
                elif cohere_api_latency_ms is None:
                    cohere_status = "error"
                else:
                    cohere_miss = cohere_acc_rank is None or cohere_acc_rank > 10
                    if a3_miss and not cohere_miss:
                        cohere_status = "rescue"
                    elif not a3_miss and cohere_miss:
                        cohere_status = "new_miss"
                    elif not a3_miss and not cohere_miss:
                        if cohere_acc_rank < a3_acc_rank:
                            cohere_status = "improvement"
                        elif cohere_acc_rank > a3_acc_rank:
                            cohere_status = "regression"
                        else:
                            cohere_status = "unchanged"

        # Xác định kết quả cuối của pipeline trước khi tạo trace/per_query.
        # Selective mode: table dùng P1; non-table dùng Cohere khi gọi thành công.
        final_rr_evaluation = None
        if use_cohere:
            if cohere_evaluation is not None:
                final_rr_evaluation = cohere_evaluation
            elif (
                not args.cohere_rerank_all
                and query.is_answerable
                and query.category in ("table_one_page", "table_multi_page")
            ):
                final_rr_evaluation = expanded_evaluation

        if final_rr_evaluation is not None and cohere_evaluation is None and query.is_answerable and query.category in ("table_one_page", "table_multi_page"):
            evaluations_selective_rr.append(final_rr_evaluation)

        final_rr_acc_rank = final_rr_evaluation.acceptable_rank if final_rr_evaluation else None

        rank_delta = None
        if use_cohere:
            if a3_acc_rank is not None and final_rr_acc_rank is not None:
                rank_delta = a3_acc_rank - final_rr_acc_rank
        elif s2_acc_rank is not None and a3_acc_rank is not None:
            rank_delta = s2_acc_rank - a3_acc_rank

        target_seed_count = 0
        non_target_seed_count = 0
        base_sibling_promoted_count = 0
        added_sibling_count = 0
        non_target_expansion_count = 0
        if expanded_result:
            target_seed_count = sum(1 for sid in expanded_result.stats.seed_group_ids if sid in target_group_ids)
            non_target_seed_count = len(expanded_result.stats.seed_group_ids) - target_seed_count
            base_sibling_promoted_count = expanded_result.stats.promoted_base_sibling_count
            added_sibling_count = expanded_result.stats.added_sibling_count
            non_target_expansion_count = sum(
                1 for c in expanded_result.candidates
                if c.source != ExpansionSource.BASE and c.table_group_id not in target_group_ids
            )

        row_extra = {
            "rank_delta": rank_delta,
            "rescue": status == "A3 rescued from S2",
            "regression": status == "A3 regressed from S2",
            "unchanged": status in ("A3 unchanged", "S2 already hit"),
            "cohere_status": cohere_status if use_cohere else None,
            "target_seed_status": target_seed_count > 0,
            "target_seed_count": target_seed_count,
            "non_target_seed_count": non_target_seed_count,
            "base_sibling_promoted_count": base_sibling_promoted_count,
            "added_sibling_count": added_sibling_count,
            "non_target_expansion_count": non_target_expansion_count,
        }

        trace = {
            "dense_only_latency_ms": dense_latency_ms,
            "sparse_only_latency_ms": sparse_latency_ms,
            "hybrid_retrieval_latency_ms": hybrid_latency_ms,
            "expansion_latency_ms": expanded_latency_ms,
            "p1_latency_ms": (hybrid_latency_ms + expanded_latency_ms) if hybrid_latency_ms is not None and expanded_latency_ms is not None else None,
            "cohere_stage_latency_ms": cohere_stage_latency_ms,
            "p1_rr_total_latency_ms": (
                hybrid_latency_ms + expanded_latency_ms + cohere_stage_latency_ms
                if hybrid_latency_ms is not None and expanded_latency_ms is not None and cohere_stage_latency_ms is not None and use_cohere
                else None
            ),
            "cohere_api_latency_ms": cohere_api_latency_ms,
            "rate_limit_wait_ms": rate_limit_wait_ms,
            "retry_wait_ms": retry_wait_ms,
            "branches": {
                "dense": dense_trace,
                "sparse": sparse_trace,
                "server_rrf_final": server_rrf_final,
                "expansion": expanded_trace,
                "cohere_rerank": {
                    "p1_candidate_count": len(expanded_result.candidates) if expanded_result else 0,
                    "cohere_input_count": len(expanded_result.candidates) if expanded_result else 0,
                    "cohere_output_count": len(cohere_ranked) if cohere_ranked else 0,
                    "retry_count": retry_count,
                    "ranking_trace": cohere_ranking_trace,
                    "error_message": cohere_error_message,
                } if use_cohere else None,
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
                "p1_primary_rank": expanded_evaluation.primary_rank if expanded_evaluation else None,
                "p1_acceptable_rank": a3_acc_rank,
                "cohere_primary_rank": cohere_evaluation.primary_rank if cohere_evaluation and use_cohere else None,
                "cohere_acceptable_rank": cohere_acc_rank if use_cohere else None,
                "final_rr_acceptable_rank": final_rr_acc_rank,
            },
            "status": status,
        }
        traces.append(trace)

        # Tạo per-query row sau khi trace và row_extra đã hoàn tất.
        if use_cohere:
            if final_rr_evaluation is not None:
                row = query_evaluation_to_dict(final_rr_evaluation)
            else:
                row = {
                    "query_id": query.query_id,
                    "category": query.category,
                    "is_answerable": query.is_answerable,
                    "retrieved_ids": [],
                    "retrieved_scores": [],
                    "primary_rank": None,
                    "acceptable_rank": None,
                    "table_group_rank": None,
                    "reciprocal_rank": 0.0,
                    "ndcg_at_10": 0.0,
                    "latency_ms": None,
                }
            row["p1"] = query_evaluation_to_dict(expanded_evaluation) if expanded_evaluation else None
            row["p1_rr"] = query_evaluation_to_dict(final_rr_evaluation) if final_rr_evaluation else None
            row["s2"] = query_evaluation_to_dict(hybrid_evaluation) if hybrid_evaluation else None
            row["trace"] = trace
            row.update(row_extra)
            per_query.append(row)
        elif expanded_evaluation:
            row = query_evaluation_to_dict(expanded_evaluation)
            row["s2"] = query_evaluation_to_dict(hybrid_evaluation) if hybrid_evaluation else None
            row["trace"] = trace
            row.update(row_extra)
            per_query.append(row)
        elif hybrid_evaluation:
            row = query_evaluation_to_dict(hybrid_evaluation)
            row["trace"] = trace
            row.update(row_extra)
            per_query.append(row)

        if use_cohere and a3_acc_rank is not None and final_rr_acc_rank is not None:
            row_extra["rank_delta"] = a3_acc_rank - final_rr_acc_rank
        if use_cohere:
            missed = query.is_answerable and is_hybrid_run and (final_rr_acc_rank is None or final_rr_acc_rank > 10)
            regressed = query.is_answerable and is_hybrid_run and cohere_status in ("regression", "new_miss")
        else:
            missed = query.is_answerable and is_hybrid_run and (a3_acc_rank is None or a3_acc_rank > 10)
            regressed = query.is_answerable and is_hybrid_run and status == "A3 regressed from S2"

        if (
            missed
            or regressed
            or (
                use_cohere
                and query.is_answerable
                and cohere_status in ("error", "not_applicable")
            )
        ):
            failure = {
                "query_id": query.query_id,
                "query_type": query.category,
                "question": query.question,
                "category": query.category,
                "is_answerable": query.is_answerable,
                "expected_primary_ids": [str(v) for v in query.relevant_chunk_ids],
                "expected_alternative_ids": [str(v) for v in query.acceptable_alternative_chunk_ids],
                "expected_table_group_ids": [str(v) for v in query.relevant_table_group_ids],
                "a0_acceptable_rank": a0_acc_rank,
                "s2_acceptable_rank": s2_acc_rank,
                "a3_acceptable_rank": a3_acc_rank,
                "cohere_acceptable_rank": cohere_acc_rank if use_cohere else None,
                "s2_retrieved_ids": [hit.point_id for hit in hybrid_hits] if hybrid_hits else [],
                "a3_retrieved_ids": [hit.chunk_id for hit in expanded_ranked] if expanded_ranked else [],
                "expansion_stats": expanded_trace if expanded_result else {},
                "p1_status": status,
                "cohere_status": cohere_status if args.cohere_rerank else None,
                "p1_candidate_count": len(expanded_result.candidates) if expanded_result else 0,
                "cohere_input_count": len(expanded_result.candidates) if expanded_result else 0,
                "cohere_output_count": len(cohere_ranked) if cohere_ranked else 0,
                "cohere_stage_latency_ms": cohere_stage_latency_ms,
                "cohere_api_latency_ms": cohere_api_latency_ms,
                "rate_limit_wait_ms": rate_limit_wait_ms,
                "retry_wait_ms": retry_wait_ms,
                "retry_count": retry_count,
                "error_message": cohere_error_message,
                "error": cohere_error_message,
                "p1_rank": a3_acc_rank,
                "cohere_rank": cohere_acc_rank if use_cohere else None,
                "final_rr_rank": final_rr_acc_rank,
                "p1_rr_rank": cohere_acc_rank if args.cohere_rerank else None,
                "rank_delta": rank_delta,
                "status": cohere_status if use_cohere else status,
                "rescued_by": cohere_status if use_cohere else status,
            }
                
            failures.append(failure)

        # Diagnostic log
        log_parts = [f"[{index:02d}/{len(queries_to_run)}] {query.query_id}:"]
        if is_hybrid_run:
            if use_cohere:
                log_parts.append(f"p1_rank={a3_acc_rank}")
                log_parts.append(f"cohere_rank={cohere_acc_rank}")
                log_parts.append(f"cohere_status={cohere_status}")
            else:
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
        if args.cohere_rerank:
            # C = cohere_stage_latency_ms (toàn bộ stage bao gồm chờ, không phải raw API latency)
            if cohere_stage_latency_ms is not None: latencies.append(f"C:{cohere_stage_latency_ms:.0f}ms")
            if rate_limit_wait_ms is not None: latencies.append(f"RL:{rate_limit_wait_ms:.0f}ms")
            if retry_count is not None: latencies.append(f"R:{retry_count}")
        log_parts.append(" | ".join(latencies))
        
        print(" ".join(log_parts))

    dense_metrics = grouped_metrics(evaluations_dense) if evaluations_dense else None
    sparse_metrics = grouped_metrics(evaluations_sparse) if evaluations_sparse else None
    hybrid_metrics = grouped_metrics(evaluations_hybrid) if evaluations_hybrid else None
    expanded_metrics = grouped_metrics(evaluations_expanded) if evaluations_expanded else None
    cohere_metrics = grouped_metrics(evaluations_cohere) if evaluations_cohere else None
    selective_rr_metrics = grouped_metrics(evaluations_selective_rr) if evaluations_selective_rr else None

    metrics_p1_answerable = None
    metrics_p1_rr_answerable = None
    metric_population_query_ids = []
    expected_answerable_query_count = sum(1 for q in dataset.queries if q.is_answerable)
    cohere_error_query_ids: list[str] = []
    cohere_not_applicable_query_ids: list[str] = []
    cohere_error_count = 0
    cohere_not_applicable_count = 0
    cohere_complete = False

    if use_cohere:
        evals_p1_ans = [e for e in evaluations_expanded if e.is_answerable]
        evals_final_rr_ans = [e for e in evaluations_cohere if e.is_answerable]
        if not args.cohere_rerank_all:
            evals_final_rr_ans += [e for e in evaluations_selective_rr if e.is_answerable and e.query_id not in {x.query_id for x in evals_final_rr_ans}]
        evals_cohere_ans = [e for e in evaluations_cohere if e.is_answerable]
        
        p1_ids = {e.query_id for e in evals_p1_ans}
        final_rr_ids = {e.query_id for e in evals_final_rr_ans}
        cohere_ids = {e.query_id for e in evals_cohere_ans}
        
        common_ids = p1_ids & final_rr_ids
        metric_population_query_ids = sorted(list(common_ids))
        
        evals_p1_ans = [e for e in evals_p1_ans if e.query_id in common_ids]
        evals_final_rr_ans = [e for e in evals_final_rr_ans if e.query_id in common_ids]
        evals_cohere_ans = [e for e in evals_cohere_ans if e.query_id in common_ids]
        
        metrics_p1_answerable = grouped_metrics(evals_p1_ans) if evals_p1_ans else None
        metrics_p1_rr_answerable = grouped_metrics(evals_final_rr_ans) if evals_final_rr_ans else None

        per_query_by_id = {str(row["query_id"]): row for row in per_query}
        cohere_error_query_ids = sorted(
            query_id
            for query_id, row in per_query_by_id.items()
            if row.get("cohere_status") == "error"
        )
        cohere_not_applicable_query_ids = sorted(
            query_id
            for query_id, row in per_query_by_id.items()
            if row.get("cohere_status") == "not_applicable"
            and any(q.query_id == query_id and q.is_answerable for q in dataset.queries)
        )
        cohere_error_count = len(cohere_error_query_ids)
        cohere_not_applicable_count = len(cohere_not_applicable_query_ids)
        expected_cohere_query_count = expected_answerable_query_count if args.cohere_rerank_all else sum(1 for q in dataset.queries if q.is_answerable and q.category not in ("table_one_page", "table_multi_page"))
        cohere_complete = (
            len(metric_population_query_ids) == expected_answerable_query_count
            and len(cohere_ids) == expected_cohere_query_count
            and cohere_error_count == 0
            and (cohere_not_applicable_count == 0 if args.cohere_rerank_all else True)
        )

    # 4. Gate evaluation và report
    if not args.smoke_test:
        gate = evaluate_runtime_gate(
            dense_prefetch=args.dense_prefetch,
            sparse_prefetch=args.sparse_prefetch,
            dense_metrics=dense_metrics,
            sparse_metrics=sparse_metrics,
            # Khi benchmark Cohere, so sánh P1 và P1-RR trên cùng
            # answerable metric population; không dùng grouped_metrics đầy đủ
            # vì population đầy đủ có thể chứa negative ở baseline nhưng không
            # thuộc metric population của rerank.
            baseline_metrics=metrics_p1_answerable if use_cohere else hybrid_metrics,
            candidate_metrics=metrics_p1_rr_answerable if use_cohere else expanded_metrics,
            a0_metrics=a0_metrics,
            query_count=len(dataset.queries)
        )
        if use_cohere:
            if len(per_query) != len(dataset.queries):
                gate["passed"] = False
                gate["checks"]["cohere_query_count"] = False
            if not cohere_complete:
                gate["passed"] = False
                gate["checks"]["cohere_complete"] = False
            if len(metric_population_query_ids) != expected_answerable_query_count:
                gate["passed"] = False
                gate["checks"]["cohere_metric_population"] = False
            if cohere_error_count > 0:
                gate["passed"] = False
                gate["checks"]["cohere_no_error"] = False
            if cohere_not_applicable_count > 0 and args.cohere_rerank_all:
                gate["passed"] = False
                gate["checks"]["cohere_no_not_applicable_answerable"] = False
    else:
        gate = {"passed": True, "checks": {"smoke_test": True}}
    
    report = {
        "report_name": REPORT_NAME,
        "schema_version": REPORT_SCHEMA_VERSION,
        "status": "passed" if gate["passed"] else "failed",
        "run_mode": "smoke" if args.smoke_test else "full",
        "expected_query_count": len(dataset.queries),
        "run_query_count": len(queries_to_run),
        "actual_query_count": len(per_query),
        "created_at": utc_now(),
        "ablation_variant": args.ablation_variant,
        "table_expansion_policy": {
            "variant": args.ablation_variant,
            "expand_target_seeds": expand_target_seeds,
            "expand_non_target_seeds": expand_non_target_seeds,
            "promote_non_target_base_siblings": promote_non_target_base_siblings,
            "add_non_target_new_siblings": add_non_target_new_siblings,
        },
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
            "cohere_rerank": {
                "enabled": use_cohere,
                "mode": "all" if args.cohere_rerank_all else ("selective_non_table" if args.cohere_rerank else None),
                "skipped_categories": ["table_one_page", "table_multi_page"] if args.cohere_rerank and not args.cohere_rerank_all else [],
                "model": cohere_reranker.config.model if use_cohere else None,
                "top_n": cohere_reranker.config.top_n if use_cohere else None,
                "requests_per_minute": cohere_reranker.config.requests_per_minute if use_cohere else None,
                "max_retries": cohere_reranker.config.max_retries if use_cohere else None,
                "rate_limit_buffer_seconds": cohere_reranker.config.rate_limit_buffer_seconds if use_cohere else None
            } if use_cohere else None,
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
        "metrics_s2": hybrid_metrics,
        "metrics_p1": expanded_metrics,
        "metrics_p1_rr": metrics_p1_rr_answerable,
        "metrics_cohere_actual": cohere_metrics,
        "metrics_p1_answerable": metrics_p1_answerable,
        "metrics_p1_rr_answerable": metrics_p1_rr_answerable,
        "metrics_p1_rr_complete": cohere_complete,
        "metric_population_query_ids": metric_population_query_ids,
        "cohere_evaluation": {
            "population": "answerable",
            "expected_answerable_query_count": expected_answerable_query_count,
            "run_query_count": len(queries_to_run),
            "metric_query_count": len(metric_population_query_ids),
            "successful_query_count": len(cohere_ids),
            "final_metric_query_count": len(metric_population_query_ids),
            "expected_cohere_query_count": expected_cohere_query_count,
            "mode": "all" if args.cohere_rerank_all else "selective_non_table",
            "error_query_count": cohere_error_count,
            "error_query_ids": cohere_error_query_ids,
            "not_applicable_query_count": cohere_not_applicable_count,
            "not_applicable_query_ids": cohere_not_applicable_query_ids,
            "complete": cohere_complete,
        } if args.cohere_rerank else None,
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
        print(f"\nP1 Metrics:")
        print(f"Recall@5     : {overall['recall_at_5']:.4f}")
        print(f"Recall@10    : {overall['recall_at_10']:.4f}")
        print(f"MRR@10       : {overall['mrr_at_10']:.4f}")
        print(f"nDCG@10      : {overall['ndcg_at_10']:.4f}")
        print(f"Table hit@10 : {overall['table_group_hit_at_10']:.4f}")
        
    if args.cohere_rerank and metrics_p1_rr_answerable:
        # P1-RR là kết quả cuối của selective pipeline: query table dùng P1,
        # còn query non-table dùng Cohere khi rerank thành công.
        # Vì vậy phải tính từ metrics_p1_rr_answerable, không phải cohere_metrics.
        rr_overall = metrics_p1_rr_answerable["overall"]
        if not cohere_complete:
            print("\nP1-RR Metrics: PARTIAL — KHÔNG DÙNG KẾT LUẬN")
        else:
            print("\nP1-RR Metrics:")
        print(f"Recall@5     : {rr_overall['recall_at_5']:.4f}")
        print(f"Recall@10    : {rr_overall['recall_at_10']:.4f}")
        print(f"MRR@10       : {rr_overall['mrr_at_10']:.4f}")
        print(f"nDCG@10      : {rr_overall['ndcg_at_10']:.4f}")
        print(f"Table hit@10 : {rr_overall['table_group_hit_at_10']:.4f}")
    print(f"\nRuntime gate : {'PASS' if gate['passed'] else 'FAIL'}")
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
