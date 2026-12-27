"""Benchmark Phase 6: Cohere Rerank (E0 vs E1)."""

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
    DEFAULT_MANIFEST,
    DEFAULT_SOURCE,
    DEFAULT_VALIDATION_REPORT,
    EXPECTED_CORPUS_COUNT,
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

from src.retrieval.dense.dense_retriever import map_search_hit, RetrievedChunk
from src.retrieval.reranking.cohere_reranker import CohereReranker, CohereRerankerConfig, CohereRerankError

REPORT_SCHEMA_VERSION = "1.0.0"
REPORT_NAME = "hcmus-handbook-phase6-cohere-rerank-benchmark"
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"

DEFAULT_QUERY_VECTORS = EVALUATION_DIR / "query_embeddings.npz"
DEFAULT_QUERY_METADATA = EVALUATION_DIR / "query_embeddings.meta.json"
DEFAULT_OUTPUT = EVALUATION_DIR / "cohere_rerank_60.json"

DEFAULT_DENSE_PREFETCH = 30
DEFAULT_SPARSE_PREFETCH = 20
DEFAULT_CANDIDATE_K = 30
DEFAULT_COHERE_K = 10
DEFAULT_RRF_K = 3
DEFAULT_DENSE_RRF_WEIGHT = 1.0
DEFAULT_SPARSE_RRF_WEIGHT = 0.45
DEFAULT_SPARSE_PREPROCESSOR = 'vietnamese-segmented'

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

    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL"))
    parser.add_argument("--qdrant-api-key", default=os.getenv("QDRANT_API_KEY") or None)
    parser.add_argument("--qdrant-timeout", type=float, default=float(os.getenv("QDRANT_TIMEOUT", "60.0")))
    parser.add_argument("--cloud-inference", action="store_true")

    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    
    parser.add_argument("--cohere-k", type=int, default=DEFAULT_COHERE_K)
    parser.add_argument("--cohere-model", type=str, default=os.getenv("COHERE_RERANK_MODEL", "rerank-multilingual-v3.0"))
    
    args = parser.parse_args()
    if args.cohere_k < 10:
        parser.error("--cohere-k phải >= 10 vì benchmark báo cáo Recall@10 / nDCG@10.")
    if not args.cohere_model.strip():
        parser.error("--cohere-model không được để trống.")
    return args


def to_ranked_hits(hits: Sequence[SearchHit]) -> tuple[RankedHit, ...]:
    return tuple(
        RankedHit(
            chunk_id=hit.point_id,
            score=hit.score,
            table_group_id=hit.payload.get("table_group_id"),
        )
        for hit in hits
    )


def compute_metric_diff(h1_metrics: Mapping[str, Any], h0_metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Tính H1-H0 cho toàn bộ nhóm metric số, giữ nguyên nested structure."""
    diff: dict[str, Any] = {}
    for cat in h1_metrics:
        if cat not in h0_metrics:
            continue
        diff[cat] = {}
        for metric, value_h1 in h1_metrics[cat].items():
            value_h0 = h0_metrics[cat].get(metric)
            if metric in {
                "recall_at_1",
                "recall_at_3",
                "recall_at_5",
                "recall_at_10",
                "acceptable_hit_at_1",
                "acceptable_hit_at_3",
                "acceptable_hit_at_5",
                "acceptable_hit_at_10",
                "mrr_at_10",
                "ndcg_at_10",
                "table_group_hit_at_10",
            } and isinstance(value_h1, (int, float)) and isinstance(value_h0, (int, float)):
                diff[cat][metric] = value_h1 - value_h0
    return diff


def recall_at(evaluation: QueryEvaluation, k: int) -> float:
    """Chuẩn hóa Recall@k từ QueryEvaluation dùng chung của benchmark."""
    if not evaluation.is_answerable:
        return 0.0
    return float(evaluation.primary_rank is not None and evaluation.primary_rank <= k)


def table_group_hit_at(evaluation: QueryEvaluation, k: int) -> float:
    """Chuẩn hóa table-group Hit@k từ QueryEvaluation."""
    return float(
        evaluation.table_group_rank is not None
        and evaluation.table_group_rank <= k
    )


def latency_stats(values: Sequence[float]) -> dict[str, Any]:
    """Tóm tắt latency bằng mean/p50/p95/max với denominator rõ ràng."""
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": None}
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "max": max(values),
    }


def run(args: argparse.Namespace) -> dict[str, Any] | None:
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(
            f"Artifact đã tồn tại: {args.output}. Dùng --overwrite nếu muốn chạy lại và thay thế artifact."
        )

    manifest = load_ingestion_manifest(args.manifest)
    dataset = load_gold_dataset(metadata_path=args.gold_metadata, queries_path=args.gold_queries)
    positive_count, negative_count = validate_locked_dataset(dataset)

    spec = locked_embedding_spec()
    bm25_spec = None
    if DEFAULT_SPARSE_PREPROCESSOR == "vietnamese-segmented":
        from src.retrieval.sparse.vietnamese_preprocessor import VietnameseSegmentationSpec
        bm25_spec = Bm25Spec.vietnamese_segmented(VietnameseSegmentationSpec())
    else:
        bm25_spec = Bm25Spec()

    contract = CollectionContract.from_manifest_and_embedding(
        manifest=manifest,
        embedding_spec=spec,
        bm25_spec=bm25_spec,
    )

    query_artifact = load_embedding_artifact(
        vectors_path=args.query_vectors,
        metadata_path=args.query_metadata,
        id_field="query_ids",
        expected_rows=len(dataset.queries),
        corpus_sha256=manifest.chunks_sha256,
        source_sha256=manifest.source_sha256,
        label="query",
    )
    
    query_id_to_vector = {qid: vector for qid, vector in zip(query_artifact.ids, query_artifact.vectors)}
    missing_query_vectors = [q.query_id for q in dataset.queries if q.query_id not in query_id_to_vector]
    if missing_query_vectors:
        raise ValueError(
            f"Thiếu query vector cho {len(missing_query_vectors)} query; ví dụ: {missing_query_vectors[:5]}"
        )

    store = QdrantVectorStore(
        contract=contract,
        connection=QdrantConnectionConfig(
            url=args.qdrant_url,
            api_key=args.qdrant_api_key,
            timeout_seconds=args.qdrant_timeout,
            cloud_inference=args.cloud_inference,
        ),
    )

    cohere_config = CohereRerankerConfig.from_environment(
        model=args.cohere_model,
        top_n=args.cohere_k,
    )
    reranker = CohereReranker(config=cohere_config)

    evaluations_h0: list[QueryEvaluation] = []
    evaluations_h1: list[QueryEvaluation] = []
    
    stats = {
        "total_queries": len(dataset.queries),
        "ambiguous_queries": 0,
        "explicit_queries": 0,
        "gold_table_queries": 0,
        "gold_non_table_queries": 0,
        
        "cohere_attempt_count": 0,
        "cohere_success_count": 0,
        "cohere_failure_count": 0,
        "cohere_fallback_count": 0,
        
        "top1_changed_count": 0,
        "top3_changed_count": 0,
        "top5_changed_count": 0,
        "sum_abs_rank_change": 0,
        "rank_change_denominator": 0,
        "negative_no_effect_count": 0,
        
        "relevant_promotion_count": 0,
        "relevant_demotion_count": 0,
        "no_effect_count": 0,
        "regression_count": 0,
        
        # C1 - C6
        "c1_correct_promotion": 0,
        "c2_correct_reorder_no_metric_change": 0,
        "c3_harmful_demotion": 0,
        "c4_hybrid_miss": 0,
        "c5_api_failure": 0,
        "c6_table_specific_failure": 0,
    }

    print(f"\n[Phase 6] Đang đánh giá Benchmark E0 vs E1 (Cohere Rerank) cho {len(dataset.queries)} queries...")
    
    latencies = {
        "hybrid_ms": [],
        "cohere_wall_ms": [],
        "cohere_api_ms": [],
        "cohere_rate_limit_wait_ms": [],
        "cohere_retry_wait_ms": [],
        "total_h0_ms": [],
        "total_h1_ms": [],
    }
    
    per_query_artifacts = []

    for index, query in enumerate(dataset.queries, start=1):
        dense_vector = query_id_to_vector[query.query_id]
        
        # E0 (H0) Retrieval (Hybrid)
        t0_hybrid = perf_counter()
        hybrid_hits = store.search_hybrid(
            dense_query_vector=dense_vector,
            sparse_query_text=query.question,
            dense_limit=DEFAULT_DENSE_PREFETCH,
            sparse_limit=DEFAULT_SPARSE_PREFETCH,
            limit=DEFAULT_CANDIDATE_K,
            rrf_k=DEFAULT_RRF_K,
            rrf_weights=(DEFAULT_DENSE_RRF_WEIGHT, DEFAULT_SPARSE_RRF_WEIGHT),
            collection_name=contract.collection_name,
        )
        hybrid_latency_ms = (perf_counter() - t0_hybrid) * 1000.0
        latencies["hybrid_ms"].append(hybrid_latency_ms)
        latencies["total_h0_ms"].append(hybrid_latency_ms)
        
        h0_ranked = to_ranked_hits(hybrid_hits)
        h0_eval = evaluate_query(query=query, hits=h0_ranked, latency_ms=hybrid_latency_ms)
        evaluations_h0.append(h0_eval)
        
        # Identify Gold sets
        gold_table_group_ids = {str(group_id) for group_id in query.relevant_table_group_ids}
        gold_relevant_chunk_ids = {str(chunk_id) for chunk_id in query.relevant_chunk_ids}
        
        is_ambiguous = (query.intent == "ambiguous")
        is_gold_table = (not is_ambiguous and (query.category in {"table_one_page", "table_multi_page"} or bool(gold_table_group_ids)))
        is_gold_non_table = (not is_ambiguous) and not is_gold_table
        
        if is_ambiguous:
            stats["ambiguous_queries"] += 1
        else:
            stats["explicit_queries"] += 1
            if is_gold_table:
                stats["gold_table_queries"] += 1
            if is_gold_non_table:
                stats["gold_non_table_queries"] += 1

        hybrid_chunks = [map_search_hit(hit, rank=r) for r, hit in enumerate(hybrid_hits, 1)]
        documents = [chunk.content for chunk in hybrid_chunks]

        # E1 (H1) Pipeline (Cohere Rerank)
        stats["cohere_attempt_count"] += 1
        t0_cohere = perf_counter()
        
        rerank_result = None
        cohere_error = None
        cohere_status = "success"
        cohere_failure_reason = None
        cohere_retry_count = 0
        cohere_rate_limit_wait_ms = 0.0
        cohere_retry_wait_ms = 0.0
        
        try:
            rerank_result = reranker.rerank(
                query=query.question,
                documents=documents
            )
        except CohereRerankError as exc:
            cohere_error = exc
            cohere_status = "error"
            cohere_failure_reason = str(exc)
            cohere_retry_count = exc.retry_count
            cohere_rate_limit_wait_ms = exc.rate_limit_wait_ms
            cohere_retry_wait_ms = exc.retry_wait_ms
        except Exception as exc:
            cohere_error = exc
            cohere_status = "error"
            cohere_failure_reason = str(exc)
            
        cohere_wall_ms = (perf_counter() - t0_cohere) * 1000.0
        cohere_api_ms = rerank_result.cohere_api_latency_ms if rerank_result else 0.0
        if rerank_result:
            cohere_retry_count = rerank_result.retry_count
            cohere_rate_limit_wait_ms = rerank_result.rate_limit_wait_ms
            cohere_retry_wait_ms = rerank_result.retry_wait_ms
        latencies["cohere_wall_ms"].append(cohere_wall_ms)
        latencies["cohere_api_ms"].append(cohere_api_ms)
        latencies["cohere_rate_limit_wait_ms"].append(cohere_rate_limit_wait_ms)
        latencies["cohere_retry_wait_ms"].append(cohere_retry_wait_ms)
        
        if rerank_result:
            stats["cohere_success_count"] += 1
            
            # Reconstruct H1 ranked hits
            h1_ranked_list = []
            rerank_scores = []
            rank_changes = []
            
            for rank_1_idx, item in enumerate(rerank_result.items):
                base_chunk = hybrid_chunks[item.index]
                h1_ranked_list.append(
                    RankedHit(
                        chunk_id=base_chunk.chunk_id,
                        score=item.relevance_score,
                        table_group_id=base_chunk.table_group_id
                    )
                )
                rerank_scores.append(item.relevance_score)
                # base_chunk.rank is 1-indexed, rank_1_idx is 0-indexed -> rank is rank_1_idx + 1
                rank_change = base_chunk.rank - (rank_1_idx + 1)
                rank_changes.append({
                    "chunk_id": base_chunk.chunk_id,
                    "base_rank": base_chunk.rank,
                    "cohere_rank": rank_1_idx + 1,
                    "change": rank_change
                })
                
                stats["sum_abs_rank_change"] += abs(rank_change)
                stats["rank_change_denominator"] += 1
                
            h1_ranked = tuple(h1_ranked_list)
            
            # Calculate top changed rates
            base_top1_id = hybrid_chunks[0].chunk_id if hybrid_chunks else None
            base_top3_ids = {c.chunk_id for c in hybrid_chunks[:3]}
            base_top5_ids = {c.chunk_id for c in hybrid_chunks[:5]}
            
            h1_top1_id = h1_ranked[0].chunk_id if h1_ranked else None
            h1_top3_ids = {c.chunk_id for c in h1_ranked[:3]}
            h1_top5_ids = {c.chunk_id for c in h1_ranked[:5]}
            
            if base_top1_id != h1_top1_id:
                stats["top1_changed_count"] += 1
            if base_top3_ids != h1_top3_ids:
                stats["top3_changed_count"] += 1
            if base_top5_ids != h1_top5_ids:
                stats["top5_changed_count"] += 1
                
        else:
            stats["cohere_failure_count"] += 1
            stats["cohere_fallback_count"] += 1
            
            # Fallback to H0
            h1_ranked = h0_ranked
            
        h1_total_ms = hybrid_latency_ms + cohere_wall_ms
        latencies["total_h1_ms"].append(h1_total_ms)
        
        h1_eval = evaluate_query(query=query, hits=h1_ranked, latency_ms=h1_total_ms)
        evaluations_h1.append(h1_eval)
        
        # Determine direct relevance movement separately from query-level metric outcome.
        # Promotion/demotion means a gold-relevant chunk (or gold table group) crosses
        # the evaluated top-K boundary; it must not be inferred from MRR/Recall deltas.
        h0_top10_ids = {hit.chunk_id for hit in h0_ranked[:10]}
        h1_top10_ids = {hit.chunk_id for hit in h1_ranked[:10]}
        h0_relevant_top10 = h0_top10_ids & gold_relevant_chunk_ids
        h1_relevant_top10 = h1_top10_ids & gold_relevant_chunk_ids
        direct_chunk_promotion = bool(h1_relevant_top10 - h0_relevant_top10)
        direct_chunk_demotion = bool(h0_relevant_top10 - h1_relevant_top10)

        h0_table_top10 = {
            hit.table_group_id for hit in h0_ranked[:10]
            if hit.table_group_id is not None
        }
        h1_table_top10 = {
            hit.table_group_id for hit in h1_ranked[:10]
            if hit.table_group_id is not None
        }
        direct_group_promotion = bool(
            gold_table_group_ids & (h1_table_top10 - h0_table_top10)
        )
        direct_group_demotion = bool(
            gold_table_group_ids & (h0_table_top10 - h1_table_top10)
        )
        direct_promotion = direct_chunk_promotion or direct_group_promotion
        direct_demotion = direct_chunk_demotion or direct_group_demotion

        # Determine outcomes and C1-C6
        outcome_api_failure = cohere_error is not None
        outcome_fallback = cohere_error is not None
        outcome_improvement = False
        outcome_regression = False
        outcome_no_effect = False
        
        error_class = None
        
        h0_recall_10 = recall_at(h0_eval, 10)
        h1_recall_10 = recall_at(h1_eval, 10)
        h0_mrr = h0_eval.reciprocal_rank
        h1_mrr = h1_eval.reciprocal_rank
        
        if outcome_fallback:
            error_class = "C5"
            stats["c5_api_failure"] += 1
        else:
            if direct_promotion:
                stats["relevant_promotion_count"] += 1
            if direct_demotion:
                stats["relevant_demotion_count"] += 1

            if h1_recall_10 > h0_recall_10 or h1_mrr > h0_mrr or h1_eval.ndcg_at_10 > h0_eval.ndcg_at_10:
                outcome_improvement = True
                error_class = "C1" if direct_promotion else "C2"
                if error_class == "C1":
                    stats["c1_correct_promotion"] += 1
                else:
                    stats["c2_correct_reorder_no_metric_change"] += 1
            elif h1_recall_10 < h0_recall_10 or h1_mrr < h0_mrr or h1_eval.ndcg_at_10 < h0_eval.ndcg_at_10:
                outcome_regression = True
                stats["regression_count"] += 1
                error_class = "C3"
                stats["c3_harmful_demotion"] += 1
            else:
                outcome_no_effect = True
                stats["no_effect_count"] += 1
                
                # Further classification
                if h0_recall_10 == 0.0 and h1_recall_10 == 0.0:
                    # C4 chỉ áp dụng cho answerable query bị Hybrid miss relevant evidence.
                    if not query.is_answerable:
                        error_class = "C2"
                        stats["negative_no_effect_count"] += 1
                        stats["c2_correct_reorder_no_metric_change"] += 1
                    elif any(c.chunk_id in gold_relevant_chunk_ids for c in hybrid_chunks):
                        if is_gold_table:
                            error_class = "C6"
                            stats["c6_table_specific_failure"] += 1
                        else:
                            # Not improved despite being in pool, wait C3 is demotion.
                            # C2 is correct reorder but no metric change. Wait, if metric is 0, no relevant item in top K.
                            # Let's say C2.
                            error_class = "C2"
                            stats["c2_correct_reorder_no_metric_change"] += 1
                    else:
                        error_class = "C4"
                        stats["c4_hybrid_miss"] += 1
                else:
                    # No evaluated quality metric changed.
                    error_class = "C2"
                    stats["c2_correct_reorder_no_metric_change"] += 1

        
        q_artifact = {
            "query_id": query.query_id,
            "question": query.question,
            "gold_category": query.category,
            "gold_relevant_chunk_ids": list(gold_relevant_chunk_ids),
            "gold_table_group_ids": list(gold_table_group_ids),
            "hybrid": {
                "candidate_chunk_ids": [c.chunk_id for c in hybrid_chunks],
                "candidate_ranks": [c.rank for c in hybrid_chunks],
                "candidate_scores": [c.score for c in hybrid_chunks],
            },
            "cohere": {
                "triggered": rerank_result is not None,
                "model": args.cohere_model,
                "input_count": len(documents),
                "output_k": args.cohere_k,
                "ranked_chunk_ids": [c.chunk_id for c in h1_ranked] if rerank_result else [],
                "rerank_scores": rerank_scores if rerank_result else [],
                "rank_changes": rank_changes if rerank_result else [],
                "direct_relevance_movement": {
                    "chunk_promotion": direct_chunk_promotion,
                    "chunk_demotion": direct_chunk_demotion,
                    "table_group_promotion": direct_group_promotion,
                    "table_group_demotion": direct_group_demotion,
                },
                "wall_latency_ms": cohere_wall_ms,
                "api_latency_ms": cohere_api_ms,
                "rate_limit_wait_ms": cohere_rate_limit_wait_ms,
                "retry_wait_ms": cohere_retry_wait_ms,
                "retry_count": cohere_retry_count,
                "status": cohere_status,
                "failure_reason": cohere_failure_reason,
            },
            "H0": {
                "recall@1": recall_at(h0_eval, 1),
                "recall@3": recall_at(h0_eval, 3),
                "recall@5": recall_at(h0_eval, 5),
                "recall@10": recall_at(h0_eval, 10),
                "mrr@10": h0_eval.reciprocal_rank,
                "ndcg@10": h0_eval.ndcg_at_10,
                "table_group_hit@10": table_group_hit_at(h0_eval, 10),
            },
            "H1": {
                "recall@1": recall_at(h1_eval, 1),
                "recall@3": recall_at(h1_eval, 3),
                "recall@5": recall_at(h1_eval, 5),
                "recall@10": recall_at(h1_eval, 10),
                "mrr@10": h1_eval.reciprocal_rank,
                "ndcg@10": h1_eval.ndcg_at_10,
                "table_group_hit@10": table_group_hit_at(h1_eval, 10),
            },
            "delta": {
                "recall@1": recall_at(h1_eval, 1) - recall_at(h0_eval, 1),
                "recall@3": recall_at(h1_eval, 3) - recall_at(h0_eval, 3),
                "recall@5": recall_at(h1_eval, 5) - recall_at(h0_eval, 5),
                "recall@10": recall_at(h1_eval, 10) - recall_at(h0_eval, 10),
                "mrr@10": h1_eval.reciprocal_rank - h0_eval.reciprocal_rank,
                "ndcg@10": h1_eval.ndcg_at_10 - h0_eval.ndcg_at_10,
                "table_group_hit@10": table_group_hit_at(h1_eval, 10) - table_group_hit_at(h0_eval, 10),
            },
            "latency": {
                "hybrid_ms": hybrid_latency_ms,
                "cohere_wall_ms": cohere_wall_ms,
                "cohere_api_ms": cohere_api_ms,
                "total_h0_ms": hybrid_latency_ms,
                "total_h1_ms": h1_total_ms,
                "added_latency_ms": h1_total_ms - hybrid_latency_ms,
            },
            "outcome": {
                "improvement": outcome_improvement,
                "no_effect": outcome_no_effect,
                "regression": outcome_regression,
                "api_failure": outcome_api_failure,
                "fallback": outcome_fallback,
                "error_class_c1_c6": error_class,
            }
        }
        per_query_artifacts.append(q_artifact)
                
        print(f"[{index}/{len(dataset.queries)}] QID: {query.query_id} | Status: {cohere_status}")

    h0_metrics = grouped_metrics(evaluations_h0) if evaluations_h0 else {}
    h1_metrics = grouped_metrics(evaluations_h1) if evaluations_h1 else {}
    h1_minus_h0 = compute_metric_diff(h1_metrics, h0_metrics)

    table_categories = {"table_one_page", "table_multi_page"}
    h0_table_metrics = grouped_metrics(
        [e for e in evaluations_h0 if e.category in table_categories]
    )
    h1_table_metrics = grouped_metrics(
        [e for e in evaluations_h1 if e.category in table_categories]
    )
    h1_minus_h0_table = compute_metric_diff(h1_table_metrics, h0_table_metrics) if h1_table_metrics else {}

    num_total = max(1, stats["total_queries"])
    num_reranked = max(1, stats["cohere_success_count"])
    num_denom = max(1, stats["rank_change_denominator"])
    num_attempted = max(1, stats["cohere_attempt_count"])

    # Summary
    summary = {
        "total_queries": stats["total_queries"],
        "ambiguous_queries": stats["ambiguous_queries"],
        "explicit_queries": stats["explicit_queries"],
        "gold_table_queries": stats["gold_table_queries"],
        "gold_non_table_queries": stats["gold_non_table_queries"],
        
        "cohere_attempt_count": stats["cohere_attempt_count"],
        "cohere_success_count": stats["cohere_success_count"],
        "cohere_failure_count": stats["cohere_failure_count"],
        "cohere_failure_rate": stats["cohere_failure_count"] / num_attempted,
        "cohere_fallback_count": stats["cohere_fallback_count"],
        
        "rerank_trigger_rate": stats["cohere_attempt_count"] / num_attempted,
        "rerank_success_rate": stats["cohere_success_count"] / num_attempted,
        "rerank_failure_rate": stats["cohere_failure_count"] / num_attempted,
        
        "top1_changed_rate": stats["top1_changed_count"] / num_reranked,
        "top3_changed_rate": stats["top3_changed_count"] / num_reranked,
        "top5_changed_rate": stats["top5_changed_count"] / num_reranked,
        "mean_abs_rank_change": stats["sum_abs_rank_change"] / num_denom,
        
        "relevant_promotion_count": stats["relevant_promotion_count"],
        "relevant_demotion_count": stats["relevant_demotion_count"],
        "relevant_promotion_rate_on_success": stats["relevant_promotion_count"] / num_reranked,
        "relevant_demotion_rate_on_success": stats["relevant_demotion_count"] / num_reranked,
        "no_effect_count": stats["no_effect_count"],
        "regression_count": stats["regression_count"],
        
        "error_analysis_c1_c6": {
            "c1_correct_promotion": stats["c1_correct_promotion"],
            "c2_correct_reorder_no_metric_change": stats["c2_correct_reorder_no_metric_change"],
            "c3_harmful_demotion": stats["c3_harmful_demotion"],
            "c4_hybrid_miss": stats["c4_hybrid_miss"],
            "c5_api_failure": stats["c5_api_failure"],
            "c6_table_specific_failure": stats["c6_table_specific_failure"],
        },
        
        "H0_metrics": h0_metrics,
        "H1_metrics": h1_metrics,
        "H1_minus_H0": h1_minus_h0,
        
        "H0_table_metrics": h0_table_metrics,
        "H1_table_metrics": h1_table_metrics,
        "H1_minus_H0_table": h1_minus_h0_table,
        
        "latency": {
            "Hybrid_latency": latency_stats(latencies["hybrid_ms"]),
            "Cohere_wall_latency": latency_stats(latencies["cohere_wall_ms"]),
            "Cohere_api_latency": latency_stats(latencies["cohere_api_ms"]),
            "Cohere_rate_limit_wait": latency_stats(latencies["cohere_rate_limit_wait_ms"]),
            "Cohere_retry_wait": latency_stats(latencies["cohere_retry_wait_ms"]),
            "Total_H0_latency": latency_stats(latencies["total_h0_ms"]),
            "Total_H1_latency": latency_stats(latencies["total_h1_ms"]),
            "Added_latency": latency_stats([h1 - h0 for h1, h0 in zip(latencies["total_h1_ms"], latencies["total_h0_ms"])]),
        }
    }

    report = {
        "report_name": REPORT_NAME,
        "schema_version": REPORT_SCHEMA_VERSION,
        "created_at": utc_now(),
        "summary": summary,
        "per_query": per_query_artifacts,
    }

    atomic_write_json(args.output, report)
    print("\nPhase 6 Cohere Rerank Benchmark hoàn tất")
    print(f"H0 Recall@10: {h0_metrics.get('overall', {}).get('recall_at_10', 0):.4f} -> H1 Recall@10: {h1_metrics.get('overall', {}).get('recall_at_10', 0):.4f}")
    print(f"H0 nDCG@10  : {h0_metrics.get('overall', {}).get('ndcg_at_10', 0):.4f} -> H1 nDCG@10  : {h1_metrics.get('overall', {}).get('ndcg_at_10', 0):.4f}")
    print(f"Rerank Success: {stats['cohere_success_count']} | Failures: {stats['cohere_failure_count']}")
    print(f"Improvements: {stats['relevant_promotion_count']} | Regressions: {stats['regression_count']}")
    print(f"Report lưu tại: {args.output.resolve()}")
    
    return report

def main() -> int:
    args = parse_args()
    run(args)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
