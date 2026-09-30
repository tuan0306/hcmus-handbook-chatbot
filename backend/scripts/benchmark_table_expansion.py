"""Benchmark Phase 5: Existing Table Expansion (E0 vs E1)."""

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
from src.retrieval.detection.table_detector import TableDetector
from src.retrieval.selection.table_seed_selector import TableSeedSelector
from src.retrieval.expansion.table_expander import TableSiblingExpander, ExpansionSource

REPORT_SCHEMA_VERSION = "1.0.0"
REPORT_NAME = "hcmus-handbook-phase5-table-expansion-benchmark"
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"

DEFAULT_QUERY_VECTORS = EVALUATION_DIR / "query_embeddings.npz"
DEFAULT_QUERY_METADATA = EVALUATION_DIR / "query_embeddings.meta.json"
DEFAULT_OUTPUT = EVALUATION_DIR / "table_expansion_60.json"
DEFAULT_A0_REPORT = EVALUATION_DIR / "dense_retrieval_a0.json"

DEFAULT_DENSE_PREFETCH = 30
DEFAULT_SPARSE_PREFETCH = 20
DEFAULT_CANDIDATE_K = 30
DEFAULT_RRF_K = 3
DEFAULT_DENSE_RRF_WEIGHT = 1.0
DEFAULT_SPARSE_RRF_WEIGHT = 0.45
DEFAULT_SPARSE_PREPROCESSOR = 'vietnamese-segmented'

class HybridResultWrapper:
    def __init__(self, query: str, hits: Sequence[RetrievedChunk]):
        self._query = query
        self._hits = hits
    @property
    def query(self) -> str: return self._query
    @property
    def hits(self) -> Sequence[RetrievedChunk]: return self._hits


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
    parser.add_argument("--cloud-inference", action="store_true")

    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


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


def derive_oracle_seeds(
    hybrid_chunks: Sequence[RetrievedChunk],
    gold_group_ids: set[str],
) -> tuple[RetrievedChunk, ...]:
    """Tạo seed oracle từ gold group chỉ cho E2 diagnostic.

    Mỗi gold group lấy candidate base có rank nhỏ nhất. Hàm này tuyệt đối không
    được gọi trong E1 production path.
    """
    seeds: list[RetrievedChunk] = []
    seen_groups: set[str] = set()
    for chunk in hybrid_chunks:
        group_id = chunk.table_group_id
        if group_id not in gold_group_ids or group_id in seen_groups:
            continue
        if not (chunk.is_table or chunk.is_table_continuation):
            continue
        seen_groups.add(group_id)
        seeds.append(chunk)
        if len(seeds) >= 3:
            break
    return tuple(seeds)


def run(args: argparse.Namespace) -> dict[str, Any] | None:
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

    store = QdrantVectorStore(
        contract=contract,
        connection=QdrantConnectionConfig(
            url=args.qdrant_url,
            api_key=args.qdrant_api_key,
            timeout_seconds=args.qdrant_timeout,
            cloud_inference=args.cloud_inference,
        ),
    )

    detector = TableDetector()
    seed_selector = TableSeedSelector()
    expander = TableSiblingExpander(vector_store=store)

    evaluations_h0: list[QueryEvaluation] = []
    evaluations_h1: list[QueryEvaluation] = []
    
    stats = {
        "total_queries": len(dataset.queries),
        "ambiguous_queries": 0,
        "explicit_queries": 0,
        "gold_table_queries": 0,
        "gold_non_table_queries": 0,
        
        "expansion_triggered_count": 0,
        "added_sibling_queries_count": 0,
        "total_added_siblings": 0,
        "total_promoted_siblings": 0,
        
        "expansion_improvements": 0,
        "expansion_successes": 0,
        "expansion_no_effects": 0,
        "expansion_regressions": 0,
        "expansion_failures": 0,
        "detector_fn_count": 0,
        "selector_no_seed_count": 0,
        "selector_wrong_group_count": 0,
        "selector_suboptimal_seed_count": 0,
        "s4_no_improvement_count": 0,
    }

    evaluations_e2: list[QueryEvaluation] = []

    print(f"\n[Phase 5] Đang đánh giá Benchmark E0 vs E1 (Table Expansion) cho {len(dataset.queries)} queries...")
    
    latencies = {
        "hybrid_ms": [],
        "detector_ms": [],
        "selector_ms": [],
        "expansion_ms": [],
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

        # E1 (H1) Pipeline (Phase 5 expansion)
        hybrid_chunks = [map_search_hit(hit, rank=r) for r, hit in enumerate(hybrid_hits, 1)]
        
        t0 = perf_counter()
        detection = detector.detect(query.question, hybrid_chunks)
        det_lat = (perf_counter() - t0) * 1000.0
        latencies["detector_ms"].append(det_lat)
        
        t0 = perf_counter()
        selection = seed_selector.select(query.question, hybrid_chunks, detection)
        sel_lat = (perf_counter() - t0) * 1000.0
        latencies["selector_ms"].append(sel_lat)

        t0 = perf_counter()
        exp_stats = None
        added_sibling_chunk_ids = []
        if selection.selected_seeds:
            wrapper = HybridResultWrapper(query.question, hybrid_chunks)
            expansion_result = expander.expand(
                wrapper, 
                production_seeds=[s.chunk for s in selection.selected_seeds]
            )
            h1_chunks = [cand.chunk for cand in expansion_result.candidates]
            exp_stats = expansion_result.stats
            
            for cand in expansion_result.candidates:
                if cand.source in (ExpansionSource.TABLE_SIBLING, ExpansionSource.BASE_AND_TABLE_SIBLING):
                    # For tracking added siblings: those not in BASE source
                    if cand.source == ExpansionSource.TABLE_SIBLING:
                        added_sibling_chunk_ids.append(cand.chunk.chunk_id)
        else:
            h1_chunks = hybrid_chunks
        exp_lat = (perf_counter() - t0) * 1000.0
        latencies["expansion_ms"].append(exp_lat)
        
        h1_total_ms = hybrid_latency_ms + det_lat + sel_lat + exp_lat
        latencies["total_h1_ms"].append(h1_total_ms)
        
        # Convert H1 back to evaluate
        h1_ranked = [RankedHit(chunk_id=c.chunk_id, score=c.score or 0.0, table_group_id=c.table_group_id) for c in h1_chunks]
        h1_eval = evaluate_query(query=query, hits=tuple(h1_ranked), latency_ms=h1_total_ms)
        evaluations_h1.append(h1_eval)

        # E2: oracle-group diagnostic. Gold is introduced only here, after H0/H1
        # production evaluation, and never enters detector/selector/production E1.
        e2_eval = None
        e2_triggered = False
        e2_expansion_ms = 0.0
        if is_gold_table and gold_table_group_ids:
            oracle_seeds = derive_oracle_seeds(hybrid_chunks, gold_table_group_ids)
            if oracle_seeds:
                t0_e2 = perf_counter()
                oracle_result = expander.expand(
                    HybridResultWrapper(query.question, hybrid_chunks),
                    production_seeds=oracle_seeds,
                )
                e2_expansion_ms = (perf_counter() - t0_e2) * 1000.0
                e2_ranked = tuple(
                    RankedHit(
                        chunk_id=c.chunk.chunk_id,
                        score=c.chunk.score or 0.0,
                        table_group_id=c.chunk.table_group_id,
                    )
                    for c in oracle_result.candidates
                )
                e2_total_ms = hybrid_latency_ms + e2_expansion_ms
                e2_eval = evaluate_query(
                    query=query,
                    hits=e2_ranked,
                    latency_ms=e2_total_ms,
                )
                evaluations_e2.append(e2_eval)
                e2_triggered = True

        # Determine outcomes
        triggered = exp_stats is not None
        outcome_no_expansion = not triggered
        outcome_expansion_improvement = False
        outcome_expansion_no_effect = False
        outcome_expansion_regression = False
        outcome_expansion_failure = exp_stats is not None and exp_stats.failed_group_count > 0
        expansion_success = False
        
        error_class_s1_s5 = None
        selected_group_ids = set(selection.selected_group_ids)
        correct_group_selected = bool(is_gold_table and selected_group_ids & gold_table_group_ids)

        # Attribute upstream errors independently from whether H1 happened to improve.
        # This avoids hiding Detector/Selector problems behind an expansion metric.
        if is_gold_table:
            if not detection.is_table_related:
                stats["detector_fn_count"] += 1
                error_class_s1_s5 = "S3_detector_fn"
            elif not selection.selected_seeds:
                stats["selector_no_seed_count"] += 1
                error_class_s1_s5 = "S3_selector_no_seed"
            elif not correct_group_selected:
                stats["selector_wrong_group_count"] += 1
                error_class_s1_s5 = "S2"
            else:
                # Selector's contract chooses the best-ranked candidate per group.
                # S1 is therefore explicitly checked rather than guessed.
                best_gold_rank = min(
                    (
                        chunk.rank
                        for chunk in hybrid_chunks
                        if chunk.table_group_id in gold_table_group_ids
                        and (chunk.is_table or chunk.is_table_continuation)
                    ),
                    default=None,
                )
                selected_gold_ranks = [
                    seed.rank
                    for seed in selection.selected_seeds
                    if seed.table_group_id in gold_table_group_ids
                ]
                if best_gold_rank is not None and selected_gold_ranks and min(selected_gold_ranks) > best_gold_rank:
                    stats["selector_suboptimal_seed_count"] += 1
                    error_class_s1_s5 = "S1"

        if triggered:
            stats["expansion_triggered_count"] += 1
            stats["total_added_siblings"] += exp_stats.added_sibling_count
            stats["total_promoted_siblings"] += exp_stats.promoted_base_sibling_count
            if exp_stats.added_sibling_count > 0:
                stats["added_sibling_queries_count"] += 1

            if exp_stats.failed_group_count > 0:
                stats["expansion_failures"] += 1

            h0_recall = recall_at(h0_eval, 10)
            h1_recall = recall_at(h1_eval, 10)
            h0_mrr = h0_eval.reciprocal_rank
            h1_mrr = h1_eval.reciprocal_rank

            # Expansion success follows the Phase 5 definition: H0 misses at @10,
            # while H1 brings a relevant result into @10.
            expansion_success = (
                h0_recall == 0.0 and h1_recall > 0.0
            )
            if expansion_success:
                stats["expansion_successes"] += 1

            if h1_recall > h0_recall or h1_mrr > h0_mrr:
                outcome_expansion_improvement = True
                stats["expansion_improvements"] += 1
            elif h1_recall < h0_recall or h1_mrr < h0_mrr:
                outcome_expansion_regression = True
                stats["expansion_regressions"] += 1
                if error_class_s1_s5 is None:
                    error_class_s1_s5 = "S5"
            else:
                outcome_expansion_no_effect = True
                stats["expansion_no_effects"] += 1
                if correct_group_selected and error_class_s1_s5 is None:
                    stats["s4_no_improvement_count"] += 1
                    error_class_s1_s5 = "S4"
        else:
            if is_gold_table and error_class_s1_s5 is None:
                # No seed despite no upstream attribution should be treated as S3.
                stats["selector_no_seed_count"] += 1
                error_class_s1_s5 = "S3_selector_no_seed"
        
        q_artifact = {
            "query_id": query.query_id,
            "question": query.question,
            "gold_category": query.category,
            "gold_relevant_chunk_ids": list(gold_relevant_chunk_ids),
            "gold_table_group_ids": list(gold_table_group_ids),
            "detector": {
                "is_table_related": detection.is_table_related,
                "confidence": detection.confidence,
            },
            "selector": {
                "selected_group_ids": list(selection.selected_group_ids),
                "selected_seed_chunk_ids": [s.chunk_id for s in selection.selected_seeds],
            },
            "expansion": {
                "triggered": triggered,
                "seed_group_count": exp_stats.seed_group_count if exp_stats else 0,
                "seed_chunk_ids": list(exp_stats.seed_chunk_ids) if exp_stats else [],
                "expanded_group_ids": list(exp_stats.seed_group_ids) if exp_stats else [],
                "added_sibling_chunk_ids": added_sibling_chunk_ids,
                "added_sibling_count": exp_stats.added_sibling_count if exp_stats else 0,
                "promoted_base_sibling_count": exp_stats.promoted_base_sibling_count if exp_stats else 0,
                "duplicate_count": exp_stats.duplicate_count if exp_stats else 0,
                "skipped_by_sibling_budget": exp_stats.skipped_by_sibling_budget if exp_stats else 0,
                "skipped_by_total_budget": exp_stats.skipped_by_total_budget if exp_stats else 0,
                "failed_group_ids": list(exp_stats.failed_group_ids) if exp_stats else [],
                "failure_reason": "sibling_lookup_failed" if exp_stats and exp_stats.failed_group_ids else None,
            },
            "E2_oracle": {
                "triggered": e2_triggered,
                "recall@1": recall_at(e2_eval, 1) if e2_eval else None,
                "recall@3": recall_at(e2_eval, 3) if e2_eval else None,
                "recall@5": recall_at(e2_eval, 5) if e2_eval else None,
                "recall@10": recall_at(e2_eval, 10) if e2_eval else None,
                "mrr@10": e2_eval.reciprocal_rank if e2_eval else None,
                "ndcg@10": e2_eval.ndcg_at_10 if e2_eval else None,
                "expansion_ms": e2_expansion_ms,
            },
            "H0": {
                "retrieved_chunk_ids": [h.chunk_id for h in h0_ranked],
                "recall@1": recall_at(h0_eval, 1),
                "recall@3": recall_at(h0_eval, 3),
                "recall@5": recall_at(h0_eval, 5),
                "recall@10": recall_at(h0_eval, 10),
                "mrr@10": h0_eval.reciprocal_rank,
                "ndcg@10": h0_eval.ndcg_at_10,
                "table_group_hit@10": table_group_hit_at(h0_eval, 10),
            },
            "H1": {
                "retrieved_chunk_ids": [h.chunk_id for h in h1_ranked],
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
            },
            "latency": {
                "hybrid_ms": hybrid_latency_ms,
                "detector_ms": det_lat,
                "selector_ms": sel_lat,
                "expansion_ms": exp_lat,
                "total_h0_ms": hybrid_latency_ms,
                "total_h1_ms": h1_total_ms,
            },
            "outcome": {
                "no_expansion": outcome_no_expansion,
                "expansion_success": expansion_success,
                "expansion_improvement": outcome_expansion_improvement,
                "expansion_no_effect": outcome_expansion_no_effect,
                "expansion_regression": outcome_expansion_regression,
                "expansion_failure": outcome_expansion_failure,
                "error_class_s1_s5": error_class_s1_s5,
            }
        }
        per_query_artifacts.append(q_artifact)
                
        print(f"[{index}/{len(dataset.queries)}] QID: {query.query_id} | Expanded: {triggered}")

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
    e2_metrics = grouped_metrics(evaluations_e2) if evaluations_e2 else {}
    e2_vs_h0_table = compute_metric_diff(e2_metrics, h0_table_metrics) if e2_metrics else {}

    num_total = max(1, stats["total_queries"])
    num_triggered = max(1, stats["expansion_triggered_count"])
    num_gold_table = max(1, stats["gold_table_queries"])

    # Summary

    summary = {
        "total_queries": stats["total_queries"],
        "ambiguous_queries": stats["ambiguous_queries"],
        "explicit_queries": stats["explicit_queries"],
        "gold_table_queries": stats["gold_table_queries"],
        "gold_non_table_queries": stats["gold_non_table_queries"],
        
        "expansion_trigger_rate": stats["expansion_triggered_count"] / num_total,
        "added_sibling_rate": stats["added_sibling_queries_count"] / num_total,
        "mean_added_siblings_all": stats["total_added_siblings"] / num_total,
        "mean_added_siblings_on_triggered": stats["total_added_siblings"] / num_triggered if stats["expansion_triggered_count"] > 0 else 0.0,
        "mean_promoted_base_siblings_on_triggered": stats["total_promoted_siblings"] / num_triggered if stats["expansion_triggered_count"] > 0 else 0.0,
        "promotion_rate_all": stats["total_promoted_siblings"] / num_total,
        
        "expansion_improvements": stats["expansion_improvements"],
        "expansion_successes": stats["expansion_successes"],
        "expansion_success_rate_on_triggered": stats["expansion_successes"] / num_triggered if stats["expansion_triggered_count"] else 0.0,
        "expansion_no_effects": stats["expansion_no_effects"],
        "expansion_regressions": stats["expansion_regressions"],
        "expansion_failures": stats["expansion_failures"],
        "failure_rate_on_triggered": stats["expansion_failures"] / num_triggered if stats["expansion_triggered_count"] else 0.0,
        "error_attribution": {
            "detector_fn_count": stats["detector_fn_count"],
            "selector_no_seed_count": stats["selector_no_seed_count"],
            "selector_wrong_group_count": stats["selector_wrong_group_count"],
            "selector_suboptimal_seed_count": stats["selector_suboptimal_seed_count"],
            "s4_no_improvement_count": stats["s4_no_improvement_count"],
        },
        "H0_metrics": h0_metrics,
        "H1_metrics": h1_metrics,
        "H1_minus_H0": h1_minus_h0,
        "H0_table_metrics": h0_table_metrics,
        "H1_table_metrics": h1_table_metrics,
        "H1_minus_H0_table": compute_metric_diff(h1_table_metrics, h0_table_metrics),
        "E2_oracle_metrics": e2_metrics,
        "E2_vs_H0_same_table_population": e2_vs_h0_table,
        "latency": {
            "Hybrid_latency": latency_stats(latencies["hybrid_ms"]),
            "Detector_latency": latency_stats(latencies["detector_ms"]),
            "Seed_selector_latency": latency_stats(latencies["selector_ms"]),
            "Expansion_latency": latency_stats(latencies["expansion_ms"]),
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
    print("\nPhase 5 Table Expansion Benchmark hoàn tất")
    print(f"H0 Recall@10: {h0_metrics.get('overall', {}).get('recall_at_10', 0):.4f} -> H1 Recall@10: {h1_metrics.get('overall', {}).get('recall_at_10', 0):.4f}")
    print(f"H0 nDCG@10  : {h0_metrics.get('overall', {}).get('ndcg_at_10', 0):.4f} -> H1 nDCG@10  : {h1_metrics.get('overall', {}).get('ndcg_at_10', 0):.4f}")
    print(f"Expansion Trigger Rate: {summary['expansion_trigger_rate']:.4f}")
    print(f"Improvements: {summary['expansion_improvements']} | Regressions: {summary['expansion_regressions']}")
    print(f"Report lưu tại: {args.output.resolve()}")
    
    return report

def main() -> int:
    args = parse_args()
    run(args)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
