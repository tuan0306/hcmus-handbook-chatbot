"""Benchmark Phase 6: E3 - Hybrid + Table Expansion + Cohere Rerank."""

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
from src.retrieval.reranking.cohere_reranker import CohereReranker, CohereRerankerConfig, CohereRerankError

REPORT_SCHEMA_VERSION = "1.0.0"
REPORT_NAME = "hcmus-handbook-phase6-e3-expansion-cohere-benchmark"
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"

DEFAULT_QUERY_VECTORS = EVALUATION_DIR / "query_embeddings.npz"
DEFAULT_QUERY_METADATA = EVALUATION_DIR / "query_embeddings.meta.json"
DEFAULT_OUTPUT = EVALUATION_DIR / "table_expansion_cohere_60.json"

DEFAULT_DENSE_PREFETCH = 30
DEFAULT_SPARSE_PREFETCH = 20
DEFAULT_CANDIDATE_K = 30
DEFAULT_COHERE_K = 10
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


def compute_metric_diff(h_target: Mapping[str, Any], h_base: Mapping[str, Any]) -> dict[str, Any]:
    """Tính Target - Base cho toàn bộ nhóm metric số."""
    diff: dict[str, Any] = {}
    for cat in h_target:
        if cat not in h_base:
            continue
        diff[cat] = {}
        for metric, value_target in h_target[cat].items():
            value_base = h_base[cat].get(metric)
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
            } and isinstance(value_target, (int, float)) and isinstance(value_base, (int, float)):
                diff[cat][metric] = value_target - value_base
    return diff


def recall_at(evaluation: QueryEvaluation, k: int) -> float:
    """Chuẩn hóa Recall@k từ QueryEvaluation."""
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
    """Tóm tắt latency bằng mean/p50/p95/max."""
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

    detector = TableDetector()
    seed_selector = TableSeedSelector()
    expander = TableSiblingExpander(vector_store=store)

    cohere_config = CohereRerankerConfig.from_environment(
        model=args.cohere_model,
        top_n=args.cohere_k,
    )
    reranker = CohereReranker(config=cohere_config)

    evaluations_h0: list[QueryEvaluation] = []
    evaluations_h1: list[QueryEvaluation] = []
    evaluations_h3: list[QueryEvaluation] = []
    
    stats = {
        "total_queries": len(dataset.queries),
        "ambiguous_queries": 0,
        "explicit_queries": 0,
        "gold_table_queries": 0,
        "gold_non_table_queries": 0,
        
        "expansion_triggered_count": 0,
        "expansion_added_sibling_count": 0,
        "expansion_promoted_base_sibling_count": 0,
        
        "cohere_attempt_count": 0,
        "cohere_success_count": 0,
        "cohere_failure_count": 0,
        "cohere_fallback_count": 0,
        
        "top1_changed_count": 0,
        "top3_changed_count": 0,
        "top5_changed_count": 0,
        
        "expansion_recovered_relevant_count": 0,
        "expansion_recovered_query_count": 0,
        "relevant_added_by_expansion_count": 0,
        "relevant_added_promoted_count": 0,
        "relevant_added_not_promoted_count": 0,
        "no_seed_count": 0,
        "cohere_promoted_existing_relevant_count": 0,
        "cohere_promoted_expanded_relevant_count": 0,
        "cohere_demoted_relevant_count": 0,
        "still_missed_after_expansion_count": 0,
        "still_missed_after_cohere_count": 0,
        
        "e3_c1": 0,
        "e3_c2": 0,
        "e3_c3": 0,
        "e3_c4": 0,
        "e3_c5": 0,
        "e3_c6": 0,
        "e3_c7": 0,
        "e3_c8": 0,
        
        "h3_success_count": 0,
        "h3_expansion_failure_count": 0,
        "h3_cohere_failure_count": 0,
        "h3_fallback_h0_count": 0,
        "h3_fallback_h1_count": 0,
    }

    print(f"\n[Phase 6 - E3] Đánh giá Hybrid + Table Expansion + Cohere Rerank cho {len(dataset.queries)} queries...")
    
    latencies = {
        "hybrid_ms": [],
        "detector_ms": [],
        "selector_ms": [],
        "expansion_ms": [],
        "cohere_wall_ms": [],
        "cohere_api_ms": [],
        "cohere_rate_limit_wait_ms": [],
        "cohere_retry_wait_ms": [],
        "total_h0_ms": [],
        "total_h1_ms": [],
        "total_h3_ms": [],
    }
    
    per_query_artifacts = []

    for index, query in enumerate(dataset.queries, start=1):
        dense_vector = query_id_to_vector[query.query_id]
        
        # H0: Hybrid Retrieval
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
        
        hybrid_chunks = [map_search_hit(hit, rank=r) for r, hit in enumerate(hybrid_hits, 1)]
        h0_ids = [c.chunk_id for c in hybrid_chunks]
        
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

        # H1: Detection -> Selection -> Expansion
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
        expansion_failure_reason = None
        
        if selection.selected_seeds:
            wrapper = HybridResultWrapper(query.question, hybrid_chunks)
            try:
                expansion_result = expander.expand(
                    wrapper, 
                    production_seeds=[s.chunk for s in selection.selected_seeds]
                )
                h1_chunks = [cand.chunk for cand in expansion_result.candidates]
                exp_stats = expansion_result.stats
                
                for cand in expansion_result.candidates:
                    if cand.source == ExpansionSource.TABLE_SIBLING:
                        added_sibling_chunk_ids.append(cand.chunk.chunk_id)

                if exp_stats.failed_group_count > 0:
                    # Production-equivalent E3 policy: any expansion lookup failure
                    # makes H1 invalid; do not pass a partial H1 pool to Cohere.
                    h1_chunks = hybrid_chunks
                    stats["h3_expansion_failure_count"] += 1
                    expansion_failure_reason = (
                        "Group lookup failed: "
                        + ", ".join(exp_stats.failed_group_ids)
                    )
                else:
                    stats["expansion_triggered_count"] += 1
                    stats["expansion_added_sibling_count"] += exp_stats.added_sibling_count
                    stats["expansion_promoted_base_sibling_count"] += exp_stats.promoted_base_sibling_count
            except Exception as e:
                # Hard expansion failure -> H0/H1 fallback baseline.
                h1_chunks = hybrid_chunks
                stats["h3_expansion_failure_count"] += 1
                expansion_failure_reason = str(e)
        else:
            h1_chunks = hybrid_chunks
            
        exp_lat = (perf_counter() - t0) * 1000.0
        latencies["expansion_ms"].append(exp_lat)
        
        h1_total_ms = hybrid_latency_ms + det_lat + sel_lat + exp_lat
        latencies["total_h1_ms"].append(h1_total_ms)
        
        h1_ranked = [RankedHit(chunk_id=c.chunk_id, score=c.score or 0.0, table_group_id=c.table_group_id) for c in h1_chunks]
        h1_eval = evaluate_query(query=query, hits=tuple(h1_ranked), latency_ms=h1_total_ms)
        evaluations_h1.append(h1_eval)
        
        h1_ids = [c.chunk_id for c in h1_chunks]

        # H3: Expansion (khi detector kích hoạt) -> Cohere.
        # E3 benchmark chủ đích chạy Cohere cho MỌI query.
        # Query non-table không có seed => H1 = H0, sau đó vẫn Cohere.
        rerank_result = None
        cohere_error = None
        cohere_status = "pending"
        cohere_failure_reason = None
        cohere_retry_count = 0
        cohere_rate_limit_wait_ms = 0.0
        cohere_retry_wait_ms = 0.0
        cohere_wall_ms = 0.0
        cohere_api_ms = 0.0
        rank_changes: list[dict[str, Any]] = []
        cohere_attempted = True
        documents = [chunk.content for chunk in h1_chunks]

        if cohere_attempted:
            stats["cohere_attempt_count"] += 1
            t0_cohere = perf_counter()
            try:
                rerank_result = reranker.rerank(
                    query=query.question,
                    documents=documents,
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
            cohere_api_ms = (
                rerank_result.cohere_api_latency_ms if rerank_result else 0.0
            )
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
            stats["h3_success_count"] += 1
            h3_ranked_list = []
            for rank_1_idx, item in enumerate(rerank_result.items):
                base_chunk = h1_chunks[item.index]
                h3_ranked_list.append(
                    RankedHit(
                        chunk_id=base_chunk.chunk_id,
                        score=item.relevance_score,
                        table_group_id=base_chunk.table_group_id,
                    )
                )
                rank_changes.append({
                    "chunk_id": base_chunk.chunk_id,
                    "h1_rank": item.index + 1,
                    "h3_rank": rank_1_idx + 1,
                    "change": (item.index + 1) - (rank_1_idx + 1),
                })
            h3_ranked = tuple(h3_ranked_list)

            h1_top1_id = h1_ranked[0].chunk_id if h1_ranked else None
            h1_top3_ids = {c.chunk_id for c in h1_ranked[:3]}
            h1_top5_ids = {c.chunk_id for c in h1_ranked[:5]}
            h3_top1_id = h3_ranked[0].chunk_id if h3_ranked else None
            h3_top3_ids = {c.chunk_id for c in h3_ranked[:3]}
            h3_top5_ids = {c.chunk_id for c in h3_ranked[:5]}
            stats["top1_changed_count"] += int(h1_top1_id != h3_top1_id)
            stats["top3_changed_count"] += int(h1_top3_ids != h3_top3_ids)
            stats["top5_changed_count"] += int(h1_top5_ids != h3_top5_ids)
        elif cohere_attempted:
            stats["cohere_failure_count"] += 1
            stats["h3_cohere_failure_count"] += 1
            stats["cohere_fallback_count"] += 1
            if expansion_failure_reason is not None:
                h3_ranked = h0_ranked
                stats["h3_fallback_h0_count"] += 1
            else:
                h3_ranked = h1_ranked
                stats["h3_fallback_h1_count"] += 1
        else:
            # Detector=False: E3 bypasses the Cohere branch.
            h3_ranked = h1_ranked

        h3_total_ms = h1_total_ms + cohere_wall_ms
        latencies["total_h3_ms"].append(h3_total_ms)

        h3_eval = evaluate_query(
            query=query,
            hits=tuple(h3_ranked),
            latency_ms=h3_total_ms,
        )
        evaluations_h3.append(h3_eval)

        h3_ids = [c.chunk_id for c in h3_ranked]

        # Attribution is computed only after retrieval/reranking.
        # A0 = relevant already present in H0 candidate pool.
        # A1 = relevant newly added by Expansion.
        # A2 = relevant already in H0/H1 pool but promoted by Cohere.
        # A3 = relevant still absent after Expansion.
        e3_c_class = None

        h0_pool_ids = set(h0_ids)
        h1_pool_ids = set(h1_ids)
        added_sibling_ids = set(added_sibling_chunk_ids)

        h0_rel_ranks = {
            h.chunk_id: i + 1
            for i, h in enumerate(h0_ranked[:10])
            if h.chunk_id in gold_relevant_chunk_ids
        }
        h1_rel_ranks = {
            h.chunk_id: i + 1
            for i, h in enumerate(h1_ranked[:10])
            if h.chunk_id in gold_relevant_chunk_ids
        }
        h3_rel_ranks = {
            h.chunk_id: i + 1
            for i, h in enumerate(h3_ranked[:10])
            if h.chunk_id in gold_relevant_chunk_ids
        }

        relevant_added_ids = gold_relevant_chunk_ids & added_sibling_ids
        relevant_added_promoted_ids = relevant_added_ids & set(h1_rel_ranks)
        relevant_added_not_promoted_ids = relevant_added_ids - relevant_added_promoted_ids

        promoted_existing_by_cohere = {
            chunk_id
            for chunk_id in gold_relevant_chunk_ids
            if chunk_id in h0_pool_ids
            and chunk_id not in h1_rel_ranks
            and chunk_id in h3_rel_ranks
        }
        promoted_expanded_by_cohere = {
            chunk_id
            for chunk_id in relevant_added_ids
            if chunk_id not in h1_rel_ranks
            and chunk_id in h3_rel_ranks
        }
        demoted_by_cohere = {
            chunk_id
            for chunk_id in gold_relevant_chunk_ids
            if chunk_id in h1_rel_ranks
            and chunk_id not in h3_rel_ranks
        }

        recovered_by_expansion = bool(relevant_added_ids)
        if recovered_by_expansion:
            stats["expansion_recovered_query_count"] += 1
            stats["expansion_recovered_relevant_count"] += len(relevant_added_ids)

        stats["cohere_promoted_existing_relevant_count"] += len(promoted_existing_by_cohere)
        stats["cohere_promoted_expanded_relevant_count"] += len(promoted_expanded_by_cohere)
        stats["cohere_demoted_relevant_count"] += len(demoted_by_cohere)

        if query.is_answerable and not (gold_relevant_chunk_ids & h1_pool_ids):
            stats["still_missed_after_expansion_count"] += 1
        if query.is_answerable and not (gold_relevant_chunk_ids & set(h3_ids)):
            stats["still_missed_after_cohere_count"] += 1

        relevant_rank_movement = []
        for chunk_id in sorted(gold_relevant_chunk_ids):
            relevant_rank_movement.append({
                "chunk_id": chunk_id,
                "h0_rank": h0_rel_ranks.get(chunk_id),
                "h1_rank": h1_rel_ranks.get(chunk_id),
                "h3_rank": h3_rel_ranks.get(chunk_id),
                "in_h0_pool": chunk_id in h0_pool_ids,
                "in_h1_pool": chunk_id in h1_pool_ids,
                "added_by_expansion": chunk_id in added_sibling_ids,
                "promoted_by_cohere": (
                    chunk_id in h3_rel_ranks
                    and chunk_id not in h1_rel_ranks
                ),
                "demoted_by_cohere": chunk_id in demoted_by_cohere,
            })

        if cohere_error:
            e3_c_class = "E3-C6"
        elif expansion_failure_reason:
            e3_c_class = "E3-C7"
        elif promoted_expanded_by_cohere:
            e3_c_class = "E3-C1"
        elif recovered_by_expansion:
            e3_c_class = "E3-C2"
        elif promoted_existing_by_cohere:
            e3_c_class = "E3-C3"
        elif demoted_by_cohere:
            e3_c_class = "E3-C4"
        elif query.is_answerable and not (gold_relevant_chunk_ids & set(h3_ids)):
            e3_c_class = "E3-C5"
        else:
            e3_c_class = "E3-C8"

        stats[e3_c_class.lower().replace("-", "_")] += 1
        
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
                "triggered": exp_stats is not None and expansion_failure_reason is None,
                "failed": expansion_failure_reason is not None,
                "failure_reason": expansion_failure_reason,
                "seed_group_ids": list(exp_stats.seed_group_ids) if exp_stats else [],
                "seed_chunk_ids": list(exp_stats.seed_chunk_ids) if exp_stats else [],
                "added_sibling_chunk_ids": added_sibling_chunk_ids,
                "added_sibling_count": exp_stats.added_sibling_count if exp_stats else 0,
                "promoted_base_sibling_count": (
                    exp_stats.promoted_base_sibling_count if exp_stats else 0
                ),
                "duplicate_count": exp_stats.duplicate_count if exp_stats else 0,
                "skipped_by_sibling_budget": (
                    exp_stats.skipped_by_sibling_budget if exp_stats else 0
                ),
                "skipped_by_total_budget": (
                    exp_stats.skipped_by_total_budget if exp_stats else 0
                ),
            },
            
            "hybrid": {
                "candidate_chunk_ids": h0_ids,
                "candidate_ranks": [c.rank for c in hybrid_chunks],
                "candidate_scores": [c.score for c in hybrid_chunks],
            },
            "h1_merged": {
                "candidate_chunk_ids": h1_ids,
                "candidate_scores": [c.score for c in h1_chunks],
            },
            "cohere": {
                "attempted": cohere_attempted,
                "triggered": rerank_result is not None,
                "model": args.cohere_model,
                "input_count": len(documents) if cohere_attempted else 0,
                "output_k": args.cohere_k,
                "ranked_chunk_ids": h3_ids if rerank_result else [],
                "rank_changes": rank_changes if rerank_result else [],
                "api_latency_ms": cohere_api_ms,
                "wall_latency_ms": cohere_wall_ms,
                "retry_count": cohere_retry_count,
                "rate_limit_wait_ms": cohere_rate_limit_wait_ms,
                "retry_wait_ms": cohere_retry_wait_ms,
                "status": cohere_status,
                "failure_reason": cohere_failure_reason,
            },
            "attribution": {
                "A0_relevant_already_in_h0_pool": sorted(
                    gold_relevant_chunk_ids & h0_pool_ids
                ),
                "A1_relevant_added_by_expansion": sorted(relevant_added_ids),
                "A2_relevant_promoted_by_cohere": sorted(
                    promoted_existing_by_cohere | promoted_expanded_by_cohere
                ),
                "A3_relevant_still_absent_after_expansion": sorted(
                    gold_relevant_chunk_ids - h1_pool_ids
                ),
                "relevant_added_promoted_in_h1_top10": sorted(
                    relevant_added_promoted_ids
                ),
                "relevant_added_not_promoted": sorted(
                    relevant_added_not_promoted_ids
                ),
                "relevant_rank_movement": relevant_rank_movement,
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
            "H3": {
                "recall@1": recall_at(h3_eval, 1),
                "recall@3": recall_at(h3_eval, 3),
                "recall@5": recall_at(h3_eval, 5),
                "recall@10": recall_at(h3_eval, 10),
                "mrr@10": h3_eval.reciprocal_rank,
                "ndcg@10": h3_eval.ndcg_at_10,
                "table_group_hit@10": table_group_hit_at(h3_eval, 10),
            },
            "delta_H1_H0": {
                "recall@10": recall_at(h1_eval, 10) - recall_at(h0_eval, 10),
                "mrr@10": h1_eval.reciprocal_rank - h0_eval.reciprocal_rank,
                "ndcg@10": h1_eval.ndcg_at_10 - h0_eval.ndcg_at_10,
            },
            "delta_H3_H1": {
                "recall@10": recall_at(h3_eval, 10) - recall_at(h1_eval, 10),
                "mrr@10": h3_eval.reciprocal_rank - h1_eval.reciprocal_rank,
                "ndcg@10": h3_eval.ndcg_at_10 - h1_eval.ndcg_at_10,
            },
            "delta_H3_H0": {
                "recall@10": recall_at(h3_eval, 10) - recall_at(h0_eval, 10),
                "mrr@10": h3_eval.reciprocal_rank - h0_eval.reciprocal_rank,
                "ndcg@10": h3_eval.ndcg_at_10 - h0_eval.ndcg_at_10,
            },
            "latency": {
                "hybrid_ms": hybrid_latency_ms,
                "detector_ms": det_lat,
                "selector_ms": sel_lat,
                "expansion_ms": exp_lat,
                "cohere_wall_ms": cohere_wall_ms,
                "cohere_api_ms": cohere_api_ms,
                "total_h0_ms": hybrid_latency_ms,
                "total_h1_ms": h1_total_ms,
                "total_h3_ms": h3_total_ms,
                "added_expansion_ms": h1_total_ms - hybrid_latency_ms,
                "added_cohere_after_expansion_ms": h3_total_ms - h1_total_ms,
                "added_total_e3_ms": h3_total_ms - hybrid_latency_ms,
            },
            "outcome": {
                "error_class_e3": e3_c_class,
            }
        }
        per_query_artifacts.append(q_artifact)
                
        print(f"[{index}/{len(dataset.queries)}] QID: {query.query_id} | E3-Class: {e3_c_class}")

    h0_metrics = grouped_metrics(evaluations_h0) if evaluations_h0 else {}
    h1_metrics = grouped_metrics(evaluations_h1) if evaluations_h1 else {}
    h3_metrics = grouped_metrics(evaluations_h3) if evaluations_h3 else {}
    
    h1_minus_h0 = compute_metric_diff(h1_metrics, h0_metrics)
    h3_minus_h1 = compute_metric_diff(h3_metrics, h1_metrics)
    h3_minus_h0 = compute_metric_diff(h3_metrics, h0_metrics)

    table_categories = {"table_one_page", "table_multi_page"}
    h0_table_metrics = grouped_metrics([e for e in evaluations_h0 if e.category in table_categories])
    h1_table_metrics = grouped_metrics([e for e in evaluations_h1 if e.category in table_categories])
    h3_table_metrics = grouped_metrics([e for e in evaluations_h3 if e.category in table_categories])
    
    h3_minus_h0_table = compute_metric_diff(h3_table_metrics, h0_table_metrics) if h3_table_metrics else {}

    num_total = max(1, stats["total_queries"])
    num_reranked = max(1, stats["cohere_success_count"])
    num_attempted = max(1, stats["cohere_attempt_count"])

    # Summary
    summary = {
        "total_queries": stats["total_queries"],
        "ambiguous_queries": stats["ambiguous_queries"],
        "explicit_queries": stats["explicit_queries"],
        "gold_table_queries": stats["gold_table_queries"],
        "gold_non_table_queries": stats["gold_non_table_queries"],
        
        "expansion_triggered_count": stats["expansion_triggered_count"],
        "expansion_added_sibling_count": stats["expansion_added_sibling_count"],
        
        "cohere_attempt_count": stats["cohere_attempt_count"],
        "cohere_success_count": stats["cohere_success_count"],
        "cohere_failure_count": stats["cohere_failure_count"],
        "cohere_fallback_count": stats["cohere_fallback_count"],
        
        "rerank_trigger_rate": stats["cohere_attempt_count"] / num_attempted,
        
        "top1_changed_rate": stats["top1_changed_count"] / num_reranked,
        "top3_changed_rate": stats["top3_changed_count"] / num_reranked,
        "top5_changed_rate": stats["top5_changed_count"] / num_reranked,
        
        "attribution": {
            "expansion_recovered_query_count": stats["expansion_recovered_query_count"],
            "expansion_recovered_relevant_count": stats["expansion_recovered_relevant_count"],
            "cohere_promoted_existing_relevant_count": stats["cohere_promoted_existing_relevant_count"],
            "cohere_promoted_expanded_relevant_count": stats["cohere_promoted_expanded_relevant_count"],
            "cohere_demoted_relevant_count": stats["cohere_demoted_relevant_count"],
            "still_missed_after_expansion_count": stats["still_missed_after_expansion_count"],
            "still_missed_after_cohere_count": stats["still_missed_after_cohere_count"],
        },
        
        "error_analysis_e3": {
            "e3_c1": stats["e3_c1"],
            "e3_c2": stats["e3_c2"],
            "e3_c3": stats["e3_c3"],
            "e3_c4": stats["e3_c4"],
            "e3_c5": stats["e3_c5"],
            "e3_c6": stats["e3_c6"],
            "e3_c7": stats["e3_c7"],
            "e3_c8": stats["e3_c8"],
        },
        
        "failure_policy_trace": {
            "h3_success_count": stats["h3_success_count"],
            "h3_expansion_failure_count": stats["h3_expansion_failure_count"],
            "h3_cohere_failure_count": stats["h3_cohere_failure_count"],
            "h3_fallback_h0_count": stats["h3_fallback_h0_count"],
            "h3_fallback_h1_count": stats["h3_fallback_h1_count"],
        },
        
        "H0_metrics": h0_metrics,
        "H1_metrics": h1_metrics,
        "H3_metrics": h3_metrics,
        "H1_minus_H0": h1_minus_h0,
        "H3_minus_H1": h3_minus_h1,
        "H3_minus_H0": h3_minus_h0,
        
        "H0_table_metrics": h0_table_metrics,
        "H3_table_metrics": h3_table_metrics,
        "H3_minus_H0_table": h3_minus_h0_table,
        
        "latency": {
            "Hybrid_latency": latency_stats(latencies["hybrid_ms"]),
            "Detector_latency": latency_stats(latencies["detector_ms"]),
            "Seed_selector_latency": latency_stats(latencies["selector_ms"]),
            "Expansion_latency": latency_stats(latencies["expansion_ms"]),
            "Cohere_wall_latency": latency_stats(latencies["cohere_wall_ms"]),
            "Cohere_api_latency": latency_stats(latencies["cohere_api_ms"]),
            "Cohere_rate_limit_wait": latency_stats(latencies["cohere_rate_limit_wait_ms"]),
            "Cohere_retry_wait": latency_stats(latencies["cohere_retry_wait_ms"]),
            "Total_H0_latency": latency_stats(latencies["total_h0_ms"]),
            "Total_H1_latency": latency_stats(latencies["total_h1_ms"]),
            "Total_H3_latency": latency_stats(latencies["total_h3_ms"]),
            "Added_Expansion_latency": latency_stats([h1 - h0 for h1, h0 in zip(latencies["total_h1_ms"], latencies["total_h0_ms"])]),
            "Added_Cohere_after_Expansion_latency": latency_stats([h3 - h1 for h3, h1 in zip(latencies["total_h3_ms"], latencies["total_h1_ms"])]),
            "Added_Total_E3_latency": latency_stats([h3 - h0 for h3, h0 in zip(latencies["total_h3_ms"], latencies["total_h0_ms"])]),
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
    print("\nPhase 6 - E3 Benchmark hoàn tất")
    print(f"H0 Recall@10: {h0_metrics.get('overall', {}).get('recall_at_10', 0):.4f}")
    print(f"H1 Recall@10: {h1_metrics.get('overall', {}).get('recall_at_10', 0):.4f}")
    print(f"H3 Recall@10: {h3_metrics.get('overall', {}).get('recall_at_10', 0):.4f}")
    print(f"E3-C1 (Recovered+Promoted): {stats['e3_c1']} | E3-C3 (Existing+Promoted): {stats['e3_c3']}")
    print(f"Report lưu tại: {args.output.resolve()}")
    
    return report

def main() -> int:
    args = parse_args()
    run(args)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
