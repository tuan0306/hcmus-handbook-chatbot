"""Benchmark Phase 4: Production Seed Selection (H0 vs H1)."""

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
from src.retrieval.expansion.table_expander import TableSiblingExpander

REPORT_SCHEMA_VERSION = "1.0.0"
REPORT_NAME = "hcmus-handbook-phase4-seed-selection-benchmark"
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"

DEFAULT_QUERY_VECTORS = EVALUATION_DIR / "query_embeddings.npz"
DEFAULT_QUERY_METADATA = EVALUATION_DIR / "query_embeddings.meta.json"
DEFAULT_OUTPUT = EVALUATION_DIR / "table_seed_selection_60.json"
DEFAULT_FAILURES_OUTPUT = EVALUATION_DIR / "table_seed_selection_60_failures.jsonl"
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
    parser.add_argument("--failures-output", type=Path, default=DEFAULT_FAILURES_OUTPUT)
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
    diff = {}
    for cat in h1_metrics:
        if cat not in h0_metrics:
            continue
        diff[cat] = {}
        for m, v1 in h1_metrics[cat].items():
            if isinstance(v1, (int, float)) and m in h0_metrics[cat]:
                v0 = h0_metrics[cat][m]
                diff[cat][m] = v1 - v0
            else:
                diff[cat][m] = v1
    return diff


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
    
    # 4.16.13 Tracking
    stats = {
        "total_queries": len(dataset.queries),
        "ambiguous_queries": 0,
        "explicit_queries": 0,
        "gold_table_queries": 0,
        "gold_non_table_queries": 0,
        
        "seed_group_hit_at_1_sum": 0,
        "seed_group_hit_at_3_sum": 0,
        "seed_group_precision_sum": 0.0,
        "seed_group_recall_sum": 0.0,
        
        "no_seed_queries": 0,
        "wrong_seed_queries": 0,
        "valid_seed_queries": 0,
        
        "non_table_seed_trigger_count": 0,
        "table_query_no_seed_count": 0,
        "table_query_valid_seed_count": 0,
        
        "detector_fn_count": 0,
        "selector_no_seed_count": 0,
        "selector_wrong_group_count": 0,
        "selector_correct_group_count": 0,
        "detector_correct_negative_count": 0,
        
        "contract_violation_count": 0,
        "determinism_failure_count": 0,
    }

    print(f"\n[Phase 4] Đang đánh giá Benchmark H0 vs H1 cho {len(dataset.queries)} queries...")
    
    latencies = {
        "detector_ms": [],
        "selector_ms": [],
        "expansion_ms": [],
        "hybrid_ms": [],
        "h0_total_ms": [],
        "h1_total_ms": [],
    }
    
    per_query_artifacts = []

    for index, query in enumerate(dataset.queries, start=1):
        dense_vector = query_id_to_vector[query.query_id]
        
        # H0 Retrieval (Hybrid)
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
        latencies["h0_total_ms"].append(hybrid_latency_ms)
        
        h0_ranked = to_ranked_hits(hybrid_hits)
        h0_eval = evaluate_query(query=query, hits=h0_ranked, latency_ms=hybrid_latency_ms)
        evaluations_h0.append(h0_eval)
        
        # Identify Gold sets
        gold_table_group_ids = {str(group_id) for group_id in query.relevant_table_group_ids}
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

        # H1 Pipeline (Phase 4 integration)
        hybrid_chunks = [map_search_hit(hit, rank=r) for r, hit in enumerate(hybrid_hits, 1)]
        
        t0 = perf_counter()
        detection = detector.detect(query.question, hybrid_chunks)
        det_lat = (perf_counter() - t0) * 1000.0
        latencies["detector_ms"].append(det_lat)
        
        t0 = perf_counter()
        selection = seed_selector.select(query.question, hybrid_chunks, detection)
        sel_lat = (perf_counter() - t0) * 1000.0
        latencies["selector_ms"].append(sel_lat)
        
        # Determinism check
        selection_dup = seed_selector.select(query.question, hybrid_chunks, detection)
        determinism_valid = (
            selection.selected_group_ids == selection_dup.selected_group_ids and
            selection.reason == selection_dup.reason and
            len(selection.selected_seeds) == len(selection_dup.selected_seeds) and
            all(s1.chunk_id == s2.chunk_id for s1, s2 in zip(selection.selected_seeds, selection_dup.selected_seeds))
        )
        if not determinism_valid:
            stats["determinism_failure_count"] += 1
            
        # Contract validation
        contract_valid = (
            len(selection.selected_group_ids) <= seed_selector.config.max_seed_groups and
            len(selection.selected_seeds) <= seed_selector.config.max_seed_groups and
            len(set(selection.selected_group_ids)) == len(selection.selected_group_ids) and
            all(s.table_group_id is not None for s in selection.selected_seeds) and
            all(s.is_table or s.is_table_continuation for s in selection.selected_seeds) and
            all(s.rank <= 30 for s in selection.selected_seeds)
        )
        if not contract_valid:
            stats["contract_violation_count"] += 1

        t0 = perf_counter()
        if selection.selected_seeds:
            wrapper = HybridResultWrapper(query.question, hybrid_chunks)
            expansion_result = expander.expand(
                wrapper, 
                production_seeds=[s.chunk for s in selection.selected_seeds]
            )
            h1_chunks = [cand.chunk for cand in expansion_result.candidates]
        else:
            h1_chunks = hybrid_chunks
        exp_lat = (perf_counter() - t0) * 1000.0
        latencies["expansion_ms"].append(exp_lat)
        
        h1_total_ms = hybrid_latency_ms + det_lat + sel_lat + exp_lat
        latencies["h1_total_ms"].append(h1_total_ms)
        
        # Convert H1 back to evaluate
        h1_ranked = [RankedHit(chunk_id=c.chunk_id, score=c.score or 0.0, table_group_id=c.table_group_id) for c in h1_chunks]
        h1_eval = evaluate_query(query=query, hits=tuple(h1_ranked), latency_ms=h1_total_ms)
        evaluations_h1.append(h1_eval)
        
        # Tracking attribution and seed metrics
        selected_groups = list(selection.selected_group_ids)
        selected_groups_set = set(selected_groups)
        
        if not selected_groups_set:
            stats["no_seed_queries"] += 1
        else:
            if is_gold_non_table:
                stats["non_table_seed_trigger_count"] += 1
                
        # Primary metrics: explicit gold-table queries only.
        # No-seed contributes precision=0 and recall=0.
        if is_gold_table:
            intersect = selected_groups_set & gold_table_group_ids
            if not selected_groups_set:
                stats["table_query_no_seed_count"] += 1
                stats["seed_group_precision_sum"] += 0.0
                stats["seed_group_recall_sum"] += 0.0
            else:
                stats["seed_group_precision_sum"] += len(intersect) / len(selected_groups_set)
                stats["seed_group_recall_sum"] += len(intersect) / len(gold_table_group_ids)
                if intersect:
                    stats["valid_seed_queries"] += 1
                    stats["table_query_valid_seed_count"] += 1
                    if selected_groups[0] in gold_table_group_ids:
                        stats["seed_group_hit_at_1_sum"] += 1
                    if any(sg in gold_table_group_ids for sg in selected_groups[:3]):
                        stats["seed_group_hit_at_3_sum"] += 1
                else:
                    stats["wrong_seed_queries"] += 1

            if not detection.is_table_related:
                stats["detector_fn_count"] += 1
            elif not selected_groups_set:
                stats["selector_no_seed_count"] += 1
            elif intersect:
                stats["selector_correct_group_count"] += 1
            else:
                stats["selector_wrong_group_count"] += 1

        elif is_gold_non_table:
            if not detection.is_table_related:
                stats["detector_correct_negative_count"] += 1

        # Prepare Per-Query Artifact
        hit_1 = False
        hit_3 = False
        p = 0.0
        r = 0.0
        if is_gold_table:
            intersect = selected_groups_set & gold_table_group_ids
            p = len(intersect) / len(selected_groups_set) if selected_groups_set else 0.0
            r = len(intersect) / len(gold_table_group_ids) if gold_table_group_ids else 0.0
            hit_1 = len(selected_groups) >= 1 and selected_groups[0] in gold_table_group_ids
            hit_3 = any(sg in gold_table_group_ids for sg in selected_groups[:3])
            
        q_artifact = {
            "query_id": query.query_id,
            "question": query.question,
            "gold_category": query.category,
            "gold_table_group_ids": list(gold_table_group_ids),
            "detector": {
                "is_table_related": detection.is_table_related,
                "confidence": detection.confidence,
                "reason": detection.evidence.reason,
            },
            "selector": {
                "selected_group_ids": list(selection.selected_group_ids),
                "selected_seed_chunk_ids": [s.chunk_id for s in selection.selected_seeds],
                "ranked_group_ids": list(selection.ranked_group_ids),
                "ranked_group_evidence": [
                    {
                        "group_id": ev.group_id,
                        "best_rank": ev.best_rank,
                        "candidate_count": ev.candidate_count,
                        "rank_mass": ev.rank_mass,
                        "detector_supported": ev.detector_supported,
                        "metadata_support": ev.metadata_support,
                        "lexical_support": ev.lexical_support,
                    } for ev in selection.ranked_group_evidence
                ],
                "reason": selection.reason,
                "max_seed_groups": seed_selector.config.max_seed_groups,
                "seeds_provenance": [
                    {
                        "chunk_id": s.chunk_id,
                        "table_group_id": s.table_group_id,
                        "rank": s.rank,
                        "score": s.score,
                        "table_part_index": s.table_part_index,
                        "table_part_count": s.table_part_count,
                    } for s in selection.selected_seeds
                ]
            },
            "validation": {
                "contract_valid": contract_valid,
                "determinism_valid": determinism_valid,
            },
            "metrics": {
                "seed_group_hit_at_1": hit_1,
                "seed_group_hit_at_3": hit_3,
                "seed_group_precision": p,
                "seed_group_recall": r,
                "no_seed": len(selected_groups) == 0,
                "wrong_seed": len(selected_groups) > 0 and len(selected_groups_set & gold_table_group_ids) == 0,
            },
            "latency": {
                "detector_ms": det_lat,
                "selector_ms": sel_lat,
                "expansion_ms": exp_lat,
                "total_ms": h1_total_ms,
            }
        }
        per_query_artifacts.append(q_artifact)
                
        print(f"[{index}/{len(dataset.queries)}] QID: {query.query_id} | Seeds: {len(selected_groups)}")

    h0_metrics = grouped_metrics(evaluations_h0) if evaluations_h0 else {}
    h1_metrics = grouped_metrics(evaluations_h1) if evaluations_h1 else {}
    h1_minus_h0 = compute_metric_diff(h1_metrics, h0_metrics)

    num_gold_table = max(1, stats["gold_table_queries"])
    num_total = max(1, stats["total_queries"])
    
    def get_lat_stats(arr):
        if not arr: return {}
        return {
            "mean": sum(arr)/len(arr),
            "median": percentile(arr, 50),
            "p95": percentile(arr, 95),
            "max": max(arr)
        }

    # Summary
    summary = {
        "total_queries": stats["total_queries"],
        "ambiguous_queries": stats["ambiguous_queries"],
        "explicit_queries": stats["explicit_queries"],
        "gold_table_queries": stats["gold_table_queries"],
        "gold_non_table_queries": stats["gold_non_table_queries"],
        
        "seed_group_hit_at_1": stats["seed_group_hit_at_1_sum"] / num_gold_table,
        "seed_group_hit_at_3": stats["seed_group_hit_at_3_sum"] / num_gold_table,
        "seed_group_precision": stats["seed_group_precision_sum"] / num_gold_table,
        "seed_group_recall": stats["seed_group_recall_sum"] / num_gold_table,
        
        "selector_trigger_rate": (stats["total_queries"] - stats["no_seed_queries"]) / num_total,
        "no_seed_rate": stats["no_seed_queries"] / num_total,
        "wrong_seed_rate": stats["wrong_seed_queries"] / num_total,
        "valid_seed_rate": stats["valid_seed_queries"] / num_total,
        "non_table_seed_trigger_rate": stats["non_table_seed_trigger_count"] / max(1, stats["gold_non_table_queries"]),
        "table_query_no_seed_rate": stats["table_query_no_seed_count"] / num_gold_table,
        "table_query_valid_seed_rate": stats["table_query_valid_seed_count"] / num_gold_table,
        
        "detector_fn_count": stats["detector_fn_count"],
        "selector_no_seed_count": stats["selector_no_seed_count"],
        "selector_wrong_group_count": stats["selector_wrong_group_count"],
        "selector_correct_group_count": stats["selector_correct_group_count"],
        
        "contract_violation_count": stats["contract_violation_count"],
        "determinism_failure_count": stats["determinism_failure_count"],
        
        "H0_metrics": h0_metrics,
        "H1_metrics": h1_metrics,
        "H1_minus_H0": h1_minus_h0,
        
        "latency": {
            "Hybrid_latency": get_lat_stats(latencies["hybrid_ms"]),
            "Detector_latency": get_lat_stats(latencies["detector_ms"]),
            "Seed_selector_latency": get_lat_stats(latencies["selector_ms"]),
            "Expansion_latency": get_lat_stats(latencies["expansion_ms"]),
            "Total_H0_latency": get_lat_stats(latencies["h0_total_ms"]),
            "Total_H1_latency": get_lat_stats(latencies["h1_total_ms"]),
            "Added_latency": get_lat_stats([h1 - h0 for h1, h0 in zip(latencies["h1_total_ms"], latencies["h0_total_ms"])]),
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
    print("\nPhase 4 Benchmark hoàn tất")
    print(f"H0 Recall@10: {h0_metrics.get('overall', {}).get('recall_at_10', 0):.4f} -> H1 Recall@10: {h1_metrics.get('overall', {}).get('recall_at_10', 0):.4f}")
    print(f"H0 nDCG@10  : {h0_metrics.get('overall', {}).get('ndcg_at_10', 0):.4f} -> H1 nDCG@10  : {h1_metrics.get('overall', {}).get('ndcg_at_10', 0):.4f}")
    print(f"Seed Group Hit@1: {summary['seed_group_hit_at_1']:.4f}")
    print(f"Seed Group Recall: {summary['seed_group_recall']:.4f}")
    print(f"Report lưu tại: {args.output.resolve()}")
    
    return report

def main() -> int:
    args = parse_args()
    run(args)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
