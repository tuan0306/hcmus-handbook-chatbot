"""Benchmark routing: Hybrid -> Table Detector -> Table Expansion OR Cohere."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Sequence

from dotenv import load_dotenv

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent
for root in (BACKEND_ROOT, Path(__file__).resolve().parent):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
load_dotenv(BACKEND_ROOT / ".env", override=False)

from evaluate_dense_parity import (
    DEFAULT_BUILD_REPORT,
    DEFAULT_CHUNKS,
    DEFAULT_GOLD_METADATA,
    DEFAULT_GOLD_QUERIES,
    DEFAULT_MANIFEST,
    DEFAULT_SOURCE,
    DEFAULT_VALIDATION_REPORT,
    RankedHit,
    atomic_write_json,
    evaluate_query,
    grouped_metrics,
    load_embedding_artifact,
    locked_embedding_spec,
    percentile,
    utc_now,
)
from evaluate_dense_retriever import validate_locked_dataset
from src.retrieval.sparse.bm25 import Bm25Spec
from src.retrieval.config import load_ingestion_manifest
from src.retrieval.evaluation_schema import load_gold_dataset
from src.database.qdrant.vector_store import (
    CollectionContract,
    QdrantConnectionConfig,
    QdrantVectorStore,
    SearchHit,
)
from src.retrieval.dense.dense_retriever import map_search_hit
from src.retrieval.detection.table_detector import TableDetector
from src.retrieval.selection.table_seed_selector import TableSeedSelector
from src.retrieval.expansion.table_expander import TableSiblingExpander
from src.retrieval.reranking.cohere_reranker import (
    CohereReranker,
    CohereRerankerConfig,
    CohereRerankError,
)

EVAL_DIR = PROJECT_ROOT / "data" / "evaluation"
DEFAULT_OUTPUT = EVAL_DIR / "hybrid_table_expansion_or_cohere_routing_60.json"
DENSE_PREFETCH, SPARSE_PREFETCH, CANDIDATE_K = 30, 20, 30
RRF_K, DENSE_WEIGHT, SPARSE_WEIGHT = 3, 1.0, 0.45
COHERE_K = 10


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    p.add_argument("--validation-report", type=Path, default=DEFAULT_VALIDATION_REPORT)
    p.add_argument("--build-report", type=Path, default=DEFAULT_BUILD_REPORT)
    p.add_argument("--gold-metadata", type=Path, default=DEFAULT_GOLD_METADATA)
    p.add_argument("--gold-queries", type=Path, default=DEFAULT_GOLD_QUERIES)
    p.add_argument("--query-vectors", type=Path, default=EVAL_DIR / "query_embeddings.npz")
    p.add_argument("--query-metadata", type=Path, default=EVAL_DIR / "query_embeddings.meta.json")
    p.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL"))
    p.add_argument("--qdrant-api-key", default=os.getenv("QDRANT_API_KEY") or None)
    p.add_argument("--qdrant-timeout", type=float, default=float(os.getenv("QDRANT_TIMEOUT", "60")))
    p.add_argument("--cloud-inference", action="store_true")
    p.add_argument("--cohere-k", type=int, default=COHERE_K)
    p.add_argument(
        "--cohere-model",
        default=os.getenv("COHERE_RERANK_MODEL", "rerank-multilingual-v3.0"),
    )
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.cohere_k < 10:
        p.error("--cohere-k phải >= 10.")
    if not args.cohere_model.strip():
        p.error("--cohere-model không được để trống.")
    return args


def to_ranked(hits: Sequence[SearchHit]) -> tuple[RankedHit, ...]:
    return tuple(
        RankedHit(h.point_id, h.score, h.payload.get("table_group_id"))
        for h in hits
    )


def recall_at(e: Any, k: int) -> float:
    return float(
        e.is_answerable
        and e.primary_rank is not None
        and e.primary_rank <= k
    )


def group_hit_at(e: Any, k: int) -> float:
    return float(e.table_group_rank is not None and e.table_group_rank <= k)


def classify(base: Any, variant: Any) -> str:
    base_values = (
        recall_at(base, 10),
        base.reciprocal_rank,
        base.ndcg_at_10,
    )
    variant_values = (
        recall_at(variant, 10),
        variant.reciprocal_rank,
        variant.ndcg_at_10,
    )
    if any(v > b for v, b in zip(variant_values, base_values)):
        return "improvement"
    if any(v < b for v, b in zip(variant_values, base_values)):
        return "regression"
    return "no_effect"


def movement(
    base: Sequence[RankedHit],
    variant: Sequence[RankedHit],
    gold_chunks: set[str],
    gold_groups: set[str],
) -> dict[str, bool]:
    base_chunks = {x.chunk_id for x in base[:10]}
    variant_chunks = {x.chunk_id for x in variant[:10]}
    base_groups = {
        x.table_group_id for x in base[:10] if x.table_group_id is not None
    }
    variant_groups = {
        x.table_group_id for x in variant[:10] if x.table_group_id is not None
    }
    return {
        "chunk_promotion": bool((variant_chunks - base_chunks) & gold_chunks),
        "chunk_demotion": bool((base_chunks - variant_chunks) & gold_chunks),
        "group_promotion": bool((variant_groups - base_groups) & gold_groups),
        "group_demotion": bool((base_groups - variant_groups) & gold_groups),
    }


def latency_stats(xs: Sequence[float]) -> dict[str, Any]:
    if not xs:
        return {
            "count": 0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "max": None,
        }
    return {
        "count": len(xs),
        "mean": sum(xs) / len(xs),
        "p50": percentile(xs, 50),
        "p95": percentile(xs, 95),
        "max": max(xs),
    }


def metric_diff(a: dict, b: dict) -> dict:
    names = {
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
    }
    out = {}
    for category, values in a.items():
        if category not in b:
            continue
        out[category] = {
            metric: values[metric] - b[category][metric]
            for metric in values
            if metric in names
            and isinstance(values[metric], (int, float))
            and isinstance(b[category].get(metric), (int, float))
        }
    return out


def gold_is_table(query: Any) -> bool:
    return query.category in {"table_one_page", "table_multi_page"}


def main() -> int:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(
            f"Artifact đã tồn tại: {args.output}; dùng --overwrite."
        )

    manifest = load_ingestion_manifest(args.manifest)
    dataset = load_gold_dataset(
        metadata_path=args.gold_metadata,
        queries_path=args.gold_queries,
    )
    validate_locked_dataset(dataset)

    spec = locked_embedding_spec()
    from src.retrieval.sparse.vietnamese_preprocessor import (
        VietnameseSegmentationSpec,
    )

    bm25 = Bm25Spec.vietnamese_segmented(VietnameseSegmentationSpec())
    contract = CollectionContract.from_manifest_and_embedding(
        manifest=manifest,
        embedding_spec=spec,
        bm25_spec=bm25,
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
    vectors = dict(zip(query_artifact.ids, query_artifact.vectors))
    missing = [
        q.query_id for q in dataset.queries if q.query_id not in vectors
    ]
    if missing:
        raise ValueError(f"Thiếu query vector: {missing[:5]}")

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
    selector = TableSeedSelector()
    expander = TableSiblingExpander(vector_store=store)
    reranker = CohereReranker(
        config=CohereRerankerConfig.from_environment(
            model=args.cohere_model,
            top_n=args.cohere_k,
        )
    )

    evaluations = {"H0": [], "H_route": []}
    latency = {
        "hybrid": [],
        "detector": [],
        "table_extra": [],
        "cohere_wall": [],
        "cohere_api": [],
        "cohere_rate_wait": [],
        "cohere_retry_wait": [],
        "H0_total": [],
        "H_route_total": [],
        "route_table_total": [],
        "route_cohere_total": [],
    }
    stats = {
        "total": len(dataset.queries),
        "ambiguous": 0,
        "explicit": 0,
        "gold_table": 0,
        "gold_non_table": 0,
        "route_table": 0,
        "route_cohere": 0,
        "detector_tp": 0,
        "detector_fp": 0,
        "detector_tn": 0,
        "detector_fn": 0,
        "table_triggered": 0,
        "table_added_queries": 0,
        "table_added": 0,
        "table_improvements": 0,
        "table_regressions": 0,
        "table_no_effects": 0,
        "table_failures": 0,
        "cohere_attempts": 0,
        "cohere_successes": 0,
        "cohere_failures": 0,
        "cohere_fallbacks": 0,
        "cohere_improvements": 0,
        "cohere_regressions": 0,
        "cohere_no_effects": 0,
        "cohere_top1_changed": 0,
        "cohere_top3_changed": 0,
        "cohere_top5_changed": 0,
        "cohere_abs_rank": 0.0,
        "cohere_rank_n": 0,
        "route_improvements": 0,
        "route_regressions": 0,
        "route_no_effects": 0,
    }
    per_query = []

    print(
        f"\n[Benchmark] {len(dataset.queries)} queries | "
        "H0=Hybrid | H_route=Detector -> Expansion OR Cohere"
    )
    print(
        "[Contract] table -> Expansion ONLY; "
        "non-table -> Cohere ONLY; không query nào chạy cả hai."
    )

    for index, query in enumerate(dataset.queries, 1):
        # ------------------------------------------------------------
        # H0: shared locked Hybrid candidate pool.
        # ------------------------------------------------------------
        hybrid_start = perf_counter()
        hybrid_hits = store.search_hybrid(
            dense_query_vector=vectors[query.query_id],
            sparse_query_text=query.question,
            dense_limit=DENSE_PREFETCH,
            sparse_limit=SPARSE_PREFETCH,
            limit=CANDIDATE_K,
            rrf_k=RRF_K,
            rrf_weights=(DENSE_WEIGHT, SPARSE_WEIGHT),
            collection_name=contract.collection_name,
        )
        hybrid_ms = (perf_counter() - hybrid_start) * 1000.0
        latency["hybrid"].append(hybrid_ms)
        latency["H0_total"].append(hybrid_ms)

        h0 = to_ranked(hybrid_hits)
        e0 = evaluate_query(
            query=query,
            hits=h0,
            latency_ms=hybrid_ms,
        )
        evaluations["H0"].append(e0)

        gold_table = gold_is_table(query)
        if query.intent == "ambiguous":
            stats["ambiguous"] += 1
        else:
            stats["explicit"] += 1
        if gold_table:
            stats["gold_table"] += 1
        else:
            stats["gold_non_table"] += 1

        chunks = [
            map_search_hit(hit, rank=rank)
            for rank, hit in enumerate(hybrid_hits, 1)
        ]

        # ------------------------------------------------------------
        # Routing decision. Gold labels are NEVER used for routing.
        # ------------------------------------------------------------
        detector_start = perf_counter()
        detection = detector.detect(query.question, chunks)
        detector_ms = (perf_counter() - detector_start) * 1000.0
        latency["detector"].append(detector_ms)

        detected_table = bool(detection.is_table_related)
        if detected_table and gold_table:
            stats["detector_tp"] += 1
        elif detected_table and not gold_table:
            stats["detector_fp"] += 1
        elif not detected_table and not gold_table:
            stats["detector_tn"] += 1
        else:
            stats["detector_fn"] += 1

        route = "table_expansion" if detected_table else "cohere"
        if route == "table_expansion":
            stats["route_table"] += 1
        else:
            stats["route_cohere"] += 1

        # ------------------------------------------------------------
        # Route A: Table Expansion. Cohere is NOT called.
        # ------------------------------------------------------------
        table_extra_ms = 0.0
        table_result = None
        table_outcome = None
        table_move = {
            "chunk_promotion": False,
            "chunk_demotion": False,
            "group_promotion": False,
            "group_demotion": False,
        }
        selection = None

        # ------------------------------------------------------------
        # Route B: Cohere. Table Selector/Expansion is NOT called.
        # ------------------------------------------------------------
        cohere_wall_ms = 0.0
        cohere_api_ms = 0.0
        rate_wait = 0.0
        retry_wait = 0.0
        retry_count = 0
        cohere_status = "not_called"
        cohere_error = None
        cohere_move = {
            "chunk_promotion": False,
            "chunk_demotion": False,
            "group_promotion": False,
            "group_demotion": False,
        }
        rerank_result = None

        if route == "table_expansion":
            route_start = perf_counter()
            selection = selector.select(
                query.question,
                chunks,
                detection,
            )
            if selection.selected_seeds:
                stats["table_triggered"] += 1
                table_result = expander.expand(
                    SimpleNamespace(query=query.question, hits=chunks),
                    production_seeds=[
                        seed.chunk for seed in selection.selected_seeds
                    ],
                )
                route_chunks = [
                    candidate.chunk for candidate in table_result.candidates
                ]
                stats["table_added"] += table_result.stats.added_sibling_count
                stats["table_added_queries"] += int(
                    table_result.stats.added_sibling_count > 0
                )
                stats["table_failures"] += int(
                    table_result.stats.failed_group_count > 0
                )
            else:
                # No valid production seed: preserve the Hybrid result.
                route_chunks = chunks

            table_extra_ms = (perf_counter() - route_start) * 1000.0
            latency["table_extra"].append(table_extra_ms)
            latency["route_table_total"].append(
                hybrid_ms + detector_ms + table_extra_ms
            )

            h_route = tuple(
                RankedHit(
                    chunk.chunk_id,
                    chunk.score or 0.0,
                    chunk.table_group_id,
                )
                for chunk in route_chunks
            )
            table_total = hybrid_ms + detector_ms + table_extra_ms
            e_route = evaluate_query(
                query=query,
                hits=h_route,
                latency_ms=table_total,
            )
            table_outcome = classify(e0, e_route)
            stats[{
                "improvement": "table_improvements",
                "regression": "table_regressions",
                "no_effect": "table_no_effects",
            }[table_outcome]] += 1
            table_move = movement(
                h0,
                h_route,
                {str(x) for x in query.relevant_chunk_ids},
                {str(x) for x in query.relevant_table_group_ids},
            )
        else:
            cohere_start = perf_counter()
            stats["cohere_attempts"] += 1
            try:
                rerank_result = reranker.rerank(
                    query=query.question,
                    documents=[chunk.content for chunk in chunks],
                )
            except CohereRerankError as exc:
                cohere_error = exc
                cohere_status = "error"
                retry_count = exc.retry_count
                rate_wait = exc.rate_limit_wait_ms
                retry_wait = exc.retry_wait_ms
            except Exception as exc:
                cohere_error = exc
                cohere_status = "error"

            cohere_wall_ms = (perf_counter() - cohere_start) * 1000.0
            if rerank_result is not None:
                cohere_status = "success"
                stats["cohere_successes"] += 1
                retry_count = rerank_result.retry_count
                rate_wait = rerank_result.rate_limit_wait_ms
                retry_wait = rerank_result.retry_wait_ms
                cohere_api_ms = rerank_result.cohere_api_latency_ms

                cohere_items = []
                for new_rank, item in enumerate(rerank_result.items, 1):
                    base = chunks[item.index]
                    cohere_items.append(
                        RankedHit(
                            base.chunk_id,
                            item.relevance_score,
                            base.table_group_id,
                        )
                    )
                    stats["cohere_abs_rank"] += abs(base.rank - new_rank)
                    stats["cohere_rank_n"] += 1
                h_route = tuple(cohere_items)

                if chunks:
                    stats["cohere_top1_changed"] += int(
                        chunks[0].chunk_id != h_route[0].chunk_id
                    )
                    stats["cohere_top3_changed"] += int(
                        {x.chunk_id for x in chunks[:3]}
                        != {x.chunk_id for x in h_route[:3]}
                    )
                    stats["cohere_top5_changed"] += int(
                        {x.chunk_id for x in chunks[:5]}
                        != {x.chunk_id for x in h_route[:5]}
                    )
            else:
                stats["cohere_failures"] += 1
                stats["cohere_fallbacks"] += 1
                cohere_status = "error_fallback_h0"
                # Fail-open to Hybrid only. Never switch to Table Expansion.
                h_route = h0

            latency["cohere_wall"].append(cohere_wall_ms)
            latency["cohere_api"].append(cohere_api_ms)
            latency["cohere_rate_wait"].append(rate_wait)
            latency["cohere_retry_wait"].append(retry_wait)
            latency["route_cohere_total"].append(
                hybrid_ms + cohere_wall_ms
            )

            e_route = evaluate_query(
                query=query,
                hits=h_route,
                latency_ms=hybrid_ms + cohere_wall_ms,
            )
            cohere_outcome = classify(e0, e_route)
            stats[{
                "improvement": "cohere_improvements",
                "regression": "cohere_regressions",
                "no_effect": "cohere_no_effects",
            }[cohere_outcome]] += 1
            cohere_move = movement(
                h0,
                h_route,
                {str(x) for x in query.relevant_chunk_ids},
                {str(x) for x in query.relevant_table_group_ids},
            )

        evaluations["H_route"].append(e_route)
        route_total_ms = e_route.latency_ms
        latency["H_route_total"].append(route_total_ms)
        route_outcome = classify(e0, e_route)
        stats[{
            "improvement": "route_improvements",
            "regression": "route_regressions",
            "no_effect": "route_no_effects",
        }[route_outcome]] += 1

        per_query.append(
            {
                "query_id": query.query_id,
                "question": query.question,
                "gold_category": query.category,
                "intent": query.intent,
                "gold_is_table": gold_table,
                "route": route,
                "detector": {
                    "is_table_related": detected_table,
                    "confidence": detection.confidence,
                },
                "gold_relevant_chunk_ids": sorted(
                    {str(x) for x in query.relevant_chunk_ids}
                ),
                "gold_table_group_ids": sorted(
                    {str(x) for x in query.relevant_table_group_ids}
                ),
                "H0": {
                    "retrieved_chunk_ids": [x.chunk_id for x in h0],
                    "recall@1": recall_at(e0, 1),
                    "recall@3": recall_at(e0, 3),
                    "recall@5": recall_at(e0, 5),
                    "recall@10": recall_at(e0, 10),
                    "mrr@10": e0.reciprocal_rank,
                    "ndcg@10": e0.ndcg_at_10,
                    "table_group_hit@10": group_hit_at(e0, 10),
                },
                "route_result": {
                    "retrieved_chunk_ids": [x.chunk_id for x in h_route],
                    "recall@1": recall_at(e_route, 1),
                    "recall@3": recall_at(e_route, 3),
                    "recall@5": recall_at(e_route, 5),
                    "recall@10": recall_at(e_route, 10),
                    "mrr@10": e_route.reciprocal_rank,
                    "ndcg@10": e_route.ndcg_at_10,
                    "table_group_hit@10": group_hit_at(e_route, 10),
                },
                "table_expansion_branch": {
                    "called": route == "table_expansion",
                    "triggered": bool(
                        selection and selection.selected_seeds
                    ),
                    "selected_group_ids": (
                        list(selection.selected_group_ids)
                        if selection is not None else []
                    ),
                    "selected_seed_chunk_ids": (
                        [x.chunk_id for x in selection.selected_seeds]
                        if selection is not None else []
                    ),
                    "added_sibling_count": (
                        table_result.stats.added_sibling_count
                        if table_result is not None else 0
                    ),
                    "failed_group_ids": (
                        list(table_result.stats.failed_group_ids)
                        if table_result is not None else []
                    ),
                    "outcome_vs_h0": table_outcome,
                    "movement_vs_h0": table_move,
                },
                "cohere_branch": {
                    "called": route == "cohere",
                    "status": cohere_status,
                    "failure_reason": (
                        str(cohere_error) if cohere_error else None
                    ),
                    "model": args.cohere_model,
                    "top_n": args.cohere_k,
                    "retry_count": retry_count,
                    "cohere_api_latency_ms": cohere_api_ms,
                    "cohere_wall_latency_ms": cohere_wall_ms,
                    "rate_limit_wait_ms": rate_wait,
                    "retry_wait_ms": retry_wait,
                    "outcome_vs_h0": (
                        cohere_outcome if route == "cohere" else "not_called"
                    ),
                    "movement_vs_h0": cohere_move,
                },
                "comparison": {"route_vs_h0": route_outcome},
                "latency": {
                    "hybrid_ms": hybrid_ms,
                    "detector_ms": detector_ms,
                    "table_extra_ms": table_extra_ms,
                    "cohere_wall_ms": cohere_wall_ms,
                    "cohere_api_ms": cohere_api_ms,
                    "cohere_rate_limit_wait_ms": rate_wait,
                    "cohere_retry_wait_ms": retry_wait,
                    "H0_total_ms": hybrid_ms,
                    "H_route_total_ms": route_total_ms,
                },
            }
        )
        print(
            f"[{index}/{len(dataset.queries)}] {query.query_id} | "
            f"gold_table={gold_table} | route={route} | "
            f"detector={detected_table}"
        )

    metrics = {
        name: grouped_metrics(values)
        for name, values in evaluations.items()
    }

    populations = {
        "all": lambda q: True,
        "explicit": lambda q: q.intent != "ambiguous",
        "ambiguous": lambda q: q.intent == "ambiguous",
        "table": lambda q: gold_is_table(q),
        "non_table": lambda q: not gold_is_table(q),
    }
    category_metrics = {}
    for population, predicate in populations.items():
        category_metrics[population] = {}
        for name, values in evaluations.items():
            selected = [
                e for e, q in zip(values, dataset.queries) if predicate(q)
            ]
            category_metrics[population][name] = (
                grouped_metrics(selected) if selected else {}
            )

    route_table_count = stats["route_table"]
    route_cohere_count = stats["route_cohere"]

    summary = {
        "total_queries": stats["total"],
        "ambiguous_queries": stats["ambiguous"],
        "explicit_queries": stats["explicit"],
        "gold_table_queries": stats["gold_table"],
        "gold_non_table_queries": stats["gold_non_table"],
        "pipeline_contract": {
            "H0": "Hybrid Dense+BM25 -> RRF -> Top-30",
            "H_route": (
                "H0 -> Table Detector -> "
                "table: Seed Selector -> Table Expansion; "
                "non-table: Cohere Rerank"
            ),
            "table_route_calls_cohere": False,
            "cohere_route_runs_table_expansion": False,
            "gold_labels_used_for_routing": False,
            "shared_hybrid_candidate_pool": True,
            "candidate_k": CANDIDATE_K,
            "cohere_output_k": args.cohere_k,
            "cohere_failure_fallback": "H0 only",
        },
        "metrics": metrics,
        "H_route_minus_H0": metric_diff(
            metrics["H_route"], metrics["H0"]
        ),
        "category_metrics": category_metrics,
        "routing": {
            "table_route_count": route_table_count,
            "cohere_route_count": route_cohere_count,
            "table_route_rate": route_table_count / max(1, stats["total"]),
            "cohere_route_rate": route_cohere_count / max(1, stats["total"]),
            "detector_tp": stats["detector_tp"],
            "detector_fp": stats["detector_fp"],
            "detector_tn": stats["detector_tn"],
            "detector_fn": stats["detector_fn"],
            "detector_precision": (
                stats["detector_tp"]
                / max(1, stats["detector_tp"] + stats["detector_fp"])
            ),
            "detector_recall": (
                stats["detector_tp"]
                / max(1, stats["detector_tp"] + stats["detector_fn"])
            ),
        },
        "outcomes": {
            "route_vs_h0": {
                "improvements": stats["route_improvements"],
                "regressions": stats["route_regressions"],
                "no_effects": stats["route_no_effects"],
            },
            "table_expansion_branch": {
                "query_count": route_table_count,
                "triggered_count": stats["table_triggered"],
                "added_sibling_queries": stats["table_added_queries"],
                "total_added_siblings": stats["table_added"],
                "improvements": stats["table_improvements"],
                "regressions": stats["table_regressions"],
                "no_effects": stats["table_no_effects"],
                "failures": stats["table_failures"],
            },
            "cohere_branch": {
                "query_count": route_cohere_count,
                "attempt_count": stats["cohere_attempts"],
                "success_count": stats["cohere_successes"],
                "failure_count": stats["cohere_failures"],
                "fallback_count": stats["cohere_fallbacks"],
                "success_rate": (
                    stats["cohere_successes"]
                    / max(1, stats["cohere_attempts"])
                ),
                "improvements": stats["cohere_improvements"],
                "regressions": stats["cohere_regressions"],
                "no_effects": stats["cohere_no_effects"],
                "top1_changed_rate": (
                    stats["cohere_top1_changed"]
                    / max(1, stats["cohere_attempts"])
                ),
                "top3_changed_rate": (
                    stats["cohere_top3_changed"]
                    / max(1, stats["cohere_attempts"])
                ),
                "top5_changed_rate": (
                    stats["cohere_top5_changed"]
                    / max(1, stats["cohere_attempts"])
                ),
                "mean_abs_rank_change": (
                    stats["cohere_abs_rank"]
                    / max(1, stats["cohere_rank_n"])
                ),
            },
        },
        "latency": {
            name: latency_stats(values)
            for name, values in latency.items()
            if values
        },
    }

    report = {
        "report_name": "hcmus-handbook-hybrid-routing-table-expansion-or-cohere",
        "schema_version": "1.0.0",
        "created_at": utc_now(),
        "summary": summary,
        "per_query": per_query,
    }
    atomic_write_json(args.output, report)

    print("\nBenchmark hoàn tất.")
    for name, values in metrics.items():
        m = values.get("overall", {})
        print(
            f"{name:12s} R@1={m.get('recall_at_1', 0):.4f} "
            f"R@3={m.get('recall_at_3', 0):.4f} "
            f"R@5={m.get('recall_at_5', 0):.4f} "
            f"R@10={m.get('recall_at_10', 0):.4f} "
            f"MRR={m.get('mrr_at_10', 0):.4f} "
            f"nDCG={m.get('ndcg_at_10', 0):.4f}"
        )
    print(
        f"Routing: table={route_table_count} | cohere={route_cohere_count} | "
        f"detector TP/FP/TN/FN="
        f"{stats['detector_tp']}/{stats['detector_fp']}/"
        f"{stats['detector_tn']}/{stats['detector_fn']}"
    )
    print(f"Artifact: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
