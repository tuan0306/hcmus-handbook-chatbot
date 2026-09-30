"""Chạy TableDetector trên approved 60-query gold set với Hybrid retrieval đã lock."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

from dotenv import load_dotenv

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"

for root in (BACKEND_ROOT,):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

load_dotenv(BACKEND_ROOT / ".env", override=False)

from evaluate_dense_parity import load_embedding_artifact, locked_embedding_spec
from src.database.qdrant.vector_store import (
    CollectionContract,
    QdrantConnectionConfig,
    QdrantVectorStore,
)
from src.retrieval.config import load_ingestion_manifest
from src.retrieval.dense.dense_retriever import map_search_hit
from src.retrieval.detection.table_detector import TableDetector
from src.retrieval.evaluation_schema import load_gold_dataset
from src.retrieval.sparse.bm25 import Bm25Spec
from src.retrieval.sparse.vietnamese_preprocessor import VietnameseSegmentationSpec

GOLD_METADATA = EVALUATION_DIR / "retrieval_gold.meta.json"
GOLD_QUERIES = EVALUATION_DIR / "retrieval_gold.jsonl"
QUERY_VECTORS = EVALUATION_DIR / "query_embeddings.npz"
QUERY_METADATA = EVALUATION_DIR / "query_embeddings.meta.json"
MANIFEST = PROJECT_ROOT / "data" / "processed" / "ingestion_manifest.json"
OUTPUT = EVALUATION_DIR / "table_detector_60.json"

COLLECTION = (
    "hcmus_handbook_v1_0_0_vietnamese_embedding_v2_1b839efae1c4_"
    "3987b3e4bfe5_bm25_bffc2189edfa"
)

DENSE_PREFETCH = 30
SPARSE_PREFETCH = 20
CANDIDATE_K = 30
RRF_K = 3
DENSE_WEIGHT = 1.0
SPARSE_WEIGHT = 0.45


def main() -> int:
    manifest = load_ingestion_manifest(MANIFEST)
    dataset = load_gold_dataset(
        metadata_path=GOLD_METADATA,
        queries_path=GOLD_QUERIES,
    )
    if len(dataset.queries) != 60:
        raise RuntimeError(f"Gold set phải có 60 query, hiện có {len(dataset.queries)}.")

    query_artifact = load_embedding_artifact(
        vectors_path=QUERY_VECTORS,
        metadata_path=QUERY_METADATA,
        id_field="query_ids",
        expected_rows=60,
        corpus_sha256=manifest.chunks_sha256,
        source_sha256=manifest.source_sha256,
        label="query",
    )
    query_vectors = {
        query_id: vector
        for query_id, vector in zip(query_artifact.ids, query_artifact.vectors)
    }

    bm25_spec = Bm25Spec.vietnamese_segmented(VietnameseSegmentationSpec())
    embedding_spec = locked_embedding_spec()
    contract = CollectionContract.from_manifest_and_embedding(
        manifest=manifest,
        embedding_spec=embedding_spec,
        bm25_spec=bm25_spec,
    )
    if contract.collection_name != COLLECTION:
        raise RuntimeError(
            "Collection contract không khớp collection Hybrid đã lock: "
            f"{contract.collection_name} != {COLLECTION}"
        )

    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY") or None
    if not url:
        raise RuntimeError("Thiếu QDRANT_URL trong backend/.env.")

    store = QdrantVectorStore(
        contract=contract,
        connection=QdrantConnectionConfig(
            url=url,
            api_key=api_key,
            timeout_seconds=float(os.getenv("QDRANT_TIMEOUT", "60")),
            cloud_inference=True,
        ),
    )

    actual_count = store.count(exact=True, collection_name=COLLECTION)
    if actual_count != 823:
        raise RuntimeError(f"Collection phải có 823 points, hiện có {actual_count}.")

    detector = TableDetector()
    rows: list[dict[str, Any]] = []
    started_all = perf_counter()

    for index, gold in enumerate(dataset.queries, start=1):
        vector = query_vectors[gold.query_id]
        started = perf_counter()
        hits = store.search_hybrid(
            dense_query_vector=vector,
            sparse_query_text=gold.question,
            dense_limit=DENSE_PREFETCH,
            sparse_limit=SPARSE_PREFETCH,
            limit=CANDIDATE_K,
            rrf_k=RRF_K,
            rrf_weights=(DENSE_WEIGHT, SPARSE_WEIGHT),
            collection_name=COLLECTION,
        )
        retrieval_ms = (perf_counter() - started) * 1000.0

        candidates = tuple(
            map_search_hit(hit, rank=rank)
            for rank, hit in enumerate(hits, start=1)
        )
        result = detector.detect(gold.question, candidates)
        evidence = result.evidence

        gold_category = (
            gold.category.value
            if hasattr(gold.category, "value")
            else str(gold.category)
        )
        expected = (
            "table" if gold_category in {"table_one_page", "table_multi_page"}
            else "non_table" if gold_category != "ambiguous"
            else "ambiguous"
        )

        rows.append(
            {
                "index": index,
                "query_id": gold.query_id,
                "question": gold.question,
                "category": gold_category,
                "expected_class": expected,
                "predicted_table": result.is_table_related,
                "confidence": result.confidence,
                "candidate_group_ids": list(result.candidate_group_ids),
                "retrieval_ms": retrieval_ms,
                "evidence": {
                    "best_table_rank": evidence.best_table_rank,
                    "table_ratio_5": evidence.table_ratio_5,
                    "table_ratio_10": evidence.table_ratio_10,
                    "table_ratio_20": evidence.table_ratio_20,
                    "table_ratio_30": evidence.table_ratio_30,
                    "table_rank_mass": evidence.table_rank_mass,
                    "top_table_group_id": evidence.top_table_group_id,
                    "top_table_group_count": evidence.top_table_group_count,
                    "top_table_group_rank_mass": evidence.top_table_group_rank_mass,
                    "table_group_count": evidence.table_group_count,
                    "metadata_richness": evidence.metadata_richness,
                    "lexical_evidence": evidence.lexical_evidence,
                    "threshold": evidence.threshold,
                    "reason": evidence.reason,
                },
            }
        )
        print(
            f"[{index:02d}/60] {gold.query_id:<18} "
            f"gold={expected:<9} predicted={'TABLE' if result.is_table_related else 'NON_TABLE':<9} "
            f"conf={result.confidence:.3f} "
            f"reason={evidence.reason}"
        )

    explicit = [row for row in rows if row["expected_class"] != "ambiguous"]
    table_rows = [row for row in explicit if row["expected_class"] == "table"]
    non_table_rows = [row for row in explicit if row["expected_class"] == "non_table"]
    tp = sum(row["predicted_table"] for row in table_rows)
    fn = len(table_rows) - tp
    fp = sum(row["predicted_table"] for row in non_table_rows)
    tn = len(non_table_rows) - fp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    report = {
        "configuration": {
            "collection": COLLECTION,
            "dense_prefetch": DENSE_PREFETCH,
            "sparse_prefetch": SPARSE_PREFETCH,
            "candidate_k": CANDIDATE_K,
            "rrf_k": RRF_K,
            "dense_rrf_weight": DENSE_WEIGHT,
            "sparse_rrf_weight": SPARSE_WEIGHT,
            "detector_threshold": detector.config.min_rank_mass_threshold,
        },
        "summary": {
            "total_queries": len(rows),
            "ambiguous_queries": sum(row["expected_class"] == "ambiguous" for row in rows),
            "explicit_queries": len(explicit),
            "table_queries": len(table_rows),
            "non_table_queries": len(non_table_rows),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "elapsed_seconds": perf_counter() - started_all,
        },
        "queries": rows,
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== TABLE DETECTOR SUMMARY ===")
    print(f"Queries   : {len(rows)} (ambiguous={len(rows) - len(explicit)})")
    print(f"TP / FP   : {tp} / {fp}")
    print(f"TN / FN   : {tn} / {fn}")
    print(f"Precision  : {precision:.4f}")
    print(f"Recall     : {recall:.4f}")
    print(f"F1         : {f1:.4f}")
    print(f"Report     : {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
