"""Promote the verified Hybrid collection to the production alias.

Safe by default: no alias mutation happens unless ``--apply`` is supplied.
This script is intentionally independent of Cohere, P1/RR and table expansion.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent
load_dotenv(BACKEND_ROOT / ".env", override=False)

DEFAULT_COLLECTION = (
    "hcmus_handbook_v1_0_0_vietnamese_embedding_v2_1b839efae1c4_"
    "3987b3e4bfe5_bm25_bffc2189edfa"
)
DEFAULT_ALIAS = "hcmus_handbook_current"
DEFAULT_POINTS = 823
DEFAULT_BUILD_REPORT = PROJECT_ROOT / "data" / "processed" / "vector_index_build_bm25_pyvi.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "vector_alias_promotion_hybrid.json"

EXPECTED_EMBEDDING_FINGERPRINT = "3987b3e4bfe5050e1230d5073effd31a57c22484396b3942e3cf045467222849"
EXPECTED_BM25_FINGERPRINT = "bffc2189edfa2b270baf1819c667ab43bc8650583e0819b2624943020cc13254"
EXPECTED_BM25_VECTOR = "bm25_vi_seg"
EXPECTED_DENSE_VECTOR = "dense"


class PromotionError(RuntimeError):
    """Promotion precondition or verification failure."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--alias", default=DEFAULT_ALIAS)
    parser.add_argument("--expected-points", type=int, default=DEFAULT_POINTS)
    parser.add_argument("--build-report", type=Path, default=DEFAULT_BUILD_REPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args()


def load_build_report(path: Path) -> dict:
    if not path.is_file():
        raise PromotionError(f"Không tìm thấy build report: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "verified":
        raise PromotionError(f"Build report chưa verified: {report.get('status')!r}")
    if report.get("mode") != "hybrid":
        raise PromotionError(f"Build report không phải Hybrid: {report.get('mode')!r}")
    if report.get("alias_promoted") is not False:
        raise PromotionError("Build report không còn ở trạng thái alias_promoted=false.")
    return report


def build_client() -> QdrantClient:
    url = os.getenv("QDRANT_URL") or os.getenv("QDRANT_HOST")
    api_key = os.getenv("QDRANT_API_KEY") or None
    if not url:
        raise PromotionError("Thiếu QDRANT_URL/QDRANT_HOST trong backend/.env.")
    if not url.startswith(("http://", "https://")):
        url = f"http://{url}"
    return QdrantClient(
        url=url,
        api_key=api_key,
        timeout=float(os.getenv("QDRANT_TIMEOUT", "60")),
        cloud_inference=True,
    )


def alias_target(client: QdrantClient, alias: str) -> str | None:
    for item in client.get_aliases().aliases:
        if item.alias_name == alias:
            return item.collection_name
    return None


def verify_collection(client: QdrantClient, collection: str, expected_points: int) -> dict:
    if not client.collection_exists(collection):
        raise PromotionError(f"Collection không tồn tại: {collection}")

    info = client.get_collection(collection)
    points = int(info.points_count or 0)
    if points != expected_points:
        raise PromotionError(f"Point count sai: expected={expected_points}, actual={points}")

    vectors = info.config.params.vectors
    if not isinstance(vectors, dict) or EXPECTED_DENSE_VECTOR not in vectors:
        raise PromotionError("Collection thiếu named dense vector.")
    if vectors[EXPECTED_DENSE_VECTOR].size != 1024:
        raise PromotionError("Dense vector dimension không phải 1024.")

    sparse = getattr(info.config.params, "sparse_vectors", None)
    if not isinstance(sparse, dict) or EXPECTED_BM25_VECTOR not in sparse:
        raise PromotionError("Collection thiếu sparse vector bm25_vi_seg.")

    metadata = getattr(info.config, "metadata", {}) or {}
    if metadata.get("embedding_fingerprint") != EXPECTED_EMBEDDING_FINGERPRINT:
        raise PromotionError("Embedding fingerprint của collection không khớp locked fingerprint.")
    if metadata.get("bm25_fingerprint") != EXPECTED_BM25_FINGERPRINT:
        raise PromotionError("BM25 fingerprint của collection không khớp locked fingerprint.")

    return {
        "collection": collection,
        "points_count": points,
        "dense_dimension": vectors[EXPECTED_DENSE_VECTOR].size,
        "dense_vector": EXPECTED_DENSE_VECTOR,
        "sparse_vector": EXPECTED_BM25_VECTOR,
        "embedding_fingerprint": metadata.get("embedding_fingerprint"),
        "bm25_fingerprint": metadata.get("bm25_fingerprint"),
        "status": str(info.status),
    }


def promote_atomically(client: QdrantClient, alias: str, collection: str, current: str | None) -> None:
    actions = []
    if current and current != collection:
        actions.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
    if current != collection:
        actions.append(models.CreateAliasOperation(create_alias=models.CreateAlias(alias_name=alias, collection_name=collection)))
    if actions:
        client.update_collection_aliases(change_aliases_operations=actions)


def main() -> int:
    args = parse_args()
    started = datetime.now(timezone.utc)
    report = load_build_report(args.build_report)
    if report.get("collection_name") != args.collection:
        raise PromotionError("Collection CLI không khớp build report.")
    if report.get("qdrant", {}).get("count_after") != args.expected_points:
        raise PromotionError("Build report point count không khớp expected-points.")
    if report.get("embedding_fingerprint") != EXPECTED_EMBEDDING_FINGERPRINT:
        raise PromotionError("Build report embedding fingerprint không khớp locked fingerprint.")
    if report.get("bm25_config", {}).get("fingerprint") != EXPECTED_BM25_FINGERPRINT:
        raise PromotionError("Build report BM25 fingerprint không khớp locked fingerprint.")

    client = build_client()
    target = verify_collection(client, args.collection, args.expected_points)
    current = alias_target(client, args.alias)

    result = {
        "timestamp_utc": started.isoformat(),
        "mode": "apply" if args.apply else "dry_run",
        "collection": args.collection,
        "alias": args.alias,
        "current_alias_target": current,
        "target_verification": target,
        "build_report": str(args.build_report),
        "build_status": report["status"],
        "alias_promoted": False,
    }

    if not args.apply:
        result["would_promote"] = current != args.collection
    else:
        promote_atomically(client, args.alias, args.collection, current)
        final_target = alias_target(client, args.alias)
        if final_target != args.collection:
            raise PromotionError(f"Alias verification failed: {final_target!r}")
        result["alias_promoted"] = True
        result["final_alias_target"] = final_target

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
