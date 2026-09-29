"""Promote Qdrant alias production sau khi build và dense parity đã PASS."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

import numpy as np
from dotenv import load_dotenv

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
load_dotenv(BACKEND_ROOT / ".env", override=False)
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from src.retrieval.config import load_ingestion_manifest, sha256_file
from src.embeddings.embeddings import build_vietnamese_embedding_v2_spec
from src.retrieval.evaluation_schema import load_corpus_records
from src.database.qdrant.vector_store import (
    DEFAULT_ALIAS_NAME,
    CollectionContract,
    QdrantConnectionConfig,
    QdrantVectorStore,
)

SCHEMA_VERSION = "1.0.0"
LOCKED_REVISION = "18b44161e041bf1d3a333ab5144b5b7b93f914d2"
LOCKED_FINGERPRINT = "3987b3e4bfe5050e1230d5073effd31a57c22484396b3942e3cf045467222849"
EXPECTED_POINT_COUNT = 823
EXPECTED_QUERY_COUNT = 60
SCORE_TOLERANCE = 1e-5
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "host.docker.internal"})

PROCESSED = PROJECT_ROOT / "data" / "processed"
EVALUATION = PROJECT_ROOT / "data" / "evaluation"
DEFAULT_MANIFEST = PROCESSED / "ingestion_manifest.json"
DEFAULT_CHUNKS = PROCESSED / "processed_chunks.jsonl"
DEFAULT_BUILD_REPORT = PROCESSED / "vector_index_build.json"
DEFAULT_PARITY_REPORT = EVALUATION / "dense_parity_report.json"
DEFAULT_QUERY_VECTORS = EVALUATION / "query_embeddings.npz"
DEFAULT_REPORT = PROCESSED / "vector_alias_promotion.json"


class AliasWorkflowError(RuntimeError):
    """Base error của production-alias workflow."""


class AliasWorkflowConfigurationError(AliasWorkflowError):
    """Báo CLI hoặc endpoint configuration không an toàn."""


class AliasWorkflowArtifactError(AliasWorkflowError):
    """Báo build/parity artifact không đủ điều kiện promotion."""


class AliasSmokeError(AliasWorkflowError):
    """Báo search qua alias không giống physical collection."""


def utc_now() -> str:
    """Trả timestamp UTC theo ISO 8601."""

    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    """Khai báo và parse CLI arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--build-report", type=Path, default=DEFAULT_BUILD_REPORT)
    parser.add_argument("--parity-report", type=Path, default=DEFAULT_PARITY_REPORT)
    parser.add_argument("--query-vectors", type=Path, default=DEFAULT_QUERY_VECTORS)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--alias-name", default=DEFAULT_ALIAS_NAME)
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL"))
    parser.add_argument("--qdrant-api-key", default=os.getenv("QDRANT_API_KEY") or None)
    parser.add_argument("--qdrant-timeout", type=float, default=float(os.getenv("QDRANT_TIMEOUT", "30")))
    parser.add_argument("--prefer-grpc", action="store_true")
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--smoke-query-count", type=int, default=5)
    parser.add_argument("--allow-remote-qdrant", action="store_true")
    parser.add_argument("--exercise-rollback", action="store_true")
    parser.add_argument("--apply", action="store_true", help="Thực sự mutate alias; mặc định chỉ preflight.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def is_remote_url(value: str) -> bool:
    """Trả True khi Qdrant URL không trỏ tới host local."""

    return (urlparse(value).hostname or "").casefold() not in LOCAL_HOSTS


def safe_url(value: str) -> str:
    """Loại credential, query và fragment khỏi URL ghi report."""

    parsed = urlparse(value)
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{parsed.hostname or ''}{port}"


def validate_args(args: argparse.Namespace) -> None:
    """Fail-fast với arguments sai hoặc remote mutation chưa xác nhận."""

    if not isinstance(args.qdrant_url, str) or not args.qdrant_url.strip():
        raise AliasWorkflowConfigurationError("Thiếu QDRANT_URL trong backend/.env hoặc --qdrant-url.")
    if not isinstance(args.alias_name, str) or not args.alias_name.strip():
        raise AliasWorkflowConfigurationError("--alias-name không được rỗng.")
    if isinstance(args.sample_size, bool) or args.sample_size < 1:
        raise AliasWorkflowConfigurationError("--sample-size phải là số nguyên dương.")
    if isinstance(args.smoke_query_count, bool) or args.smoke_query_count < 1:
        raise AliasWorkflowConfigurationError("--smoke-query-count phải là số nguyên dương.")
    if not math.isfinite(args.qdrant_timeout) or args.qdrant_timeout <= 0:
        raise AliasWorkflowConfigurationError("--qdrant-timeout phải là số hữu hạn lớn hơn 0.")
    if args.apply and is_remote_url(args.qdrant_url) and not args.allow_remote_qdrant:
        raise AliasWorkflowConfigurationError("Qdrant remote yêu cầu --allow-remote-qdrant.")
    if args.apply and args.output.exists() and not args.overwrite:
        raise AliasWorkflowConfigurationError("Promotion report đã tồn tại; dùng --overwrite để xác nhận thay thế.")


def load_json(path: Path, *, label: str) -> dict[str, Any]:
    """Đọc một JSON object bắt buộc tồn tại."""

    if not path.is_file():
        raise AliasWorkflowArtifactError(f"Không tìm thấy {label}: {path.resolve()}.")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AliasWorkflowArtifactError(f"{label} không phải JSON hợp lệ: {exc}.") from exc
    if not isinstance(value, dict):
        raise AliasWorkflowArtifactError(f"{label} phải là JSON object.")
    return value


def require_equal(actual: Any, expected: Any, *, label: str) -> None:
    """Báo artifact mismatch với expected/actual rõ ràng."""

    if actual != expected:
        raise AliasWorkflowArtifactError(f"{label} không khớp: expected={expected!r}, actual={actual!r}.")


def load_smoke_vectors(path: Path, *, expected_sha256: str, count: int) -> tuple[np.ndarray, tuple[str, ...]]:
    """Đọc một tập query vectors nhỏ đã được parity artifact khóa hash."""

    if not path.is_file():
        raise AliasWorkflowArtifactError(f"Không tìm thấy query artifact: {path.resolve()}.")
    require_equal(sha256_file(path), expected_sha256, label="query artifact SHA-256")
    try:
        with np.load(path, allow_pickle=False) as artifact:
            require_equal(set(artifact.files), {"vectors", "query_ids"}, label="query NPZ fields")
            vectors = np.asarray(artifact["vectors"], dtype=np.float32)
            query_ids = tuple(str(value) for value in artifact["query_ids"].tolist())
    except (OSError, ValueError, KeyError) as exc:
        raise AliasWorkflowArtifactError(f"Không đọc được query NPZ: {exc}.") from exc
    require_equal(vectors.shape, (EXPECTED_QUERY_COUNT, 1024), label="query vector shape")
    if not np.isfinite(vectors).all():
        raise AliasWorkflowArtifactError("Query vectors chứa NaN hoặc Inf.")
    if len(set(query_ids)) != EXPECTED_QUERY_COUNT:
        raise AliasWorkflowArtifactError("Query IDs không đủ 60 giá trị duy nhất.")
    indexes = np.linspace(0, EXPECTED_QUERY_COUNT - 1, num=min(count, EXPECTED_QUERY_COUNT), dtype=int)
    return np.ascontiguousarray(vectors[indexes]), tuple(query_ids[index] for index in indexes)


def preflight(args: argparse.Namespace) -> tuple[CollectionContract, tuple[str, ...], np.ndarray, tuple[str, ...], dict[str, Any]]:
    """Khóa chuỗi manifest→build→parity và tạo promotion inputs."""

    manifest = load_ingestion_manifest(args.manifest)
    corpus = load_corpus_records(args.chunks)
    build = load_json(args.build_report, label="vector index build report")
    parity = load_json(args.parity_report, label="dense parity report")
    require_equal(len(corpus), EXPECTED_POINT_COUNT, label="corpus count")
    require_equal(build.get("status"), "verified", label="build status")
    require_equal(build.get("alias_promoted"), False, label="build alias_promoted")
    require_equal(build.get("corpus_sha256"), manifest.chunks_sha256, label="build corpus hash")
    require_equal(build.get("embedding_fingerprint"), LOCKED_FINGERPRINT, label="build embedding fingerprint")
    require_equal(build.get("qdrant", {}).get("count_after"), EXPECTED_POINT_COUNT, label="build point count")
    require_equal(parity.get("status"), "passed", label="parity status")
    require_equal(parity.get("gate", {}).get("passed"), True, label="parity gate")
    require_equal(parity.get("qdrant", {}).get("point_count"), EXPECTED_POINT_COUNT, label="parity point count")
    require_equal(parity.get("corpus", {}).get("corpus_sha256"), manifest.chunks_sha256, label="parity corpus hash")
    require_equal(parity.get("embedding", {}).get("embedding_fingerprint"), LOCKED_FINGERPRINT, label="parity embedding fingerprint")
    require_equal(parity.get("qdrant", {}).get("build_report_sha256"), sha256_file(args.build_report), label="parity build-report hash")
    require_equal(parity.get("configuration", {}).get("qdrant_url"), safe_url(args.qdrant_url), label="parity Qdrant URL")
    spec = build_vietnamese_embedding_v2_spec(revision=LOCKED_REVISION)
    require_equal(spec.fingerprint, LOCKED_FINGERPRINT, label="runtime embedding fingerprint")
    contract = CollectionContract.from_manifest_and_embedding(manifest=manifest, embedding_spec=spec)
    require_equal(build.get("collection_name"), contract.collection_name, label="build collection name")
    require_equal(parity.get("qdrant", {}).get("collection_name"), contract.collection_name, label="parity collection name")
    sample_ids = tuple(corpus.keys())[: min(args.sample_size, len(corpus))]
    vectors, query_ids = load_smoke_vectors(
        args.query_vectors,
        expected_sha256=parity["gold_set"]["query_vectors_sha256"],
        count=args.smoke_query_count,
    )
    evidence = {
        "build_report_sha256": sha256_file(args.build_report),
        "parity_report_sha256": sha256_file(args.parity_report),
        "query_vectors_sha256": sha256_file(args.query_vectors),
        "corpus_sha256": manifest.chunks_sha256,
        "embedding_fingerprint": spec.fingerprint,
    }
    return contract, sample_ids, vectors, query_ids, evidence


def smoke_alias(store: QdrantVectorStore, *, alias_name: str, vectors: np.ndarray, query_ids: Sequence[str]) -> list[dict[str, Any]]:
    """So sánh search qua physical collection và alias trên các query cố định."""

    require_equal(store.count(exact=True, collection_name=alias_name), EXPECTED_POINT_COUNT, label="alias point count")
    rows: list[dict[str, Any]] = []
    for query_id, vector in zip(query_ids, vectors, strict=True):
        physical = store.search_dense(vector, limit=10, collection_name=store.collection_name)
        aliased = store.search_dense(vector, limit=10, collection_name=alias_name)
        physical_ids = tuple(hit.point_id for hit in physical)
        alias_ids = tuple(hit.point_id for hit in aliased)
        if physical_ids != alias_ids:
            raise AliasSmokeError(f"Alias top-10 order lệch physical collection cho {query_id}.")
        maximum_error = max((abs(left.score - right.score) for left, right in zip(physical, aliased, strict=True)), default=0.0)
        if maximum_error > SCORE_TOLERANCE:
            raise AliasSmokeError(f"Alias score lệch physical collection cho {query_id}: {maximum_error}.")
        rows.append({"query_id": query_id, "top_10_order_equal": True, "maximum_score_difference": maximum_error})
    return rows


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    """Ghi promotion report UTF-8 bằng atomic replace."""

    resolved = path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_name(f".{resolved.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(resolved)
    finally:
        if temporary.exists():
            temporary.unlink()


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Verify, promote, smoke test, optional rollback drill và ghi report."""

    started = perf_counter()
    contract, sample_ids, vectors, query_ids, evidence = preflight(args)
    store = QdrantVectorStore(
        contract=contract,
        connection=QdrantConnectionConfig(
            url=args.qdrant_url,
            api_key=args.qdrant_api_key,
            timeout_seconds=args.qdrant_timeout,
            prefer_grpc=args.prefer_grpc,
        ),
    )
    store.assert_collection_contract()
    verification = store.verify_collection(expected_count=EXPECTED_POINT_COUNT, sample_point_ids=sample_ids)
    previous = store.resolve_alias(args.alias_name)
    print("Promotion preflight PASS")
    print(f"Collection : {contract.collection_name}")
    print(f"Alias      : {args.alias_name} -> {previous}")
    print(f"Points     : {verification.actual_count}")
    if not args.apply:
        print("DRY RUN: alias chưa bị thay đổi; thêm --apply để promote.")
        return {"status": "dry_run_passed", "previous_collection": previous}

    promotion = None
    rollback_drill: dict[str, Any] = {"requested": args.exercise_rollback, "executed": False}
    try:
        promotion = store.promote_alias(
            alias_name=args.alias_name,
            expected_point_count=EXPECTED_POINT_COUNT,
            sample_point_ids=sample_ids,
        )
        smoke = smoke_alias(store, alias_name=args.alias_name, vectors=vectors, query_ids=query_ids)
        if args.exercise_rollback and promotion.changed:
            rolled_back = store.rollback_alias(
                alias_name=args.alias_name,
                previous_collection=promotion.previous_collection,
            )
            require_equal(store.resolve_alias(args.alias_name), promotion.previous_collection, label="rollback target")
            restored = store.promote_alias(
                alias_name=args.alias_name,
                expected_point_count=EXPECTED_POINT_COUNT,
                sample_point_ids=sample_ids,
            )
            smoke = smoke_alias(store, alias_name=args.alias_name, vectors=vectors, query_ids=query_ids)
            rollback_drill = {
                "requested": True,
                "executed": True,
                "rollback": asdict(rolled_back),
                "restore": asdict(restored),
            }
        final_target = store.resolve_alias(args.alias_name)
        require_equal(final_target, contract.collection_name, label="final alias target")
    except Exception:
        if promotion is not None and promotion.changed:
            store.rollback_alias(
                alias_name=args.alias_name,
                previous_collection=promotion.previous_collection,
            )
        raise

    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "promoted_and_verified",
        "completed_at": utc_now(),
        "elapsed_seconds": perf_counter() - started,
        "qdrant_url": safe_url(args.qdrant_url),
        "alias_name": args.alias_name,
        "previous_collection": previous,
        "target_collection": contract.collection_name,
        "final_alias_target": final_target,
        "promotion": asdict(promotion),
        "rollback_drill": rollback_drill,
        "collection_verification": asdict(verification),
        "smoke_queries": smoke,
        "evidence": evidence,
    }
    atomic_json(args.output, report)
    print("Alias promotion PASS")
    print(f"Final alias: {args.alias_name} -> {final_target}")
    print(f"Report     : {args.output.resolve()}")
    return report


def main() -> int:
    """Chạy CLI và chuyển exception thành exit code ổn định."""

    args = parse_args()
    try:
        validate_args(args)
        run(args)
    except KeyboardInterrupt:
        print("ERROR: Đã hủy bởi người dùng.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
