from __future__ import annotations

import argparse
from dataclasses import asdict, fields
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter, sleep
from typing import Any, Iterator, Literal, Mapping, Sequence
from urllib.parse import urlparse
from uuid import UUID

import numpy as np
from dotenv import load_dotenv
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent
load_dotenv(BACKEND_ROOT / ".env", override=False)
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from src.ingestion.schema import Chunk
from src.retrieval.config import (
    IngestionManifest,
    load_ingestion_manifest,
    sha256_file,
    validate_corpus_against_manifest,
    validate_sha256_hex,
)
from src.embeddings.embeddings import EmbeddingModelSpec
from src.retrieval.evaluation_schema import load_corpus_records
from src.database.qdrant.vector_store import (
    CollectionContract,
    QdrantConnectionConfig,
    QdrantVectorStore,
    SearchHit,
    VectorPoint,
    VectorStoreOperationError,
)

BUILD_SCHEMA_VERSION = "1.0.0"
EXPECTED_MODEL = "AITeamVN/Vietnamese_Embedding_v2"
EXPECTED_REVISION = "18b44161e041bf1d3a333ab5144b5b7b93f914d2"
EXPECTED_FINGERPRINT = "3987b3e4bfe5050e1230d5073effd31a57c22484396b3942e3cf045467222849"
EXPECTED_DIMENSION = 1024
MAX_NORM_TOLERANCE = 1e-3

PROCESSED = PROJECT_ROOT / "data" / "processed"
DEFAULT_MANIFEST = PROCESSED / "ingestion_manifest.json"
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "raw" / "STSV2025_ONLINE.pdf"
DEFAULT_CHUNKS = PROCESSED / "processed_chunks.jsonl"
DEFAULT_VALIDATION = PROCESSED / "chunk_stats.json"
DEFAULT_VECTORS = PROCESSED / "corpus_embeddings.npz"
DEFAULT_METADATA = PROCESSED / "corpus_embeddings.meta.json"
DEFAULT_REPORT = PROCESSED / "vector_index_build.json"
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "host.docker.internal"})
FloatMatrix = NDArray[np.float32]


class VectorIndexBuildError(RuntimeError):
    """Base error của pipeline xây dựng chỉ mục vector."""


class ConfigurationError(VectorIndexBuildError):
    """Báo tham số hoặc môi trường chạy không hợp lệ."""


class ArtifactError(VectorIndexBuildError):
    """Báo embedding artifact vi phạm contract."""


class VerificationError(VectorIndexBuildError):
    """Báo Qdrant staging collection không vượt verification."""


class ArtifactMetadata(BaseModel):
    """Schema strict của corpus_embeddings.meta.json."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    artifact_name: Literal["hcmus-handbook-corpus-embeddings"]
    schema_version: Literal["1.0.0"]
    status: Literal["verified"]
    created_at: datetime
    corpus_sha256: str
    source_sha256: str
    corpus_schema_version: str = Field(min_length=1)
    ingestion_version: str = Field(min_length=1)
    chunk_count: int = Field(ge=1)
    model_name: str
    model_revision: str
    embedding_fingerprint: str
    vector_dimension: int = Field(ge=1)
    vector_dtype: Literal["float32"]
    normalized: Literal[True]
    normalization_tolerance: float = Field(gt=0)
    query_prefix: str
    document_prefix: str
    vectors_content_sha256: str
    chunk_ids_content_sha256: str
    chunk_indexes_content_sha256: str
    vectors_file: str
    vectors_file_size_bytes: int = Field(ge=1)
    vectors_sha256: str
    build: dict[str, Any]
    batch_stats: dict[str, Any]
    runtime: dict[str, Any]

    @field_validator(
        "corpus_sha256", "source_sha256", "embedding_fingerprint",
        "vectors_content_sha256", "chunk_ids_content_sha256",
        "chunk_indexes_content_sha256", "vectors_sha256",
    )
    @classmethod
    def validate_hashes(cls, value: str) -> str:
        """Chuẩn hóa và kiểm tra một metadata SHA-256."""
        return validate_sha256_hex(value)

    @field_validator("created_at")
    @classmethod
    def validate_time(cls, value: datetime) -> datetime:
        """Yêu cầu timestamp có timezone và chuẩn hóa UTC."""
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at phải có timezone")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_contract(self) -> "ArtifactMetadata":
        """Đối chiếu artifact với embedding contract đã benchmark."""
        expected = {
            "model_name": EXPECTED_MODEL,
            "model_revision": EXPECTED_REVISION,
            "embedding_fingerprint": EXPECTED_FINGERPRINT,
            "vector_dimension": EXPECTED_DIMENSION,
            "query_prefix": "",
            "document_prefix": "",
        }
        mismatches = {
            key: {"expected": wanted, "actual": getattr(self, key)}
            for key, wanted in expected.items() if getattr(self, key) != wanted
        }
        if self.normalization_tolerance > MAX_NORM_TOLERANCE:
            mismatches["normalization_tolerance"] = {
                "expected_max": MAX_NORM_TOLERANCE,
                "actual": self.normalization_tolerance,
            }
        if self.batch_stats.get("text_count") != self.chunk_count:
            mismatches["batch_stats.text_count"] = {"actual": self.batch_stats.get("text_count")}
        if self.batch_stats.get("truncated_text_count") != 0:
            mismatches["batch_stats.truncated_text_count"] = {"actual": self.batch_stats.get("truncated_text_count")}
        if mismatches:
            raise ValueError(f"Embedding contract mismatch: {mismatches}")
        return self


def utc_now() -> str:
    """Trả timestamp UTC ISO 8601."""
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    """Khai báo và parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--validation-report", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--dependency-lock", type=Path, default=None)
    parser.add_argument("--vectors", type=Path, default=DEFAULT_VECTORS)
    parser.add_argument("--embedding-metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--mode", choices=["dense", "hybrid"], default="dense", help="Chế độ build index")
    parser.add_argument("--sparse-preprocessor", choices=["none", "vietnamese-segmented"], default="none", help="Cấu hình preprocessing cho BM25 (chỉ áp dụng khi --mode hybrid)")
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL"))
    parser.add_argument("--qdrant-api-key", default=os.getenv("QDRANT_API_KEY") or None)
    parser.add_argument("--qdrant-timeout", type=float, default=60.0)
    parser.add_argument("--prefer-grpc", action="store_true")
    parser.add_argument("--allow-remote-qdrant", action="store_true")
    parser.add_argument("--collection-prefix", default="hcmus_handbook")
    parser.add_argument("--upsert-batch-size", type=int, default=32)
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--retry-base-seconds", type=float, default=1.0)
    parser.add_argument("--skip-idempotency-check", action="store_true")
    parser.add_argument("--overwrite-report", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cloud-inference", action="store_true", help="Kích hoạt cloud inference cho Qdrant Cloud")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Fail-fast với CLI arguments không hợp lệ hoặc không an toàn."""
    if getattr(args, "mode", "dense") != "hybrid" and getattr(args, "sparse_preprocessor", "none") != "none":
        raise ConfigurationError("Chỉ được chỉ định sparse-preprocessor khi mode là hybrid.")
        
    for name in ("upsert_batch_size", "sample_size"):
        value = getattr(args, name)
        if isinstance(value, bool) or value < 1:
            raise ConfigurationError(f"--{name.replace('_', '-')} phải là số nguyên dương.")
    if isinstance(args.max_retries, bool) or args.max_retries < 0:
        raise ConfigurationError("--max-retries phải là số nguyên không âm.")
    for name in ("qdrant_timeout", "retry_base_seconds"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ConfigurationError(f"--{name.replace('_', '-')} phải là số hữu hạn dương.")
    if not args.collection_prefix.strip():
        raise ConfigurationError("--collection-prefix không được rỗng.")
    if args.report.exists() and not args.overwrite_report and not args.dry_run:
        raise ConfigurationError(f"Report đã tồn tại: {args.report.resolve()}; dùng --overwrite-report.")
    if args.dry_run:
        return
    if not args.qdrant_url:
        raise ConfigurationError("Thiếu QDRANT_URL trong backend/.env hoặc --qdrant-url.")
    parsed = urlparse(str(args.qdrant_url).strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ConfigurationError("Qdrant URL phải là HTTP(S) URL hợp lệ.")
    if parsed.hostname.lower() not in LOCAL_HOSTS and not args.allow_remote_qdrant:
        raise ConfigurationError("Qdrant remote yêu cầu --allow-remote-qdrant.")


def array_sha256(array: np.ndarray) -> str:
    """Hash dtype, shape và raw bytes của NumPy array."""
    value = np.ascontiguousarray(array)
    digest = sha256()
    digest.update(value.dtype.str.encode("ascii"))
    digest.update(json.dumps(value.shape).encode("ascii"))
    digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def load_metadata(path: Path) -> ArtifactMetadata:
    """Đọc embedding metadata bằng schema strict."""

    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy metadata: {path.resolve()}")
    try:
        return ArtifactMetadata.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ArtifactError(f"Embedding metadata không hợp lệ: {exc}") from exc


def validate_metadata_manifest(metadata: ArtifactMetadata, manifest: IngestionManifest) -> None:
    """Đảm bảo artifact được sinh từ đúng ingestion manifest hiện tại."""
    pairs = {
        "corpus_sha256": (metadata.corpus_sha256, manifest.chunks_sha256),
        "source_sha256": (metadata.source_sha256, manifest.source_sha256),
        "corpus_schema_version": (metadata.corpus_schema_version, manifest.schema_version),
        "ingestion_version": (metadata.ingestion_version, manifest.ingestion_version),
        "chunk_count": (metadata.chunk_count, manifest.chunk_count),
    }
    errors = {name: {"actual": actual, "expected": expected} for name, (actual, expected) in pairs.items() if actual != expected}
    if errors:
        raise ArtifactError(f"Artifact không khớp manifest: {errors}")


def validate_vectors(vectors: np.ndarray, metadata: ArtifactMetadata) -> FloatMatrix:
    """Kiểm tra dtype, shape, finite, zero và norm của vectors."""

    if vectors.dtype != np.float32 or vectors.shape != (metadata.chunk_count, metadata.vector_dimension):
        raise ArtifactError(f"Vector matrix sai dtype/shape: dtype={vectors.dtype}, shape={vectors.shape}.")
    if not np.isfinite(vectors).all():
        raise ArtifactError("Vector matrix chứa NaN hoặc Inf.")
    norms = np.linalg.norm(vectors.astype(np.float64, copy=False), axis=1)
    if np.any(norms <= 1e-12):
        raise ArtifactError("Vector matrix chứa zero vector.")
    error = float(np.max(np.abs(norms - 1.0)))
    if error > metadata.normalization_tolerance:
        raise ArtifactError(f"Vector norm vượt tolerance: maximum_error={error}.")
    return np.ascontiguousarray(vectors, dtype=np.float32)


def load_npz(path: Path, metadata: ArtifactMetadata) -> tuple[FloatMatrix, np.ndarray, np.ndarray]:
    """Đọc NPZ không pickle và xác minh file/content hashes."""

    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy NPZ: {path.resolve()}")
    if path.name != metadata.vectors_file or path.stat().st_size != metadata.vectors_file_size_bytes:
        raise ArtifactError("Tên hoặc kích thước NPZ không khớp metadata.")
    if sha256_file(path) != metadata.vectors_sha256:
        raise ArtifactError("NPZ SHA-256 không khớp metadata.")
    try:
        with np.load(path, allow_pickle=False) as artifact:
            if set(artifact.files) != {"vectors", "chunk_ids", "chunk_indexes"}:
                raise ArtifactError(f"NPZ fields không đúng: {artifact.files}.")
            vectors = np.asarray(artifact["vectors"]).copy()
            chunk_ids = np.asarray(artifact["chunk_ids"]).copy()
            indexes = np.asarray(artifact["chunk_indexes"]).copy()
    except ArtifactError:
        raise
    except Exception as exc:
        raise ArtifactError(f"Không thể đọc NPZ an toàn: {exc}") from exc
    if any(value.dtype.hasobject for value in (vectors, chunk_ids, indexes)):
        raise ArtifactError("NPZ không được chứa object array.")
    vectors = validate_vectors(vectors, metadata)
    if chunk_ids.shape != (metadata.chunk_count,) or chunk_ids.dtype.kind != "U":
        raise ArtifactError("chunk_ids phải là Unicode array một chiều đúng count.")
    if indexes.dtype != np.int64 or not np.array_equal(indexes, np.arange(metadata.chunk_count, dtype=np.int64)):
        raise ArtifactError("chunk_indexes phải là int64 liên tục 0..N-1.")
    for value in chunk_ids:
        if str(UUID(str(value))) != str(value):
            raise ArtifactError(f"chunk_id không canonical: {value!r}.")
    if len(set(chunk_ids.tolist())) != metadata.chunk_count:
        raise ArtifactError("NPZ chứa chunk_id trùng.")
    hashes = {
        "vectors": (array_sha256(vectors), metadata.vectors_content_sha256),
        "chunk_ids": (array_sha256(chunk_ids), metadata.chunk_ids_content_sha256),
        "chunk_indexes": (array_sha256(indexes), metadata.chunk_indexes_content_sha256),
    }
    mismatches = {name: {"actual": actual, "expected": expected} for name, (actual, expected) in hashes.items() if actual != expected}
    if mismatches:
        raise ArtifactError(f"NPZ content hash mismatch: {mismatches}")
    return vectors, chunk_ids, indexes


def load_chunks(path: Path) -> tuple[Chunk, ...]:
    """Khôi phục Chunk objects và sắp xếp theo chunk_index."""
    raw_records = load_corpus_records(path)
    init_fields = {field.name for field in fields(Chunk) if field.init}
    derived = {"page_num", "page_start", "page_end", "page_label"}
    chunks: list[Chunk] = []
    for record_id, record in raw_records.items():
        extras = set(record) - init_fields - derived
        if extras:
            raise ArtifactError(f"Chunk {record_id} có fields không hỗ trợ: {sorted(extras)}")
        try:
            chunk = Chunk(**{name: record[name] for name in init_fields if name in record})
        except (TypeError, ValueError) as exc:
            raise ArtifactError(f"Không thể khôi phục Chunk {record_id}: {exc}") from exc
        if chunk.chunk_id != record_id:
            raise ArtifactError(f"Chunk ID thay đổi sau restore: {record_id}.")
        if any(name in record and record[name] != getattr(chunk, name) for name in derived):
            raise ArtifactError(f"Derived page metadata sai ở Chunk {record_id}.")
        chunks.append(chunk)
    chunks.sort(key=lambda chunk: chunk.chunk_index if chunk.chunk_index is not None else -1)
    if [chunk.chunk_index for chunk in chunks] != list(range(len(chunks))):
        raise ArtifactError("Corpus chunk_index không liên tục từ 0.")
    return tuple(chunks)


def validate_row_mapping(chunks: Sequence[Chunk], ids: np.ndarray, indexes: np.ndarray) -> None:
    """Đối chiếu từng NPZ row với corpus chunk ID/index."""
    corpus_ids = np.asarray([chunk.chunk_id for chunk in chunks], dtype=np.str_)
    corpus_indexes = np.asarray([chunk.chunk_index for chunk in chunks], dtype=np.int64)
    if not np.array_equal(corpus_ids, ids) or not np.array_equal(corpus_indexes, indexes):
        raise ArtifactError("NPZ row order không khớp corpus chunk_id/chunk_index.")


def batch_ranges(total: int, size: int) -> Iterator[tuple[int, int]]:
    """Sinh các khoảng batch dạng [start, end)."""
    for start in range(0, total, size):
        yield start, min(start + size, total)


def is_transient(error: BaseException) -> bool:
    """Nhận diện timeout/transport/429/5xx có thể retry an toàn."""

    current = error
    while current.__cause__ is not None:
        current = current.__cause__
    status = getattr(current, "status_code", None)
    if status is None:
        status = getattr(getattr(current, "response", None), "status_code", None)
    if isinstance(status, int) and (status == 429 or 500 <= status <= 599):
        return True
    identity = f"{type(current).__module__}.{type(current).__name__}".lower()
    return any(word in identity for word in ("timeout", "transporterror", "connecterror", "connectionerror"))


def upsert_with_retry(store: QdrantVectorStore, points: Sequence[VectorPoint], args: argparse.Namespace) -> tuple[int, int]:
    """Upsert một batch và retry hữu hạn chỉ với lỗi tạm thời."""

    retries = 0
    rng = random.Random(42)
    while True:
        try:
            return store.upsert_points(points, batch_size=len(points), wait=True), retries
        except VectorStoreOperationError as exc:
            if retries >= args.max_retries or not is_transient(exc):
                raise
            delay = args.retry_base_seconds * (2**retries) + rng.uniform(0, args.retry_base_seconds * 0.25)
            retries += 1
            print(f"Transient Qdrant error; retry {retries}/{args.max_retries} sau {delay:.2f}s.", file=sys.stderr)
            sleep(delay)


def upload(store: QdrantVectorStore, chunks: Sequence[Chunk], vectors: FloatMatrix, args: argparse.Namespace, label: str) -> dict[str, Any]:
    """Build và upsert toàn bộ points theo batch, giữ đúng thứ tự dòng."""

    started = perf_counter()
    uploaded = retries = 0
    for number, (start, end) in enumerate(batch_ranges(len(chunks), args.upsert_batch_size), 1):
        points = store.build_points(chunks=chunks[start:end], vectors=vectors[start:end])
        count, retry_count = upsert_with_retry(store, points, args)
        uploaded += count
        retries += retry_count
        print(f"[{label}] {uploaded}/{len(chunks)} points; batch={number}")
    return {"name": label, "uploaded": uploaded, "retries": retries, "elapsed_seconds": perf_counter() - started}


def sample_indexes(total: int, count: int) -> tuple[int, ...]:
    """Chọn các sample index phân bố đều và deterministic."""
    count = min(total, count)
    if count <= 1:
        return (0,) if count else ()
    return tuple(sorted({round(index * (total - 1) / (count - 1)) for index in range(count)}))


def verify_samples(store: QdrantVectorStore, chunks: Sequence[Chunk], vectors: FloatMatrix, indexes: Sequence[int], args: argparse.Namespace) -> dict[str, Any]:
    """Đối chiếu payload và vector Qdrant với artifact gốc."""

    ids = [chunks[index].chunk_id for index in indexes]
    # Lấy raw points để verify tất cả named vectors (dense + sparse)
    raw_points = store._client.retrieve(
        collection_name=store.collection_name,
        ids=ids,
        with_payload=True,
        with_vectors=True
    )
    if len(raw_points) != len(ids):
        raise VerificationError("Không retrieve đủ sample points.")
    by_id = {str(point.id): point for point in raw_points}
    maximum_error = 0.0
    for index in indexes:
        chunk = chunks[index]
        point = by_id[chunk.chunk_id]
        if dict(point.payload) != store.build_payload(chunk):
            raise VerificationError(f"Payload mismatch: {chunk.chunk_id}.")

        point_vectors = point.vector or {}
        dense_vector = point_vectors.get(store._contract.vector_name) if isinstance(point_vectors, dict) else point_vectors
        if not dense_vector:
            raise VerificationError(f"Point thiếu dense vector: {chunk.chunk_id}.")

        error = float(np.max(np.abs(np.asarray(dense_vector, dtype=np.float64) - vectors[index].astype(np.float64))))
        maximum_error = max(maximum_error, error)
        if error > 1e-6:
            raise VerificationError(f"Vector round-trip mismatch: {chunk.chunk_id}, error={error}.")

        if args.mode == "hybrid" and store._contract.bm25_spec is not None:
            sparse_vector = point_vectors.get(store._contract.bm25_spec.vector_name) if isinstance(point_vectors, dict) else None
            if not sparse_vector:
                raise VerificationError(f"Point thiếu sparse vector BM25: {chunk.chunk_id}.")

    return {"count": len(indexes), "vector_max_abs_error": maximum_error}


def verify_tables(store: QdrantVectorStore, chunks: Sequence[Chunk]) -> dict[str, int]:
    """Đảm bảo mọi logical table group đủ parts và đúng thứ tự."""
    groups: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        if chunk.is_table and chunk.table_group_id:
            groups.setdefault(chunk.table_group_id, []).append(chunk)
    parts = 0
    for group_id, expected in groups.items():
        expected.sort(key=lambda chunk: (chunk.table_part_index or 0, chunk.page_start, chunk.chunk_index or 0))
        actual = store.get_table_siblings(group_id)
        if [hit.point_id for hit in actual] != [chunk.chunk_id for chunk in expected]:
            raise VerificationError(f"Table siblings mismatch: {group_id}.")
        parts += len(actual)
    return {"group_count": len(groups), "part_count": parts}


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    """Ghi report UTF-8 qua file tạm và atomic replace."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def safe_url(value: str) -> str:
    """Loại credential/query/fragment khỏi URL ghi vào report."""
    parsed = urlparse(value)
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{parsed.hostname or ''}{port}"


def preflight(args: argparse.Namespace) -> tuple[IngestionManifest, ArtifactMetadata, tuple[Chunk, ...], FloatMatrix, CollectionContract]:
    """Xác minh manifest/corpus/NPZ và tạo contract mà không gọi Qdrant."""

    manifest = load_ingestion_manifest(args.manifest)
    inspection = validate_corpus_against_manifest(
        manifest=manifest, source_path=args.source, chunks_path=args.chunks,
        validation_report_path=args.validation_report, dependency_lock_path=args.dependency_lock,
    )
    metadata = load_metadata(args.embedding_metadata)
    validate_metadata_manifest(metadata, manifest)
    vectors, ids, indexes = load_npz(args.vectors, metadata)
    chunks = load_chunks(args.chunks)
    if len(chunks) != manifest.chunk_count or len(chunks) != inspection.chunk_count:
        raise ArtifactError("Corpus count không đồng nhất.")
    validate_row_mapping(chunks, ids, indexes)
    spec = EmbeddingModelSpec(
        model_name=metadata.model_name, revision=metadata.model_revision,
        query_prefix=metadata.query_prefix, document_prefix=metadata.document_prefix,
        normalize_embeddings=True, expected_dimension=metadata.vector_dimension,
        trust_remote_code=False,
    )
    if spec.fingerprint != metadata.embedding_fingerprint:
        raise ArtifactError("EmbeddingModelSpec fingerprint không khớp metadata.")
        
    from src.retrieval.sparse.bm25 import Bm25Spec
    bm25_spec = None
    if getattr(args, "mode", "dense") == "hybrid":
        if getattr(args, "sparse_preprocessor", "none") == "vietnamese-segmented":
            from src.retrieval.sparse.vietnamese_preprocessor import VietnameseSegmentationSpec
            bm25_spec = Bm25Spec.vietnamese_segmented(VietnameseSegmentationSpec())
        else:
            bm25_spec = Bm25Spec()
        
    contract = CollectionContract.from_manifest_and_embedding(
        manifest=manifest, embedding_spec=spec,
        collection_prefix=args.collection_prefix, vector_name="dense", on_disk_vectors=False,
        bm25_spec=bm25_spec,
    )
    return manifest, metadata, chunks, vectors, contract


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Điều phối preflight, staging upsert, verification và report data."""
    started = perf_counter()
    started_at = utc_now()
    manifest, metadata, chunks, vectors, contract = preflight(args)
    print("Preflight PASS")
    print(f"Chunks                : {len(chunks)}")
    print(f"Vectors               : {vectors.shape} {vectors.dtype}")
    print(f"NPZ SHA-256           : {metadata.vectors_sha256}")
    print(f"Embedding fingerprint : {metadata.embedding_fingerprint}")
    print(f"Collection            : {contract.collection_name}")
    print("Alias promotion       : DISABLED")
    base: dict[str, Any] = {
        "schema_version": BUILD_SCHEMA_VERSION, "started_at": started_at,
        "corpus_sha256": manifest.chunks_sha256, "vectors_sha256": metadata.vectors_sha256,
        "embedding_fingerprint": metadata.embedding_fingerprint,
        "collection_name": contract.collection_name, "alias_promoted": False,
        "mode": args.mode,
    }
    if contract.bm25_spec:
        base["bm25_config"] = {
            "vector_name": contract.bm25_spec.vector_name,
            "fingerprint": contract.bm25_spec.fingerprint,
        }
        if contract.bm25_spec.segmentation is not None:
            base["sparse_preprocessor"] = "vietnamese-segmented"
            base["segmentation"] = contract.bm25_spec.segmentation.contract_payload()
        else:
            base["sparse_preprocessor"] = "none"
    if args.dry_run:
        print("Dry run PASS; không kết nối hoặc ghi Qdrant.")
        return {**base, "status": "dry_run_passed", "completed_at": utc_now(), "elapsed_seconds": perf_counter() - started}
    store = QdrantVectorStore(
        contract=contract,
        connection=QdrantConnectionConfig(
            url=str(args.qdrant_url), api_key=args.qdrant_api_key,
            timeout_seconds=args.qdrant_timeout, prefer_grpc=args.prefer_grpc,
            cloud_inference=args.cloud_inference,
        ),
    )
    created = store.create_collection(wait=True)
    count_before = store.count(exact=True)
    passes = [upload(store, chunks, vectors, args, "primary")]
    count_first = store.count(exact=True)
    if count_first != len(chunks):
        raise VerificationError(f"Count sai sau upsert: {count_first}/{len(chunks)}.")
    count_final = count_first

    if not args.skip_idempotency_check:
        passes.append(upload(store, chunks, vectors, args, "idempotency"))
        count_final = store.count(exact=True)
        if count_final != count_first:
            raise VerificationError("Idempotency upsert làm thay đổi point count.")

    indexes = sample_indexes(len(chunks), args.sample_size)
    verification = store.verify_collection(
        expected_count=len(chunks), sample_point_ids=[chunks[index].chunk_id for index in indexes]
    )
    samples = verify_samples(store, chunks, vectors, indexes, args)
    tables = verify_tables(store, chunks)
    print("Vector index build PASS")
    print(f"Point count : {count_final}")
    print(f"Samples     : {samples['count']}")
    print(f"Table groups: {tables['group_count']}")
    print("Alias promotion: SKIPPED — chờ P3.6 parity")
    return {
        **base, "status": "verified", "completed_at": utc_now(),
        "elapsed_seconds": perf_counter() - started,
        "qdrant": {
            "url": safe_url(str(args.qdrant_url)),
            "created": created,
            "count_before": count_before,
            "count_after": count_final,
            "cloud_inference": args.cloud_inference
        },
        "upsert_passes": passes,
        "verification": {"collection": asdict(verification), "samples": samples, "tables": tables},
    }


def main() -> int:
    """Chạy CLI, ghi success/failure report và trả exit code ổn định."""
    args = parse_args()
    started = perf_counter()
    started_at = utc_now()
    try:
        validate_args(args)
        report = run(args)
        if not args.dry_run:
            atomic_json(args.report, report)
            print(f"Build report: {args.report.resolve()}")
        return 0
    except KeyboardInterrupt:
        print("ERROR: Đã hủy bởi người dùng.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        if not getattr(args, "dry_run", False):
            try:
                atomic_json(args.report, {
                    "schema_version": BUILD_SCHEMA_VERSION, "status": "failed",
                    "started_at": started_at, "completed_at": utc_now(),
                    "elapsed_seconds": perf_counter() - started,
                    "alias_promoted": False,
                    "error": {"type": type(exc).__name__, "message": str(exc)},
                })
            except Exception as report_error:
                print(f"Không thể ghi failure report: {report_error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
