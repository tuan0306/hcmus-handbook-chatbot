from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import random
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

for output_stream in (sys.stdout, sys.stderr):
    if hasattr(output_stream, "reconfigure"):
        output_stream.reconfigure(encoding="utf-8")


BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent

if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


from src.retrieval.config import (
    IngestionManifest,
    load_ingestion_manifest,
    sha256_file,
    validate_corpus_against_manifest,
)
from src.embeddings.embeddings import (
    EmbeddingBatch,
    EmbeddingModelSpec,
    SentenceTransformerEmbeddingAdapter,
    build_vietnamese_embedding_v2_spec,
)
from src.retrieval.evaluation_schema import (
    load_corpus_records,
)


ARTIFACT_SCHEMA_VERSION = "1.0.0"
ARTIFACT_NAME = "hcmus-handbook-corpus-embeddings"

LOCKED_MODEL_REVISION = (
    "18b44161e041bf1d3a333ab5144b5b7b93f914d2"
)
EXPECTED_MODEL_NAME = "AITeamVN/Vietnamese_Embedding_v2"
EXPECTED_VECTOR_DIMENSION = 1024
EXPECTED_EMBEDDING_FINGERPRINT = (
    "3987b3e4bfe5050e1230d5073effd31a57c22484396b3942e3cf045467222849"
)
NORMALIZATION_TOLERANCE = 1e-3

DEFAULT_RANDOM_SEED = 42
DEFAULT_BATCH_SIZE = 8

DEFAULT_MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "ingestion_manifest.json"
)
DEFAULT_SOURCE_PATH = (
    PROJECT_ROOT / "data" / "raw" / "STSV2025_ONLINE.pdf"
)
DEFAULT_CHUNKS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "processed_chunks.jsonl"
)
DEFAULT_VALIDATION_REPORT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "chunk_stats.json"
)
DEFAULT_VECTORS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "corpus_embeddings.npz"
)
DEFAULT_METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "corpus_embeddings.meta.json"
)

FloatMatrix = NDArray[np.float32]


class CorpusEmbeddingBuildError(RuntimeError):
    """Base error của pipeline tạo embedding corpus ngoại tuyến."""


class CorpusEmbeddingConfigurationError(CorpusEmbeddingBuildError):
    """CLI, path hoặc embedding contract không hợp lệ."""


class CorpusEmbeddingDataError(CorpusEmbeddingBuildError):
    """Corpus record hoặc quan hệ row-to-chunk không hợp lệ."""


class CorpusEmbeddingArtifactError(CorpusEmbeddingBuildError):
    """Vector output hoặc artifact sau khi ghi không hợp lệ."""


@dataclass(frozen=True, slots=True)
class CorpusEmbeddingRecord:
    chunk_id: str
    chunk_index: int
    content: str


def utc_now_iso() -> str:
    """Trả thời điểm UTC hiện tại theo định dạng ISO 8601 có timezone."""
    return datetime.now(timezone.utc).isoformat()


def package_version(package_name: str) -> str | None:
    """Đọc phiên bản package đã cài hoặc trả None nếu package không tồn tại."""
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def parse_args() -> argparse.Namespace:
    """Khai báo và parse toàn bộ tham số dòng lệnh của pipeline."""
    
    parser = argparse.ArgumentParser(
        description=(
            "Sinh NPZ dense embeddings bất biến cho HCMUS handbook corpus."
        )
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_PATH)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument(
        "--validation-report",
        type=Path,
        default=DEFAULT_VALIDATION_REPORT_PATH,
    )
    parser.add_argument(
        "--dependency-lock",
        type=Path,
        default=None,
        help="Bắt buộc nếu ingestion manifest khai báo dependency lock.",
    )
    parser.add_argument("--vectors-output", type=Path, default=DEFAULT_VECTORS_PATH)
    parser.add_argument("--metadata-output", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--device", default=None, help="cpu, cuda hoặc cuda:0")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--show-progress-bar", action="store_true")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Không tải model từ Hugging Face; chỉ dùng cache local.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Cho phép thay thế cả NPZ và metadata đã tồn tại.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ chạy preflight; không load model và không ghi output.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Kiểm tra tính hợp lệ và an toàn của CLI arguments trước khi xử lý."""
    
    if isinstance(args.batch_size, bool) or args.batch_size < 1:
        raise CorpusEmbeddingConfigurationError(
            "--batch-size phải là số nguyên dương."
        )
    if args.torch_threads is not None and (
        isinstance(args.torch_threads, bool) or args.torch_threads < 1
    ):
        raise CorpusEmbeddingConfigurationError(
            "--torch-threads phải là số nguyên dương hoặc bỏ trống."
        )
    if args.vectors_output.resolve() == args.metadata_output.resolve():
        raise CorpusEmbeddingConfigurationError(
            "NPZ output và metadata output không được cùng một path."
        )
    if not args.dry_run and not args.overwrite:
        existing = [
            path.resolve()
            for path in (args.vectors_output, args.metadata_output)
            if path.exists()
        ]
        if existing:
            raise CorpusEmbeddingConfigurationError(
                "Artifact đã tồn tại; từ chối ghi đè: "
                f"{existing}. Dùng --overwrite khi đã chủ động xác nhận."
            )


def configure_runtime(*, seed: int, torch_threads: int | None) -> None:
    """Cố định random seed và số Torch CPU threads để tăng tính tái lập."""
    
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch_threads is not None:
        torch.set_num_threads(torch_threads)


def normalize_corpus_records(
    raw_corpus: Mapping[str, Mapping[str, Any]],
) -> tuple[CorpusEmbeddingRecord, ...]:
    """Validate corpus records và sắp xếp chúng theo chunk_index liên tục."""
    
    records: list[CorpusEmbeddingRecord] = []
    for raw_chunk_id, raw_record in raw_corpus.items():
        try:
            chunk_id = str(UUID(str(raw_chunk_id)))
        except (TypeError, ValueError, AttributeError) as exc:
            raise CorpusEmbeddingDataError(
                f"chunk_id không hợp lệ: {raw_chunk_id!r}."
            ) from exc
        chunk_index = raw_record.get("chunk_index")
        content = raw_record.get("content")
        if (
            isinstance(chunk_index, bool)
            or not isinstance(chunk_index, int)
            or chunk_index < 0
        ):
            raise CorpusEmbeddingDataError(
                f"Chunk {chunk_id} có chunk_index không hợp lệ: "
                f"{chunk_index!r}."
            )
        if not isinstance(content, str) or not content.strip():
            raise CorpusEmbeddingDataError(
                f"Chunk {chunk_id} có content rỗng hoặc sai kiểu."
            )
        records.append(
            CorpusEmbeddingRecord(
                chunk_id=chunk_id,
                chunk_index=chunk_index,
                content=content,
            )
        )
    records.sort(key=lambda record: record.chunk_index)
    indexes = [record.chunk_index for record in records]
    if indexes != list(range(len(records))):
        raise CorpusEmbeddingDataError(
            "chunk_index phải liên tục, duy nhất và bắt đầu từ 0."
        )
    chunk_ids = [record.chunk_id for record in records]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise CorpusEmbeddingDataError("Corpus chứa chunk_id trùng.")
    return tuple(records)


def build_embedding_spec(*, local_files_only: bool) -> EmbeddingModelSpec:
    """Tạo và xác minh Vietnamese-v2 embedding contract đã khóa bởi benchmark."""
    
    base = build_vietnamese_embedding_v2_spec(
        revision=LOCKED_MODEL_REVISION
    )
    spec = EmbeddingModelSpec(
        model_name=base.model_name,
        revision=base.revision,
        query_prefix=base.query_prefix,
        document_prefix=base.document_prefix,
        normalize_embeddings=base.normalize_embeddings,
        expected_dimension=base.expected_dimension,
        trust_remote_code=base.trust_remote_code,
        local_files_only=local_files_only,
    )
    if spec.model_name != EXPECTED_MODEL_NAME:
        raise CorpusEmbeddingConfigurationError("Model name lệch contract.")
    if spec.revision != LOCKED_MODEL_REVISION:
        raise CorpusEmbeddingConfigurationError("Model revision lệch contract.")
    if spec.expected_dimension != EXPECTED_VECTOR_DIMENSION:
        raise CorpusEmbeddingConfigurationError("Vector dimension lệch contract.")
    if spec.query_prefix or spec.document_prefix:
        raise CorpusEmbeddingConfigurationError("Embedding prefix lệch contract.")
    if not spec.normalize_embeddings:
        raise CorpusEmbeddingConfigurationError("Embedding phải được normalize.")
    if spec.fingerprint != EXPECTED_EMBEDDING_FINGERPRINT:
        raise CorpusEmbeddingConfigurationError(
            "Embedding fingerprint lệch benchmark đã khóa: "
            f"expected={EXPECTED_EMBEDDING_FINGERPRINT}, "
            f"actual={spec.fingerprint}."
        )
    return spec


def validate_vector_matrix(
    vectors: Any,
    *,
    expected_rows: int,
    expected_dimension: int,
) -> FloatMatrix:
    """Xác minh shape, dtype, giá trị hữu hạn và norm của ma trận embedding."""
    
    if not isinstance(vectors, np.ndarray):
        raise CorpusEmbeddingArtifactError("Embedding output phải là ndarray.")
    if vectors.dtype != np.float32:
        raise CorpusEmbeddingArtifactError(
            f"Embedding dtype phải là float32, actual={vectors.dtype}."
        )
    expected_shape = (expected_rows, expected_dimension)
    if vectors.shape != expected_shape:
        raise CorpusEmbeddingArtifactError(
            f"Embedding shape sai: expected={expected_shape}, "
            f"actual={vectors.shape}."
        )
    if not np.isfinite(vectors).all():
        invalid_count = int(
            vectors.size - np.count_nonzero(np.isfinite(vectors))
        )
        raise CorpusEmbeddingArtifactError(
            f"Embedding có NaN/Inf: invalid_values={invalid_count}."
        )
    validation_norms = np.linalg.norm(
        vectors.astype(np.float64, copy=False), axis=1
    )
    zero_indexes = np.flatnonzero(validation_norms <= 1e-12)
    if zero_indexes.size:
        raise CorpusEmbeddingArtifactError(
            "Embedding có zero vector tại indexes="
            f"{zero_indexes[:20].tolist()}."
        )
    maximum_norm_error = float(np.max(np.abs(validation_norms - 1.0)))
    if maximum_norm_error > NORMALIZATION_TOLERANCE:
        raise CorpusEmbeddingArtifactError(
            "Embedding chưa normalize đúng contract: "
            f"min_norm={validation_norms.min():.8f}, "
            f"max_norm={validation_norms.max():.8f}, "
            f"maximum_error={maximum_norm_error:.8f}."
        )
    return np.ascontiguousarray(vectors, dtype=np.float32)


def sha256_array(array: np.ndarray) -> str:
    """Tính SHA-256 có bao gồm dtype, shape và raw bytes của NumPy array."""
    
    contiguous = np.ascontiguousarray(array)
    digest = sha256()
    digest.update(contiguous.dtype.str.encode("ascii"))
    digest.update(json.dumps(contiguous.shape).encode("ascii"))
    digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


def atomic_write_artifacts(
    *,
    vectors_path: Path,
    metadata_path: Path,
    vectors: FloatMatrix,
    chunk_ids: np.ndarray,
    chunk_indexes: np.ndarray,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Ghi NPZ và metadata qua file tạm rồi thay thế atomically từng artifact."""
    
    vectors_path = vectors_path.resolve()
    metadata_path = metadata_path.resolve()
    vectors_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}-{os.urandom(6).hex()}"
    vectors_temp = vectors_path.with_name(f".{vectors_path.name}.{token}.tmp")
    metadata_temp = metadata_path.with_name(f".{metadata_path.name}.{token}.tmp")
    try:
        with vectors_temp.open("wb") as stream:
            np.savez_compressed(
                stream,
                vectors=vectors,
                chunk_ids=chunk_ids,
                chunk_indexes=chunk_indexes,
            )
            stream.flush()
            os.fsync(stream.fileno())
        npz_sha256 = sha256_file(vectors_temp)
        finalized_metadata = {
            **metadata,
            "vectors_file": vectors_path.name,
            "vectors_file_size_bytes": vectors_temp.stat().st_size,
            "vectors_sha256": npz_sha256,
        }
        serialized = json.dumps(
            finalized_metadata,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        with metadata_temp.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(serialized)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        vectors_temp.replace(vectors_path)
        metadata_temp.replace(metadata_path)
        return finalized_metadata
    finally:
        for temporary_path in (vectors_temp, metadata_temp):
            if temporary_path.exists():
                temporary_path.unlink()


def verify_written_artifacts(*, vectors_path: Path, metadata_path: Path) -> None:
    """Đọc lại NPZ/metadata vừa ghi và xác minh toàn bộ artifact contract."""
    
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if sha256_file(vectors_path) != metadata.get("vectors_sha256"):
        raise CorpusEmbeddingArtifactError(
            "NPZ SHA-256 không khớp metadata sau khi ghi."
        )
    with np.load(vectors_path, allow_pickle=False) as artifact:
        if set(artifact.files) != {"vectors", "chunk_ids", "chunk_indexes"}:
            raise CorpusEmbeddingArtifactError(
                f"NPZ fields không đúng contract: {artifact.files}."
            )
        vectors = artifact["vectors"]
        chunk_ids = artifact["chunk_ids"]
        chunk_indexes = artifact["chunk_indexes"]
        if vectors.dtype.hasobject or chunk_ids.dtype.hasobject:
            raise CorpusEmbeddingArtifactError("NPZ không được chứa object array.")
        validate_vector_matrix(
            vectors,
            expected_rows=int(metadata["chunk_count"]),
            expected_dimension=int(metadata["vector_dimension"]),
        )
        if chunk_ids.ndim != 1 or chunk_indexes.ndim != 1:
            raise CorpusEmbeddingArtifactError("ID/index arrays phải một chiều.")
        if chunk_indexes.dtype != np.int64:
            raise CorpusEmbeddingArtifactError("chunk_indexes phải là int64.")
        if not np.array_equal(
            chunk_indexes, np.arange(len(chunk_indexes), dtype=np.int64)
        ):
            raise CorpusEmbeddingArtifactError("chunk_indexes trong NPZ không liên tục.")


def runtime_snapshot() -> dict[str, Any]:
    """Thu thập phiên bản runtime và thông tin CUDA/GPU phục vụ audit."""
    
    snapshot: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "sentence_transformers": package_version("sentence-transformers"),
        "torch": package_version("torch"),
    }
    try:
        import torch
        snapshot["cuda_available"] = bool(torch.cuda.is_available())
        snapshot["cuda_version"] = torch.version.cuda
        snapshot["gpu_name"] = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        )
    except ImportError:
        snapshot["cuda_available"] = False
        snapshot["cuda_version"] = None
        snapshot["gpu_name"] = None
    return snapshot


def build_metadata(
    *,
    manifest: IngestionManifest,
    spec: EmbeddingModelSpec,
    records: Sequence[CorpusEmbeddingRecord],
    embedding_batch: EmbeddingBatch,
    vectors: FloatMatrix,
    seed: int,
    device: str | None,
    batch_size: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Tạo metadata khóa corpus, model, vector, runtime và encoding statistics."""
    
    stats = asdict(embedding_batch.stats)
    stats["truncation_rate"] = embedding_batch.stats.truncation_rate
    return {
        "artifact_name": ARTIFACT_NAME,
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "status": "verified",
        "created_at": utc_now_iso(),
        "corpus_sha256": manifest.chunks_sha256,
        "source_sha256": manifest.source_sha256,
        "corpus_schema_version": manifest.schema_version,
        "ingestion_version": manifest.ingestion_version,
        "chunk_count": len(records),
        "model_name": spec.model_name,
        "model_revision": spec.revision,
        "embedding_fingerprint": spec.fingerprint,
        "vector_dimension": vectors.shape[1],
        "vector_dtype": str(vectors.dtype),
        "normalized": spec.normalize_embeddings,
        "normalization_tolerance": NORMALIZATION_TOLERANCE,
        "query_prefix": spec.query_prefix,
        "document_prefix": spec.document_prefix,
        "vectors_content_sha256": sha256_array(vectors),
        "chunk_ids_content_sha256": sha256_array(
            np.asarray([record.chunk_id for record in records], dtype=np.str_)
        ),
        "chunk_indexes_content_sha256": sha256_array(
            np.arange(len(records), dtype=np.int64)
        ),
        "build": {
            "device": device,
            "batch_size": batch_size,
            "random_seed": seed,
            "elapsed_seconds": elapsed_seconds,
            "local_files_only": spec.local_files_only,
        },
        "batch_stats": stats,
        "runtime": runtime_snapshot(),
    }


def run(args: argparse.Namespace) -> dict[str, Any] | None:
    """Điều phối preflight, embedding, validation, export và read-back verification."""
    
    manifest = load_ingestion_manifest(args.manifest)
    inspection = validate_corpus_against_manifest(
        manifest=manifest,
        source_path=args.source,
        chunks_path=args.chunks,
        validation_report_path=args.validation_report,
        dependency_lock_path=args.dependency_lock,
    )
    raw_corpus = load_corpus_records(args.chunks)
    records = normalize_corpus_records(raw_corpus)
    if len(records) != manifest.chunk_count or len(records) != inspection.chunk_count:
        raise CorpusEmbeddingDataError(
            "Corpus count không khớp manifest/inspection: "
            f"records={len(records)}, manifest={manifest.chunk_count}, "
            f"inspection={inspection.chunk_count}."
        )
    spec = build_embedding_spec(local_files_only=args.local_files_only)
    print("Preflight PASS")
    print(f"Chunks               : {len(records)}")
    print(f"Corpus SHA-256        : {manifest.chunks_sha256}")
    print(f"Model                 : {spec.model_name}")
    print(f"Revision              : {spec.revision}")
    print(f"Embedding fingerprint : {spec.fingerprint}")
    print(f"Expected dimension    : {spec.expected_dimension}")
    if args.dry_run:
        print("Dry run hoàn tất; model chưa được load và không có file được ghi.")
        return None
    configure_runtime(seed=args.seed, torch_threads=args.torch_threads)
    started = perf_counter()
    adapter = SentenceTransformerEmbeddingAdapter(
        spec=spec,
        device=args.device,
        batch_size=args.batch_size,
        show_progress_bar=args.show_progress_bar,
    )
    if adapter.dimension != EXPECTED_VECTOR_DIMENSION:
        raise CorpusEmbeddingConfigurationError(
            f"Model dimension sai: {adapter.dimension}."
        )
    embedding_batch = adapter.encode_documents(
        [record.content for record in records]
    )
    vectors = validate_vector_matrix(
        embedding_batch.vectors,
        expected_rows=len(records),
        expected_dimension=EXPECTED_VECTOR_DIMENSION,
    )
    stats = embedding_batch.stats
    if stats.max_sequence_length is None or stats.maximum_input_tokens is None:
        raise CorpusEmbeddingArtifactError(
            "Không đo được token length/max sequence length; từ chối khẳng định "
            "corpus không bị truncate."
        )
    if stats.truncated_text_count != 0:
        raise CorpusEmbeddingArtifactError(
            "Corpus embedding có text bị truncate: "
            f"count={stats.truncated_text_count}, "
            f"maximum_input_tokens={stats.maximum_input_tokens}, "
            f"max_sequence_length={stats.max_sequence_length}."
        )
    elapsed_seconds = perf_counter() - started
    chunk_ids = np.asarray(
        [record.chunk_id for record in records], dtype=np.str_
    )
    chunk_indexes = np.arange(len(records), dtype=np.int64)
    metadata = build_metadata(
        manifest=manifest,
        spec=spec,
        records=records,
        embedding_batch=embedding_batch,
        vectors=vectors,
        seed=args.seed,
        device=args.device,
        batch_size=args.batch_size,
        elapsed_seconds=elapsed_seconds,
    )
    finalized_metadata = atomic_write_artifacts(
        vectors_path=args.vectors_output,
        metadata_path=args.metadata_output,
        vectors=vectors,
        chunk_ids=chunk_ids,
        chunk_indexes=chunk_indexes,
        metadata=metadata,
    )
    verify_written_artifacts(
        vectors_path=args.vectors_output,
        metadata_path=args.metadata_output,
    )
    print("Corpus embedding artifact PASS")
    print(f"Vectors  : {args.vectors_output.resolve()}")
    print(f"Metadata : {args.metadata_output.resolve()}")
    print(f"NPZ SHA  : {finalized_metadata['vectors_sha256']}")
    print(f"Shape    : {vectors.shape}")
    print(f"Elapsed  : {elapsed_seconds:.2f}s")
    return finalized_metadata


def main() -> int:
    """Chạy CLI và chuyển exception thành exit code ổn định cho automation."""
    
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
