"""Sinh query-embedding artifact từ approved retrieval gold set trên Colab."""

from __future__ import annotations

import argparse
from dataclasses import asdict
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

import numpy as np
from numpy.typing import NDArray

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from src.retrieval.config import (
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
    GoldDataset,
    load_gold_dataset,
    validate_gold_dataset_against_corpus,
)

ARTIFACT_NAME = "hcmus-handbook-query-embeddings"
ARTIFACT_SCHEMA_VERSION = "1.0.0"
LOCKED_REVISION = "18b44161e041bf1d3a333ab5144b5b7b93f914d2"
EXPECTED_MODEL = "AITeamVN/Vietnamese_Embedding_v2"
EXPECTED_FINGERPRINT = "3987b3e4bfe5050e1230d5073effd31a57c22484396b3942e3cf045467222849"
EXPECTED_DIMENSION = 1024
NORM_TOLERANCE = 1e-3
DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 16

PROCESSED = PROJECT_ROOT / "data" / "processed"
EVALUATION = PROJECT_ROOT / "data" / "evaluation"
DEFAULT_MANIFEST = PROCESSED / "ingestion_manifest.json"
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "raw" / "STSV2025_ONLINE.pdf"
DEFAULT_CHUNKS = PROCESSED / "processed_chunks.jsonl"
DEFAULT_VALIDATION = PROCESSED / "chunk_stats.json"
DEFAULT_GOLD_METADATA = EVALUATION / "retrieval_gold.meta.json"
DEFAULT_GOLD_QUERIES = EVALUATION / "retrieval_gold.jsonl"
DEFAULT_VECTORS = EVALUATION / "query_embeddings.npz"
DEFAULT_METADATA = EVALUATION / "query_embeddings.meta.json"

FloatMatrix = NDArray[np.float32]


class QueryEmbeddingBuildError(RuntimeError):
    """Base error của pipeline xuất embedding truy vấn."""


class QueryEmbeddingConfigurationError(QueryEmbeddingBuildError):
    """Báo CLI hoặc embedding contract không hợp lệ."""


class QueryEmbeddingArtifactError(QueryEmbeddingBuildError):
    """Báo vector hoặc output artifact vi phạm contract."""


def utc_now() -> str:
    """Trả timestamp UTC theo ISO 8601."""
    return datetime.now(timezone.utc).isoformat()


def package_version(name: str) -> str | None:
    """Đọc package version hoặc trả None nếu package chưa cài."""
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def parse_args() -> argparse.Namespace:
    """Khai báo và parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--validation-report", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--dependency-lock", type=Path, default=None)
    parser.add_argument("--gold-metadata", type=Path, default=DEFAULT_GOLD_METADATA)
    parser.add_argument("--gold-queries", type=Path, default=DEFAULT_GOLD_QUERIES)
    parser.add_argument("--vectors-output", type=Path, default=DEFAULT_VECTORS)
    parser.add_argument("--metadata-output", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--device", default=None, help="cpu, cuda hoặc cuda:0")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--show-progress-bar", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Fail-fast với arguments sai hoặc thao tác ghi đè chưa xác nhận."""
    if isinstance(args.batch_size, bool) or args.batch_size < 1:
        raise QueryEmbeddingConfigurationError("--batch-size phải là số nguyên dương.")
    if args.torch_threads is not None and (
        isinstance(args.torch_threads, bool) or args.torch_threads < 1
    ):
        raise QueryEmbeddingConfigurationError("--torch-threads phải là số nguyên dương.")
    if args.vectors_output.resolve() == args.metadata_output.resolve():
        raise QueryEmbeddingConfigurationError("NPZ và metadata không được cùng path.")
    if not args.dry_run and not args.overwrite:
        existing = [path.resolve() for path in (args.vectors_output, args.metadata_output) if path.exists()]
        if existing:
            raise QueryEmbeddingConfigurationError(
                f"Artifact đã tồn tại: {existing}; dùng --overwrite để xác nhận thay thế."
            )


def configure_runtime(seed: int, torch_threads: int | None) -> None:
    """Cố định random seed và Torch CPU threads cho run tái lập."""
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


def build_spec(local_files_only: bool) -> EmbeddingModelSpec:
    """Tạo Vietnamese-v2 spec và khóa nó với benchmark fingerprint."""
    base = build_vietnamese_embedding_v2_spec(revision=LOCKED_REVISION)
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
    if (
        spec.model_name != EXPECTED_MODEL
        or spec.revision != LOCKED_REVISION
        or spec.expected_dimension != EXPECTED_DIMENSION
        or spec.fingerprint != EXPECTED_FINGERPRINT
        or spec.query_prefix != ""
        or spec.document_prefix != ""
        or not spec.normalize_embeddings
    ):
        raise QueryEmbeddingConfigurationError("Embedding spec lệch benchmark contract.")
    return spec


def validate_inputs(args: argparse.Namespace) -> tuple[GoldDataset, EmbeddingModelSpec]:
    """Xác minh corpus provenance, approved gold set và embedding contract."""
    manifest = load_ingestion_manifest(args.manifest)
    validate_corpus_against_manifest(
        manifest=manifest,
        source_path=args.source,
        chunks_path=args.chunks,
        validation_report_path=args.validation_report,
        dependency_lock_path=args.dependency_lock,
    )
    dataset = load_gold_dataset(
        metadata_path=args.gold_metadata,
        queries_path=args.gold_queries,
    )
    validate_gold_dataset_against_corpus(
        dataset=dataset,
        manifest_path=args.manifest,
        chunks_path=args.chunks,
    )
    if dataset.provenance.review_status != "approved":
        raise QueryEmbeddingConfigurationError("Gold set phải có review_status=approved.")
    if len(dataset.queries) != dataset.provenance.query_count:
        raise QueryEmbeddingConfigurationError("Gold query count không khớp provenance.")
    return dataset, build_spec(args.local_files_only)


def validate_vectors(vectors: Any, expected_rows: int) -> FloatMatrix:
    """Kiểm tra query vector shape, dtype, finite, zero và normalization."""
    if not isinstance(vectors, np.ndarray) or vectors.dtype != np.float32:
        raise QueryEmbeddingArtifactError("Query vectors phải là float32 ndarray.")
    if vectors.shape != (expected_rows, EXPECTED_DIMENSION):
        raise QueryEmbeddingArtifactError(
            f"Query vectors shape sai: expected={(expected_rows, EXPECTED_DIMENSION)}, actual={vectors.shape}."
        )
    if not np.isfinite(vectors).all():
        raise QueryEmbeddingArtifactError("Query vectors chứa NaN hoặc Inf.")
    norms = np.linalg.norm(vectors.astype(np.float64, copy=False), axis=1)
    if np.any(norms <= 1e-12):
        raise QueryEmbeddingArtifactError("Query vectors chứa zero vector.")
    error = float(np.max(np.abs(norms - 1.0)))
    if error > NORM_TOLERANCE:
        raise QueryEmbeddingArtifactError(f"Query vector norm vượt tolerance: {error}.")
    return np.ascontiguousarray(vectors, dtype=np.float32)


def array_sha256(array: np.ndarray) -> str:
    """Hash dtype, shape và raw bytes của một NumPy array."""
    value = np.ascontiguousarray(array)
    digest = sha256()
    digest.update(value.dtype.str.encode("ascii"))
    digest.update(json.dumps(value.shape).encode("ascii"))
    digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def runtime_snapshot() -> dict[str, Any]:
    """Thu thập Python/package/CUDA/GPU metadata phục vụ audit."""
    result: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "sentence_transformers": package_version("sentence-transformers"),
        "torch": package_version("torch"),
    }
    try:
        import torch
        result["cuda_available"] = bool(torch.cuda.is_available())
        result["cuda_version"] = torch.version.cuda
        result["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        result.update(cuda_available=False, cuda_version=None, gpu_name=None)
    return result


def atomic_write(
    *,
    vectors_path: Path,
    metadata_path: Path,
    vectors: FloatMatrix,
    query_ids: np.ndarray,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Ghi NPZ trước, khóa SHA-256 rồi ghi metadata cuối bằng atomic replace."""
    vectors_path = vectors_path.resolve()
    metadata_path = metadata_path.resolve()
    vectors_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}-{os.urandom(6).hex()}"
    vectors_temp = vectors_path.with_name(f".{vectors_path.name}.{token}.tmp")
    metadata_temp = metadata_path.with_name(f".{metadata_path.name}.{token}.tmp")
    try:
        with vectors_temp.open("wb") as stream:
            np.savez_compressed(stream, vectors=vectors, query_ids=query_ids)
            stream.flush()
            os.fsync(stream.fileno())
        result = {
            **metadata,
            "vectors_file": vectors_path.name,
            "vectors_file_size_bytes": vectors_temp.stat().st_size,
            "vectors_sha256": sha256_file(vectors_temp),
        }
        with metadata_temp.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        vectors_temp.replace(vectors_path)
        metadata_temp.replace(metadata_path)
        return result
    finally:
        for path in (vectors_temp, metadata_temp):
            if path.exists():
                path.unlink()


def verify_written(vectors_path: Path, metadata_path: Path) -> None:
    """Đọc lại output không pickle và xác minh file/content hashes."""
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if sha256_file(vectors_path) != metadata["vectors_sha256"]:
        raise QueryEmbeddingArtifactError("NPZ hash không khớp sau khi ghi.")
    with np.load(vectors_path, allow_pickle=False) as artifact:
        if set(artifact.files) != {"vectors", "query_ids"}:
            raise QueryEmbeddingArtifactError(f"NPZ fields sai: {artifact.files}.")
        vectors = artifact["vectors"]
        query_ids = artifact["query_ids"]
        if vectors.dtype.hasobject or query_ids.dtype.hasobject:
            raise QueryEmbeddingArtifactError("NPZ không được chứa object array.")
        validate_vectors(vectors, int(metadata["query_count"]))
        if array_sha256(vectors) != metadata["vectors_content_sha256"]:
            raise QueryEmbeddingArtifactError("Vector content hash sai.")
        if array_sha256(query_ids) != metadata["query_ids_content_sha256"]:
            raise QueryEmbeddingArtifactError("Query ID content hash sai.")


def build_metadata(
    *,
    dataset: GoldDataset,
    spec: EmbeddingModelSpec,
    batch: EmbeddingBatch,
    vectors: FloatMatrix,
    query_ids: np.ndarray,
    questions: np.ndarray,
    args: argparse.Namespace,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Tạo metadata khóa gold set, model, query order, vectors và runtime."""
    stats = asdict(batch.stats)
    stats["truncation_rate"] = batch.stats.truncation_rate
    provenance = dataset.provenance
    return {
        "artifact_name": ARTIFACT_NAME,
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "status": "verified",
        "created_at": utc_now(),
        "gold_set_id": provenance.gold_set_id,
        "gold_set_version": provenance.gold_set_version,
        "gold_schema_version": provenance.gold_schema_version,
        "gold_metadata_sha256": sha256_file(args.gold_metadata),
        "gold_queries_sha256": sha256_file(args.gold_queries),
        "corpus_sha256": provenance.corpus_chunks_sha256,
        "source_sha256": provenance.source_sha256,
        "query_count": len(dataset.queries),
        "model_name": spec.model_name,
        "model_revision": spec.revision,
        "embedding_fingerprint": spec.fingerprint,
        "vector_dimension": vectors.shape[1],
        "vector_dtype": str(vectors.dtype),
        "normalized": spec.normalize_embeddings,
        "normalization_tolerance": NORM_TOLERANCE,
        "query_prefix": spec.query_prefix,
        "document_prefix": spec.document_prefix,
        "vectors_content_sha256": array_sha256(vectors),
        "query_ids_content_sha256": array_sha256(query_ids),
        "questions_content_sha256": array_sha256(questions),
        "build": {
            "device": args.device,
            "batch_size": args.batch_size,
            "random_seed": args.seed,
            "local_files_only": args.local_files_only,
            "elapsed_seconds": elapsed_seconds,
        },
        "batch_stats": stats,
        "runtime": runtime_snapshot(),
    }


def run(args: argparse.Namespace) -> dict[str, Any] | None:
    """Điều phối preflight, query encoding, artifact export và read-back."""
    dataset, spec = validate_inputs(args)
    query_ids = np.asarray([query.query_id for query in dataset.queries], dtype=np.str_)
    questions = np.asarray([query.question for query in dataset.queries], dtype=np.str_)
    if len(set(query_ids.tolist())) != len(query_ids):
        raise QueryEmbeddingConfigurationError("Gold set có query_id trùng.")
    print("Preflight PASS")
    print(f"Gold set     : {dataset.provenance.gold_set_id} {dataset.provenance.gold_set_version}")
    print(f"Queries      : {len(dataset.queries)}")
    print(f"Corpus SHA   : {dataset.provenance.corpus_chunks_sha256}")
    print(f"Model        : {spec.model_name}")
    print(f"Revision     : {spec.revision}")
    print(f"Fingerprint  : {spec.fingerprint}")
    if args.dry_run:
        print("Dry run PASS; model chưa được load và không ghi artifact.")
        return None
    configure_runtime(args.seed, args.torch_threads)
    started = perf_counter()
    adapter = SentenceTransformerEmbeddingAdapter(
        spec=spec,
        device=args.device,
        batch_size=args.batch_size,
        show_progress_bar=args.show_progress_bar,
    )
    if adapter.dimension != EXPECTED_DIMENSION:
        raise QueryEmbeddingConfigurationError(f"Model dimension sai: {adapter.dimension}.")
    batch = adapter.encode_queries(questions.tolist())
    vectors = validate_vectors(batch.vectors, len(dataset.queries))
    if batch.stats.max_sequence_length is None or batch.stats.maximum_input_tokens is None:
        raise QueryEmbeddingArtifactError("Không đo được token lengths; từ chối xác nhận không truncation.")
    if batch.stats.truncated_text_count:
        raise QueryEmbeddingArtifactError(
            f"Có {batch.stats.truncated_text_count} query bị truncate."
        )
    elapsed = perf_counter() - started
    metadata = build_metadata(
        dataset=dataset,
        spec=spec,
        batch=batch,
        vectors=vectors,
        query_ids=query_ids,
        questions=questions,
        args=args,
        elapsed_seconds=elapsed,
    )
    result = atomic_write(
        vectors_path=args.vectors_output,
        metadata_path=args.metadata_output,
        vectors=vectors,
        query_ids=query_ids,
        metadata=metadata,
    )
    verify_written(args.vectors_output, args.metadata_output)
    print("Query embedding artifact PASS")
    print(f"Vectors  : {args.vectors_output.resolve()}")
    print(f"Metadata : {args.metadata_output.resolve()}")
    print(f"NPZ SHA  : {result['vectors_sha256']}")
    print(f"Shape    : {vectors.shape}")
    print(f"Elapsed  : {elapsed:.2f}s")
    return result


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
