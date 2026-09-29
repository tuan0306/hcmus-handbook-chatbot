"""Đánh giá exact/Qdrant dense parity trên approved retrieval gold set."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from dotenv import load_dotenv
from numpy.typing import NDArray

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent

if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

load_dotenv(BACKEND_ROOT / ".env", override=False)

from src.retrieval.config import (
    load_ingestion_manifest,
    sha256_file,
    validate_corpus_against_manifest,
)
from src.embeddings.embeddings import (
    EmbeddingModelSpec,
    build_vietnamese_embedding_v2_spec,
)
from src.retrieval.evaluation_schema import (
    GoldDataset,
    GoldQuery,
    load_corpus_records,
    load_gold_dataset,
    validate_gold_dataset_against_corpus,
)
from src.database.qdrant.vector_store import (
    CollectionContract,
    QdrantConnectionConfig,
    QdrantVectorStore,
    SearchHit,
)


REPORT_SCHEMA_VERSION = "1.0.0"
REPORT_NAME = "hcmus-handbook-dense-parity"

LOCKED_MODEL = "AITeamVN/Vietnamese_Embedding_v2"
LOCKED_REVISION = "18b44161e041bf1d3a333ab5144b5b7b93f914d2"
LOCKED_FINGERPRINT = (
    "3987b3e4bfe5050e1230d5073effd31a57c22484396b3942e3cf045467222849"
)
LOCKED_DIMENSION = 1024

DEFAULT_K_VALUES = (1, 3, 5, 10)
DEFAULT_SEARCH_LIMIT = 10
DEFAULT_SCORE_TOLERANCE = 1e-5
DEFAULT_METRIC_TOLERANCE = 1e-12

EXPECTED_CORPUS_COUNT = 823
EXPECTED_QUERY_COUNT = 60
EXPECTED_POSITIVE_QUERY_COUNT = 56
EXPECTED_NEGATIVE_QUERY_COUNT = 4

EXACT_RECALL_AT_10_GATE = 0.9642857142857143
CONTACT_RECALL_AT_10_GATE = 1.0
TABLE_GROUP_HIT_AT_10_GATE = 1.0
BODY_CROSS_PAGE_RECALL_AT_10_GATE = 1.0

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"

DEFAULT_MANIFEST = PROCESSED_DIR / "ingestion_manifest.json"
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "raw" / "STSV2025_ONLINE.pdf"
DEFAULT_CHUNKS = PROCESSED_DIR / "processed_chunks.jsonl"
DEFAULT_VALIDATION_REPORT = PROCESSED_DIR / "chunk_stats.json"

DEFAULT_CORPUS_VECTORS = PROCESSED_DIR / "corpus_embeddings.npz"
DEFAULT_CORPUS_METADATA = PROCESSED_DIR / "corpus_embeddings.meta.json"

DEFAULT_GOLD_METADATA = EVALUATION_DIR / "retrieval_gold.meta.json"
DEFAULT_GOLD_QUERIES = EVALUATION_DIR / "retrieval_gold.jsonl"
DEFAULT_QUERY_VECTORS = EVALUATION_DIR / "query_embeddings.npz"
DEFAULT_QUERY_METADATA = EVALUATION_DIR / "query_embeddings.meta.json"

DEFAULT_BUILD_REPORT = PROCESSED_DIR / "vector_index_build.json"
DEFAULT_OUTPUT = EVALUATION_DIR / "dense_parity_report.json"
DEFAULT_FAILURES_OUTPUT = EVALUATION_DIR / "dense_parity_failures.jsonl"

FloatMatrix = NDArray[np.float32]

class DenseParityError(RuntimeError):
    """Base exception của pipeline kiểm tra dense parity."""

class DenseParityConfigurationError(DenseParityError):
    """Báo cấu hình hoặc CLI argument không hợp lệ."""


class DenseParityArtifactError(DenseParityError):
    """Báo embedding artifact không khớp contract."""


class DenseParityGateError(DenseParityError):
    """Báo kết quả evaluation không vượt qua P3.6 gate."""

@dataclass(frozen=True,slots=True)
class EmbeddingArtifact:
    """Biểu diễn một embedding artifact đã được validate."""

    vectors: FloatMatrix
    ids: tuple[str,...]
    metadata: Mapping[str,Any]

@dataclass(frozen=True,slots=True)
class RankedHit:
    """Kết quả retrieval đã chuẩn hóa giữa exact search và Qdrant."""

    chunk_id: str
    score:float
    table_group_id:str | None=None

@dataclass(frozen=True, slots=True)
class QueryEvaluation:
    """Kết quả đánh giá một gold query trên một retrieval backend."""

    query_id: str
    category: str
    is_answerable: bool
    retrieved_ids: tuple[str, ...]
    retrieved_scores: tuple[float, ...]
    primary_rank: int | None
    acceptable_rank: int | None
    table_group_rank: int | None
    reciprocal_rank: float
    ndcg_at_10: float
    latency_ms: float

def utc_now() -> str:
    """Trả timestamp UTC theo ISO 8601."""

    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    """Khai báo và parse CLI arguments."""

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--validation-report",type=Path,default=DEFAULT_VALIDATION_REPORT,)

    parser.add_argument("--corpus-vectors",type=Path,default=DEFAULT_CORPUS_VECTORS,)
    parser.add_argument("--corpus-metadata",type=Path,default=DEFAULT_CORPUS_METADATA,)
    parser.add_argument("--query-vectors",type=Path,default=DEFAULT_QUERY_VECTORS,)
    parser.add_argument("--query-metadata",type=Path,default=DEFAULT_QUERY_METADATA,)

    parser.add_argument("--gold-metadata",type=Path,default=DEFAULT_GOLD_METADATA,)
    parser.add_argument("--gold-queries",type=Path,default=DEFAULT_GOLD_QUERIES,)
    parser.add_argument("--build-report",type=Path,default=DEFAULT_BUILD_REPORT,)

    parser.add_argument("--qdrant-url",default=os.getenv("QDRANT_URL"),)
    parser.add_argument("--qdrant-api-key",default=os.getenv("QDRANT_API_KEY") or None,)
    parser.add_argument("--qdrant-timeout",type=float,default=float(os.getenv("QDRANT_TIMEOUT", "30")),)
    parser.add_argument("--prefer-grpc",action="store_true",)
    parser.add_argument("--collection-name",default=None,help="Mặc định dùng collection_name trong vector_index_build.json.",)

    parser.add_argument("--search-limit",type=int,default=DEFAULT_SEARCH_LIMIT,)
    parser.add_argument("--score-tolerance",type=float,default=DEFAULT_SCORE_TOLERANCE,)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT,)
    parser.add_argument("--failures-output",type=Path,default=DEFAULT_FAILURES_OUTPUT,)
    parser.add_argument("--overwrite",action="store_true",)
    parser.add_argument("--dry-run",action="store_true",help="Validate artifact và contract nhưng không gọi Qdrant.",)
    parser.add_argument("--allow-gate-failure",action="store_true",help="Vẫn trả exit code 0 khi quality gate không đạt.",)

    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Kiểm tra CLI arguments trước khi đọc artifact."""

    if not args.qdrant_url and not args.dry_run:
        raise DenseParityConfigurationError(
            "Thiếu QDRANT_URL trong backend/.env hoặc --qdrant-url."
        )

    if isinstance(args.search_limit, bool) or args.search_limit < max(DEFAULT_K_VALUES):
        raise DenseParityConfigurationError(f"--search-limit phải >= {max(DEFAULT_K_VALUES)}.")

    if not math.isfinite(args.qdrant_timeout) or args.qdrant_timeout <= 0:
        raise DenseParityConfigurationError(
            "--qdrant-timeout phải là số hữu hạn lớn hơn 0."
        )

    if not math.isfinite(args.score_tolerance) or args.score_tolerance < 0:
        raise DenseParityConfigurationError(
            "--score-tolerance phải là số hữu hạn không âm."
        )

    if args.output.resolve() == args.failures_output.resolve():
        raise DenseParityConfigurationError(
            "Report JSON và failures JSONL không được cùng đường dẫn."
        )

    if not args.dry_run and not args.overwrite:
        existing = [
            str(path.resolve())
            for path in (args.output, args.failures_output)
            if path.exists()
        ]
        if existing:
            raise DenseParityConfigurationError(
                f"Output đã tồn tại: {existing}; dùng --overwrite để thay thế."
            )


def require_file(path: Path, *, label: str) -> Path:
    """Xác nhận một input path tồn tại và là file."""

    resolved = path.resolve()

    if not resolved.is_file():
        raise DenseParityArtifactError(
            f"Không tìm thấy {label}: {resolved}"
        )

    return resolved

def load_json_object(path: Path, *, label: str) -> dict[str, Any]:
    """Đọc một JSON object với thông báo lỗi rõ ràng."""

    require_file(path, label=label)

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DenseParityArtifactError(
            f"{label} không phải JSON hợp lệ: "
            f"line={exc.lineno}, column={exc.colno}, error={exc.msg}."
        ) from exc

    if not isinstance(value, dict):
        raise DenseParityArtifactError(
            f"{label} phải chứa JSON object."
        )

    return value

def array_sha256(array: np.ndarray)->str:
    """Hash dtype, shape và raw bytes của một NumPy array."""

    contiguous=np.ascontiguousarray(array)
    digest=sha256()
    digest.update(contiguous.dtype.str.encode("ascii"))
    digest.update(json.dumps(contiguous.shape).encode("ascii"))
    digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()

def normalize_ids(values: np.ndarray, *, label: str) -> tuple[str, ...]:
    """Chuyển ID array thành tuple string và kiểm tra uniqueness."""

    if values.ndim != 1:
        raise DenseParityArtifactError(f"{label} phải là array một chiều, actual={values.shape}.")

    if values.dtype.hasobject:
        raise DenseParityArtifactError(f"{label} không được là object array.")

    result = tuple(str(value) for value in values.tolist())

    if any(not value.strip() for value in result):
        raise DenseParityArtifactError(f"{label} chứa ID rỗng.")

    if len(set(result)) != len(result):
        raise DenseParityArtifactError(f"{label} chứa ID trùng.")

    return result

def validate_vector_matrix(vectors: np.ndarray,*,expected_rows: int,label: str,) -> FloatMatrix:
    """Kiểm tra vector shape, dtype, finite, zero và normalization."""

    if not isinstance(vectors, np.ndarray):
        raise DenseParityArtifactError(f"{label} phải là ndarray.")

    if vectors.dtype != np.float32:
        raise DenseParityArtifactError(f"{label} phải có dtype float32, actual={vectors.dtype}.")

    expected_shape = (expected_rows, LOCKED_DIMENSION)

    if vectors.shape != expected_shape:
        raise DenseParityArtifactError(f"{label} shape sai: "f"expected={expected_shape}, actual={vectors.shape}.")

    if not np.isfinite(vectors).all():
        raise DenseParityArtifactError(f"{label} chứa NaN hoặc Inf.")

    norms = np.linalg.norm(vectors.astype(np.float64, copy=False),axis=1,)

    if np.any(norms <= 1e-12):
        raise DenseParityArtifactError(f"{label} chứa zero vector.")

    maximum_error = float(np.max(np.abs(norms - 1.0)))

    if maximum_error > 1e-3:
        raise DenseParityArtifactError(
            f"{label} không được normalize đúng: "
            f"maximum_error={maximum_error:.8f}."
        )

    return np.ascontiguousarray(vectors, dtype=np.float32)

def validate_common_metadata(
    metadata: Mapping[str, Any],
    *,
    corpus_sha256: str,
    source_sha256: str,
    label: str,
) -> None:
    """Kiểm tra model/corpus contract chung của embedding metadata."""

    expected = {
        "model_name": LOCKED_MODEL,
        "model_revision": LOCKED_REVISION,
        "embedding_fingerprint": LOCKED_FINGERPRINT,
        "vector_dimension": LOCKED_DIMENSION,
        "corpus_sha256": corpus_sha256,
        "source_sha256": source_sha256,
        "normalized": True,
        "query_prefix": "",
        "document_prefix": "",
    }

    mismatches = {
        key: {
            "expected": expected_value,
            "actual": metadata.get(key),
        }
        for key, expected_value in expected.items()
        if metadata.get(key) != expected_value
    }

    if mismatches:
        raise DenseParityArtifactError(
            f"{label} lệch embedding contract: {mismatches}."
        )

def load_embedding_artifact(
    *,
    vectors_path: Path,
    metadata_path: Path,
    id_field: str,
    expected_rows: int,
    corpus_sha256: str,
    source_sha256: str,
    label: str,
    extra_fields: Sequence[str] = (),
) -> EmbeddingArtifact:
    """Đọc và xác minh một NPZ embedding artifact."""

    require_file(vectors_path, label=f"{label} NPZ")
    metadata = load_json_object(metadata_path,label=f"{label} metadata",)

    if metadata.get("status") != "verified":
        raise DenseParityArtifactError(
            f"{label} metadata chưa có status=verified."
        )

    if sha256_file(vectors_path) != metadata.get("vectors_sha256"):
        raise DenseParityArtifactError(f"{label} NPZ SHA-256 không khớp metadata.")

    validate_common_metadata(
        metadata,
        corpus_sha256=corpus_sha256,
        source_sha256=source_sha256,
        label=label,
    )

    expected_fields = {"vectors", id_field, *extra_fields}

    try:
        with np.load(vectors_path, allow_pickle=False) as artifact:
            if set(artifact.files) != expected_fields:
                raise DenseParityArtifactError(
                    f"{label} NPZ fields sai: "
                    f"expected={sorted(expected_fields)}, "
                    f"actual={sorted(artifact.files)}."
                )

            raw_vectors = np.array(artifact["vectors"], copy=True)
            raw_ids = np.array(artifact[id_field], copy=True)
            raw_extra_fields = {
                field_name: np.array(artifact[field_name], copy=True)
                for field_name in extra_fields
            }
    except (OSError, ValueError, KeyError) as exc:
        raise DenseParityArtifactError(
            f"Không đọc được {label} NPZ: {exc}"
        ) from exc

    vectors = validate_vector_matrix(
        raw_vectors,
        expected_rows=expected_rows,
        label=f"{label}.vectors",
    )
    ids = normalize_ids(raw_ids,label=f"{label}.{id_field}",)

    if len(ids) != expected_rows:
        raise DenseParityArtifactError(
            f"{label} ID count sai: "
            f"expected={expected_rows}, actual={len(ids)}."
        )

    if array_sha256(vectors) != metadata.get("vectors_content_sha256"):
        raise DenseParityArtifactError(
            f"{label} vector content hash không khớp."
        )

    metadata_id_hash_key = (
        "query_ids_content_sha256"
        if id_field == "query_ids"
        else "chunk_ids_content_sha256"
    )

    if array_sha256(raw_ids) != metadata.get(metadata_id_hash_key):
        raise DenseParityArtifactError(
            f"{label} ID content hash không khớp."
        )

    if "chunk_indexes" in raw_extra_fields:
        chunk_indexes = raw_extra_fields["chunk_indexes"]

        if chunk_indexes.ndim != 1:
            raise DenseParityArtifactError(
                f"{label}.chunk_indexes phải là array một chiều, "
                f"actual={chunk_indexes.shape}."
            )

        if chunk_indexes.dtype.hasobject:
            raise DenseParityArtifactError(
                f"{label}.chunk_indexes không được là object array."
            )

        if not np.issubdtype(chunk_indexes.dtype, np.integer):
            raise DenseParityArtifactError(
                f"{label}.chunk_indexes phải có integer dtype, "
                f"actual={chunk_indexes.dtype}."
            )

        if len(chunk_indexes) != expected_rows:
            raise DenseParityArtifactError(
                f"{label}.chunk_indexes count sai: "
                f"expected={expected_rows}, actual={len(chunk_indexes)}."
            )

        normalized_indexes = tuple(
            int(value) for value in chunk_indexes.tolist()
        )
        expected_indexes = tuple(range(expected_rows))

        if len(set(normalized_indexes)) != expected_rows:
            raise DenseParityArtifactError(
                f"{label}.chunk_indexes chứa giá trị trùng."
            )

        if normalized_indexes != expected_indexes:
            mismatch_indexes = [
                index
                for index, (actual, expected) in enumerate(
                    zip(normalized_indexes, expected_indexes, strict=True)
                )
                if actual != expected
            ]
            raise DenseParityArtifactError(
                f"{label}.chunk_indexes không phải dãy 0..N-1 "
                "theo đúng row order: "
                f"first_mismatches={mismatch_indexes[:10]}."
            )

        expected_indexes_hash = metadata.get(
            "chunk_indexes_content_sha256"
        )

        if not isinstance(expected_indexes_hash, str):
            raise DenseParityArtifactError(
                f"{label} metadata thiếu chunk_indexes_content_sha256."
            )

        if array_sha256(chunk_indexes) != expected_indexes_hash:
            raise DenseParityArtifactError(
                f"{label} chunk-index content hash không khớp."
            )

    return EmbeddingArtifact(
        vectors=vectors,
        ids=ids,
        metadata=metadata,
    )

def locked_embedding_spec() -> EmbeddingModelSpec:
    """Tạo embedding spec đúng contract đã benchmark."""

    spec = build_vietnamese_embedding_v2_spec(revision=LOCKED_REVISION,)

    if (
        spec.model_name != LOCKED_MODEL
        or spec.revision != LOCKED_REVISION
        or spec.expected_dimension != LOCKED_DIMENSION
        or spec.fingerprint != LOCKED_FINGERPRINT
        or spec.query_prefix != ""
        or spec.document_prefix != ""
        or not spec.normalize_embeddings
    ):
        raise DenseParityConfigurationError(
            "Embedding spec hiện tại lệch locked benchmark contract."
        )

    return spec

def validate_query_order(dataset: GoldDataset,artifact: EmbeddingArtifact,) -> None:
    """Đảm bảo query-vector rows giữ đúng thứ tự gold JSONL."""

    expected = tuple(query.query_id for query in dataset.queries)

    if artifact.ids != expected:
        mismatch_indexes = [
            index
            for index, (actual, wanted) in enumerate(
                zip(artifact.ids, expected, strict=True)
            )
            if actual != wanted
        ]

        raise DenseParityArtifactError(
            "Query embedding row order không khớp gold JSONL: "
            f"first_mismatches={mismatch_indexes[:10]}."
        )

def validate_corpus_order(
    corpus: Mapping[str, Mapping[str, Any]],
    artifact: EmbeddingArtifact,
) -> None:
    """Đảm bảo corpus-vector rows giữ đúng thứ tự corpus JSONL."""

    expected = tuple(corpus.keys())

    if artifact.ids != expected:
        raise DenseParityArtifactError(
            "Corpus embedding row order không khớp processed_chunks.jsonl."
        )

def relevance_grade(query: GoldQuery, chunk_id: str) -> int:
    """Trả relevance grade 3/2/1/0 của một retrieved chunk."""

    primary = {str(value) for value in query.relevant_chunk_ids}
    alternatives = {
        str(value)
        for value in query.acceptable_alternative_chunk_ids
    }
    supporting = {str(value) for value in query.supporting_chunk_ids}

    if chunk_id in primary:
        return 3
    if chunk_id in alternatives:
        return 2
    if chunk_id in supporting:
        return 1
    return 0

def first_rank(retrieved_ids: Sequence[str],relevant_ids: Iterable[str],) -> int | None:
    """Tìm rank một-based đầu tiên thuộc relevance set."""

    relevant = set(relevant_ids)

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant:
            return rank

    return None

def first_table_group_rank(hits:Sequence[RankedHit],relevant_group_ids:Iterable[str])->int|None:
    """Tìm rank đầu tiên khớp logical table group."""

    expected=set(relevant_group_ids)

    if not expected:
        return None

    for rank,hit in enumerate(hits,start=1):
        if hit.table_group_id in expected:
            return rank
        
    return None

def dcg(grades: Sequence[int], *, limit: int) -> float:
    """Tính discounted cumulative gain tại K."""

    total=0.0

    for rank,grade in enumerate(grades[:limit],start=1):
        gain=(2**grade)-1
        total+=gain/math.log2(rank+1)

    return total

def ndcg_at_10(query:GoldQuery,retrieved_ids:Sequence[str])->float:
    """Tính nDCG@10 với relevance grades primary/alternative/supporting."""

    if not query.is_answerable:
        return 0.0

    actual_grades=[
        relevance_grade(query,chunk_id)
        for chunk_id in retrieved_ids[:10]
    ]

    ideal_grades = sorted(
        [
            *([3] * len(query.relevant_chunk_ids)),
            *([2] * len(query.acceptable_alternative_chunk_ids)),
            *([1] * len(query.supporting_chunk_ids)),
        ],
        reverse=True,
    )

    ideal=dcg(ideal_grades,limit=10)

    if ideal<=0:
        return 0.0

    return dcg(actual_grades,limit=10)/ideal

def exact_search(
    *,
    query_vector: NDArray[np.float32],
    corpus_vectors: FloatMatrix,
    chunk_ids: Sequence[str],
    corpus: Mapping[str, Mapping[str, Any]],
    limit: int,
)->tuple[tuple[RankedHit, ...], float]:
    """Chạy exact cosine search bằng dot product trên normalized vectors."""

    started = perf_counter()

    scores=corpus_vectors @ query_vector

    candidate_count=min(limit,scores.shape[0])
    candidate_indexes=np.argpartition(-scores,candidate_count-1)[:candidate_count]

    ordered_indexes=sorted(
        candidate_indexes.tolist(),
        key=lambda index: (-float(scores[index]),index)
    )

    hits=tuple(
        RankedHit(
            chunk_id=chunk_ids[index],
            score=float(scores[index]),
            table_group_id=(
                str(corpus[chunk_ids[index]]["table_group_id"])
                if corpus[chunk_ids[index]].get("table_group_id")
                else None
            )
        )
        for index in ordered_indexes
    )

    elapsed_ms = (perf_counter() - started) * 1000.0

    return hits,elapsed_ms

def qdrant_search(
    *,
    store: QdrantVectorStore,
    collection_name:str,
    query_vector:NDArray[np.float32],
    limit:int
)->tuple[tuple[RankedHit, ...], float]:
    """Chạy named-vector dense search trên Qdrant và đo latency."""

    started = perf_counter()

    raw_hits:tuple[SearchHit,...]=store.search_dense(
        query_vector,
        limit=limit,
        with_vectors=False,
        collection_name=collection_name
    )

    elapsed_ms = (perf_counter() - started) * 1000.0

    hits = tuple(
        RankedHit(
            chunk_id=hit.point_id,
            score=float(hit.score),
            table_group_id=(
                str(hit.payload["table_group_id"])
                if hit.payload.get("table_group_id")
                else None
            ),
        )
        for hit in raw_hits
    )

    if len({hit.chunk_id for hit in hits}) != len(hits):
        raise DenseParityError(
            "Qdrant trả chunk_id trùng trong cùng một query."
        )

    return hits, elapsed_ms

def evaluate_query(
    *,
    query:GoldQuery,
    hits:Sequence[RankedHit],
    latency_ms: float
)->QueryEvaluation:
    """Tính metric chi tiết cho một gold query."""

    retrieved_ids=tuple(hit.chunk_id for hit in hits)

    primary_ids={str(value) for value in query.relevant_chunk_ids}
    acceptable_ids=primary_ids | {str(value) for value in query.acceptable_alternative_chunk_ids}

    primary_rank=first_rank(retrieved_ids,primary_ids)
    acceptable_rank=first_rank(retrieved_ids,acceptable_ids)

    group_rank=first_table_group_rank(hits,(str(value) for value in query.relevant_table_group_ids))

    reciprocal_rank=(
        1.0/primary_rank
        if primary_rank is not None and primary_rank<=10
        else 0.0
    )

    return QueryEvaluation(
        query_id=query.query_id,
        category=query.category,
        is_answerable=query.is_answerable,
        retrieved_ids=retrieved_ids,
        retrieved_scores=tuple(hit.score for hit in hits),
        primary_rank=primary_rank,
        acceptable_rank=acceptable_rank,
        table_group_rank=group_rank,
        reciprocal_rank=reciprocal_rank,
        ndcg_at_10=ndcg_at_10(query, retrieved_ids),
        latency_ms=latency_ms,
    )

def percentile(values: Sequence[float], q: float) -> float | None:
    """Tính percentile hoặc trả None khi input rỗng."""

    if not values:
        return None

    return float(np.percentile(np.asarray(values, dtype=np.float64), q))

def aggregate_metrics(evaluations: Sequence[QueryEvaluation])->dict[str,Any]:
    """Tổng hợp retrieval metrics cho một nhóm query."""

    positives=[
        item
        for item in evaluations
        if item.is_answerable
    ]

    negatives=[
        item
        for item in evaluations
        if not item.is_answerable
    ]

    table_queries=[
        item
        for item in positives
        if item.table_group_rank is not None or item.category in {"table_one_page", "table_multi_page"}
    ]

    metrics: dict[str, Any] = {
        "query_count": len(evaluations),
        "positive_query_count": len(positives),
        "negative_query_count": len(negatives),
    }

    for k in DEFAULT_K_VALUES:
        metrics[f"recall_at_{k}"]=(
            sum(
                item.primary_rank is not None and item.primary_rank<=k
                for item in positives
            ) / len(positives)
            if positives else 0.0
        )

        metrics[f"acceptable_hit_at_{k}"] = (
            sum(
                item.acceptable_rank is not None
                and item.acceptable_rank <= k
                for item in positives
            ) / len(positives)
            if positives else 0.0
        )

    metrics["mrr_at_10"] = (
        sum(item.reciprocal_rank for item in positives) / len(positives)
        if positives
        else 0.0
    )

    metrics["ndcg_at_10"] = (
        sum(item.ndcg_at_10 for item in positives) / len(positives)
        if positives
        else 0.0
    )

    metrics["positive_zero_hit_at_10_rate"] = (
        sum(
            item.primary_rank is None or item.primary_rank > 10
            for item in positives
        ) / len(positives)
        if positives
        else 0.0
    )

    metrics["table_group_hit_at_10"] = (
        sum(
            item.table_group_rank is not None
            and item.table_group_rank <= 10
            for item in table_queries
        ) / len(table_queries)
        if table_queries
        else 0.0
    )

    negative_scores = [
        item.retrieved_scores[0]
        for item in negatives
        if item.retrieved_scores
    ]

    metrics["negative_top_score"] = {
        "count": len(negative_scores),
        "mean": (
            float(np.mean(negative_scores))
            if negative_scores
            else 0.0
        ),
        "p50": percentile(negative_scores, 50),
        "p95": percentile(negative_scores, 95),
        "maximum": max(negative_scores) if negative_scores else None,
    }

    latencies = [item.latency_ms for item in evaluations]

    metrics["latency_ms"] = {
        "count": len(latencies),
        "mean": float(np.mean(latencies)) if latencies else 0.0,
        "p50": percentile(latencies, 50),
        "p95": percentile(latencies, 95),
        "maximum": max(latencies) if latencies else None,
    }

    return metrics

def grouped_metrics(evaluations: Sequence[QueryEvaluation],) -> dict[str, Any]:
    """Tính overall và by-category metrics."""

    groups: dict[str, list[QueryEvaluation]] = defaultdict(list)

    for evaluation in evaluations:
        groups[evaluation.category].append(evaluation)

    return {
        "overall": aggregate_metrics(evaluations),
        "by_category": {
            category: aggregate_metrics(items)
            for category, items in sorted(groups.items())
        },
    }

def compare_rankings(
    *,
    query_id: str,
    exact: QueryEvaluation,
    qdrant: QueryEvaluation,
    score_tolerance: float,
) -> dict[str, Any]:
    """Đối chiếu ranking và scores của exact với Qdrant."""

    exact_ids=exact.retrieved_ids
    qdrant_ids=qdrant.retrieved_ids

    exact_set=set(exact_ids)
    qdrant_set=set(qdrant_ids)

    overlap= exact_set & qdrant_set
    union= exact_set | qdrant_set

    score_by_id = dict(
        zip(exact_ids, exact.retrieved_scores, strict=True)
    )
    qdrant_score_by_id = dict(
        zip(qdrant_ids, qdrant.retrieved_scores, strict=True)
    )

    score_differences={
        chunk_id: abs(score_by_id[chunk_id]-qdrant_score_by_id[chunk_id])
        for chunk_id in overlap
    }

    maximum_score_difference=(
        max(score_differences.values())
        if score_differences
        else None
    )

    return {
        "query_id": query_id,
        "exact_ids": list(exact_ids),
        "qdrant_ids": list(qdrant_ids),
        "exact_only_ids": sorted(exact_set - qdrant_set),
        "qdrant_only_ids": sorted(qdrant_set - exact_set),
        "top_10_exact_order_equal": exact_ids[:10] == qdrant_ids[:10],
        "top_10_set_equal": exact_set == qdrant_set,
        "jaccard_at_10": (
            len(overlap) / len(union)
            if union
            else 1.0
        ),
        "maximum_common_score_difference": maximum_score_difference,
        "scores_within_tolerance": (
            maximum_score_difference is None
            or maximum_score_difference <= score_tolerance
        ),
        "exact_primary_rank": exact.primary_rank,
        "qdrant_primary_rank": qdrant.primary_rank,
        "exact_table_group_rank": exact.table_group_rank,
        "qdrant_table_group_rank": qdrant.table_group_rank,
    }

def evaluate_gates(
    *,
    exact_metrics: Mapping[str,Any],
    qdrant_metrics: Mapping[str,Any],
    parity: Mapping[str,Any]
)->dict[str,Any]:
    """Đánh giá toàn bộ quality gate"""

    exact_overall=exact_metrics["overall"]
    qdrant_overall=qdrant_metrics["overall"]
    qdrant_categories=qdrant_metrics["by_category"]

    gates={
        "exact_recall_at_10_matches_locked_baseline": math.isclose(
            exact_overall["recall_at_10"],
            EXACT_RECALL_AT_10_GATE,
            abs_tol=DEFAULT_METRIC_TOLERANCE
        ),
        "qdrant_recall_at_10_not_below_exact":(
            qdrant_overall["recall_at_10"]+DEFAULT_METRIC_TOLERANCE>=exact_overall["recall_at_10"]
        ),
        "qdrant_recall_at_10_gte_locked_gate":(
            qdrant_overall["recall_at_10"]+ DEFAULT_METRIC_TOLERANCE>= EXACT_RECALL_AT_10_GATE
        ),
        "contact_recall_at_10_eq_1":math.isclose(
            qdrant_categories["contact"]["recall_at_10"],
            CONTACT_RECALL_AT_10_GATE,
            abs_tol=DEFAULT_METRIC_TOLERANCE
        ),
        "table_group_hit_at_10_eq_1":math.isclose(
            qdrant_overall["table_group_hit_at_10"],
            TABLE_GROUP_HIT_AT_10_GATE,
            abs_tol=DEFAULT_METRIC_TOLERANCE
        ),
        "body_cross_page_recall_at_10_eq_1":math.isclose(
            qdrant_categories["body_cross_page"]["recall_at_10"],
            BODY_CROSS_PAGE_RECALL_AT_10_GATE,
            abs_tol=DEFAULT_METRIC_TOLERANCE
        ),
        "all_qdrant_queries_returned_results": (
            parity["empty_qdrant_result_count"] == 0
        ),
        "all_top_10_sets_equal": (
            parity["top_10_set_mismatch_count"] == 0
        ),
        "all_common_scores_within_tolerance": (
            parity["score_tolerance_failure_count"] == 0
        )
    }

    return {
        "passed": all(gates.values()),
        "checks": gates,
    }

def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Ghi JSON atomically để tránh artifact dở dang."""

    resolved = path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)

    temporary = resolved.with_name(f".{resolved.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp")

    try:
        with temporary.open("w",encoding="utf-8",newline="\n",) as stream:
            json.dump(value,stream,ensure_ascii=False,indent=2,sort_keys=True,)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())

        temporary.replace(resolved)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_jsonl(path: Path,records: Sequence[Mapping[str, Any]],) -> None:
    """Ghi JSONL atomically, mỗi failure là một dòng."""

    resolved = path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)

    temporary = resolved.with_name(
        f".{resolved.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp"
    )

    try:
        with temporary.open("w",encoding="utf-8",newline="\n",) as stream:
            for record in records:
                stream.write(json.dumps(record,ensure_ascii=False,sort_keys=True,))
                stream.write("\n")

            stream.flush()
            os.fsync(stream.fileno())

        temporary.replace(resolved)
    finally:
        if temporary.exists():
            temporary.unlink()

def query_evaluation_to_dict(evaluation: QueryEvaluation,) -> dict[str, Any]:
    """Serialize QueryEvaluation thành JSON-safe dictionary."""

    return {
        "query_id": evaluation.query_id,
        "category": evaluation.category,
        "is_answerable": evaluation.is_answerable,
        "retrieved_ids": list(evaluation.retrieved_ids),
        "retrieved_scores": list(evaluation.retrieved_scores),
        "primary_rank": evaluation.primary_rank,
        "acceptable_rank": evaluation.acceptable_rank,
        "table_group_rank": evaluation.table_group_rank,
        "reciprocal_rank": evaluation.reciprocal_rank,
        "ndcg_at_10": evaluation.ndcg_at_10,
        "latency_ms": evaluation.latency_ms,
    }

def run(args: argparse.Namespace) -> dict[str, Any] | None:
    """Điều phối preflight, exact search, Qdrant search và parity report."""

    manifest = load_ingestion_manifest(args.manifest)

    validate_corpus_against_manifest(
        manifest=manifest,
        source_path=args.source,
        chunks_path=args.chunks,
        validation_report_path=args.validation_report,
        dependency_lock_path=None,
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
        raise DenseParityArtifactError(
            "Gold set phải có review_status=approved."
        )

    if len(dataset.queries) != EXPECTED_QUERY_COUNT:
        raise DenseParityArtifactError(
            f"Gold set phải có đúng {EXPECTED_QUERY_COUNT} queries."
        )
    
    positive_count=sum(query.is_answerable for query in dataset.queries)
    if positive_count != EXPECTED_POSITIVE_QUERY_COUNT:
        raise DenseParityArtifactError("Positive query count không khớp locked baseline.")
    
    if len(dataset.queries) - positive_count != EXPECTED_NEGATIVE_QUERY_COUNT:
        raise DenseParityArtifactError(
            "Negative query count không khớp locked baseline."
        )
    
    corpus = load_corpus_records(args.chunks)

    if len(corpus) != EXPECTED_CORPUS_COUNT:
        raise DenseParityArtifactError(
            f"Corpus phải có đúng {EXPECTED_CORPUS_COUNT} chunks."
        )
    
    corpus_artifact = load_embedding_artifact(
        vectors_path=args.corpus_vectors,
        metadata_path=args.corpus_metadata,
        id_field="chunk_ids",
        expected_rows=len(corpus),
        corpus_sha256=manifest.chunks_sha256,
        source_sha256=manifest.source_sha256,
        label="corpus embedding",
        extra_fields=("chunk_indexes",),
    )

    query_artifact = load_embedding_artifact(
        vectors_path=args.query_vectors,
        metadata_path=args.query_metadata,
        id_field="query_ids",
        expected_rows=len(dataset.queries),
        corpus_sha256=manifest.chunks_sha256,
        source_sha256=manifest.source_sha256,
        label="query embedding",
    )

    validate_corpus_order(corpus, corpus_artifact)
    validate_query_order(dataset, query_artifact)

    if (query_artifact.metadata.get("gold_metadata_sha256")!= sha256_file(args.gold_metadata)):
        raise DenseParityArtifactError(
            "Query artifact không khớp retrieval_gold.meta.json hiện tại."
        )
    
    if (query_artifact.metadata.get("gold_queries_sha256")!= sha256_file(args.gold_queries)):
        raise DenseParityArtifactError(
            "Query artifact không khớp retrieval_gold.jsonl hiện tại."
        )
    
    build_report = load_json_object(
        args.build_report,
        label="vector index build report",
    )

    if build_report.get("status") != "verified":
        raise DenseParityArtifactError(
            "Vector index build report chưa có status=verified."
        )

    if build_report.get("corpus_sha256") != manifest.chunks_sha256:
        raise DenseParityArtifactError(
            "Vector index build report lệch corpus SHA-256."
        )

    if (build_report.get("embedding_fingerprint")!= LOCKED_FINGERPRINT):
        raise DenseParityArtifactError(
            "Vector index build report lệch embedding fingerprint."
        )

    collection_name = (args.collection_name or build_report.get("collection_name"))

    if not isinstance(collection_name, str) or not collection_name.strip():
        raise DenseParityConfigurationError(
            "Không xác định được Qdrant collection name."
        )

    collection_name = collection_name.strip()

    print("Preflight PASS")
    print(f"Corpus       : {len(corpus)} chunks")
    print(f"Gold queries : {len(dataset.queries)}")
    print(f"Collection   : {collection_name}")
    print(f"Model        : {LOCKED_MODEL}")
    print(f"Fingerprint  : {LOCKED_FINGERPRINT}")

    if args.dry_run:
        print("Dry run PASS; chưa kết nối Qdrant và chưa ghi report.")
        return None
    
    spec = locked_embedding_spec()

    contract = CollectionContract.from_manifest_and_embedding(
        manifest=manifest,
        embedding_spec=spec,
    )

    if contract.collection_name != collection_name:
        raise DenseParityArtifactError(
            "Collection name không khớp deterministic contract: "
            f"expected={contract.collection_name!r}, "
            f"actual={collection_name!r}."
        )

    store = QdrantVectorStore(
        contract=contract,
        connection=QdrantConnectionConfig(
            url=args.qdrant_url,
            api_key=args.qdrant_api_key,
            timeout_seconds=args.qdrant_timeout,
            prefer_grpc=args.prefer_grpc,
        ),
    )

    if not store.collection_exists(collection_name):
        raise DenseParityArtifactError(
            f"Qdrant collection không tồn tại: {collection_name!r}."
        )

    store.assert_collection_contract()

    actual_count = store.count(exact=True,collection_name=collection_name,)

    if actual_count != len(corpus):
        raise DenseParityArtifactError(
            "Qdrant point count sai: "
            f"expected={len(corpus)}, actual={actual_count}."
        )

    exact_evaluations: list[QueryEvaluation] = []
    qdrant_evaluations: list[QueryEvaluation] = []
    parity_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []

    for index,query in enumerate(dataset.queries):
        query_vector=query_artifact.vectors[index]

        exact_hits,exact_latency_ms=exact_search(
            query_vector=query_vector,
            corpus_vectors=corpus_artifact.vectors,
            chunk_ids=corpus_artifact.ids,
            corpus=corpus,
            limit=args.search_limit
        )

        qdrant_hits, qdrant_latency_ms = qdrant_search(
            store=store,
            collection_name=collection_name,
            query_vector=query_vector,
            limit=args.search_limit,
        )

        exact_evaluation = evaluate_query(
            query=query,
            hits=exact_hits,
            latency_ms=exact_latency_ms,
        )
        qdrant_evaluation = evaluate_query(
            query=query,
            hits=qdrant_hits,
            latency_ms=qdrant_latency_ms,
        )

        exact_evaluations.append(exact_evaluation)
        qdrant_evaluations.append(qdrant_evaluation)

        parity = compare_rankings(
            query_id=query.query_id,
            exact=exact_evaluation,
            qdrant=qdrant_evaluation,
            score_tolerance=args.score_tolerance,
        )
        parity_rows.append(parity)

        is_failure = (
            (query.is_answerable and (qdrant_evaluation.primary_rank is None or qdrant_evaluation.primary_rank > 10))
            or not parity["top_10_set_equal"]
            or not parity["scores_within_tolerance"]
        )

        if is_failure:
            failure_rows.append(
                {
                    "query_id": query.query_id,
                    "question": query.question,
                    "category": query.category,
                    "difficulty": query.difficulty,
                    "is_answerable": query.is_answerable,
                    "expected_primary_ids": [
                        str(value)
                        for value in query.relevant_chunk_ids
                    ],
                    "expected_alternative_ids": [
                        str(value)
                        for value
                        in query.acceptable_alternative_chunk_ids
                    ],
                    "expected_table_group_ids": [
                        str(value)
                        for value in query.relevant_table_group_ids
                    ],
                    "exact": query_evaluation_to_dict(exact_evaluation),
                    "qdrant": query_evaluation_to_dict(qdrant_evaluation),
                    "parity": parity,
                }
            )

        print(
            f"[{index + 1:02d}/{len(dataset.queries)}] "
            f"{query.query_id}: "
            f"exact_rank={exact_evaluation.primary_rank}, "
            f"qdrant_rank={qdrant_evaluation.primary_rank}, "
            f"latency={qdrant_latency_ms:.2f}ms"
        )

    exact_metrics = grouped_metrics(exact_evaluations)
    qdrant_metrics = grouped_metrics(qdrant_evaluations) 

    parity_summary = {
        "query_count": len(parity_rows),
        "top_10_order_equal_count": sum(
            row["top_10_exact_order_equal"]
            for row in parity_rows
        ),
        "top_10_order_mismatch_count": sum(
            not row["top_10_exact_order_equal"]
            for row in parity_rows
        ),
        "top_10_set_equal_count": sum(
            row["top_10_set_equal"]
            for row in parity_rows
        ),
        "top_10_set_mismatch_count": sum(
            not row["top_10_set_equal"]
            for row in parity_rows
        ),
        "score_tolerance_failure_count": sum(
            not row["scores_within_tolerance"]
            for row in parity_rows
        ),
        "empty_qdrant_result_count": sum(
            not evaluation.retrieved_ids
            for evaluation in qdrant_evaluations
        ),
        "mean_jaccard_at_10": float(
            np.mean([
                row["jaccard_at_10"]
                for row in parity_rows
            ])
        ),
        "minimum_jaccard_at_10": min(
            row["jaccard_at_10"]
            for row in parity_rows
        ),
        "maximum_common_score_difference": max(
            (
                row["maximum_common_score_difference"]
                for row in parity_rows
                if row["maximum_common_score_difference"] is not None
            ),
            default=None,
        ),
    }

    gate = evaluate_gates(
        exact_metrics=exact_metrics,
        qdrant_metrics=qdrant_metrics,
        parity=parity_summary,
    )

    report = {
        "report_name": REPORT_NAME,
        "schema_version": REPORT_SCHEMA_VERSION,
        "status": "passed" if gate["passed"] else "failed",
        "created_at": utc_now(),
        "configuration": {
            "search_limit": args.search_limit,
            "k_values": list(DEFAULT_K_VALUES),
            "score_tolerance": args.score_tolerance,
            "qdrant_url": args.qdrant_url,
            "prefer_grpc": args.prefer_grpc,
            "collection_name": collection_name,
        },
        "corpus": {
            "chunk_count": len(corpus),
            "corpus_sha256": manifest.chunks_sha256,
            "source_sha256": manifest.source_sha256,
            "corpus_vectors_sha256": sha256_file(
                args.corpus_vectors
            ),
        },
        "gold_set": {
            "gold_set_id": dataset.provenance.gold_set_id,
            "gold_set_version": dataset.provenance.gold_set_version,
            "query_count": len(dataset.queries),
            "positive_query_count": positive_count,
            "negative_query_count": (
                len(dataset.queries) - positive_count
            ),
            "metadata_sha256": sha256_file(args.gold_metadata),
            "queries_sha256": sha256_file(args.gold_queries),
            "query_vectors_sha256": sha256_file(
                args.query_vectors
            ),
        },
        "embedding": {
            "model_name": LOCKED_MODEL,
            "model_revision": LOCKED_REVISION,
            "embedding_fingerprint": LOCKED_FINGERPRINT,
            "dimension": LOCKED_DIMENSION,
            "normalized": True,
        },
        "qdrant": {
            "collection_name": collection_name,
            "point_count": actual_count,
            "build_report_sha256": sha256_file(
                args.build_report
            ),
        },
        "exact": exact_metrics,
        "qdrant_dense": qdrant_metrics,
        "parity": parity_summary,
        "gate": gate,
        "failures": {
            "count": len(failure_rows),
            "path": str(args.failures_output.resolve()),
        },
        "per_query_parity": parity_rows,
    }

    atomic_write_json(args.output, report)
    atomic_write_jsonl(args.failures_output, failure_rows)

    print()
    print("Dense parity evaluation hoàn tất")
    print("Exact R@10   : "f"{exact_metrics['overall']['recall_at_10']:.4f}")
    print("Qdrant R@10  : "f"{qdrant_metrics['overall']['recall_at_10']:.4f}")
    print("Contact R@10 : "f"{qdrant_metrics['by_category']['contact']['recall_at_10']:.4f}")
    print("Table hit@10 : "f"{qdrant_metrics['overall']['table_group_hit_at_10']:.4f}")
    print("Cross-page   : "f"{qdrant_metrics['by_category']['body_cross_page']['recall_at_10']:.4f}")
    print("Parity gate  : "f"{'PASS' if gate['passed'] else 'FAIL'}")
    print(f"Report       : {args.output.resolve()}")
    print(f"Failures     : {args.failures_output.resolve()}")

    if not gate["passed"] and not args.allow_gate_failure:
        failed_checks = [
            name
            for name, passed in gate["checks"].items()
            if not passed
        ]

        raise DenseParityGateError(
            f"P3.6 gate không đạt: {failed_checks}."
        )

    return report

def main() -> int:
    """Chạy CLI và chuyển exception thành exit code ổn định."""

    args = parse_args()

    try:
        validate_args(args)
        run(args)
    except KeyboardInterrupt:
        print(
            "ERROR: Đã hủy bởi người dùng.",
            file=sys.stderr,
        )
        return 130
    except DenseParityGateError as exc:
        print(
            f"GATE FAILED: {exc}",
            file=sys.stderr,
        )
        return 2
    except Exception as exc:
        print(
            f"ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
