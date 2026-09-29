"""
Benchmark các dense embedding candidate trên immutable retrieval gold set.

Pipeline:
1. Xác minh PDF, processed_chunks.jsonl và validation report theo manifest.
2. Xác minh retrieval gold set đã approved và khớp corpus.
3. Resolve Hugging Face revision thành immutable commit SHA.
4. Chạy từng candidate trong process riêng để cô lập RAM.
5. Embed toàn bộ chunk.content và gold queries.
6. Exact cosine retrieval, không dùng Qdrant.
7. Tính Recall@K, MRR@10, nDCG@10 và table-group recall.
8. Đo model load time, encoding latency, truncation và peak RSS.
9. Ghi embedding_benchmark.json và embedding_failures.jsonl.

Chạy từ backend:

    ..\\venv\\Scripts\\python.exe scripts\\benchmark_embeddings.py

Chạy một candidate:

    ..\\venv\\Scripts\\python.exe scripts\\benchmark_embeddings.py \
        --candidate vietnamese-v2

Chạy CPU với batch nhỏ:

    ..\\venv\\Scripts\\python.exe scripts\\benchmark_embeddings.py \
        --device cpu \
        --document-batch-size 4 \
        --query-batch-size 16

Script không:
- ghi vào Qdrant;
- thay đổi corpus/gold set;
- tải model vào web backend;
- gọi Cohere;
- chạy reranker.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import random
import statistics
import sys
from threading import Event, Thread
from time import perf_counter
import traceback
from typing import Any, Iterable, Mapping, Optional, Sequence


# Cho phép chạy trực tiếp:
# python scripts/benchmark_embeddings.py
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
    build_bge_m3_spec,
    build_multilingual_e5_spec,
    build_vietnamese_embedding_v2_spec,
)
from src.retrieval.evaluation_schema import (  # noqa: E402
    GoldDataset,
    GoldQuery,
    load_corpus_records,
    load_gold_dataset,
    validate_gold_dataset_against_corpus,
)


BENCHMARK_SCHEMA_VERSION = "1.0.0"
BENCHMARK_NAME = "hcmus-handbook-embedding-benchmark"

DEFAULT_E5_INSTRUCTION = (
    "Given a Vietnamese student handbook question, "
    "retrieve relevant passages that answer the question"
)

DEFAULT_CANDIDATES = (
    "bge-m3",
    "multilingual-e5",
    "vietnamese-v2",
)

SUPPORTED_CANDIDATES = frozenset(DEFAULT_CANDIDATES)

METRIC_K_VALUES = (1, 3, 5, 10)

DEFAULT_MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ingestion_manifest.json"
)
DEFAULT_CHUNKS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "processed_chunks.jsonl"
)
DEFAULT_VALIDATION_REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunk_stats.json"
)
DEFAULT_SOURCE_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "STSV2025_ONLINE.pdf"
)
DEFAULT_GOLD_METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "retrieval_gold.meta.json"
)
DEFAULT_GOLD_QUERIES_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "retrieval_gold.jsonl"
)
DEFAULT_REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "embedding_benchmark.json"
)
DEFAULT_FAILURES_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "embedding_failures.jsonl"
)


class BenchmarkError(RuntimeError):
    """Base exception của embedding benchmark."""


class BenchmarkConfigurationError(BenchmarkError):
    """CLI hoặc benchmark configuration không hợp lệ."""


class CandidateExecutionError(BenchmarkError):
    """Một candidate process thất bại."""


@dataclass(frozen=True, slots=True)
class CandidateDefinition:
    alias: str
    model_name: str
    revision: str
    dimension: int
    query_prefix: str
    document_prefix: str
    normalize_embeddings: bool
    trust_remote_code: bool
    repository_size_bytes: Optional[int]


@dataclass(frozen=True, slots=True)
class CorpusRecord:
    chunk_id: str
    chunk_index: int
    content: str
    category: str
    page_numbers: tuple[int, ...]
    table_group_id: Optional[str]


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    candidate_alias: str
    revision: str
    repository_size_bytes: Optional[int]

    manifest_path: str
    source_path: str
    chunks_path: str
    validation_report_path: str
    gold_metadata_path: str
    gold_queries_path: str

    device: str
    document_batch_size: int
    query_batch_size: int
    warmup_count: int
    random_seed: int
    torch_threads: Optional[int]
    e5_instruction: str


class PeakRssSampler:
    """
    Lấy mẫu RSS của candidate process.

    RSS bao gồm Python, PyTorch, tokenizer, model weights và native buffers, phù hợp hơn tracemalloc khi đo ML runtime.
    """

    def __init__(self,*,interval_seconds: float = 0.02,) -> None:
        if interval_seconds <= 0:
            raise ValueError(
                "interval_seconds phải lớn hơn 0."
            )

        try:
            import psutil
        except ImportError as exc:
            raise BenchmarkConfigurationError(
                "Thiếu dependency 'psutil'. "
                "Cần psutil để đo peak RSS của model."
            ) from exc

        self._process = psutil.Process(os.getpid())
        self._interval_seconds = interval_seconds

        self._stop_event = Event()
        self._thread: Optional[Thread] = None

        self.baseline_bytes = 0
        self.peak_bytes = 0

    def __enter__(self) -> "PeakRssSampler":
        self.baseline_bytes = int(self._process.memory_info().rss)
        self.peak_bytes = self.baseline_bytes

        self._thread = Thread(
            target=self._sample,
            name="embedding-rss-sampler",
            daemon=True,
        )
        self._thread.start()

        return self

    def __exit__(self,exc_type: Any,exc: Any,exc_tb: Any,) -> None:
        self._stop_event.set()

        if self._thread is not None:
            self._thread.join(timeout=2.0)

        self._capture_once()

    @property
    def peak_delta_bytes(self) -> int:
        return max(0,self.peak_bytes - self.baseline_bytes,)

    def _sample(self) -> None:
        while not self._stop_event.wait(
            self._interval_seconds
        ):
            self._capture_once()

    def _capture_once(self) -> None:
        try:
            current = int(self._process.memory_info().rss)
        except Exception:
            return

        self.peak_bytes = max(self.peak_bytes,current,)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def package_version(package_name: str) -> Optional[str]:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def environment_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "packages": {
            name: package_version(name)
            for name in (
                "numpy",
                "pandas",
                "psutil",
                "torch",
                "transformers",
                "sentence-transformers",
                "huggingface-hub",
                "pydantic",
            )
        },
        "cpu_count": os.cpu_count(),
    }

    try:
        import torch
    except ImportError:
        snapshot["torch_runtime"] = None
    else:
        snapshot["torch_runtime"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "cuda_device_count": (
                torch.cuda.device_count()
                if torch.cuda.is_available()
                else 0
            ),
            "cuda_devices": (
                [
                    torch.cuda.get_device_name(index)
                    for index in range(
                        torch.cuda.device_count()
                    )
                ]
                if torch.cuda.is_available()
                else []
            ),
            "num_threads": torch.get_num_threads(),
        }

    return snapshot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark dense embedding models trên HCMUS "
            "retrieval gold set."
        )
    )

    parser.add_argument(
        "--candidate",
        action="append",
        choices=sorted(SUPPORTED_CANDIDATES),
        help=(
            "Candidate cần chạy. Có thể truyền nhiều lần. "
            "Mặc định chạy cả ba candidate."
        ),
    )
    parser.add_argument(
        "--revision",
        action="append",
        default=[],
        metavar="ALIAS=REVISION",
        help=(
            "Khóa revision cho candidate. Ví dụ "
            "--revision bge-m3=<commit_sha>. "
            "Nếu không truyền, script resolve HEAD thành commit SHA."
        ),
    )

    parser.add_argument(
        "--device",
        default="cpu",
        help="Sentence Transformers device, mặc định cpu.",
    )
    parser.add_argument(
        "--document-batch-size",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--warmup-count",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260904,
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--e5-instruction",
        default=DEFAULT_E5_INSTRUCTION,
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE_PATH,
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_CHUNKS_PATH,
    )
    parser.add_argument(
        "--validation-report",
        type=Path,
        default=DEFAULT_VALIDATION_REPORT_PATH,
    )
    parser.add_argument(
        "--gold-metadata",
        type=Path,
        default=DEFAULT_GOLD_METADATA_PATH,
    )
    parser.add_argument(
        "--gold-queries",
        type=Path,
        default=DEFAULT_GOLD_QUERIES_PATH,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
    )
    parser.add_argument(
        "--failures-output",
        type=Path,
        default=DEFAULT_FAILURES_PATH,
    )

    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    for field_name in (
        "document_batch_size",
        "query_batch_size",
        "warmup_count",
    ):
        value = getattr(args, field_name)

        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 1
        ):
            raise BenchmarkConfigurationError(
                f"{field_name} phải là số nguyên dương."
            )

    if (
        args.torch_threads is not None
        and args.torch_threads < 1
    ):
        raise BenchmarkConfigurationError(
            "torch_threads phải là số nguyên dương."
        )

    if not args.device.strip():
        raise BenchmarkConfigurationError(
            "device không được rỗng."
        )

    if not args.e5_instruction.strip():
        raise BenchmarkConfigurationError(
            "e5_instruction không được rỗng."
        )

    required_paths = (
        (args.manifest, "ingestion manifest"),
        (args.source, "PDF nguồn"),
        (args.chunks, "processed chunks"),
        (args.validation_report, "validation report"),
        (args.gold_metadata, "gold metadata"),
        (args.gold_queries, "gold queries"),
    )

    missing = [
        f"{label}: {path}"
        for path, label in required_paths
        if not path.is_file()
    ]

    if missing:
        raise BenchmarkConfigurationError(
            "Thiếu benchmark input:\n- "
            + "\n- ".join(missing)
        )


def parse_revision_overrides(values: Sequence[str],) -> dict[str, str]:
    revisions: dict[str, str] = {}

    for raw_value in values:
        if "=" not in raw_value:
            raise BenchmarkConfigurationError(
                "revision phải có dạng ALIAS=REVISION: "
                f"{raw_value!r}."
            )

        alias, revision = raw_value.split(
            "=",
            maxsplit=1,
        )
        alias = alias.strip()
        revision = revision.strip()

        if alias not in SUPPORTED_CANDIDATES:
            raise BenchmarkConfigurationError(
                f"Candidate revision không hợp lệ: {alias!r}."
            )

        if not revision:
            raise BenchmarkConfigurationError(
                f"Revision của {alias!r} không được rỗng."
            )

        if alias in revisions:
            raise BenchmarkConfigurationError(
                f"Revision của {alias!r} bị khai báo trùng."
            )

        revisions[alias] = revision

    return revisions


def candidate_model_name(alias: str) -> str:
    mapping = {
        "bge-m3": "BAAI/bge-m3",
        "multilingual-e5": "intfloat/multilingual-e5-large-instruct",
        "vietnamese-v2": "AITeamVN/Vietnamese_Embedding_v2",
    }
    return mapping[alias]


def resolve_model_revision(*,model_name: str,requested_revision: Optional[str],) -> tuple[str, Optional[int]]:
    """
    Resolve branch/tag/revision thành immutable Hugging Face commit SHA.
    """

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise BenchmarkConfigurationError(
            "Thiếu dependency 'huggingface-hub'."
        ) from exc

    api = HfApi()

    try:
        info = api.model_info(
            repo_id=model_name,
            revision=requested_revision,
            files_metadata=True,
        )
    except Exception as exc:
        raise BenchmarkConfigurationError(
            "Không resolve được Hugging Face revision cho "
            f"{model_name!r}: {exc}"
        ) from exc

    resolved_revision = str(info.sha).strip()

    if not resolved_revision:
        raise BenchmarkConfigurationError(
            f"Hugging Face không trả commit SHA cho {model_name!r}."
        )

    unique_files: dict[str, int] = {}

    for sibling in info.siblings or []:
        filename = getattr(sibling,"rfilename",None,)
        size = getattr(sibling,"size",None,)

        if (
            isinstance(filename, str)
            and isinstance(size, int)
            and size >= 0
        ):
            unique_files[filename] = size

    repository_size = (
        sum(unique_files.values())
        if unique_files
        else None
    )

    return resolved_revision, repository_size


def build_spec(*,alias: str,revision: str,e5_instruction: str,) -> EmbeddingModelSpec:
    if alias == "bge-m3":
        return build_bge_m3_spec(
            revision=revision
        )

    if alias == "multilingual-e5":
        return build_multilingual_e5_spec(
            revision=revision,
            query_instruction=e5_instruction,
        )

    if alias == "vietnamese-v2":
        return build_vietnamese_embedding_v2_spec(
            revision=revision
        )

    raise BenchmarkConfigurationError(
        f"Candidate không được hỗ trợ: {alias!r}."
    )


def validate_inputs(args: argparse.Namespace,) -> tuple[GoldDataset, dict[str, dict[str, Any]]]:
    manifest = load_ingestion_manifest(
        args.manifest
    )

    validate_corpus_against_manifest(
        manifest=manifest,
        source_path=args.source,
        chunks_path=args.chunks,
        validation_report_path=args.validation_report,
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
        raise BenchmarkConfigurationError(
            "Gold set chưa approved; benchmark bị từ chối."
        )

    corpus = load_corpus_records(args.chunks)

    if len(corpus) != manifest.chunk_count:
        raise BenchmarkError(
            "Số corpus records không khớp manifest: "
            f"expected={manifest.chunk_count}, "
            f"actual={len(corpus)}."
        )

    return dataset, corpus


def normalize_corpus_records(raw_corpus: Mapping[str, Mapping[str, Any]],) -> tuple[CorpusRecord, ...]:
    records: list[CorpusRecord] = []

    for chunk_id, record in raw_corpus.items():
        content = record.get("content")
        chunk_index = record.get("chunk_index")
        pages = record.get("page_numbers")

        if not isinstance(content, str) or not content.strip():
            raise BenchmarkError(
                f"Chunk {chunk_id} có content không hợp lệ."
            )

        if (
            isinstance(chunk_index, bool)
            or not isinstance(chunk_index, int)
            or chunk_index < 0
        ):
            raise BenchmarkError(
                f"Chunk {chunk_id} có chunk_index không hợp lệ."
            )

        if not isinstance(pages, list) or not pages:
            raise BenchmarkError(
                f"Chunk {chunk_id} có page_numbers không hợp lệ."
            )

        if record.get("is_table"):
            category = "table"
        elif record.get("is_contact_card"):
            category = "contact"
        else:
            category = "body"

        table_group_id = record.get(
            "table_group_id"
        )

        records.append(
            CorpusRecord(
                chunk_id=chunk_id,
                chunk_index=chunk_index,
                content=content,
                category=category,
                page_numbers=tuple(
                    int(page)
                    for page in pages
                ),
                table_group_id=(
                    str(table_group_id)
                    if table_group_id
                    else None
                ),
            )
        )

    records.sort(key=lambda record: record.chunk_index)

    indexes = [
        record.chunk_index
        for record in records
    ]

    expected_indexes = list(
        range(len(records))
    )

    if indexes != expected_indexes:
        raise BenchmarkError(
            "Corpus chunk_index không liên tục hoặc sai thứ tự."
        )

    chunk_ids = [
        record.chunk_id
        for record in records
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise BenchmarkError(
            "Corpus có chunk_id trùng."
        )

    return tuple(records)


def configure_runtime(*,seed: int,torch_threads: Optional[int],) -> None:
    random.seed(seed)

    import numpy as np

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


def batch_stats_to_dict(batch: EmbeddingBatch,) -> dict[str, Any]:
    return {
        **asdict(batch.stats),
        "truncation_rate": (
            batch.stats.truncation_rate
        ),
    }


def stable_rank_indexes(*,scores: Any,chunk_ids: Sequence[str],) -> list[int]:
    """
    Sắp xếp giảm dần theo score và tie-break bằng chunk_id.

    Tie-break deterministic giúp hai lần benchmark không thay đổi rank vì thứ tự nội bộ của NumPy.
    """

    return sorted(
        range(len(chunk_ids)),
        key=lambda index: (
            -float(scores[index]),
            chunk_ids[index],
        ),
    )


def reciprocal_rank(ranked_ids: Sequence[str],acceptable_ids: set[str],*,limit: int,) -> float:
    for rank, chunk_id in enumerate(ranked_ids[:limit],start=1,):
        if chunk_id in acceptable_ids:
            return 1.0 / rank

    return 0.0


def recall_at_k(ranked_ids: Sequence[str],relevant_ids: set[str],*,k: int,) -> float:
    if not relevant_ids:
        return 0.0

    hits = relevant_ids.intersection(ranked_ids[:k])

    return len(hits) / len(relevant_ids)


def dcg_at_k(ranked_ids: Sequence[str],grades: Mapping[str, int],*,k: int,) -> float:
    # Discounted Cumulative Gain
    score = 0.0

    for rank, chunk_id in enumerate(ranked_ids[:k],start=1):
        grade = grades.get(chunk_id,0,)

        if grade <= 0:
            continue

        score += ((2**grade - 1) / math.log2(rank + 1))

    return score


def ndcg_at_k(ranked_ids: Sequence[str],grades: Mapping[str, int],*,k: int,) -> float:
    # Normalized Discounted Cumulative Gain - DCG đã chuẩn hóa
    actual = dcg_at_k(ranked_ids,grades,k=k,)

    ideal_grades = sorted(grades.values(),reverse=True,)

    ideal = 0.0

    for rank, grade in enumerate(ideal_grades[:k],start=1,):
        ideal += ((2**grade - 1) / math.log2(rank + 1))

    if ideal <= 0:
        return 0.0

    return actual / ideal


def mean(values: Iterable[float]) -> float:
    materialized = list(values)

    if not materialized:
        return 0.0

    return float(statistics.fmean(materialized))


def percentile(values: Sequence[float],percentile_value: float,) -> float:
    if not values:
        return 0.0

    if not 0.0 <= percentile_value <= 100.0:
        raise ValueError(
            "percentile phải nằm trong [0, 100]."
        )

    ordered = sorted(float(value) for value in values)

    if len(ordered) == 1:
        return ordered[0]

    position = ((len(ordered) - 1) * percentile_value / 100.0)

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    weight = position - lower

    return (ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def aggregate_query_metrics(query_results: Sequence[Mapping[str, Any]],) -> dict[str, Any]:
    positive_results = [
        result
        for result in query_results
        if result["is_answerable"]
    ]

    negative_results = [
        result
        for result in query_results
        if not result["is_answerable"]
    ]

    metrics: dict[str, Any] = {
        "query_count": len(query_results),
        "positive_query_count": len(
            positive_results
        ),
        "negative_query_count": len(
            negative_results
        ),
    }

    for k in METRIC_K_VALUES:
        metrics[f"recall_at_{k}"] = mean(
            result[f"recall_at_{k}"]
            for result in positive_results
        )
        metrics[f"acceptable_hit_at_{k}"] = mean(
            result[f"acceptable_hit_at_{k}"]
            for result in positive_results
        )

    metrics["mrr_at_10"] = mean(
        result["reciprocal_rank_at_10"]
        for result in positive_results
    )
    metrics["ndcg_at_10"] = mean(
        result["ndcg_at_10"]
        for result in positive_results
    )
    metrics["positive_zero_hit_at_10_rate"] = mean(
        float(result["recall_at_10"] == 0.0)
        for result in positive_results
    )
    metrics["table_group_hit_at_10"] = mean(
        result["table_group_hit_at_10"]
        for result in positive_results
        if result["has_relevant_table_groups"]
    )

    negative_top_scores = [
        result["top_score"]
        for result in negative_results
    ]

    metrics["negative_top_score"] = {
        "count": len(negative_top_scores),
        "mean": mean(negative_top_scores),
        "p50": percentile(negative_top_scores,50.0,),
        "p95": percentile(negative_top_scores,95.0,),
        "maximum": (
            max(negative_top_scores)
            if negative_top_scores
            else None
        ),
    }

    return metrics


def evaluate_retrieval(*,dataset: GoldDataset,corpus: Sequence[CorpusRecord],document_vectors: Any,
query_vectors: Any,) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    import numpy as np

    expected_document_shape = (
        len(corpus),
        document_vectors.shape[1],
    )
    expected_query_shape = (
        len(dataset.queries),
        document_vectors.shape[1],
    )

    if document_vectors.shape != expected_document_shape:
        raise BenchmarkError(
            "Document vector shape không hợp lệ."
        )

    if query_vectors.shape != expected_query_shape:
        raise BenchmarkError(
            "Query vector shape không hợp lệ: "
            f"expected={expected_query_shape}, "
            f"actual={query_vectors.shape}."
        )

    retrieval_start = perf_counter()

    similarities = np.matmul(
        query_vectors,
        document_vectors.T,
    )

    retrieval_seconds = perf_counter() - retrieval_start

    chunk_ids = [
        record.chunk_id
        for record in corpus
    ]
    record_by_id = {
        record.chunk_id: record
        for record in corpus
    }

    query_results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for query_index, query in enumerate(dataset.queries):
        scores = similarities[query_index]

        ranked_indexes = stable_rank_indexes(
            scores=scores,
            chunk_ids=chunk_ids,
        )
        ranked_ids = [
            chunk_ids[index]
            for index in ranked_indexes
        ]

        primary_ids = {
            str(chunk_id)
            for chunk_id in query.relevant_chunk_ids
        }
        alternative_ids = {
            str(chunk_id)
            for chunk_id
            in query.acceptable_alternative_chunk_ids
        }
        supporting_ids = {
            str(chunk_id)
            for chunk_id
            in query.supporting_chunk_ids
        }

        acceptable_ids = (
            primary_ids
            | alternative_ids
        )

        # Graded relevance:
        # primary=3, alternative=2, supporting=1.
        grades: dict[str, int] = {chunk_id: 1 for chunk_id in supporting_ids}
        grades.update({chunk_id: 2 for chunk_id in alternative_ids})
        grades.update({chunk_id: 3 for chunk_id in primary_ids})

        relevant_table_groups = {
            str(group_id)
            for group_id
            in query.relevant_table_group_ids
        }

        retrieved_table_groups = {
            record_by_id[chunk_id].table_group_id
            for chunk_id in ranked_ids[:10]
            if record_by_id[chunk_id].table_group_id is not None
        }

        table_group_hit = (
            len(relevant_table_groups.intersection(retrieved_table_groups))/ len(relevant_table_groups)
            if relevant_table_groups
            else 0.0
        )

        result: dict[str, Any] = {
            "query_id": query.query_id,
            "category": query.category,
            "difficulty": query.difficulty,
            "intent": query.intent,
            "is_answerable": query.is_answerable,
            "top_score": float(scores[ranked_indexes[0]]),
            "reciprocal_rank_at_10": (
                reciprocal_rank(ranked_ids,acceptable_ids,limit=10,)
                if query.is_answerable
                else 0.0
            ),
            "ndcg_at_10": (
                ndcg_at_k(ranked_ids,grades,k=10,)
                if query.is_answerable
                else 0.0
            ),
            "has_relevant_table_groups": bool(relevant_table_groups),
            "table_group_hit_at_10": (table_group_hit),
        }

        for k in METRIC_K_VALUES:
            result[f"recall_at_{k}"] = (
                recall_at_k(ranked_ids,primary_ids,k=k,)
                if query.is_answerable
                else 0.0
            )
            result[f"acceptable_hit_at_{k}"] = (
                float(bool(acceptable_ids.intersection(ranked_ids[:k])))
                if query.is_answerable
                else 0.0
            )

        top_results = [
            {
                "rank": rank,
                "chunk_id": chunk_ids[index],
                "score": float(scores[index]),
                "pages": list(corpus[index].page_numbers),
                "chunk_type": corpus[index].category,
                "table_group_id": (corpus[index].table_group_id),
            }
            for rank, index in enumerate(ranked_indexes[:10],start=1,)
        ]

        result["top_10"] = top_results
        query_results.append(result)

        failure_reasons: list[str] = []

        if query.is_answerable and result["recall_at_10"] == 0.0:
            failure_reasons.append("NO_PRIMARY_EVIDENCE_AT_10")

        if (
            query.is_answerable
            and alternative_ids
            and result["acceptable_hit_at_10"] == 0.0
        ):
            failure_reasons.append("NO_ACCEPTABLE_EVIDENCE_AT_10")

        if (
            relevant_table_groups
            and table_group_hit == 0.0
        ):
            failure_reasons.append("NO_TABLE_GROUP_AT_10")

        # Negative query chưa có threshold ở dense embedding phase.
        # Lưu top score để P4 hiệu chỉnh abstention threshold.
        if not query.is_answerable:
            failure_reasons.append("NEGATIVE_QUERY_DIAGNOSTIC")

        if failure_reasons:
            failures.append(
                {
                    "query_id": query.query_id,
                    "question": query.question,
                    "category": query.category,
                    "difficulty": query.difficulty,
                    "is_answerable": query.is_answerable,
                    "failure_reasons": failure_reasons,
                    "expected_primary_chunk_ids": sorted(primary_ids),
                    "acceptable_alternative_chunk_ids": sorted(alternative_ids),
                    "supporting_chunk_ids": sorted(supporting_ids),
                    "relevant_table_group_ids": sorted(relevant_table_groups),
                    "top_10": top_results,
                }
            )

    category_groups: dict[
        str,
        list[dict[str, Any]],
    ] = defaultdict(list)

    for result in query_results:
        category_groups[str(result["category"])].append(result)

    metrics = {
        "overall": aggregate_query_metrics(query_results),
        "by_category": 
        {   
            category: aggregate_query_metrics(results)
            for category, results
            in sorted(category_groups.items())
        },
        "exact_search": {
            "elapsed_seconds": retrieval_seconds,
            "queries_per_second": (
                len(dataset.queries) / retrieval_seconds
                if retrieval_seconds > 0
                else 0.0
            ),
            "distance_metric": "cosine",
            "implementation": ("normalized_dot_product_exact"),
        },
    }

    return metrics, query_results, failures


def run_worker(config: WorkerConfig,) -> dict[str, Any]:
    configure_runtime(
        seed=config.random_seed,
        torch_threads=config.torch_threads,
    )

    manifest_path = Path(config.manifest_path)
    source_path = Path(config.source_path)
    chunks_path = Path(config.chunks_path)
    validation_report_path = Path(config.validation_report_path)
    gold_metadata_path = Path(config.gold_metadata_path)
    gold_queries_path = Path(config.gold_queries_path)

    manifest = load_ingestion_manifest(manifest_path)

    validate_corpus_against_manifest(
        manifest=manifest,
        source_path=source_path,
        chunks_path=chunks_path,
        validation_report_path=validation_report_path,
    )

    dataset = load_gold_dataset(
        metadata_path=gold_metadata_path,
        queries_path=gold_queries_path,
    )

    validate_gold_dataset_against_corpus(
        dataset=dataset,
        manifest_path=manifest_path,
        chunks_path=chunks_path,
    )

    raw_corpus = load_corpus_records(
        chunks_path
    )
    corpus = normalize_corpus_records(
        raw_corpus
    )

    spec = build_spec(
        alias=config.candidate_alias,
        revision=config.revision,
        e5_instruction=config.e5_instruction,
    )

    document_texts = [
        record.content
        for record in corpus
    ]
    query_texts = [
        query.question
        for query in dataset.queries
    ]

    with PeakRssSampler() as memory:
        load_start = perf_counter()

        document_adapter = (
            SentenceTransformerEmbeddingAdapter(
                spec=spec,
                device=config.device,
                batch_size=config.document_batch_size,
                show_progress_bar=True,
            )
        )

        dimension = document_adapter.dimension
        model_load_seconds = (perf_counter() - load_start)

        warmup_texts = query_texts[
            : config.warmup_count
        ]

        warmup_start = perf_counter()

        warmup_batch = (
            SentenceTransformerEmbeddingAdapter(
                spec=spec,
                device=config.device,
                batch_size=config.query_batch_size,
                show_progress_bar=False,
                model=document_adapter._ensure_model(),
            )
            .encode_queries(warmup_texts)
        )

        warmup_seconds = (
            perf_counter() - warmup_start
        )

        document_batch = (
            document_adapter.encode_documents(
                document_texts
            )
        )

        query_adapter = (
            SentenceTransformerEmbeddingAdapter(
                spec=spec,
                device=config.device,
                batch_size=config.query_batch_size,
                show_progress_bar=False,
                model=document_adapter._ensure_model(),
            )
        )

        query_batch = (
            query_adapter.encode_queries(
                query_texts
            )
        )

        metrics, query_results, failures = (
            evaluate_retrieval(
                dataset=dataset,
                corpus=corpus,
                document_vectors=(
                    document_batch.vectors
                ),
                query_vectors=query_batch.vectors,
            )
        )

    required_ram_with_headroom = math.ceil(
        memory.peak_bytes * 1.30
    )

    candidate = CandidateDefinition(
        alias=config.candidate_alias,
        model_name=spec.model_name,
        revision=config.revision,
        dimension=dimension,
        query_prefix=spec.query_prefix,
        document_prefix=spec.document_prefix,
        normalize_embeddings=(
            spec.normalize_embeddings
        ),
        trust_remote_code=spec.trust_remote_code,
        repository_size_bytes=(
            config.repository_size_bytes
        ),
    )

    return {
        "candidate": {
            **asdict(candidate),
            "embedding_contract_fingerprint": (
                spec.fingerprint
            ),
        },
        "quality": metrics,
        "runtime": {
            "model_load_seconds": (
                model_load_seconds
            ),
            "warmup_seconds": warmup_seconds,
            "warmup_text_count": len(
                warmup_texts
            ),
            "document_encoding": (
                batch_stats_to_dict(
                    document_batch
                )
            ),
            "query_encoding": (
                batch_stats_to_dict(
                    query_batch
                )
            ),
        },
        "resource": {
            "rss_baseline_bytes": (
                memory.baseline_bytes
            ),
            "rss_peak_bytes": memory.peak_bytes,
            "rss_peak_delta_bytes": (
                memory.peak_delta_bytes
            ),
            "required_ram_with_30_percent_headroom_bytes": (
                required_ram_with_headroom
            ),
        },
        "deployment_compatibility": {
            "render_512mb_local_model": (
                required_ram_with_headroom
                <= 512 * 1024 * 1024
            ),
            "render_2gb_local_model": (
                required_ram_with_headroom
                <= 2 * 1024 * 1024 * 1024
            ),
            "vercel_standard_function_bundle": (
                config.repository_size_bytes
                is not None
                and config.repository_size_bytes
                <= 500 * 1024 * 1024
            ),
            "production_recommendation": (
                "Local model compatibility chỉ là phép đo; "
                "production vẫn phải so sánh remote embedding "
                "latency, cost và revision guarantees."
            ),
        },
        "cost_assumption": {
            "execution_mode": "local_model",
            "embedding_api_cost": 0.0,
            "host_cost": None,
            "currency": None,
            "notes": (
                "Chưa bao gồm điện/compute local và chưa so sánh "
                "remote embedding provider."
            ),
        },
        "query_results": query_results,
        "failures": failures,
    }


def worker_entry(
    connection: Any,
    config: WorkerConfig,
) -> None:
    try:
        result = run_worker(config)

        connection.send(
            {
                "ok": True,
                "result": result,
            }
        )
    except BaseException as exc:
        connection.send(
            {
                "ok": False,
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            }
        )
    finally:
        connection.close()


def run_candidate_in_subprocess(
    config: WorkerConfig,
) -> dict[str, Any]:
    """
    Mỗi model chạy trong process riêng để model trước được giải phóng hoàn
    toàn trước khi model sau được load.
    """

    context = multiprocessing.get_context(
        "spawn"
    )

    parent_connection, child_connection = (
        context.Pipe(duplex=False)
    )

    process = context.Process(
        target=worker_entry,
        args=(child_connection, config),
        name=(
            f"embedding-benchmark-"
            f"{config.candidate_alias}"
        ),
    )

    process.start()
    child_connection.close()

    process.join()

    if not parent_connection.poll(5.0):
        raise CandidateExecutionError(
            f"Candidate {config.candidate_alias!r} "
            "kết thúc mà không trả kết quả; "
            f"exit_code={process.exitcode}."
        )

    payload = parent_connection.recv()
    parent_connection.close()

    if not payload.get("ok"):
        error = payload.get(
            "error",
            {},
        )

        raise CandidateExecutionError(
            "Candidate thất bại: "
            f"{config.candidate_alias}\n"
            f"{error.get('type')}: "
            f"{error.get('message')}\n"
            f"{error.get('traceback')}"
        )

    if process.exitcode != 0:
        raise CandidateExecutionError(
            f"Candidate {config.candidate_alias!r} "
            f"có exit code {process.exitcode}."
        )

    return payload["result"]


def gate_candidate(
    candidate_result: Mapping[str, Any],
) -> dict[str, Any]:
    overall = candidate_result[
        "quality"
    ]["overall"]

    by_category = candidate_result[
        "quality"
    ]["by_category"]

    contact_recall = by_category.get(
        "contact",
        {},
    ).get(
        "recall_at_10",
        0.0,
    )

    table_category_names = (
        "table_one_page",
        "table_multi_page",
    )

    table_results = [
        category
        for name, category in by_category.items()
        if name in table_category_names
    ]

    table_recall = mean(
        category.get(
            "recall_at_10",
            0.0,
        )
        for category in table_results
    )

    conditions = {
        "overall_recall_at_5_gte_0_85": (
            overall["recall_at_5"] >= 0.85
        ),
        "overall_recall_at_10_gte_0_92": (
            overall["recall_at_10"] >= 0.92
        ),
        "contact_recall_at_10_gte_0_90": (
            contact_recall >= 0.90
        ),
        "table_recall_at_10_gte_0_90": (
            table_recall >= 0.90
        ),
        "multi_page_table_zero_hit_absent": (
            by_category.get(
                "table_multi_page",
                {},
            ).get(
                "positive_zero_hit_at_10_rate",
                1.0,
            )
            == 0.0
        ),
        "document_embedding_error_free": True,
        "query_embedding_error_free": True,
    }

    return {
        "passed": all(conditions.values()),
        "conditions": conditions,
        "observed": {
            "overall_recall_at_5": (
                overall["recall_at_5"]
            ),
            "overall_recall_at_10": (
                overall["recall_at_10"]
            ),
            "contact_recall_at_10": (
                contact_recall
            ),
            "table_recall_at_10": (
                table_recall
            ),
        },
    }


def select_quality_leader(
    candidates: Sequence[Mapping[str, Any]],
) -> Optional[str]:
    passed = [
        candidate
        for candidate in candidates
        if candidate["quality_gate"]["passed"]
    ]

    if not passed:
        return None

    ranked = sorted(
        passed,
        key=lambda candidate: (
            -candidate["quality"]["overall"][
                "ndcg_at_10"
            ],
            -candidate["quality"]["overall"][
                "recall_at_10"
            ],
            candidate["runtime"][
                "query_encoding"
            ]["elapsed_seconds"],
            candidate["resource"][
                "rss_peak_bytes"
            ],
            candidate["candidate"]["alias"],
        ),
    )

    return ranked[0]["candidate"]["alias"]


def atomic_write_json(
    *,
    path: Path,
    payload: Mapping[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        sort_keys=False,
    )

    try:
        temporary.write_text(
            serialized + "\n",
            encoding="utf-8",
            newline="\n",
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_jsonl(
    *,
    path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    try:
        with temporary.open(
            "w",
            encoding="utf-8",
            newline="\n",
        ) as stream:
            for row in rows:
                stream.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
                stream.write("\n")

        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def benchmark_run_id(
    *,
    corpus_hash: str,
    gold_hash: str,
    candidates: Sequence[
        Mapping[str, Any]
    ],
) -> str:
    identity = {
        "corpus_hash": corpus_hash,
        "gold_hash": gold_hash,
        "candidates": [
            candidate["candidate"]
            for candidate in candidates
        ],
    }

    serialized = json.dumps(
        identity,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    return sha256(
        serialized.encode("utf-8")
    ).hexdigest()[:16]


def main() -> int:
    args = parse_args()
    validate_args(args)

    # Fail fast trước khi resolve/download model.
    dataset, corpus = validate_inputs(
        args
    )

    selected_aliases = tuple(
        dict.fromkeys(
            args.candidate
            or DEFAULT_CANDIDATES
        )
    )

    revision_overrides = (
        parse_revision_overrides(
            args.revision
        )
    )

    print(
        "Corpus/gold validation: PASS",
        flush=True,
    )
    print(
        f"Corpus chunks: {len(corpus)}",
        flush=True,
    )
    print(
        f"Gold queries: {len(dataset.queries)}",
        flush=True,
    )
    print(
        "Candidates: "
        + ", ".join(selected_aliases),
        flush=True,
    )

    candidate_results: list[
        dict[str, Any]
    ] = []
    all_failures: list[
        dict[str, Any]
    ] = []

    for alias in selected_aliases:
        model_name = candidate_model_name(
            alias
        )

        requested_revision = (
            revision_overrides.get(alias)
        )

        print(
            f"\nResolving {alias}: {model_name}",
            flush=True,
        )

        revision, repository_size = (
            resolve_model_revision(
                model_name=model_name,
                requested_revision=(
                    requested_revision
                ),
            )
        )

        print(
            f"Revision: {revision}",
            flush=True,
        )
        print(
            f"Running candidate: {alias}",
            flush=True,
        )

        worker_config = WorkerConfig(
            candidate_alias=alias,
            revision=revision,
            repository_size_bytes=(
                repository_size
            ),
            manifest_path=str(
                args.manifest.resolve()
            ),
            source_path=str(
                args.source.resolve()
            ),
            chunks_path=str(
                args.chunks.resolve()
            ),
            validation_report_path=str(
                args.validation_report.resolve()
            ),
            gold_metadata_path=str(
                args.gold_metadata.resolve()
            ),
            gold_queries_path=str(
                args.gold_queries.resolve()
            ),
            device=args.device.strip(),
            document_batch_size=(
                args.document_batch_size
            ),
            query_batch_size=(
                args.query_batch_size
            ),
            warmup_count=args.warmup_count,
            random_seed=args.seed,
            torch_threads=args.torch_threads,
            e5_instruction=(
                args.e5_instruction.strip()
            ),
        )

        result = run_candidate_in_subprocess(
            worker_config
        )

        result["quality_gate"] = (
            gate_candidate(result)
        )

        candidate_results.append(result)

        for failure in result.pop(
            "failures"
        ):
            all_failures.append(
                {
                    "candidate": alias,
                    "model_name": model_name,
                    "revision": revision,
                    **failure,
                }
            )

        overall = result["quality"][
            "overall"
        ]

        print(
            f"{alias}: "
            f"Recall@5={overall['recall_at_5']:.4f}, "
            f"Recall@10={overall['recall_at_10']:.4f}, "
            f"MRR@10={overall['mrr_at_10']:.4f}, "
            f"nDCG@10={overall['ndcg_at_10']:.4f}, "
            f"gate={'PASS' if result['quality_gate']['passed'] else 'FAIL'}",
            flush=True,
        )

        gc.collect()

    manifest = load_ingestion_manifest(
        args.manifest
    )

    gold_queries_hash = sha256_file(
        args.gold_queries
    )
    gold_metadata_hash = sha256_file(
        args.gold_metadata
    )

    run_id = benchmark_run_id(
        corpus_hash=manifest.chunks_sha256,
        gold_hash=gold_queries_hash,
        candidates=candidate_results,
    )

    quality_leader = select_quality_leader(
        candidate_results
    )

    report = {
        "benchmark_schema_version": (
            BENCHMARK_SCHEMA_VERSION
        ),
        "benchmark_name": BENCHMARK_NAME,
        "run_id": run_id,
        "created_at": utc_now_iso(),
        "status": "completed",
        "execution_mode": "local_model",
        "corpus": {
            "manifest_path": str(
                args.manifest.resolve()
            ),
            "chunks_path": str(
                args.chunks.resolve()
            ),
            "source_file": manifest.source_file,
            "source_sha256": (
                manifest.source_sha256
            ),
            "chunks_sha256": (
                manifest.chunks_sha256
            ),
            "chunk_count": (
                manifest.chunk_count
            ),
            "schema_version": (
                manifest.schema_version
            ),
            "ingestion_version": (
                manifest.ingestion_version
            ),
        },
        "gold_set": {
            "metadata_path": str(
                args.gold_metadata.resolve()
            ),
            "queries_path": str(
                args.gold_queries.resolve()
            ),
            "metadata_sha256": (
                gold_metadata_hash
            ),
            "queries_sha256": (
                gold_queries_hash
            ),
            "gold_set_id": (
                dataset.provenance.gold_set_id
            ),
            "gold_set_version": (
                dataset.provenance
                .gold_set_version
            ),
            "gold_schema_version": (
                dataset.provenance
                .gold_schema_version
            ),
            "review_status": (
                dataset.provenance.review_status
            ),
            "query_count": len(
                dataset.queries
            ),
        },
        "configuration": {
            "device": args.device.strip(),
            "document_batch_size": (
                args.document_batch_size
            ),
            "query_batch_size": (
                args.query_batch_size
            ),
            "warmup_count": (
                args.warmup_count
            ),
            "seed": args.seed,
            "torch_threads": (
                args.torch_threads
            ),
            "e5_instruction": (
                args.e5_instruction.strip()
            ),
            "metric_k_values": list(
                METRIC_K_VALUES
            ),
            "relevance_grades": {
                "primary": 3,
                "acceptable_alternative": 2,
                "supporting": 1,
            },
        },
        "environment": (
            environment_snapshot()
        ),
        "candidates": candidate_results,
        "decision": {
            "quality_leader": quality_leader,
            "final_model_selected": None,
            "decision_status": (
                "requires_manual_failure_review"
                if quality_leader is not None
                else "no_candidate_passed_gate"
            ),
            "notes": [
                (
                    "quality_leader chỉ là model dẫn đầu theo "
                    "quality gate và tie-break đã khai báo."
                ),
                (
                    "Chưa được coi là production winner trước "
                    "khi review failure cases và benchmark "
                    "remote embedding."
                ),
                (
                    "Negative query scores chỉ dùng để hiệu "
                    "chỉnh abstention threshold ở P4."
                ),
            ],
        },
    }

    atomic_write_json(
        path=args.output,
        payload=report,
    )
    atomic_write_jsonl(
        path=args.failures_output,
        rows=all_failures,
    )

    print(
        "\nBenchmark completed.",
        flush=True,
    )
    print(
        f"Report: {args.output.resolve()}",
        flush=True,
    )
    print(
        "Failures: "
        f"{args.failures_output.resolve()}",
        flush=True,
    )
    print(
        f"Quality leader: {quality_leader}",
        flush=True,
    )

    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()

    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print(
            "\nBenchmark bị hủy bởi người dùng.",
            file=sys.stderr,
        )
        raise SystemExit(130)
    except (
        BenchmarkError,
        OSError,
        ValueError,
    ) as exc:
        print(
            f"ERROR: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1)