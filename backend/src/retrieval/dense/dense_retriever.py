from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Mapping, Optional, Protocol, Sequence
import unicodedata
from uuid import UUID

import numpy as np
from qdrant_client import models

from src.ingestion.zone_detector import ZoneType
from src.embeddings.embeddings import (
    EmbeddingAdapter,
    EmbeddingBatchStats,
)
from src.database.qdrant.vector_store import (
    DEFAULT_ALIAS_NAME,
    SearchHit,
)


DEFAULT_CANDIDATE_K = 30


class DenseRetrievalError(RuntimeError):
    """Lỗi vận hành của dense-retrieval pipeline."""


class DenseRetrievalValidationError(DenseRetrievalError):
    """Input, embedding batch hoặc search result vi phạm retrieval contract."""


class DenseSearchStore(Protocol):
    """Public search surface mà retriever cần từ vector store."""

    def search_dense(
        self,
        query_vector: Sequence[float],
        *,
        limit: int,
        query_filter: Optional[models.Filter],
        score_threshold: Optional[float],
        with_vectors: bool,
        collection_name: Optional[str],
    ) -> tuple[SearchHit, ...]:
        """Tìm các dense candidates đã được vector store validate."""
        ...


def _require_optional_text(value: Any, *, field_name: str) -> Optional[str]:
    """Chuẩn hóa metadata text tùy chọn từ payload."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise DenseRetrievalValidationError(
            f"Payload field {field_name!r} phải là string hoặc None."
        )
    normalized = value.strip()
    return normalized or None


def _require_text(value: Any, *, field_name: str) -> str:
    """Đọc một metadata text bắt buộc và không rỗng."""
    normalized = _require_optional_text(value, field_name=field_name)
    if normalized is None:
        raise DenseRetrievalValidationError(
            f"Payload field {field_name!r} không được thiếu hoặc rỗng."
        )
    return normalized


def _require_bool(value: Any, *, field_name: str) -> bool:
    """Đọc boolean nghiêm ngặt, không chấp nhận truthy value."""
    if not isinstance(value, bool):
        raise DenseRetrievalValidationError(
            f"Payload field {field_name!r} phải là boolean."
        )
    return value


def _require_non_negative_int(value: Any, *, field_name: str) -> int:
    """Đọc integer không âm và loại boolean khỏi miền integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DenseRetrievalValidationError(
            f"Payload field {field_name!r} phải là số nguyên không âm."
        )
    return value


def _normalize_pages(value: Any) -> tuple[int, ...]:
    """Chuẩn hóa danh sách trang có thứ tự tăng dần và không trùng."""
    if isinstance(value, (str, bytes)):
        raise DenseRetrievalValidationError(
            "Payload field 'page_numbers' phải là sequence số nguyên."
        )
    try:
        pages = tuple(value)
    except TypeError as exc:
        raise DenseRetrievalValidationError(
            "Payload field 'page_numbers' phải là sequence số nguyên."
        ) from exc
    if not pages or any(
        isinstance(page, bool) or not isinstance(page, int) or page < 1
        for page in pages
    ):
        raise DenseRetrievalValidationError(
            "Payload field 'page_numbers' phải chứa số nguyên >= 1."
        )
    return tuple(sorted(set(pages)))


def _normalize_uuid(value: Any, *, field_name: str) -> str:
    """Chuẩn hóa UUID về canonical string."""
    try:
        return str(UUID(str(value).strip()))
    except (TypeError, ValueError, AttributeError) as exc:
        raise DenseRetrievalValidationError(
            f"{field_name} không phải UUID hợp lệ: {value!r}."
        ) from exc


@dataclass(frozen=True, slots=True)
class DenseRetrievalConfig:
    """Cấu hình bất biến của dense baseline A0."""

    candidate_k: int = DEFAULT_CANDIDATE_K
    score_threshold: Optional[float] = None
    collection_name: str = DEFAULT_ALIAS_NAME

    def __post_init__(self) -> None:
        """Xác nhận cấu hình trước khi tạo retriever."""
        if (
            isinstance(self.candidate_k, bool)
            or not isinstance(self.candidate_k, int)
            or self.candidate_k < 1
        ):
            raise DenseRetrievalValidationError("candidate_k phải là số nguyên dương.")

        if self.score_threshold is not None and (
            isinstance(self.score_threshold, bool)
            or not isinstance(self.score_threshold, (int, float))
            or not math.isfinite(float(self.score_threshold))
        ):
            raise DenseRetrievalValidationError("score_threshold phải là số hữu hạn hoặc None.")

        if not isinstance(self.collection_name, str):
            raise DenseRetrievalValidationError("collection_name phải là string.")

        collection_name = self.collection_name.strip()
        if not collection_name:
            raise DenseRetrievalValidationError(
                "collection_name không được rỗng."
            )

        object.__setattr__(self, "collection_name", collection_name)
        if self.score_threshold is not None:
            object.__setattr__(self,"score_threshold",float(self.score_threshold),)


@dataclass(frozen=True, slots=True)
class RetrievalFilters:
    """Các hard filters tường minh; A0 không tự suy diễn chúng từ intent."""

    zones: tuple[ZoneType, ...] | Sequence[ZoneType] = ()
    page_numbers: tuple[int, ...] | Sequence[int] = ()
    source_file: Optional[str] = None
    is_table: Optional[bool] = None
    is_contact_card: Optional[bool] = None
    table_group_id: Optional[str] = None

    def __post_init__(self) -> None:
        """Chuẩn hóa filter values và từ chối filter rỗng."""
        try:
            raw_zones = tuple(self.zones)
        except TypeError as exc:
            raise DenseRetrievalValidationError("zones phải là sequence ZoneType.") from exc

        zones: list[ZoneType] = []
        for value in raw_zones:
            try:
                zone = value if isinstance(value, ZoneType) else ZoneType(value)
            except (TypeError, ValueError) as exc:
                raise DenseRetrievalValidationError(
                    f"zones chứa giá trị không hợp lệ: {value!r}."
                ) from exc
            if zone not in zones:
                zones.append(zone)

        try:
            raw_pages = tuple(self.page_numbers)
        except TypeError as exc:
            raise DenseRetrievalValidationError("page_numbers phải là sequence số nguyên.") from exc
        if raw_pages:
            pages = _normalize_pages(raw_pages)
        else:
            pages = ()

        source_file = _require_optional_text(
            self.source_file,
            field_name="source_file",
        )

        for field_name in ("is_table", "is_contact_card"):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, bool):
                raise DenseRetrievalValidationError(f"{field_name} phải là boolean hoặc None.")

        table_group_id = self.table_group_id
        if table_group_id is not None:
            table_group_id = _normalize_uuid(table_group_id,field_name="table_group_id",)

        if not any(
            (
                zones,
                pages,
                source_file is not None,
                self.is_table is not None,
                self.is_contact_card is not None,
                table_group_id is not None,
            )
        ):
            raise DenseRetrievalValidationError("RetrievalFilters phải chứa ít nhất một điều kiện.")

        object.__setattr__(self, "zones", tuple(zones))
        object.__setattr__(self, "page_numbers", pages)
        object.__setattr__(self, "source_file", source_file)
        object.__setattr__(self, "table_group_id", table_group_id)

    def to_qdrant_filter(self) -> models.Filter:
        """Chuyển explicit domain filters thành Qdrant must conditions."""
        conditions: list[models.FieldCondition] = []

        if self.zones:
            conditions.append(
                models.FieldCondition(
                    key="zone",
                    match=models.MatchAny(any=[zone.value for zone in self.zones]),
                )
            )
        if self.page_numbers:
            conditions.append(
                models.FieldCondition(
                    key="page_numbers",
                    match=models.MatchAny(any=list(self.page_numbers)),
                )
            )
        for field_name in (
            "source_file",
            "is_table",
            "is_contact_card",
            "table_group_id",
        ):
            value = getattr(self, field_name)
            if value is not None:
                conditions.append(
                    models.FieldCondition(key=field_name,match=models.MatchValue(value=value))
                )

        return models.Filter(must=conditions)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Domain result đã map từ một vector-store SearchHit."""

    chunk_id: str
    rank: int
    score: float
    content: str
    raw_content: str
    header_prefix: str
    zone: ZoneType
    page_numbers: tuple[int, ...]
    source_file: Optional[str]
    chunk_index: int
    doc_title: Optional[str]
    chapter: Optional[str]
    article: Optional[str]
    clause: Optional[str]
    point: Optional[str]
    is_table: bool
    is_contact_card: bool
    table_group_id: Optional[str]
    table_part_index: Optional[int]
    table_part_count: Optional[int]
    is_table_continuation: bool
    table_title: Optional[str]
    table_columns: tuple[str, ...]
    char_count: int
    token_estimate: int
    payload: Mapping[str, Any]

    @property
    def page_label(self) -> str:
        """Biểu diễn trang đơn, khoảng liên tục hoặc danh sách rời rạc."""
        if len(self.page_numbers) == 1:
            return str(self.page_numbers[0])
        start, end = self.page_numbers[0], self.page_numbers[-1]
        if self.page_numbers == tuple(range(start, end + 1)):
            return f"{start}-{end}"
        return ", ".join(map(str, self.page_numbers))


@dataclass(frozen=True, slots=True)
class DenseRetrievalResult:
    """Kết quả dense retrieval cùng thống kê đủ cho evaluation trace."""

    query: str
    hits: tuple[RetrievedChunk, ...]
    embedding_stats: EmbeddingBatchStats
    raw_candidate_count: int
    duplicate_count: int

    @property
    def candidate_count(self) -> int:
        """Số candidates còn lại sau deduplicate."""
        return len(self.hits)


def normalize_query(query: str) -> str:
    """Chuẩn hóa Unicode và whitespace mà không xóa số/ký hiệu có nghĩa."""
    if not isinstance(query, str):
        raise DenseRetrievalValidationError("query phải là string.")
    normalized = " ".join(unicodedata.normalize("NFC", query).split())
    if not normalized:
        raise DenseRetrievalValidationError("query không được rỗng.")
    return normalized


def _optional_non_negative_int(
    payload: Mapping[str, Any],
    field_name: str,
) -> Optional[int]:
    """Đọc integer payload tùy chọn."""
    value = payload.get(field_name)
    if value is None:
        return None
    return _require_non_negative_int(value, field_name=field_name)


def map_search_hit(hit: SearchHit, *, rank: int) -> RetrievedChunk:
    """Chuyển hit từ vector store đã được xác thực sang kết quả truy hồi miền."""

    if not isinstance(hit, SearchHit):
        raise DenseRetrievalValidationError(
            "Vector store phải trả các phần tử SearchHit."
        )
    if isinstance(hit.score, bool) or not isinstance(hit.score, (int, float)):
        raise DenseRetrievalValidationError("SearchHit score phải là số hữu hạn.")
    score = float(hit.score)
    if not math.isfinite(score):
        raise DenseRetrievalValidationError("SearchHit score phải là số hữu hạn.")

    chunk_id = _normalize_uuid(hit.point_id, field_name="chunk_id")
    if not isinstance(hit.payload, Mapping):
        raise DenseRetrievalValidationError("SearchHit payload phải là mapping.")
    payload = dict(hit.payload)

    content = _require_text(payload.get("content"), field_name="content")
    raw_content = _require_text(payload.get("raw_content"),field_name="raw_content",)
    header_prefix = payload.get("header_prefix", "")
    if not isinstance(header_prefix, str):
        raise DenseRetrievalValidationError(
            "Payload field 'header_prefix' phải là string."
        )
    header_prefix = header_prefix.strip()

    try:
        zone = ZoneType(payload.get("zone"))
    except (TypeError, ValueError) as exc:
        raise DenseRetrievalValidationError(
            "Payload field 'zone' không phải ZoneType hợp lệ."
        ) from exc

    page_numbers = _normalize_pages(payload.get("page_numbers"))
    chunk_index = _require_non_negative_int(payload.get("chunk_index"),field_name="chunk_index",)
    is_table = _require_bool(payload.get("is_table"), field_name="is_table")
    is_contact_card = _require_bool(
        payload.get("is_contact_card"),
        field_name="is_contact_card",
    )
    is_table_continuation = _require_bool(
        payload.get("is_table_continuation", False),
        field_name="is_table_continuation",
    )

    raw_columns = payload.get("table_columns", [])
    if isinstance(raw_columns, (str, bytes)):
        raise DenseRetrievalValidationError(
            "Payload field 'table_columns' phải là sequence string."
        )
    try:
        table_columns = tuple(raw_columns)
    except TypeError as exc:
        raise DenseRetrievalValidationError(
            "Payload field 'table_columns' phải là sequence string."
        ) from exc
    if any(not isinstance(column, str) for column in table_columns):
        raise DenseRetrievalValidationError(
            "Payload field 'table_columns' phải là sequence string."
        )

    return RetrievedChunk(
        chunk_id=chunk_id,
        rank=rank,
        score=score,
        content=content,
        raw_content=raw_content,
        header_prefix=header_prefix,
        zone=zone,
        page_numbers=page_numbers,
        source_file=_require_optional_text(
            payload.get("source_file"),
            field_name="source_file",
        ),
        chunk_index=chunk_index,
        doc_title=_require_optional_text(payload.get("doc_title"), field_name="doc_title"),
        chapter=_require_optional_text(payload.get("chapter"), field_name="chapter"),
        article=_require_optional_text(payload.get("article"), field_name="article"),
        clause=_require_optional_text(payload.get("clause"), field_name="clause"),
        point=_require_optional_text(payload.get("point"), field_name="point"),
        is_table=is_table,
        is_contact_card=is_contact_card,
        table_group_id=_require_optional_text(
            payload.get("table_group_id"),
            field_name="table_group_id",
        ),
        table_part_index=_optional_non_negative_int(payload, "table_part_index"),
        table_part_count=_optional_non_negative_int(payload, "table_part_count"),
        is_table_continuation=is_table_continuation,
        table_title=_require_optional_text(
            payload.get("table_title"), field_name="table_title"
        ),
        table_columns=tuple(column.strip() for column in table_columns),
        char_count=_require_non_negative_int(
            payload.get("char_count"), field_name="char_count"
        ),
        token_estimate=_require_non_negative_int(
            payload.get("token_estimate"), field_name="token_estimate"
        ),
        payload=MappingProxyType(payload),
    )


class DenseRetriever:
    """A0 orchestration: normalize, embed query, search và map candidates."""

    def __init__(
        self,
        *,
        embedding: EmbeddingAdapter,
        vector_store: DenseSearchStore,
        config: Optional[DenseRetrievalConfig] = None,
    ) -> None:
        """Khởi tạo retriever từ public embedding/vector-store contracts."""
        if not isinstance(embedding, EmbeddingAdapter):
            raise DenseRetrievalValidationError(
                "embedding phải triển khai EmbeddingAdapter."
            )
        if not callable(getattr(vector_store, "search_dense", None)):
            raise DenseRetrievalValidationError(
                "vector_store phải cung cấp search_dense()."
            )
        if config is not None and not isinstance(config, DenseRetrievalConfig):
            raise DenseRetrievalValidationError(
                "config phải là DenseRetrievalConfig hoặc None."
            )
        self._embedding = embedding
        self._vector_store = vector_store
        self._config = config or DenseRetrievalConfig()

    @property
    def config(self) -> DenseRetrievalConfig:
        """Trả cấu hình retrieval bất biến hiện tại."""
        return self._config

    def retrieve(
        self,
        query: str,
        *,
        filters: Optional[RetrievalFilters] = None,
    ) -> DenseRetrievalResult:
        """Chạy dense retrieval một query qua alias production đã cấu hình."""
        normalized_query = normalize_query(query)
        if filters is not None and not isinstance(filters, RetrievalFilters):
            raise DenseRetrievalValidationError("filters phải là RetrievalFilters hoặc None.")

        try:
            embedding_batch = self._embedding.encode_queries([normalized_query])
        except Exception as exc:
            raise DenseRetrievalError(f"Không thể tạo query embedding: {exc}") from exc

        vectors = np.asarray(embedding_batch.vectors)
        if vectors.ndim != 2 or vectors.shape[0] != 1:
            raise DenseRetrievalValidationError(
                "Embedding adapter phải trả đúng một vector cho một query; "
                f"actual_shape={vectors.shape!r}."
            )
        if embedding_batch.stats.text_count != 1:
            raise DenseRetrievalValidationError(
                "Embedding stats phải ghi nhận đúng một query."
            )
        if embedding_batch.stats.truncated_text_count:
            raise DenseRetrievalValidationError(
                "Query embedding bị truncate; từ chối retrieval không đầy đủ."
            )

        query_filter = filters.to_qdrant_filter() if filters else None
        try:
            raw_hits = self._vector_store.search_dense(
                vectors[0],
                limit=self._config.candidate_k,
                query_filter=query_filter,
                score_threshold=self._config.score_threshold,
                with_vectors=False,
                collection_name=self._config.collection_name,
            )
        except Exception as exc:
            raise DenseRetrievalError(
                f"Dense vector/Qdrant search thất bại: {exc}"
            ) from exc

        seen_ids: set[str] = set()
        mapped_hits: list[RetrievedChunk] = []
        for raw_hit in raw_hits:
            if not isinstance(raw_hit, SearchHit):
                raise DenseRetrievalValidationError(
                    "Vector store phải trả các phần tử SearchHit."
                )
            canonical_id = _normalize_uuid(
                raw_hit.point_id,
                field_name="chunk_id",
            )
            if canonical_id in seen_ids:
                continue
            mapped = map_search_hit(raw_hit, rank=len(mapped_hits) + 1)
            seen_ids.add(mapped.chunk_id)
            mapped_hits.append(mapped)

        raw_candidate_count = len(raw_hits)
        return DenseRetrievalResult(
            query=normalized_query,
            hits=tuple(mapped_hits),
            embedding_stats=embedding_batch.stats,
            raw_candidate_count=raw_candidate_count,
            duplicate_count=raw_candidate_count - len(mapped_hits),
        )
