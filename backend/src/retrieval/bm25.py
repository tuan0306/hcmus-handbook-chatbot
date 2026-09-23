from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from typing import Any, Mapping, Optional

from qdrant_client import models

from src.retrieval.vietnamese_sparse_preprocessor import VietnameseSegmentationSpec


DEFAULT_BM25_MODEL_NAME = "qdrant/bm25"
DEFAULT_BM25_VECTOR_NAME = "bm25"

DEFAULT_BM25_K = 1.2
DEFAULT_BM25_B = 0.75
DEFAULT_BM25_AVERAGE_LENGTH = 256.0


class Bm25Error(RuntimeError):
    """Lỗi cơ sở của lớp BM25 contract."""


class Bm25ValidationError(Bm25Error):
    """Cấu hình hoặc đầu vào BM25 vi phạm contract."""


def _normalize_required_text(value: object,*,field_name: str,) -> str:
    """Chuẩn hóa một chuỗi bắt buộc và từ chối giá trị rỗng."""

    if not isinstance(value, str):
        raise Bm25ValidationError(f"{field_name} phải là string.")

    normalized = value.strip()

    if not normalized:
        raise Bm25ValidationError(f"{field_name} không được rỗng.")

    return normalized


def _validate_positive_finite_number(value: object,*,field_name: str,) -> float:
    """Yêu cầu giá trị là số hữu hạn lớn hơn 0."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Bm25ValidationError(f"{field_name} phải là số hữu hạn lớn hơn 0.")

    normalized = float(value)

    if not isfinite(normalized) or normalized <= 0.0:
        raise Bm25ValidationError(f"{field_name} phải là số hữu hạn lớn hơn 0.")

    return normalized


def _validate_unit_interval_number(value: object,*,field_name: str,) -> float:
    """Yêu cầu giá trị là số hữu hạn trong đoạn đóng từ 0 đến 1."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Bm25ValidationError(f"{field_name} phải là số hữu hạn trong đoạn [0, 1].")

    normalized = float(value)

    if (
        not isfinite(normalized)
        or normalized < 0.0
        or normalized > 1.0
    ):
        raise Bm25ValidationError(f"{field_name} phải là số hữu hạn trong đoạn [0, 1].")

    return normalized


def _validate_optional_positive_int(value: object,*,field_name: str,) -> int | None:
    """Yêu cầu giá trị tùy chọn là số nguyên dương."""

    if value is None:
        return None

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 1
    ):
        raise Bm25ValidationError(f"{field_name} phải là số nguyên dương hoặc None.")

    return value


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    """Tạo SHA-256 từ JSON canonical không phụ thuộc thứ tự dictionary."""

    if not isinstance(payload, Mapping):
        raise Bm25ValidationError("Fingerprint payload phải là một mapping.")

    try:
        serialized = json.dumps(
            dict(payload),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise Bm25ValidationError(
            "Fingerprint payload phải JSON-serializable "
            "và không được chứa NaN/Infinity."
        ) from exc

    return sha256(serialized.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Bm25Spec:
    """
    Contract bất biến của Qdrant native BM25.
    """

    model_name: str = DEFAULT_BM25_MODEL_NAME
    vector_name: str = DEFAULT_BM25_VECTOR_NAME

    k: float = DEFAULT_BM25_K
    b: float = DEFAULT_BM25_B
    avg_len: float = DEFAULT_BM25_AVERAGE_LENGTH

    lowercase: bool = True
    ascii_folding: bool = False

    min_token_len: int | None = None
    max_token_len: int | None = None
    
    segmentation: Optional[VietnameseSegmentationSpec] = None

    @classmethod
    def vietnamese_segmented(cls, segmentation: Optional[VietnameseSegmentationSpec] = None, **kwargs: Any) -> "Bm25Spec":
        """Factory tạo Bm25Spec chuẩn cho Vietnamese segmentation."""
        seg = segmentation or VietnameseSegmentationSpec()
        return cls(vector_name="bm25_vi_seg", segmentation=seg, **kwargs)

    def __post_init__(self) -> None:
        """Chuẩn hóa và kiểm tra toàn bộ BM25 contract."""

        model_name = _normalize_required_text(
            self.model_name,
            field_name="model_name",
        )
        vector_name = _normalize_required_text(
            self.vector_name,
            field_name="vector_name",
        )
        
        if self.segmentation is not None:
            if not isinstance(self.segmentation, VietnameseSegmentationSpec):
                raise Bm25ValidationError("segmentation phải là VietnameseSegmentationSpec.")
            if vector_name != "bm25_vi_seg":
                raise Bm25ValidationError("Khi có segmentation, vector_name phải là 'bm25_vi_seg'.")

        k = _validate_positive_finite_number(
            self.k,
            field_name="k",
        )
        b = _validate_unit_interval_number(
            self.b,
            field_name="b",
        )
        avg_len = _validate_positive_finite_number(
            self.avg_len,
            field_name="avg_len",
        )

        if not isinstance(self.lowercase, bool):
            raise Bm25ValidationError(
                "lowercase phải là boolean."
            )

        if not isinstance(self.ascii_folding, bool):
            raise Bm25ValidationError(
                "ascii_folding phải là boolean."
            )

        min_token_len = _validate_optional_positive_int(
            self.min_token_len,
            field_name="min_token_len",
        )
        max_token_len = _validate_optional_positive_int(
            self.max_token_len,
            field_name="max_token_len",
        )

        if (
            min_token_len is not None
            and max_token_len is not None
            and min_token_len > max_token_len
        ):
            raise Bm25ValidationError(
                "min_token_len không được lớn hơn max_token_len."
            )

        object.__setattr__(self, "model_name", model_name)
        object.__setattr__(self, "vector_name", vector_name)
        object.__setattr__(self, "k", k)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "avg_len", avg_len)
        object.__setattr__(self, "min_token_len", min_token_len)
        object.__setattr__(self, "max_token_len", max_token_len)

    @property
    def config(self) -> models.Bm25Config:
        """Tạo typed Qdrant BM25 config phù hợp văn bản tiếng Việt."""

        tokenizer = (
            models.TokenizerType.WHITESPACE 
            if self.segmentation is not None 
            else models.TokenizerType.MULTILINGUAL
        )

        return models.Bm25Config(
            k=self.k,
            b=self.b,
            avg_len=self.avg_len,
            tokenizer=tokenizer,
            lowercase=self.lowercase,
            ascii_folding=self.ascii_folding,
            stopwords=models.StopwordsSet(
                languages=[],
                custom=[],
            ),
            stemmer=models.DisabledStemmerParams(type=models.NoStemmer.NONE,),
            min_token_len=self.min_token_len,
            max_token_len=self.max_token_len,
        )

    def document(self, text: str) -> models.Document:
        """Tạo Qdrant Document bằng đúng BM25 contract đã khóa."""

        if not isinstance(text, str):
            raise Bm25ValidationError("text phải là string.")

        if not text.strip():
            raise Bm25ValidationError("text không được rỗng.")

        return models.Document(
            text=text,
            model=self.model_name,
            options=self.config,
        )

    def config_payload(self) -> dict[str, Any]:
        """Chuyển Qdrant config thành dictionary JSON-compatible."""

        return self.config.model_dump(mode="json",exclude_none=True,)

    def contract_payload(self) -> dict[str, Any]:
        """Tạo payload canonical chứa toàn bộ collection-relevant contract."""

        payload: dict[str, Any] = {
            "vector_name": self.vector_name,
            "model_name": self.model_name,
            "config": self.config_payload(),
        }
        if self.segmentation is not None:
            payload["segmentation"] = self.segmentation.contract_payload()
        return payload

    @staticmethod
    def fingerprint_for(payload: Mapping[str, Any]) -> str:
        """Tạo fingerprint canonical cho một mapping JSON-compatible."""

        return _canonical_sha256(payload)

    @property
    def fingerprint(self) -> str:
        """Tạo SHA-256 fingerprint cho toàn bộ BM25 contract."""

        return self.fingerprint_for(self.contract_payload())

    def metadata_payload(self) -> dict[str, Any]:
        """Tạo metadata đủ để audit và xác minh BM25 collection contract."""

        payload = {
            "vector_name": self.vector_name,
            "model_name": self.model_name,
            "fingerprint": self.fingerprint,
            "config": self.config_payload(),
        }
        if self.segmentation is not None:
            payload["segmentation"] = self.segmentation.contract_payload()
        return payload