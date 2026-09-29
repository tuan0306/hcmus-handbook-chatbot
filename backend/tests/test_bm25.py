"""Unit tests cho contract BM25 tiếng Việt dùng với Qdrant."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest
from pydantic import ValidationError
from qdrant_client import models

from src.retrieval.sparse.bm25 import (
    DEFAULT_BM25_MODEL_NAME,
    DEFAULT_BM25_VECTOR_NAME,
    Bm25Spec,
    Bm25ValidationError,
)


def _config_payload(spec: Bm25Spec) -> dict[str, object]:
    """Chuyển Bm25Config thành JSON-compatible dict để assertion rõ ràng."""

    return spec.config.model_dump(mode="json", exclude_none=True)


class TestVietnameseSegmentation:
    def test_factory_creates_correct_spec(self) -> None:
        from src.retrieval.sparse.bm25 import Bm25Spec
        from src.retrieval.sparse.vietnamese_preprocessor import VietnameseSegmentationSpec
        
        spec = Bm25Spec.vietnamese_segmented()
        assert spec.vector_name == "bm25_vi_seg"
        assert isinstance(spec.segmentation, VietnameseSegmentationSpec)
        
        config = spec.config
        from qdrant_client import models
        assert config.tokenizer == models.TokenizerType.WHITESPACE
        
        payload = spec.contract_payload()
        assert "segmentation" in payload
        assert payload["vector_name"] == "bm25_vi_seg"


class TestBm25SpecDefaults:
    """Khóa cấu hình mặc định an toàn cho corpus tiếng Việt."""

    def test_defaults_disable_english_specific_processing(self) -> None:
        """Mặc định phải tokenize đa ngôn ngữ, giữ dấu và tắt English NLP."""

        spec = Bm25Spec()
        payload = _config_payload(spec)

        assert spec.model_name == DEFAULT_BM25_MODEL_NAME == "qdrant/bm25"
        assert spec.vector_name == DEFAULT_BM25_VECTOR_NAME == "bm25"
        assert payload == {
            "k": 1.2,
            "b": 0.75,
            "avg_len": 256.0,
            "tokenizer": "multilingual",
            "lowercase": True,
            "ascii_folding": False,
            "stopwords": {"languages": [], "custom": []},
            "stemmer": {"type": "none"},
        }

    def test_config_uses_qdrant_typed_models(self) -> None:
        """Contract phải dùng model chính thức thay vì dict tùy ý."""

        config = Bm25Spec().config

        assert isinstance(config, models.Bm25Config)
        assert config.tokenizer is models.TokenizerType.MULTILINGUAL
        assert isinstance(config.stemmer, models.DisabledStemmerParams)
        assert isinstance(config.stopwords, models.StopwordsSet)
        assert config.stopwords.languages == []
        assert config.stopwords.custom == []

    def test_spec_is_immutable(self) -> None:
        """Không cho thay contract sau khi đã dùng để build collection."""

        spec = Bm25Spec()

        with pytest.raises(FrozenInstanceError):
            spec.k = 2.0  # type: ignore[misc]


class TestBm25Documents:
    """Kiểm tra corpus và query tạo cùng một Qdrant Document contract."""

    @pytest.mark.parametrize(
        "text",
        [
            "Điều kiện xét tuyển ngành Công nghệ thông tin",
            "Mã học phần CSC10001",
            "Email: pdt@hcmus.edu.vn",
            "Điện thoại: (028) 38 350 096",
        ],
    )
    def test_document_preserves_normalized_input_text(self, text: str) -> None:
        """Spec không được tự tách từ, bỏ dấu hoặc sửa nội dung đầu vào."""

        document = Bm25Spec().document(text)

        assert isinstance(document, models.Document)
        assert document.text == text
        assert document.model == "qdrant/bm25"
        assert document.options == Bm25Spec().config

    def test_corpus_and_query_documents_share_exact_options(self) -> None:
        """Ingest/query lệch option sẽ làm token ID không tương thích."""

        spec = Bm25Spec(k=1.5, b=0.6, avg_len=180.0)

        corpus_document = spec.document("Quy chế đào tạo đại học")
        query_document = spec.document("quy chế đào tạo")

        assert corpus_document.model == query_document.model
        assert corpus_document.options == query_document.options == spec.config

    @pytest.mark.parametrize("text", ["", " ", "\t\r\n", "\u2003"])
    def test_document_rejects_blank_text(self, text: str) -> None:
        """Không gửi document không có nội dung sang inference endpoint."""

        with pytest.raises(Bm25ValidationError, match="text"):
            Bm25Spec().document(text)

    @pytest.mark.parametrize("text", [None, 123, ["query"]])
    def test_document_rejects_non_string_text(self, text: object) -> None:
        """Từ chối type sai tại boundary thay vì để Qdrant báo lỗi muộn."""

        with pytest.raises(Bm25ValidationError, match="text"):
            Bm25Spec().document(text)  # type: ignore[arg-type]


class TestBm25Validation:
    """Khóa invariant có ảnh hưởng đến scoring và collection identity."""

    @pytest.mark.parametrize(
        ("field_name", "value"),
        [
            ("model_name", ""),
            ("model_name", "   "),
            ("vector_name", ""),
            ("vector_name", "\t"),
        ],
    )
    def test_rejects_blank_names(self, field_name: str, value: str) -> None:
        """Model/vector name phải hiện diện và có thể fingerprint ổn định."""

        with pytest.raises(Bm25ValidationError, match=field_name):
            Bm25Spec(**{field_name: value})

    @pytest.mark.parametrize("value", [0, -0.1, float("inf"), float("nan")])
    def test_rejects_invalid_k(self, value: float) -> None:
        """BM25 k phải hữu hạn và lớn hơn 0."""

        with pytest.raises(Bm25ValidationError, match="k"):
            Bm25Spec(k=value)

    @pytest.mark.parametrize(
        "value",
        [-0.1, 1.1, float("inf"), float("nan")],
    )
    def test_rejects_invalid_b(self, value: float) -> None:
        """BM25 b chỉ hợp lệ trong đoạn đóng từ 0 đến 1."""

        with pytest.raises(Bm25ValidationError, match="b"):
            Bm25Spec(b=value)

    @pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
    def test_rejects_invalid_average_length(self, value: float) -> None:
        """Độ dài document trung bình phải hữu hạn và dương."""

        with pytest.raises(Bm25ValidationError, match="avg_len"):
            Bm25Spec(avg_len=value)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"min_token_len": 0},
            {"max_token_len": 0},
            {"min_token_len": 8, "max_token_len": 4},
        ],
    )
    def test_rejects_invalid_token_length_bounds(
        self,
        overrides: dict[str, int],
    ) -> None:
        """Token bounds phải dương và min không vượt max."""

        with pytest.raises(Bm25ValidationError, match="token_len"):
            Bm25Spec(**overrides)

    def test_accepts_boundary_b_values_and_token_bounds(self) -> None:
        """Cho phép tắt hoặc bật hoàn toàn document-length normalization."""

        lower = Bm25Spec(b=0.0, min_token_len=1, max_token_len=64)
        upper = Bm25Spec(b=1.0, min_token_len=1, max_token_len=64)

        assert lower.config.b == 0.0
        assert upper.config.b == 1.0
        assert lower.config.min_token_len == upper.config.min_token_len == 1
        assert lower.config.max_token_len == upper.config.max_token_len == 64


class TestBm25FingerprintAndMetadata:
    """Đảm bảo version collection thay đổi đúng khi BM25 contract đổi."""

    def test_fingerprint_is_stable_and_sha256_shaped(self) -> None:
        """Hai spec tương đương phải có cùng fingerprint SHA-256."""

        first = Bm25Spec()
        second = Bm25Spec()

        assert first.fingerprint == second.fingerprint
        assert len(first.fingerprint) == 64
        assert set(first.fingerprint) <= set("0123456789abcdef")

    @pytest.mark.parametrize(
        "changed",
        [
            replace(Bm25Spec(), vector_name="lexical"),
            replace(Bm25Spec(), model_name="qdrant/another-bm25"),
            replace(Bm25Spec(), k=1.8),
            replace(Bm25Spec(), b=0.5),
            replace(Bm25Spec(), avg_len=128.0),
            replace(Bm25Spec(), lowercase=False),
            replace(Bm25Spec(), ascii_folding=True),
            replace(Bm25Spec(), min_token_len=2),
            replace(Bm25Spec(), max_token_len=48),
        ],
    )
    def test_fingerprint_changes_with_every_config_field(
        self,
        changed: Bm25Spec,
    ) -> None:
        """Mọi thay đổi scoring/tokenization phải tạo collection identity mới."""

        assert changed.fingerprint != Bm25Spec().fingerprint

    def test_metadata_is_json_safe_and_contains_no_document_text(self) -> None:
        """Metadata đủ audit contract nhưng không chứa corpus/query hay secret."""

        spec = Bm25Spec()
        metadata = spec.metadata_payload()

        assert metadata == {
            "vector_name": "bm25",
            "model_name": "qdrant/bm25",
            "fingerprint": spec.fingerprint,
            "config": _config_payload(spec),
        }
        serialized = repr(metadata).lower()
        assert "query" not in serialized
        assert "api_key" not in serialized
        assert "access_token" not in serialized
        assert "authorization" not in serialized

    def test_fingerprint_uses_canonical_content_not_dict_order(self) -> None:
        """Metadata dựng lại với thứ tự key khác vẫn biểu diễn cùng contract."""

        spec = Bm25Spec()
        config = _config_payload(spec)
        reversed_config = dict(reversed(tuple(config.items())))

        assert spec.fingerprint_for(config) == spec.fingerprint_for(
            reversed_config
        )


def test_invalid_qdrant_config_cannot_leak_from_spec() -> None:
    """Guard xác nhận config tạo ra luôn hợp lệ theo Qdrant Pydantic schema."""

    spec = Bm25Spec(min_token_len=2, max_token_len=80)

    try:
        models.Document(
            text="học bổng khuyến khích học tập",
            model=spec.model_name,
            options=spec.config,
        )
    except ValidationError as error:  # pragma: no cover - thông báo giàu ngữ cảnh
        pytest.fail(f"Bm25Spec tạo Qdrant contract không hợp lệ: {error}")
