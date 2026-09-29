from __future__ import annotations

from collections import UserDict
from dataclasses import FrozenInstanceError
from typing import Any, Sequence

import numpy as np
import pytest

from src.embeddings.embeddings import (
    EmbeddingAdapter,
    EmbeddingBatch,
    EmbeddingBatchStats,
    EmbeddingConfigurationError,
    EmbeddingEncodingError,
    EmbeddingModelLoadError,
    EmbeddingModelSpec,
    EmbeddingValidationError,
    SentenceTransformerEmbeddingAdapter,
    build_bge_m3_spec,
    build_multilingual_e5_spec,
    build_vietnamese_embedding_v2_spec,
)


class FakeTokenizer:
    """Tokenizer tối giản trả token length trước truncation."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    def __call__(self, texts: list[str], **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"texts": list(texts), **kwargs})

        if self.fail:
            raise RuntimeError("tokenizer failure")

        lengths = [len(text.split()) + 2 for text in texts]
        return {
            "length": lengths,
            "input_ids": [list(range(length)) for length in lengths],
        }


class MappingTokenizer(FakeTokenizer):
    """Mô phỏng Hugging Face BatchEncoding không kế thừa trực tiếp dict."""

    def __call__(self, texts: list[str], **kwargs: Any) -> UserDict[str, Any]:
        return UserDict(super().__call__(texts, **kwargs))


class FakeSentenceTransformer:
    """Fake model không tải model thật và ghi lại toàn bộ encode arguments."""

    def __init__(
        self,
        *,
        dimension: int = 3,
        max_seq_length: Any = 8,
        tokenizer: Any = None,
        output: Any = None,
        encode_error: Exception | None = None,
        dimension_error: Exception | None = None,
        eval_error: Exception | None = None,
    ) -> None:
        self._dimension = dimension
        self.max_seq_length = max_seq_length
        self.tokenizer = tokenizer if tokenizer is not None else FakeTokenizer()
        self.output = output
        self.encode_error = encode_error
        self.dimension_error = dimension_error
        self.eval_error = eval_error

        self.eval_call_count = 0
        self.encode_calls: list[dict[str, Any]] = []

    def eval(self) -> None:
        self.eval_call_count += 1
        if self.eval_error is not None:
            raise self.eval_error

    def get_sentence_embedding_dimension(self) -> int:
        if self.dimension_error is not None:
            raise self.dimension_error
        return self._dimension

    def encode(self, texts: Sequence[str], **kwargs: Any) -> np.ndarray:
        prepared_texts = list(texts)
        self.encode_calls.append({"texts": prepared_texts, **kwargs})

        if self.encode_error is not None:
            raise self.encode_error

        if self.output is not None:
            return np.asarray(self.output)

        rows: list[np.ndarray] = []
        for index, text in enumerate(prepared_texts, start=1):
            vector = np.arange(
                index,
                index + self._dimension,
                dtype=np.float32,
            )
            vector[0] += len(text) / 1000.0

            if kwargs.get("normalize_embeddings"):
                vector /= np.linalg.norm(vector)

            rows.append(vector)

        return np.stack(rows)


def make_spec(**overrides: Any) -> EmbeddingModelSpec:
    values: dict[str, Any] = {
        "model_name": "fake/model",
        "revision": "abc123",
        "query_prefix": "query: ",
        "document_prefix": "passage: ",
        "normalize_embeddings": True,
        "expected_dimension": 3,
    }
    values.update(overrides)
    return EmbeddingModelSpec(**values)


def make_adapter(
    *,
    model: FakeSentenceTransformer | None = None,
    spec: EmbeddingModelSpec | None = None,
    **kwargs: Any,
) -> SentenceTransformerEmbeddingAdapter:
    return SentenceTransformerEmbeddingAdapter(
        spec=spec or make_spec(),
        model=model or FakeSentenceTransformer(),
        **kwargs,
    )


class TestEmbeddingModelSpec:
    def test_normalizes_model_name_and_revision(self) -> None:
        spec = EmbeddingModelSpec(
            model_name="  fake/model  ",
            revision="  abc123  ",
        )

        assert spec.model_name == "fake/model"
        assert spec.revision == "abc123"

    @pytest.mark.parametrize("model_name", ["", "   "])
    def test_rejects_empty_model_name(self, model_name: str) -> None:
        with pytest.raises(
            EmbeddingConfigurationError,
            match="model_name không được rỗng",
        ):
            EmbeddingModelSpec(model_name=model_name)

    @pytest.mark.parametrize("revision", ["", "   "])
    def test_rejects_empty_revision(self, revision: str) -> None:
        with pytest.raises(
            EmbeddingConfigurationError,
            match="revision không được là chuỗi rỗng",
        ):
            EmbeddingModelSpec(
                model_name="fake/model",
                revision=revision,
            )

    @pytest.mark.parametrize(
        "dimension",
        [True, False, 0, -1, 3.5, "3"],
    )
    def test_rejects_invalid_expected_dimension(self, dimension: Any) -> None:
        with pytest.raises(
            EmbeddingConfigurationError,
            match="expected_dimension phải là số nguyên dương",
        ):
            EmbeddingModelSpec(
                model_name="fake/model",
                expected_dimension=dimension,
            )

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("query_prefix", None),
            ("query_prefix", 1),
            ("document_prefix", None),
            ("document_prefix", 1),
        ],
    )
    def test_rejects_non_string_prefix(
        self,
        field: str,
        value: Any,
    ) -> None:
        with pytest.raises(
            EmbeddingConfigurationError,
            match=f"{field} phải là string",
        ):
            EmbeddingModelSpec(
                model_name="fake/model",
                **{field: value},
            )

    def test_is_immutable(self) -> None:
        spec = make_spec()

        with pytest.raises(FrozenInstanceError):
            spec.model_name = "another/model"  # type: ignore[misc]

    def test_fingerprint_is_stable_for_identical_contract(self) -> None:
        assert make_spec().fingerprint == make_spec().fingerprint

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("model_name", "other/model"),
            ("revision", "def456"),
            ("query_prefix", "q: "),
            ("document_prefix", "d: "),
            ("normalize_embeddings", False),
            ("expected_dimension", 4),
            ("trust_remote_code", True),
        ],
    )
    def test_fingerprint_changes_when_contract_changes(
        self,
        field: str,
        value: Any,
    ) -> None:
        assert make_spec().fingerprint != make_spec(**{field: value}).fingerprint

    def test_local_files_only_does_not_change_vector_contract(self) -> None:
        assert (
            make_spec(local_files_only=False).fingerprint
            == make_spec(local_files_only=True).fingerprint
        )

    @pytest.mark.parametrize(
        "field",
        [
            "normalize_embeddings",
            "trust_remote_code",
            "local_files_only",
        ],
    )
    def test_rejects_non_boolean_flags(self, field: str) -> None:
        with pytest.raises(
            EmbeddingConfigurationError,
            match=f"{field} phải là boolean",
        ):
            EmbeddingModelSpec(
                model_name="fake/model",
                **{field: 1},
            )


class TestEmbeddingBatchStats:
    def test_calculates_truncation_rate(self) -> None:
        stats = EmbeddingBatchStats(
            kind="document",
            text_count=4,
            dimension=3,
            elapsed_seconds=1.0,
            texts_per_second=4.0,
            max_sequence_length=8,
            maximum_input_tokens=10,
            truncated_text_count=1,
            normalized=True,
        )

        assert stats.truncation_rate == pytest.approx(0.25)

    def test_empty_batch_has_zero_truncation_rate(self) -> None:
        stats = EmbeddingBatchStats(
            kind="query",
            text_count=0,
            dimension=3,
            elapsed_seconds=0.0,
            texts_per_second=0.0,
            max_sequence_length=8,
            maximum_input_tokens=None,
            truncated_text_count=0,
            normalized=True,
        )

        assert stats.truncation_rate == 0.0


class TestSentenceTransformerEmbeddingAdapterConfiguration:
    @pytest.mark.parametrize("batch_size", [True, False, 0, -1])
    def test_rejects_invalid_batch_size(self, batch_size: Any) -> None:
        with pytest.raises(
            EmbeddingConfigurationError,
            match="batch_size phải là số nguyên dương",
        ):
            SentenceTransformerEmbeddingAdapter(
                spec=make_spec(),
                batch_size=batch_size,
            )

    @pytest.mark.parametrize("device", ["", "   "])
    def test_rejects_empty_device(self, device: str) -> None:
        with pytest.raises(
            EmbeddingConfigurationError,
            match="device không được là chuỗi rỗng",
        ):
            SentenceTransformerEmbeddingAdapter(
                spec=make_spec(),
                device=device,
            )

    def test_rejects_non_string_device(self) -> None:
        with pytest.raises(
            EmbeddingConfigurationError,
            match="device phải là string hoặc None",
        ):
            SentenceTransformerEmbeddingAdapter(
                spec=make_spec(),
                device=1,  # type: ignore[arg-type]
            )

    def test_exposes_configuration_and_dimension(self) -> None:
        spec = make_spec()
        adapter = make_adapter(
            spec=spec,
            device="cpu",
            batch_size=7,
        )

        assert adapter.spec is spec
        assert adapter.device == "cpu"
        assert adapter.batch_size == 7
        assert adapter.dimension == 3
        assert adapter.max_sequence_length == 8

    def test_injected_model_is_put_in_eval_mode_once(self) -> None:
        model = FakeSentenceTransformer()

        make_adapter(model=model)

        assert model.eval_call_count == 1

    def test_rejects_dimension_mismatch_during_initialization(self) -> None:
        with pytest.raises(
            EmbeddingConfigurationError,
            match="Embedding dimension không khớp cấu hình",
        ):
            make_adapter(
                model=FakeSentenceTransformer(dimension=4),
            )

    def test_wraps_dimension_lookup_error(self) -> None:
        with pytest.raises(
            EmbeddingModelLoadError,
            match="Không đọc được embedding dimension",
        ):
            make_adapter(
                model=FakeSentenceTransformer(
                    dimension_error=RuntimeError("broken dimension"),
                ),
            )

    def test_wraps_eval_error(self) -> None:
        with pytest.raises(
            EmbeddingModelLoadError,
            match="eval mode",
        ):
            make_adapter(
                model=FakeSentenceTransformer(
                    eval_error=RuntimeError("broken eval"),
                ),
            )

    @pytest.mark.parametrize(
        "raw_value",
        [None, True, False, 0, -1, "256"],
    )
    def test_invalid_max_sequence_length_is_reported_as_none(
        self,
        raw_value: Any,
    ) -> None:
        adapter = make_adapter(
            model=FakeSentenceTransformer(
                max_seq_length=raw_value,
            )
        )

        assert adapter.max_sequence_length is None

    def test_satisfies_embedding_adapter_protocol(self) -> None:
        adapter = make_adapter()

        assert isinstance(adapter, EmbeddingAdapter)


class TestSentenceTransformerEncoding:
    def test_encodes_documents_with_document_prefix(self) -> None:
        model = FakeSentenceTransformer()
        adapter = make_adapter(model=model, batch_size=2)

        result = adapter.encode_documents(["Điều một", "Điều hai"])

        assert isinstance(result, EmbeddingBatch)
        assert result.vectors.shape == (2, 3)
        assert result.vectors.dtype == np.float32
        assert result.vectors.flags.c_contiguous

        call = model.encode_calls[0]
        assert call["texts"] == [
            "passage: Điều một",
            "passage: Điều hai",
        ]
        assert call["batch_size"] == 2
        assert call["show_progress_bar"] is False
        assert call["convert_to_numpy"] is True
        assert call["normalize_embeddings"] is True

        assert result.stats.kind == "document"
        assert result.stats.text_count == 2
        assert result.stats.dimension == 3
        assert result.stats.normalized is True
        assert result.stats.elapsed_seconds >= 0.0
        assert result.stats.texts_per_second >= 0.0

    def test_encodes_queries_with_query_prefix_and_preserves_order(self) -> None:
        model = FakeSentenceTransformer()
        adapter = make_adapter(model=model)

        result = adapter.encode_queries(["câu một", "câu hai"])

        assert model.encode_calls[0]["texts"] == [
            "query: câu một",
            "query: câu hai",
        ]
        assert result.stats.kind == "query"
        assert not np.array_equal(
            result.vectors[0],
            result.vectors[1],
        )

    def test_empty_input_returns_typed_empty_matrix_without_encode_call(
        self,
    ) -> None:
        model = FakeSentenceTransformer()
        adapter = make_adapter(model=model)

        result = adapter.encode_documents([])

        assert result.vectors.shape == (0, 3)
        assert result.vectors.dtype == np.float32
        assert result.stats.text_count == 0
        assert result.stats.maximum_input_tokens is None
        assert result.stats.truncated_text_count == 0
        assert result.stats.truncation_rate == 0.0
        assert model.encode_calls == []

    @pytest.mark.parametrize("texts", ["single string", b"bytes"])
    def test_rejects_single_string_or_bytes(self, texts: Any) -> None:
        adapter = make_adapter()

        with pytest.raises(
            EmbeddingValidationError,
            match="texts phải là sequence",
        ):
            adapter.encode_queries(texts)

    @pytest.mark.parametrize(
        "texts",
        [
            ["valid", ""],
            ["valid", "   "],
            ["valid", None],
            ["valid", 1],
        ],
    )
    def test_rejects_invalid_text_items(self, texts: list[Any]) -> None:
        adapter = make_adapter()

        with pytest.raises(EmbeddingValidationError, match=r"texts\[1\]"):
            adapter.encode_documents(texts)

    def test_wraps_model_encode_error(self) -> None:
        adapter = make_adapter(
            model=FakeSentenceTransformer(
                encode_error=RuntimeError("out of memory"),
            )
        )

        with pytest.raises(
            EmbeddingEncodingError,
            match="Không thể encode 1 query texts",
        ) as exc_info:
            adapter.encode_queries(["Câu hỏi"])

        assert isinstance(exc_info.value.__cause__, RuntimeError)

    def test_reports_token_length_and_truncation(self) -> None:
        tokenizer = FakeTokenizer()
        adapter = make_adapter(
            model=FakeSentenceTransformer(
                max_seq_length=5,
                tokenizer=tokenizer,
            )
        )

        result = adapter.encode_documents(
            [
                "ngắn",
                "một hai ba bốn năm sáu",
            ]
        )

        # "passage:" + 6 từ nội dung + 2 special tokens.
        assert result.stats.maximum_input_tokens == 9
        assert result.stats.truncated_text_count == 1
        assert result.stats.truncation_rate == pytest.approx(0.5)

        tokenizer_call = tokenizer.calls[0]
        assert tokenizer_call["add_special_tokens"] is True
        assert tokenizer_call["padding"] is False
        assert tokenizer_call["truncation"] is False
        assert tokenizer_call["return_length"] is True

    def test_accepts_mapping_tokenizer_output_like_batch_encoding(self) -> None:
        tokenizer = MappingTokenizer()
        adapter = make_adapter(
            model=FakeSentenceTransformer(
                max_seq_length=5,
                tokenizer=tokenizer,
            )
        )

        result = adapter.encode_documents(["một hai ba bốn"])

        assert result.stats.maximum_input_tokens == 7
        assert result.stats.truncated_text_count == 1

    def test_tokenizer_failure_does_not_fail_embedding(self) -> None:
        adapter = make_adapter(
            model=FakeSentenceTransformer(
                tokenizer=FakeTokenizer(fail=True),
            )
        )

        result = adapter.encode_queries(["Câu hỏi"])

        assert result.stats.maximum_input_tokens is None
        assert result.stats.truncated_text_count == 0

    def test_accepts_input_ids_fallback_when_length_is_absent(self) -> None:
        class InputIdsOnlyTokenizer:
            def __call__(self, texts: list[str], **_: Any) -> dict[str, Any]:
                return {
                    "input_ids": [
                        list(range(len(text.split()) + 2))
                        for text in texts
                    ]
                }

        adapter = make_adapter(
            model=FakeSentenceTransformer(
                max_seq_length=3,
                tokenizer=InputIdsOnlyTokenizer(),
            )
        )

        result = adapter.encode_queries(["một hai"])

        # "query:" + 2 từ nội dung + 2 special tokens.
        assert result.stats.maximum_input_tokens == 5
        assert result.stats.truncated_text_count == 1


class TestEmbeddingVectorValidation:
    @pytest.mark.parametrize(
        "output",
        [
            np.array([1.0, 2.0, 3.0]),
            np.ones((1, 3, 1), dtype=np.float32),
        ],
    )
    def test_rejects_non_matrix_output(self, output: np.ndarray) -> None:
        adapter = make_adapter(
            model=FakeSentenceTransformer(output=output)
        )

        with pytest.raises(
            EmbeddingValidationError,
            match="matrix hai chiều",
        ):
            adapter.encode_documents(["document"])

    @pytest.mark.parametrize(
        "output",
        [
            np.ones((2, 3), dtype=np.float32),
            np.ones((1, 4), dtype=np.float32),
        ],
    )
    def test_rejects_wrong_output_shape(self, output: np.ndarray) -> None:
        adapter = make_adapter(
            model=FakeSentenceTransformer(output=output)
        )

        with pytest.raises(
            EmbeddingValidationError,
            match="shape không hợp lệ",
        ):
            adapter.encode_documents(["document"])

    @pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
    def test_rejects_nan_and_infinity(self, invalid_value: float) -> None:
        output = np.array(
            [[invalid_value, 0.0, 1.0]],
            dtype=np.float32,
        )
        adapter = make_adapter(
            model=FakeSentenceTransformer(output=output)
        )

        with pytest.raises(
            EmbeddingValidationError,
            match="NaN hoặc Inf",
        ):
            adapter.encode_queries(["query"])

    def test_rejects_zero_vector(self) -> None:
        adapter = make_adapter(
            model=FakeSentenceTransformer(
                output=np.zeros((1, 3), dtype=np.float32)
            )
        )

        with pytest.raises(
            EmbeddingValidationError,
            match="zero vector",
        ):
            adapter.encode_queries(["query"])

    def test_rejects_non_normalized_vectors_when_required(self) -> None:
        adapter = make_adapter(
            model=FakeSentenceTransformer(
                output=np.array([[1.0, 1.0, 1.0]], dtype=np.float32)
            )
        )

        with pytest.raises(
            EmbeddingValidationError,
            match="vector norm không gần 1.0",
        ):
            adapter.encode_queries(["query"])

    def test_accepts_non_normalized_vectors_when_not_required(self) -> None:
        adapter = make_adapter(
            spec=make_spec(normalize_embeddings=False),
            model=FakeSentenceTransformer(
                output=np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
            ),
        )

        result = adapter.encode_queries(["query"])

        assert result.vectors.dtype == np.float32
        np.testing.assert_allclose(
            result.vectors,
            [[1.0, 2.0, 3.0]],
        )


class TestCandidateFactories:
    def test_builds_bge_m3_contract(self) -> None:
        spec = build_bge_m3_spec(revision="commit-bge")

        assert spec.model_name == "BAAI/bge-m3"
        assert spec.revision == "commit-bge"
        assert spec.expected_dimension == 1024
        assert spec.normalize_embeddings is True
        assert spec.query_prefix == ""
        assert spec.document_prefix == ""

    def test_builds_multilingual_e5_contract(self) -> None:
        spec = build_multilingual_e5_spec(
            revision="commit-e5",
            query_instruction=(
                "Given a student handbook question, retrieve relevant passages"
            ),
        )

        assert spec.model_name == "intfloat/multilingual-e5-large-instruct"
        assert spec.revision == "commit-e5"
        assert spec.expected_dimension == 1024
        assert spec.document_prefix == ""
        assert spec.query_prefix == (
            "Instruct: Given a student handbook question, "
            "retrieve relevant passages\n"
            "Query: "
        )

    def test_builds_vietnamese_embedding_v2_contract(self) -> None:
        spec = build_vietnamese_embedding_v2_spec(
            revision="commit-vietnamese-v2",
        )

        assert spec.model_name == "AITeamVN/Vietnamese_Embedding_v2"
        assert spec.revision == "commit-vietnamese-v2"
        assert spec.expected_dimension == 1024
        assert spec.normalize_embeddings is True
        assert spec.query_prefix == ""
        assert spec.document_prefix == ""
        assert spec.trust_remote_code is False

    @pytest.mark.parametrize("instruction", ["", "   "])
    def test_rejects_empty_e5_instruction(self, instruction: str) -> None:
        with pytest.raises(
            EmbeddingConfigurationError,
            match="query_instruction không được rỗng",
        ):
            build_multilingual_e5_spec(
                query_instruction=instruction,
            )
