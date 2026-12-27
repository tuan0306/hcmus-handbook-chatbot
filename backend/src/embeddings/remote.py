"""Gọi model embedding chạy trên Modal (xem scripts/modal_embedding.py)."""

from typing import Any, Optional, Sequence

import httpx
import numpy as np

from .embeddings import EmbeddingModelSpec, EmbeddingValidationError, FloatMatrix

# Đủ cho một lần khởi động nguội, và thấp hơn mốc 150 giây mà Modal chuyển sang trả redirect.
TIMEOUT_SECONDS = 120.0


class RemoteEmbeddingModel:
    """Thay cho SentenceTransformer trong SentenceTransformerEmbeddingAdapter, nơi kiểm tra vector trả về."""

    def __init__(
        self,
        *,
        spec: EmbeddingModelSpec,
        url: str,
        key: str,
        secret: str,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self._spec = spec
        self._url = url
        self._client = httpx.Client(
            headers={"Modal-Key": key, "Modal-Secret": secret}, timeout=TIMEOUT_SECONDS, transport=transport
        )

    def get_sentence_embedding_dimension(self) -> Optional[int]:
        return self._spec.expected_dimension

    def encode(self, texts: Sequence[str], **_: Any) -> FloatMatrix:
        response = self._client.post(self._url, json={"texts": list(texts)})
        if response.status_code != 200:
            raise EmbeddingValidationError(f"Dịch vụ embedding trả HTTP {response.status_code}.")
        body = response.json()
        if body["fingerprint"] != self._spec.fingerprint:
            raise EmbeddingValidationError("Dịch vụ embedding chạy model khác fingerprint đã khóa; cần deploy lại.")
        if body["truncated_text_count"]:
            raise EmbeddingValidationError("Câu hỏi quá dài so với giới hạn của model embedding.")
        return np.asarray(body["vectors"], dtype=np.float32)
