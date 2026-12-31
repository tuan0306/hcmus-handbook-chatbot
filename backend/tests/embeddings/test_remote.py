import json
import threading

import httpx
import numpy as np
import pytest

from src.application.bootstrap import build_query_embedding
from src.embeddings.embeddings import EmbeddingEncodingError, SentenceTransformerEmbeddingAdapter
from src.embeddings.locked_spec import locked_embedding_spec
from src.embeddings.remote import RemoteEmbeddingModel, keep_warm

SPEC = locked_embedding_spec()
VECTOR = np.eye(1, 1024, dtype=np.float32)[0].tolist()


def _adapter(handler):
    model = RemoteEmbeddingModel(
        spec=SPEC, url="https://embed.test", key="wk-1", secret="ws-bi-mat", transport=httpx.MockTransport(handler)
    )
    return SentenceTransformerEmbeddingAdapter(spec=SPEC, model=model)


def _reply(**overrides):
    body = {"fingerprint": SPEC.fingerprint, "vectors": [VECTOR], "truncated_text_count": 0, **overrides}
    return lambda request: httpx.Response(200, json=body)


def test_encodes_query_through_authenticated_request():
    requests = []

    def handler(request):
        requests.append(request)
        return _reply()(request)

    batch = _adapter(handler).encode_queries(["Một tín chỉ là mấy tiết?"])

    assert batch.vectors.tolist() == [VECTOR]
    assert batch.stats.text_count == 1
    assert json.loads(requests[0].content) == {"texts": ["Một tín chỉ là mấy tiết?"]}
    assert (requests[0].headers["Modal-Key"], requests[0].headers["Modal-Secret"]) == ("wk-1", "ws-bi-mat")


@pytest.mark.parametrize(
    "handler, message",
    [
        (_reply(fingerprint="model-khác"), "fingerprint"),
        (_reply(truncated_text_count=1), "quá dài"),
        (lambda request: httpx.Response(401, text="missing credentials"), "401"),
        (lambda request: httpx.Response(303, headers={"location": "https://embed.test/later"}), "303"),
    ],
)
def test_bad_reply_is_rejected_without_leaking_secret(handler, message):
    with pytest.raises(EmbeddingEncodingError, match=message) as error:
        _adapter(handler).encode_queries(["Hỏi"])

    assert "ws-bi-mat" not in str(error.value)


def test_bootstrap_uses_local_model_only_when_url_is_not_set(monkeypatch):
    for name in ("EMBEDDING_API_URL", "EMBEDDING_API_KEY", "EMBEDDING_API_SECRET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("src.application.bootstrap.find_spec", lambda name: object())
    assert build_query_embedding(SPEC)._model is None

    # Image Docker: không có thư viện để tự nạp model thì phải báo lỗi ngay lúc khởi động.
    monkeypatch.setattr("src.application.bootstrap.find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="EMBEDDING_API_URL"):
        build_query_embedding(SPEC)

    monkeypatch.setenv("EMBEDDING_API_URL", "https://embed.test")
    with pytest.raises(KeyError, match="EMBEDDING_API_KEY"):
        build_query_embedding(SPEC)

    monkeypatch.setenv("EMBEDDING_API_KEY", "wk-1")
    monkeypatch.setenv("EMBEDDING_API_SECRET", "ws-1")
    assert isinstance(build_query_embedding(SPEC)._model, RemoteEmbeddingModel)


def test_keep_warm_calls_repeatedly_and_survives_errors():
    calls, called_three_times = [], threading.Event()

    def handler(request):
        calls.append(request)
        if len(calls) >= 3:
            called_three_times.set()
        return httpx.Response(500) if len(calls) == 1 else _reply()(request)

    stop = threading.Event()
    thread = keep_warm(_adapter(handler), interval_seconds=0.01, stop=stop)

    assert called_three_times.wait(5)
    stop.set()
    thread.join(5)
    assert not thread.is_alive()
