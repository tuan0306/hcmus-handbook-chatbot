from types import SimpleNamespace
from unittest.mock import MagicMock

import cohere
import httpx
import pytest
from cohere.errors import TooManyRequestsError

from src.retrieval.reranking.base import RerankerError
from src.retrieval.reranking.cohere_reranker import CohereReranker, CohereRerankerConfig


@pytest.fixture
def sleeps(monkeypatch):
    """Đồng hồ giả: sleep chỉ đẩy thời gian tới, để test không phải chờ thật."""
    clock, slept = [0.0], []

    def sleep(seconds):
        slept.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr("time.monotonic", lambda: clock[0])
    monkeypatch.setattr("time.sleep", sleep)
    return slept


def _reranker(**config):
    reranker = CohereReranker(config=CohereRerankerConfig(api_key="k", requests_per_minute=1, **config))
    result = SimpleNamespace(results=[SimpleNamespace(index=0, relevance_score=0.9)])
    reranker._client = MagicMock()
    reranker._client.rerank.return_value = result
    return reranker


def test_full_quota_fails_fast_when_wait_is_capped(sleeps):
    reranker = _reranker(max_wait_seconds=2.0)
    reranker.rerank(query="q", documents=["d"])

    with pytest.raises(RerankerError):
        reranker.rerank(query="q", documents=["d"])

    assert sleeps == []
    assert reranker._client.rerank.call_count == 1


def test_long_retry_after_fails_fast_when_wait_is_capped(sleeps):
    reranker = _reranker(max_wait_seconds=2.0)
    reranker._client.rerank.side_effect = TooManyRequestsError(body=None, headers={"Retry-After": "30"})

    with pytest.raises(RerankerError):
        reranker.rerank(query="q", documents=["d"])

    assert sleeps == []


def test_benchmarks_without_cap_still_wait_for_quota(sleeps):
    reranker = _reranker()
    reranker.rerank(query="q", documents=["d"])

    result = reranker.rerank(query="q", documents=["d"])

    assert sleeps == [61.0]
    assert result.rate_limit_wait_ms == 61000.0


@pytest.mark.parametrize("value", [-1, float("nan"), True, "2"])
def test_invalid_wait_cap_is_rejected(value):
    with pytest.raises(RerankerError):
        CohereRerankerConfig(api_key="k", max_wait_seconds=value)


def test_sdk_does_not_retry_behind_the_wait_cap(sleeps):
    """Cohere SDK tự ngủ theo Retry-After trước khi ném 429, nên phải kiểm tra với client thật."""
    calls = []

    def always_429(request):
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "30"}, json={"message": "slow down"})

    reranker = _reranker(max_wait_seconds=2.0)
    reranker._client = cohere.ClientV2(
        api_key="k", httpx_client=httpx.Client(transport=httpx.MockTransport(always_429))
    )

    with pytest.raises(RerankerError):
        reranker.rerank(query="q", documents=["d"])

    assert (len(calls), sleeps) == (1, [])
