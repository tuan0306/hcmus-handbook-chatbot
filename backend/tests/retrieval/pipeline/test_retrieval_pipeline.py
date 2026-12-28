from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.retrieval.pipeline.retrieval_pipeline import RetrievalPipeline
from src.retrieval.reranking.base import RerankedItem
from src.retrieval.reranking.cohere_reranker import CohereRerankResult


def _chunks(count):
    return tuple(
        SimpleNamespace(chunk_id=f"c{n}", score=1 / n, content=f"nội dung {n}") for n in range(1, count + 1)
    )


@pytest.fixture
def hybrid():
    return Mock(retrieve=Mock(return_value=SimpleNamespace(hits=_chunks(3))))


@pytest.fixture
def reranker():
    """Cohere đảo đoạn 2 lên trước đoạn 1 và loại đoạn 3."""
    items = (RerankedItem(index=1, relevance_score=0.95), RerankedItem(index=0, relevance_score=0.85))
    return Mock(rerank=Mock(return_value=CohereRerankResult(items, 150.0, 20.0, 0.0, 0)))


def test_every_query_is_reranked_by_cohere(hybrid, reranker):
    result = RetrievalPipeline(hybrid_retriever=hybrid, reranker=reranker).retrieve("bảng quy đổi điểm")

    reranker.rerank.assert_called_once_with(
        query="bảng quy đổi điểm", documents=["nội dung 1", "nội dung 2", "nội dung 3"]
    )
    assert [(h.chunk_id, h.rank, h.score, h.source) for h in result.hits] == [
        ("c2", 1, 0.95, "cohere_reranked"), ("c1", 2, 0.85, "cohere_reranked"),
    ]
    assert not result.fallback.fallback
    assert (result.latency.cohere_api_ms, result.latency.rate_limit_wait_ms) == (150.0, 20.0)


def test_cohere_failure_falls_back_to_hybrid_order(hybrid, reranker):
    reranker.rerank.side_effect = RuntimeError("hết quota")

    result = RetrievalPipeline(hybrid_retriever=hybrid, reranker=reranker, final_top_k=2).retrieve("câu hỏi")

    assert [(h.chunk_id, h.source) for h in result.hits] == [("c1", "hybrid"), ("c2", "hybrid")]
    assert result.hits[0].score == 1.0
    assert result.fallback.failed_component == "CohereReranker"
    assert "hết quota" in result.fallback.fallback_reason


def test_no_candidates_does_not_call_cohere(hybrid, reranker):
    hybrid.retrieve.return_value = SimpleNamespace(hits=())

    result = RetrievalPipeline(hybrid_retriever=hybrid, reranker=reranker).retrieve("câu hỏi")

    assert result.hits == [] and not result.fallback.fallback
    reranker.rerank.assert_not_called()


def test_at_most_final_top_k_hits(hybrid, reranker):
    result = RetrievalPipeline(hybrid_retriever=hybrid, reranker=reranker, final_top_k=1).retrieve("câu hỏi")

    assert [h.chunk_id for h in result.hits] == ["c2"]


def test_final_top_k_must_be_positive(hybrid, reranker):
    with pytest.raises(ValueError):
        RetrievalPipeline(hybrid_retriever=hybrid, reranker=reranker, final_top_k=0)


def test_production_config_builds_the_pipeline(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "x")

    embedding = SimpleNamespace(spec=None, dimension=1024, encode_queries=Mock(), encode_documents=Mock())
    pipeline = RetrievalPipeline.from_config(embedding=embedding, vector_store=Mock())

    assert pipeline.final_top_k == 5
    assert pipeline.reranker.config.model == "rerank-v3.5"
