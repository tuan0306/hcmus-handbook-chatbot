from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Optional, Sequence

from ..dense.dense_retriever import RetrievalFilters
from ..hybrid.hybrid_retriever import HybridRetriever, HybridRetrievalConfig
from ..reranking.cohere_reranker import CohereReranker, CohereRerankerConfig


@dataclass(frozen=True)
class PipelineLatency:
    hybrid_ms: float
    cohere_api_ms: float
    rate_limit_wait_ms: float
    retry_wait_ms: float
    cohere_wall_ms: float
    total_ms: float


@dataclass(frozen=True)
class PipelineFallback:
    fallback: bool = False
    failed_component: Optional[str] = None
    fallback_reason: Optional[str] = None


@dataclass(frozen=True)
class PipelineHit:
    chunk_id: str
    rank: int
    score: float
    source: str
    content: str


@dataclass(frozen=True)
class RetrievalResult:
    hits: Sequence[PipelineHit]
    fallback: PipelineFallback
    latency: PipelineLatency


class RetrievalPipeline:
    """Hybrid search rồi Cohere xếp hạng lại; Cohere lỗi thì giữ thứ tự hybrid."""

    def __init__(
        self,
        *,
        hybrid_retriever: HybridRetriever,
        reranker: CohereReranker,
        final_top_k: int = 5,
    ) -> None:
        if final_top_k <= 0:
            raise ValueError("final_top_k phải lớn hơn 0")

        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.final_top_k = final_top_k

    @classmethod
    def from_config(
        cls,
        *,
        embedding: Any,
        vector_store: Any,
        config_path: Optional[Path] = None,
    ) -> "RetrievalPipeline":
        """Khởi tạo toàn bộ Retrieval từ một file YAML duy nhất."""
        import yaml

        path = config_path or Path(__file__).resolve().parents[3] / "config.yaml"
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy retrieval config: {path}")

        with path.open("r", encoding="utf-8") as stream:
            raw = yaml.safe_load(stream) or {}

        try:
            retrieval = raw["retrieval"]
            hybrid_cfg = HybridRetrievalConfig(**retrieval["hybrid"])
            final_top_k = int(retrieval.get("final_top_k", 5))
            cohere_values = dict(retrieval["cohere_rerank"])
            api_key_env = cohere_values.pop("api_key_env", "COHERE_API_KEY")
            cohere_cfg = CohereRerankerConfig.from_environment(
                api_key_env=api_key_env,
                **cohere_values,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Retrieval config không hợp lệ: {exc}") from exc

        return cls(
            hybrid_retriever=HybridRetriever(
                embedding=embedding,
                vector_store=vector_store,
                config=hybrid_cfg,
            ),
            reranker=CohereReranker(config=cohere_cfg),
            final_top_k=final_top_k,
        )

    def retrieve(
        self,
        query: str,
        *,
        filters: Optional[RetrievalFilters] = None,
    ) -> RetrievalResult:
        """Chạy Retrieval production từ query; embedding/search do HybridRetriever sở hữu."""
        started = perf_counter()
        candidates = list(self.hybrid_retriever.retrieve(query, filters=filters).hits)
        hybrid_ms = (perf_counter() - started) * 1000.0

        ranked = [(chunk, chunk.score or 0.0) for chunk in candidates]
        source = "hybrid"
        rerank = None
        fallback = PipelineFallback()

        rerank_started = perf_counter()
        if candidates:
            try:
                rerank = self.reranker.rerank(query=query, documents=[chunk.content for chunk in candidates])
                ranked = [(candidates[item.index], item.relevance_score) for item in rerank.items]
                source = "cohere_reranked"
            except Exception as exc:
                fallback = PipelineFallback(
                    fallback=True, failed_component="CohereReranker", fallback_reason=str(exc)
                )
        finished = perf_counter()

        return RetrievalResult(
            hits=[
                PipelineHit(chunk_id=chunk.chunk_id, rank=rank, score=score, source=source, content=chunk.content)
                for rank, (chunk, score) in enumerate(ranked[: self.final_top_k], 1)
            ],
            fallback=fallback,
            latency=PipelineLatency(
                hybrid_ms=hybrid_ms,
                cohere_api_ms=rerank.cohere_api_latency_ms if rerank else 0.0,
                rate_limit_wait_ms=rerank.rate_limit_wait_ms if rerank else 0.0,
                retry_wait_ms=rerank.retry_wait_ms if rerank else 0.0,
                cohere_wall_ms=(finished - rerank_started) * 1000.0,
                total_ms=(finished - started) * 1000.0,
            ),
        )
