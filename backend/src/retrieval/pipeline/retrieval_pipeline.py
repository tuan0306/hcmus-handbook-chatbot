from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Sequence
from pathlib import Path
from time import perf_counter

from ..dense.dense_retriever import RetrievedChunk, RetrievalFilters
from ..hybrid.hybrid_retriever import HybridRetriever, HybridRetrievalConfig
from ..detection.table_detector import TableDetector, TableDetectionConfig, TableDetectionResult
from ..selection.table_seed_selector import TableSeedSelector, TableSeedSelectionConfig, TableSeedSelectionResult
from ..expansion.table_expander import TableSiblingExpander, TableExpansionConfig, TableExpansionResult
from ..reranking.cohere_reranker import CohereReranker, CohereRerankerConfig


class RouteType(str, Enum):
    """Các nhánh kết thúc của Retrieval Pipeline."""

    TABLE_EXPANSION = "TABLE_EXPANSION"
    COHERE_RERANK = "COHERE_RERANK"
    HYBRID_FALLBACK = "HYBRID_FALLBACK"


@dataclass(frozen=True)
class PipelineLatency:
    hybrid_ms: float
    detector_ms: float
    selector_ms: float
    expansion_ms: float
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
    table_group_id: Optional[str]
    source: str
    content: str


@dataclass(frozen=True)
class RetrievalResult:
    hits: Sequence[PipelineHit]
    route: RouteType
    detector: Optional[TableDetectionResult]
    selector: Optional[TableSeedSelectionResult]
    expansion: Optional[TableExpansionResult]
    rerank: Optional[Any] # Result from Cohere
    fallback: PipelineFallback
    latency: PipelineLatency
    candidate_count_before_routing: int = 0
    
    @property
    def candidate_count_after_expansion(self) -> Optional[int]:
        if self.expansion:
            return len(self.expansion.candidates)
        return None

    @property
    def final_count(self) -> int:
        return len(self.hits)


class RetrievalPipeline:
    """Orchestrate Hybrid, table branch và Cohere branch cho production Retrieval."""

    def __init__(
        self,
        *,
        hybrid_retriever: HybridRetriever,
        detector: TableDetector,
        selector: TableSeedSelector,
        expander: TableSiblingExpander,
        reranker: CohereReranker,
        final_top_k: int = 5,
    ) -> None:
        if final_top_k <= 0:
            raise ValueError("final_top_k phải lớn hơn 0")

        self.hybrid_retriever = hybrid_retriever
        self.detector = detector
        self.selector = selector
        self.expander = expander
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
            detector_cfg = TableDetectionConfig(**retrieval["table_detection"])
            selector_cfg = TableSeedSelectionConfig(**retrieval["table_seed_selection"])
            expansion_cfg = TableExpansionConfig(**retrieval["table_expansion"])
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
            detector=TableDetector(detector_cfg),
            selector=TableSeedSelector(selector_cfg),
            expander=TableSiblingExpander(
                vector_store=vector_store,
                config=expansion_cfg,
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
        t0_total = perf_counter()

        # 1. Hybrid Retrieval
        t0 = perf_counter()
        hybrid_result = self.hybrid_retriever.retrieve(query, filters=filters)
        hybrid_ms = (perf_counter() - t0) * 1000.0
        hybrid_chunks = list(hybrid_result.hits)
        
        fallback_info = PipelineFallback()
        route = RouteType.COHERE_RERANK
        
        detector_result = None
        selector_result = None
        expansion_result = None
        rerank_result = None
        
        final_chunks: Sequence[RetrievedChunk] = hybrid_chunks
        
        det_ms = 0.0
        sel_ms = 0.0
        exp_ms = 0.0
        cohere_api_ms = 0.0
        cohere_wall_ms = 0.0
        rate_limit_wait_ms = 0.0
        retry_wait_ms = 0.0
        
        # 2. Table Detector
        t0 = perf_counter()
        try:
            detector_result = self.detector.detect(query, hybrid_chunks)
            if detector_result.is_table_related:
                route = RouteType.TABLE_EXPANSION
        except Exception as exc:
            # Không xác định được branch an toàn → fail-open về Hybrid.
            fallback_info = PipelineFallback(
                fallback=True,
                failed_component="Detector",
                fallback_reason=f"{type(exc).__name__}: {exc}",
            )
            route = RouteType.HYBRID_FALLBACK

        det_ms = (perf_counter() - t0) * 1000.0
        
        if fallback_info.fallback:
            # Skip everything and return hybrid
            pass
        elif route == RouteType.TABLE_EXPANSION:
            # 3. Seed Selector
            t0 = perf_counter()
            try:
                selector_result = self.selector.select(query, hybrid_chunks, detector_result)
            except Exception as e:
                fallback_info = PipelineFallback(fallback=True, failed_component="SeedSelector", fallback_reason=str(e))
            sel_ms = (perf_counter() - t0) * 1000.0
            
            if fallback_info.fallback:
                pass
            elif not selector_result or not selector_result.selected_seeds:
                # Không có seed: không thể expansion, nên fallback sang Cohere.
                route = RouteType.COHERE_RERANK
                fallback_info = PipelineFallback(
                    fallback=True,
                    failed_component=None,
                    fallback_reason="NO_SEED",
                )
                t0 = perf_counter()
                try:
                    documents = [chunk.content for chunk in hybrid_chunks]
                    if documents:
                        rerank_result = self.reranker.rerank(
                            query=query,
                            documents=documents
                        )
                        cohere_api_ms = rerank_result.cohere_api_latency_ms
                        rate_limit_wait_ms = rerank_result.rate_limit_wait_ms
                        retry_wait_ms = rerank_result.retry_wait_ms
                        final_chunks = [hybrid_chunks[item.index] for item in rerank_result.items]
                except Exception as e:
                    fallback_info = PipelineFallback(
                        fallback=True,
                        failed_component="CohereReranker",
                        fallback_reason=f"NO_SEED: {e}",
                    )
                    final_chunks = hybrid_chunks
                cohere_wall_ms = (perf_counter() - t0) * 1000.0
            elif selector_result and selector_result.selected_seeds:
                # 4. Table Expansion
                t0 = perf_counter()
                try:
                    expansion_result = self.expander.expand(
                        hybrid_result,
                        production_seeds=[s.chunk for s in selector_result.selected_seeds]
                    )
                    final_chunks = [cand.chunk for cand in expansion_result.candidates]
                    if expansion_result.stats.failed_group_count > 0:
                        fallback_info = PipelineFallback(fallback=True, failed_component="TableExpansion", fallback_reason="Group lookup failed")
                        final_chunks = hybrid_chunks
                except Exception as e:
                    fallback_info = PipelineFallback(fallback=True, failed_component="TableExpansion", fallback_reason=str(e))
                    final_chunks = hybrid_chunks
                exp_ms = (perf_counter() - t0) * 1000.0
        else:
            # COHERE RERANK
            t0 = perf_counter()
            try:
                documents = [chunk.content for chunk in hybrid_chunks]
                if documents:
                    rerank_result = self.reranker.rerank(
                        query=query,
                        documents=documents
                    )
                    cohere_api_ms = rerank_result.cohere_api_latency_ms
                    rate_limit_wait_ms = rerank_result.rate_limit_wait_ms
                    retry_wait_ms = rerank_result.retry_wait_ms
                    
                    # Chỉ thay đổi thứ tự candidate; score Cohere được lấy từ rerank result khi đóng gói output.
                    final_chunks = [hybrid_chunks[item.index] for item in rerank_result.items]
            except Exception as e:
                fallback_info = PipelineFallback(fallback=True, failed_component="CohereReranker", fallback_reason=str(e))
                final_chunks = hybrid_chunks
            cohere_wall_ms = (perf_counter() - t0) * 1000.0
            
        total_ms = (perf_counter() - t0_total) * 1000.0
        
        latency = PipelineLatency(
            hybrid_ms=hybrid_ms,
            detector_ms=det_ms,
            selector_ms=sel_ms,
            expansion_ms=exp_ms,
            cohere_api_ms=cohere_api_ms,
            rate_limit_wait_ms=rate_limit_wait_ms,
            retry_wait_ms=retry_wait_ms,
            cohere_wall_ms=cohere_wall_ms,
            total_ms=total_ms,
        )
        
        # Retrieval contract: mọi branch đều chỉ trả tối đa final_top_k candidates.
        final_chunks = list(final_chunks)[:self.final_top_k]

        pipeline_hits = []
        for i, chunk in enumerate(final_chunks, 1):
            source = "hybrid"
            if route == RouteType.TABLE_EXPANSION and expansion_result and not fallback_info.fallback:
                # determine source from expansion_result
                for cand in expansion_result.candidates:
                    if cand.chunk.chunk_id == chunk.chunk_id:
                        source = cand.source.value
                        break
            elif route == RouteType.COHERE_RERANK and rerank_result:
                source = "cohere_reranked"
                
            score = chunk.score or 0.0
            if route == RouteType.COHERE_RERANK and rerank_result:
                score = rerank_result.items[i - 1].relevance_score

            pipeline_hits.append(PipelineHit(
                chunk_id=chunk.chunk_id,
                rank=i,
                score=score,
                table_group_id=chunk.table_group_id,
                source=source,
                content=chunk.content
            ))
            
        return RetrievalResult(
            hits=pipeline_hits,
            route=route,
            detector=detector_result,
            selector=selector_result,
            expansion=expansion_result,
            rerank=rerank_result,
            fallback=fallback_info,
            latency=latency,
            candidate_count_before_routing=len(hybrid_chunks)
        )
