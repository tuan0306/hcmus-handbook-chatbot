import pytest
from src.retrieval.pipeline.retrieval_pipeline import RetrievalResult, PipelineHit, RouteType, PipelineLatency, PipelineFallback
from src.context.schemas import AssembledContext
from src.context.config import ContextAssemblyConfig
from src.context.assembler import ContextAssembler

def create_mock_hit(chunk_id: str, content: str, rank: int = 1) -> PipelineHit:
    return PipelineHit(
        chunk_id=chunk_id,
        rank=rank,
        score=0.9,
        table_group_id=None,
        source="hybrid",
        content=content
    )

def test_assembler_no_truncation():
    config = ContextAssemblyConfig(max_context_tokens=1000, chars_per_token=3.5, include_chunk_id=True)
    assembler = ContextAssembler(config)
    
    hits = [
        create_mock_hit("1", "Hello world"),
        create_mock_hit("2", "Xin chao the gioi")
    ]
    retrieval_result = RetrievalResult(
        hits=hits, route=RouteType.COHERE_RERANK, detector=None, selector=None, 
        expansion=None, rerank=None, fallback=PipelineFallback(), 
        latency=PipelineLatency(0,0,0,0,0,0,0,0,0)
    )
    
    context = assembler.assemble(retrieval_result)
    assert not context.truncated
    assert context.chunk_count == 2
    assert "Hello world" in context.context_str
    assert "Xin chao the gioi" in context.context_str
    assert "[Chunk ID: 1]" in context.context_str

def test_assembler_truncation():
    config = ContextAssemblyConfig(max_context_tokens=10, chars_per_token=1.0)
    assembler = ContextAssembler(config)
    
    hits = [
        create_mock_hit("1", "Short"),
        create_mock_hit("2", "Another short")
    ]
    retrieval_result = RetrievalResult(
        hits=hits, route=RouteType.COHERE_RERANK, detector=None, selector=None, 
        expansion=None, rerank=None, fallback=PipelineFallback(), 
        latency=PipelineLatency(0,0,0,0,0,0,0,0,0)
    )
    
    context = assembler.assemble(retrieval_result)
    assert context.truncated
    assert context.chunk_count == 1
    assert "Short" in context.context_str
    assert "Another short" not in context.context_str
