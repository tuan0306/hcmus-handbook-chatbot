import pytest
from unittest.mock import MagicMock
from src.application.chat_pipeline import ChatPipeline
from src.intent.schemas import IntentRoutingResult
from src.retrieval.pipeline.retrieval_pipeline import RetrievalResult, PipelineFallback, PipelineLatency
from src.context.schemas import AssembledContext
from src.generation.schemas import GenerationResult

def test_chat_pipeline_handbook():
    mock_router = MagicMock()
    mock_router.route.return_value = IntentRoutingResult(
        intent="HANDBOOK_RELATED", confidence=0.9, reason="", model="mock", status="success", latency_ms=10.0, fallback=False
    )
    
    mock_retrieval = MagicMock()
    mock_retrieval.retrieve.return_value = RetrievalResult(
        hits=[], route="COHERE_RERANK", detector=None, selector=None, expansion=None, rerank=None,
        fallback=PipelineFallback(), latency=PipelineLatency(0,0,0,0,0,0,0,0,0)
    )
    
    mock_assembler = MagicMock()
    mock_assembler.assemble.return_value = AssembledContext("", [], False, 0)
    
    mock_generator = MagicMock()
    mock_generator.generate_rag.return_value = GenerationResult(
        answer="Handbook answer", branch="rag", model="mock", status="success", latency_ms=50.0, usage={}, fallback=False
    )
    
    pipeline = ChatPipeline(mock_router, mock_retrieval, mock_assembler, mock_generator)
    result = pipeline.handle_query("What is tuition?")
    
    assert result.intent.intent == "HANDBOOK_RELATED"
    assert result.answer == "Handbook answer"
    assert result.context is not None
    assert result.retrieval is not None
    mock_retrieval.retrieve.assert_called_once_with("What is tuition?")
    mock_assembler.assemble.assert_called_once()
    mock_generator.generate_rag.assert_called_once()

def test_chat_pipeline_general():
    mock_router = MagicMock()
    mock_router.route.return_value = IntentRoutingResult(
        intent="GENERAL", confidence=0.9, reason="", model="mock", status="success", latency_ms=10.0, fallback=False
    )
    
    mock_retrieval = MagicMock()
    mock_assembler = MagicMock()
    
    mock_generator = MagicMock()
    mock_generator.generate_direct.return_value = GenerationResult(
        answer="General answer", branch="direct", model="mock", status="success", latency_ms=50.0, usage={}, fallback=False
    )
    
    pipeline = ChatPipeline(mock_router, mock_retrieval, mock_assembler, mock_generator)
    result = pipeline.handle_query("What is python?")
    
    assert result.intent.intent == "GENERAL"
    assert result.answer == "General answer"
    assert result.context is None
    assert result.retrieval is None
    mock_retrieval.retrieve.assert_not_called()
    mock_assembler.assemble.assert_not_called()
    mock_generator.generate_direct.assert_called_once_with("What is python?")

if __name__ == "__main__":
    pytest.main(["-v", __file__])
