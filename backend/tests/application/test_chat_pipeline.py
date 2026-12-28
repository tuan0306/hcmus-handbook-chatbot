import pytest
from unittest.mock import MagicMock
from src.application.chat_pipeline import ChatPipeline
from src.query_understanding.schemas import QueryUnderstandingResult
from src.retrieval.pipeline.retrieval_pipeline import (
    RetrievalResult,
    PipelineFallback,
    PipelineLatency,
)
from src.context.schemas import AssembledContext
from src.generation.schemas import GenerationResult


def test_chat_pipeline_handbook():
    """Kiểm tra luồng xử lý câu hỏi liên quan đến Sổ tay Sinh viên (RAG branch)."""
    mock_qu = MagicMock()
    mock_qu.config.history_max_messages = 5
    mock_qu.process.return_value = QueryUnderstandingResult(
        original_query="Học phí thế nào?",
        rewritten_query="Học phí trường HCMUS năm 2024?",
        intent="HANDBOOK_RELATED",
        confidence=0.9,
        reason="Rõ nghĩa",
        model="mock",
        status="success",
        latency_ms=10.0,
        fallback=False,
    )

    mock_repo = MagicMock()
    mock_repo.get_recent_messages.return_value = []

    mock_retrieval = MagicMock()
    mock_retrieval.retrieve.return_value = RetrievalResult(
        hits=[],
        route="COHERE_RERANK",
        detector=None,
        selector=None,
        expansion=None,
        rerank=None,
        fallback=PipelineFallback(),
        latency=PipelineLatency(0, 0, 0, 0, 0, 0, 0, 0, 0),
    )

    mock_assembler = MagicMock()
    mock_assembler.assemble.return_value = AssembledContext("", [], False, 0)

    mock_generator = MagicMock()
    mock_generator.generate_rag.return_value = GenerationResult(
        answer="Handbook answer",
        branch="rag",
        model="mock",
        status="success",
        latency_ms=50.0,
        usage={},
        fallback=False,
    )

    pipeline = ChatPipeline(
        query_understanding_processor=mock_qu,
        conversation_repository=mock_repo,
        retrieval_pipeline=mock_retrieval,
        context_assembler=mock_assembler,
        answer_generator=mock_generator,
    )
    result = pipeline.handle_query("Học phí thế nào?", conversation_id="conv-1", owner_id="user-1")

    assert result.conversation_id == "conv-1"
    assert result.original_query == "Học phí thế nào?"
    assert result.query_understanding.intent == "HANDBOOK_RELATED"
    assert result.answer == "Handbook answer"
    assert result.context is not None
    assert result.retrieval is not None

    mock_repo.get_recent_messages.assert_called_once_with("conv-1", limit=5, owner_id="user-1")
    mock_repo.append_message.assert_any_call("conv-1", "user", "Học phí thế nào?", "user-1")
    mock_repo.append_message.assert_any_call("conv-1", "assistant", "Handbook answer", "user-1", sources=[])
    mock_retrieval.retrieve.assert_called_once_with("Học phí trường HCMUS năm 2024?")
    mock_assembler.assemble.assert_called_once()
    mock_generator.generate_rag.assert_called_once()


def test_chat_pipeline_general():
    """Kiểm tra luồng xử lý câu hỏi tổng quát không cần tra cứu sổ tay (Direct LLM branch)."""
    mock_qu = MagicMock()
    mock_qu.config.history_max_messages = 5
    mock_qu.process.return_value = QueryUnderstandingResult(
        original_query="Python là gì?",
        rewritten_query="Python là gì?",
        intent="GENERAL",
        confidence=0.9,
        reason="",
        model="mock",
        status="success",
        latency_ms=10.0,
        fallback=False,
    )

    mock_repo = MagicMock()
    mock_repo.get_recent_messages.return_value = []

    mock_retrieval = MagicMock()
    mock_assembler = MagicMock()

    mock_generator = MagicMock()
    mock_generator.generate_direct.return_value = GenerationResult(
        answer="General answer",
        branch="direct",
        model="mock",
        status="success",
        latency_ms=50.0,
        usage={},
        fallback=False,
    )

    pipeline = ChatPipeline(
        query_understanding_processor=mock_qu,
        conversation_repository=mock_repo,
        retrieval_pipeline=mock_retrieval,
        context_assembler=mock_assembler,
        answer_generator=mock_generator,
    )
    result = pipeline.handle_query("Python là gì?", conversation_id="conv-1", owner_id="user-1")

    assert result.conversation_id == "conv-1"
    assert result.query_understanding.intent == "GENERAL"
    assert result.answer == "General answer"
    assert result.context is None
    assert result.retrieval is None

    mock_retrieval.retrieve.assert_not_called()
    mock_assembler.assemble.assert_not_called()
    mock_generator.generate_direct.assert_called_once_with("Python là gì?", [])
    mock_repo.append_message.assert_any_call("conv-1", "assistant", "General answer", "user-1", sources=[])


def test_chat_pipeline_ambiguous():
    """Kiểm tra luồng xử lý câu hỏi mơ hồ (Clarification branch)."""
    mock_qu = MagicMock()
    mock_qu.config.history_max_messages = 5
    mock_qu.process.return_value = QueryUnderstandingResult(
        original_query="Nó là gì?",
        rewritten_query="Nó là gì?",
        intent="AMBIGUOUS",
        confidence=0.2,
        reason="Mơ hồ",
        model="mock",
        status="low_confidence_fallback",
        latency_ms=10.0,
        fallback=True,
    )

    mock_repo = MagicMock()
    mock_repo.get_recent_messages.return_value = []

    mock_retrieval = MagicMock()
    mock_assembler = MagicMock()

    mock_generator = MagicMock()
    mock_generator.clarify.return_value = GenerationResult(
        answer="Bạn có thể nói rõ hơn được không?",
        branch="clarification",
        model="none",
        status="success",
        latency_ms=0.0,
        usage={},
        fallback=False,
    )

    pipeline = ChatPipeline(
        query_understanding_processor=mock_qu,
        conversation_repository=mock_repo,
        retrieval_pipeline=mock_retrieval,
        context_assembler=mock_assembler,
        answer_generator=mock_generator,
    )
    result = pipeline.handle_query("Nó là gì?", conversation_id="conv-1", owner_id="user-1")

    assert result.conversation_id == "conv-1"
    assert result.query_understanding.intent == "AMBIGUOUS"
    assert result.answer == "Bạn có thể nói rõ hơn được không?"
    assert result.context is None
    assert result.retrieval is None

    mock_retrieval.retrieve.assert_not_called()
    mock_assembler.assemble.assert_not_called()
    mock_generator.clarify.assert_called_once()
    mock_repo.append_message.assert_any_call("conv-1", "assistant", "Bạn có thể nói rõ hơn được không?", "user-1", sources=[])


def test_chat_pipeline_unauthorized_conversation():
    """Kiểm tra từ chối ngay lập tức khi cuộc hội thoại không tồn tại hoặc không thuộc về người dùng."""
    mock_qu = MagicMock()
    mock_repo = MagicMock()
    # Repository trả về None nếu cuộc hội thoại không tồn tại
    mock_repo.get_recent_messages.return_value = None

    mock_retrieval = MagicMock()
    mock_assembler = MagicMock()
    mock_generator = MagicMock()

    pipeline = ChatPipeline(
        query_understanding_processor=mock_qu,
        conversation_repository=mock_repo,
        retrieval_pipeline=mock_retrieval,
        context_assembler=mock_assembler,
        answer_generator=mock_generator,
    )

    with pytest.raises(ValueError, match="không tồn tại hoặc không có quyền truy cập"):
        pipeline.handle_query("Test query", conversation_id="conv-missing", owner_id="user-1")

    mock_repo.append_message.assert_not_called()


if __name__ == "__main__":
    pytest.main(["-v", __file__])
