import pytest
from unittest.mock import MagicMock
from src.application.chat_pipeline import ChatPipeline
from src.query_understanding.schemas import QueryUnderstandingResult
from src.retrieval.pipeline.retrieval_pipeline import (
    RetrievalResult,
    PipelineFallback,
    PipelineLatency,
)
from src.context.hierarchy_index import ClauseHierarchyIndex, HierarchyEntry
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
        fallback=PipelineFallback(),
        latency=PipelineLatency(0, 0, 0, 0, 0, 0),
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


def _entry(chunk_id, index, clause, pages, article="Điều 9"):
    return HierarchyEntry(
        chunk_id=chunk_id, source_file="s.pdf", doc_title="Quy chế", chapter=None, article=article, clause=clause,
        point=None, chunk_index=index, content="x", page_numbers=pages,
    )


@pytest.mark.parametrize("cited, expected", [
    ([2], [("Điều 5", "1.", [66])]),
    ([1], [("Điều 9", None, [90, 91])]),          # cả danh sách cấp Điều là một nguồn, gộp trang
    ([2, 1], [("Điều 5", "1.", [66]), ("Điều 9", None, [90, 91])]),
    ([3], [("Điều 7", "2.", [70, 71])]),          # nhiều phần của cùng một Khoản
    ([9, 0], []),                                 # số đoạn không tồn tại
    ([], []),
    (None, [("Điều 9", None, [90, 91]), ("Điều 5", "1.", [66]), ("Điều 7", "2.", [70, 71])]),
])
def test_sources_are_only_the_blocks_the_answer_used(cited, expected):
    index = ClauseHierarchyIndex([
        _entry("a", 1, None, (90,)), _entry("b", 2, "1.", (90, 91)), _entry("c", 3, "1.", (66,), "Điều 5"),
        _entry("d", 4, "2.", (70,), "Điều 7"), _entry("e", 5, "2.", (71,), "Điều 7"),
    ])
    generator = MagicMock()
    generator.config.no_info_answer = "Không có"
    pipeline = ChatPipeline(MagicMock(), MagicMock(), MagicMock(), MagicMock(hierarchy_index=index), generator)
    context = AssembledContext("x", [["a", "b"], ["c"], ["d", "e"]], False, 1)
    generation = GenerationResult("Trả lời", "rag", "m", "success", 1.0, {}, False, cited_blocks=cited)

    sources = pipeline._sources_of(context, generation)

    assert [(s.article, s.clause, s.pages) for s in sources] == expected


if __name__ == "__main__":
    pytest.main(["-v", __file__])
