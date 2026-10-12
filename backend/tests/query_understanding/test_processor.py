from datetime import datetime, timezone
import pytest
from pydantic import BaseModel

from src.conversation.schemas import Message
from src.query_understanding.config import QueryUnderstandingConfig
from src.query_understanding.processor import QueryUnderstandingProcessor
from src.query_understanding.schemas import (
    QueryUnderstandingInput,
    QueryUnderstandingOutput,
)


def make_config(**overrides):
    values = {
        "enabled": True,
        "max_query_chars": 4000,
        "history_max_messages": 5,
        "history_max_chars": 5000,
        "confidence_threshold": 0.7,
        "fallback_policy": "safe_original_query",
        "ambiguous_policy": "clarification",
    }
    values.update(overrides)
    return QueryUnderstandingConfig(**values)


class FakeStructuredLLM:
    def __init__(self, result):
        self.result = result
        self.calls = 0
        self.last_messages = None

    def invoke(self, messages):
        self.calls += 1
        self.last_messages = messages
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeGroqClient:
    def __init__(self, result):
        self.model = "groq-test-model"
        self.structured_llm = FakeStructuredLLM(result)
        self.last_schema = None

    def with_structured_output(self, schema):
        self.last_schema = schema
        return self.structured_llm


def make_output(rewritten_query: str, intent: str, confidence: float, reason: str = "test reason"):
    return QueryUnderstandingOutput(
        rewritten_query=rewritten_query,
        intent=intent,
        confidence=confidence,
        reason=reason,
    )


def test_interface_calls_with_structured_output_only_with_schema():
    client = FakeGroqClient(make_output("Học phí ngành CNTT?", "HANDBOOK_RELATED", 0.95))
    processor = QueryUnderstandingProcessor(make_config(), client)
    
    assert client.last_schema == QueryUnderstandingOutput
    assert processor.llm_client.model == "groq-test-model"


def test_high_confidence_is_accepted():
    output = make_output("Quy chế đào tạo HCMUS?", "HANDBOOK_RELATED", 0.95, "Rõ nghĩa")
    client = FakeGroqClient(output)
    processor = QueryUnderstandingProcessor(make_config(), client)

    input_data = QueryUnderstandingInput(current_query="Quy chế đào tạo?")
    result = processor.process(input_data)

    assert result.intent == "HANDBOOK_RELATED"
    assert result.rewritten_query == "Quy chế đào tạo HCMUS?"
    assert result.confidence == 0.95
    assert result.status == "success"
    assert result.fallback is False
    assert result.model == "groq-test-model"
    assert client.structured_llm.calls == 1


def test_low_confidence_clarification_fallback():
    output = make_output("Điều kiện học bổng?", "HANDBOOK_RELATED", 0.5, "Mơ hồ")
    client = FakeGroqClient(output)
    processor = QueryUnderstandingProcessor(make_config(confidence_threshold=0.7, ambiguous_policy="clarification"), client)

    input_data = QueryUnderstandingInput(current_query="Điều kiện là gì?")
    result = processor.process(input_data)

    assert result.intent == "AMBIGUOUS"
    assert result.rewritten_query == "Điều kiện là gì?"  # safe_original_query
    assert result.status == "low_confidence_fallback"
    assert result.fallback is True


def test_low_confidence_conservative_retrieval_fallback():
    output = make_output("Điều kiện học bổng?", "HANDBOOK_RELATED", 0.5, "Mơ hồ")
    client = FakeGroqClient(output)
    processor = QueryUnderstandingProcessor(make_config(confidence_threshold=0.7, ambiguous_policy="conservative_retrieval"), client)

    input_data = QueryUnderstandingInput(current_query="Điều kiện là gì?")
    result = processor.process(input_data)

    assert result.intent == "HANDBOOK_RELATED"
    assert result.rewritten_query == "Điều kiện là gì?"
    assert result.status == "low_confidence_fallback"
    assert result.fallback is True


def test_empty_query_returns_validation_error():
    client = FakeGroqClient(None)
    processor = QueryUnderstandingProcessor(make_config(), client)

    input_data = QueryUnderstandingInput(current_query="   ")
    result = processor.process(input_data)

    assert result.status == "validation_error"
    assert result.fallback is True
    assert client.structured_llm.calls == 0


def test_disabled_processor_clarification_policy():
    client = FakeGroqClient(None)
    processor = QueryUnderstandingProcessor(make_config(enabled=False, ambiguous_policy="clarification"), client)

    input_data = QueryUnderstandingInput(current_query="Học phí?")
    result = processor.process(input_data)

    assert result.status == "disabled"
    assert result.intent == "AMBIGUOUS"
    assert result.rewritten_query == "Học phí?"
    assert result.fallback is True
    assert client.structured_llm.calls == 0


def test_disabled_processor_conservative_retrieval_policy():
    client = FakeGroqClient(None)
    processor = QueryUnderstandingProcessor(make_config(enabled=False, ambiguous_policy="conservative_retrieval"), client)

    input_data = QueryUnderstandingInput(current_query="Học phí?")
    result = processor.process(input_data)

    assert result.status == "disabled"
    assert result.intent == "HANDBOOK_RELATED"
    assert result.rewritten_query == "Học phí?"
    assert result.fallback is True
    assert client.structured_llm.calls == 0


def test_disabled_processor_direct_llm_policy():
    client = FakeGroqClient(None)
    processor = QueryUnderstandingProcessor(make_config(enabled=False, ambiguous_policy="direct_llm"), client)

    input_data = QueryUnderstandingInput(current_query="Học phí?")
    result = processor.process(input_data)

    assert result.status == "disabled"
    assert result.intent == "GENERAL"
    assert result.rewritten_query == "Học phí?"
    assert result.fallback is True
    assert client.structured_llm.calls == 0


def test_history_window_and_char_limit():
    client = FakeGroqClient(make_output("Học phí ngành Hóa học?", "HANDBOOK_RELATED", 0.95))
    processor = QueryUnderstandingProcessor(make_config(history_max_messages=2, history_max_chars=50), client)

    now = datetime.now(timezone.utc)
    history = [
        Message(role="user", content="Message 1 rất dài bỏ qua vì vượt quá số lượng", created_at=now, sequence_number=1),
        Message(role="assistant", content="Msg 2", created_at=now, sequence_number=2),
        Message(role="user", content="Msg 3", created_at=now, sequence_number=3),
    ]

    input_data = QueryUnderstandingInput(current_query="Học phí của nó?", history=history)
    result = processor.process(input_data)

    assert result.status == "success"
    assert client.structured_llm.calls == 1
    # Check that messages passed to LLM contain history
    human_msg = client.structured_llm.last_messages[1].content
    assert "Msg 2" in human_msg
    assert "Msg 3" in human_msg
    assert "Message 1" not in human_msg


def test_too_long_query_returns_validation_error():
    client = FakeGroqClient(None)
    processor = QueryUnderstandingProcessor(make_config(max_query_chars=10), client)

    input_data = QueryUnderstandingInput(current_query="Đây là câu hỏi quá mười ký tự")
    result = processor.process(input_data)

    assert result.status == "validation_error"
    assert result.fallback is True
    assert "giới hạn độ dài" in result.reason
    assert client.structured_llm.calls == 0


def test_fallback_policy_empty_query():
    client = FakeGroqClient(TimeoutError("Internal server timeout"))
    processor = QueryUnderstandingProcessor(make_config(fallback_policy="empty_query"), client)

    input_data = QueryUnderstandingInput(current_query="Quy chế thi lại?")
    result = processor.process(input_data)

    assert result.status == "timeout"
    assert result.rewritten_query == ""
    assert result.intent == "AMBIGUOUS"
    assert result.fallback is True


def test_llm_failure_returns_classified_fallback_with_sanitized_reason():
    client = FakeGroqClient(TimeoutError("internal connection refused at 10.0.0.1:443"))
    processor = QueryUnderstandingProcessor(make_config(fallback_policy="safe_original_query"), client)

    input_data = QueryUnderstandingInput(current_query="Quy chế thi lại?")
    result = processor.process(input_data)

    assert result.status == "timeout"
    assert result.intent == "AMBIGUOUS"
    assert result.rewritten_query == "Quy chế thi lại?"
    assert result.fallback is True
    # Reason không được làm lộ chi tiết kỹ thuật nội bộ
    assert result.reason == "Không thể phân tích câu hỏi do lỗi dịch vụ."
    assert "10.0.0.1" not in result.reason


def test_history_window_skips_too_long_message_and_retains_older():
    # Giả sử: msg3 (mới nhất) quá dài (>30 ký tự), nhưng msg2 ngắn (10 ký tự)
    # Với continue, msg2 vẫn được giữ lại thay vì bị break sớm.
    client = FakeGroqClient(make_output("Học phí CNTT?", "HANDBOOK_RELATED", 0.9))
    processor = QueryUnderstandingProcessor(make_config(history_max_messages=3, history_max_chars=20), client)

    now = datetime.now(timezone.utc)
    history = [
        Message(role="user", content="Msg 1 ngắn", created_at=now, sequence_number=1),
        Message(role="assistant", content="Msg 2 ngắn", created_at=now, sequence_number=2),
        Message(role="user", content="Tin nhắn thứ ba này quá dài vượt quá hai mươi ký tự", created_at=now, sequence_number=3),
    ]

    input_data = QueryUnderstandingInput(current_query="Học phí?", history=history)
    result = processor.process(input_data)

    assert result.status == "success"
    human_msg = client.structured_llm.last_messages[1].content
    assert "Msg 1 ngắn" in human_msg
    assert "Msg 2 ngắn" in human_msg
    assert "Tin nhắn thứ ba này quá dài" not in human_msg


def test_whitespace_only_rewritten_query_rejected_by_schema():
    with pytest.raises(ValueError, match="khoảng trắng"):
        QueryUnderstandingOutput(
            rewritten_query="   ",
            intent="HANDBOOK_RELATED",
            confidence=0.9,
            reason="test",
        )


def test_schema_error_classification():
    # LLM trả về type không đúng hoặc lỗi parsing
    client = FakeGroqClient(TypeError("Structured output không trả về QueryUnderstandingOutput."))
    processor = QueryUnderstandingProcessor(make_config(), client)

    input_data = QueryUnderstandingInput(current_query="Học phí?")
    result = processor.process(input_data)

    assert result.status == "schema_error"
    assert result.fallback is True


def test_result_confidence_bounds():
    from src.query_understanding.schemas import QueryUnderstandingResult
    with pytest.raises(ValueError):
        QueryUnderstandingResult(
            original_query="q",
            rewritten_query="q",
            intent="AMBIGUOUS",
            confidence=1.5,  # Vượt quá 1.0
            reason="r",
            model="m",
            status="s",
            latency_ms=0.0,
        )

