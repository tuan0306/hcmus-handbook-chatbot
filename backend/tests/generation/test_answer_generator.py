from datetime import datetime, timezone

import groq
import httpx
import pytest
from unittest.mock import MagicMock
from langchain_core.messages import HumanMessage
from src.generation.schemas import GenerationResult
from src.generation.config import AnswerGeneratorConfig
from src.generation.generator import AnswerGenerator
from src.context.schemas import AssembledContext
from src.conversation.schemas import Message
from src.llm.client import GroqClient

class MockLLM:
    def __init__(self, response_text="Mock response"):
        self.response_text = response_text
        self.should_timeout = False
        self.should_auth_error = False

    def invoke(self, messages):
        if self.should_auth_error:
            exc = Exception("Unauthorized")
            exc.status_code = 401
            raise exc
        if self.should_timeout:
            exc = Exception("Timeout")
            raise exc
        
        mock_response = MagicMock()
        mock_response.content = self.response_text
        mock_response.response_metadata = {"token_usage": {"total_tokens": 10}}
        return mock_response

def setup_generator(response_text="Mock response"):
    llm = MockLLM(response_text)
    
    mock_client = MagicMock(spec=GroqClient)
    mock_client.model = "test-model"
    mock_client.llm = llm
    
    config = AnswerGeneratorConfig(
        enabled=True,
        clarification_template="Bạn có thể nói rõ hơn không?",
        fallback_answer="Xin lỗi, hiện không thể xử lý.",
        no_info_answer="Không tìm thấy thông tin.",
    )
    return AnswerGenerator(llm_client=mock_client, config=config), llm

def test_generate_rag_success():
    gen, _ = setup_generator("Here is the handbook answer.")
    context = AssembledContext(context_str="Context text", chunk_ids=["1", "2"], truncated=False, estimated_tokens=10)
    
    res = gen.generate_rag("What is tuition?", context)
    assert res.status == "success"
    assert res.branch == "rag"
    assert res.answer == "Here is the handbook answer."
    assert not res.fallback

def test_generate_rag_fallback_on_timeout():
    gen, llm = setup_generator()
    llm.should_timeout = True
    context = AssembledContext(context_str="Context text", chunk_ids=["1"], truncated=False, estimated_tokens=10)
    
    res = gen.generate_rag("Query", context)
    assert res.status == "timeout"
    assert res.fallback
    assert res.answer == gen.config.fallback_answer

def test_generate_rag_raise_on_auth_error():
    gen, llm = setup_generator()
    llm.should_auth_error = True
    context = AssembledContext(context_str="Context text", chunk_ids=["1"], truncated=False, estimated_tokens=10)
    
    with pytest.raises(Exception) as excinfo:
        gen.generate_rag("Query", context)
    assert "Unauthorized" in str(excinfo.value)

def test_clarify_branch():
    gen, _ = setup_generator()
    res = gen.clarify()
    
    assert res.status == "success"
    assert res.branch == "clarification"
    assert res.answer == gen.config.clarification_template
    assert not res.fallback

@pytest.mark.parametrize("content", ["", "  \n"])
def test_empty_llm_answer_is_reported_as_failure(content):
    gen, _ = setup_generator(content)

    res = gen.generate_direct("Query")

    assert res.status == "error"
    assert res.fallback
    assert res.answer == gen.config.fallback_answer


def test_groq_timeout_is_classified_as_timeout():
    """Thông báo của Groq là 'Request timed out.', chỉ tên class có chữ Timeout."""
    gen, llm = setup_generator()
    llm.invoke = MagicMock(side_effect=groq.APITimeoutError(request=httpx.Request("POST", "http://groq")))

    assert gen.generate_direct("Query").status == "timeout"


def test_generate_direct_sends_history_to_llm():
    gen, llm = setup_generator()
    llm.invoke = MagicMock(side_effect=llm.invoke)
    now = datetime.now(timezone.utc)
    history = [
        Message(role="user", content="Viết hàm giai thừa", created_at=now, sequence_number=1),
        Message(role="assistant", content="def f(n): ...", created_at=now, sequence_number=2),
    ]

    gen.generate_direct("Giải thích đoạn code trên", history)

    sent = [(m.type, m.content) for m in llm.invoke.call_args.args[0][1:]]
    assert sent == [
        ("human", "Viết hàm giai thừa"), ("ai", "def f(n): ..."), ("human", "Giải thích đoạn code trên"),
    ]


if __name__ == "__main__":
    pytest.main(["-v", __file__])
