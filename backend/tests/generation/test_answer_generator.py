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
        model="test-model",
        clarification_template="Bạn có thể nói rõ hơn không?",
        fallback_answer="Xin lỗi, hiện không thể xử lý.",
        no_info_answer="Không tìm thấy thông tin.",
    )
    return AnswerGenerator(llm_client=mock_client, config=config), llm

def test_generate_rag_success():
    gen, _ = setup_generator("Here is the handbook answer.")
    context = AssembledContext(context_str="Context text", blocks=[["1"], ["2"]], truncated=False, estimated_tokens=10)
    
    res = gen.generate_rag("What is tuition?", context)
    assert res.status == "success"
    assert res.branch == "rag"
    assert res.answer == "Here is the handbook answer."
    assert not res.fallback

CONTEXT = AssembledContext(context_str="[Đoạn 1]\nMột tín chỉ là 15 tiết.", blocks=[["1"]], truncated=False, estimated_tokens=10)


@pytest.mark.parametrize("line, cited", [
    ("ĐOẠN ĐÃ DÙNG: 1, 3", [1, 3]),
    ("**Đoạn đã dùng:** [3], [1], [3]", [3, 1]),
    ("ĐOẠN ĐÃ DÙNG: không có", []),
    ("ĐOẠN ĐÃ DÙNG:", []),
])
def test_cited_blocks_are_read_and_hidden_from_the_answer(line, cited):
    gen, _ = setup_generator(f"15 tiết.\n- Ý khác\n\n{line}\n")

    res = gen.generate_rag("Một tín chỉ mấy tiết?", CONTEXT)

    assert (res.answer, res.cited_blocks) == ("15 tiết.\n- Ý khác", cited)


def test_inline_block_references_are_removed():
    """gpt-oss hay chèn trích dẫn kiểu 【...】 dù prompt cấm; người dùng không thấy các đoạn nên chúng vô nghĩa."""
    gen, _ = setup_generator("Được hỗ trợ【Đoạn 1】. Trừ 50% [Đoạn 2] (Đoạn 1, Điều 9). Xem (Điều 9 – Đoạn 2).\nĐOẠN ĐÃ DÙNG: 1, 2")

    res = gen.generate_rag("Hỏi", CONTEXT)

    assert (res.answer, res.cited_blocks) == ("Được hỗ trợ. Trừ 50%. Xem (Điều 9).", [1, 2])


def test_worded_block_references_are_removed():
    gen, _ = setup_generator(
        "Cấp 12 tháng – theo quy định trong đoạn 2. Miễn học phí (theo quy định tại Đoạn 3). "
        "Trong giai đoạn 2 thì theo Điều 5.\nĐOẠN ĐÃ DÙNG: 2, 3"
    )

    res = gen.generate_rag("Hỏi", CONTEXT)

    assert res.answer == "Cấp 12 tháng. Miễn học phí. Trong giai đoạn 2 thì theo Điều 5."


def test_narrow_spaces_do_not_hide_references_or_the_citation_line():
    """gpt-oss hay dùng dấu cách hẹp U+202F thay dấu cách thường."""
    gen, _ = setup_generator("Buộc thôi học (Đoạn\u202f1) (đoạn 2).\nĐOẠN\u202fĐÃ\u202fDÙNG: 1")

    res = gen.generate_rag("Hỏi", CONTEXT)

    assert (res.answer, res.cited_blocks) == ("Buộc thôi học.", [1])


def test_missing_citation_line_is_reported_as_unknown():
    gen, _ = setup_generator("Đoạn đã dùng nhiều lần. Xem Điều 3.")

    res = gen.generate_rag("Hỏi", CONTEXT)

    assert (res.answer, res.cited_blocks) == ("Đoạn đã dùng nhiều lần. Xem Điều 3.", None)


def test_answer_with_only_a_citation_line_is_a_failure():
    gen, _ = setup_generator("ĐOẠN ĐÃ DÙNG: 1")

    res = gen.generate_rag("Hỏi", CONTEXT)

    assert (res.status, res.answer) == ("error", gen.config.fallback_answer)


def test_generate_rag_fallback_on_timeout():
    gen, llm = setup_generator()
    llm.should_timeout = True
    context = AssembledContext(context_str="Context text", blocks=[["1"]], truncated=False, estimated_tokens=10)
    
    res = gen.generate_rag("Query", context)
    assert res.status == "timeout"
    assert res.fallback
    assert res.answer == gen.config.fallback_answer

def test_generate_rag_raise_on_auth_error():
    gen, llm = setup_generator()
    llm.should_auth_error = True
    context = AssembledContext(context_str="Context text", blocks=[["1"]], truncated=False, estimated_tokens=10)
    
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
