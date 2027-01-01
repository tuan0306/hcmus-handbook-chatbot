import logging
import threading
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.api.concurrency import RateLimiter
from src.application.bootstrap import load_app_config
from src.application.chat_pipeline import ChatPipeline
from src.context.hierarchy_index import ClauseHierarchyIndex, HierarchyEntry
from src.context.schemas import AssembledContext
from src.conversation import (
    ConversationConfig,
    InMemoryConversationRepository,
    InMemorySessionRepository,
    SessionService,
)
from src.generation.config import AnswerGeneratorConfig
from src.generation.generator import AnswerGenerator
from src.generation.schemas import GenerationResult
from src.query_understanding.schemas import QueryUnderstandingResult

COOKIE = "__Host-hcmus_session"


def _generation(answer="Câu trả lời", status="success"):
    return GenerationResult(answer, "rag", "mock", status, 1.0, {}, status != "success")


@pytest.fixture
def pipeline():
    """ChatPipeline và repository thật; chỉ giả lập phần gọi LLM và retrieval."""
    understanding = MagicMock()
    understanding.config.history_max_messages = 6
    understanding.config.history_max_chars = 3000
    understanding.config.max_query_chars = 100
    understanding.process.side_effect = lambda qu_input: QueryUnderstandingResult(
        original_query=qu_input.current_query, rewritten_query=qu_input.current_query,
        intent="HANDBOOK_RELATED", confidence=0.9, reason="x", model="mock", status="success", latency_ms=1.0,
    )
    entry = HierarchyEntry(
        chunk_id="c1", source_file="s.pdf", doc_title="Quy chế", chapter=None, article="Điều 3",
        clause="Khoản 1", point=None, chunk_index=0, content="x", page_numbers=(65, 66),
    )
    assembler = MagicMock(hierarchy_index=ClauseHierarchyIndex([entry]))
    assembler.assemble.return_value = AssembledContext("x", [["c1"], ["c1"], ["không-có"]], False, 1)
    generator = MagicMock()
    generator.generate_rag.return_value = _generation()
    return ChatPipeline(understanding, InMemoryConversationRepository(), MagicMock(), assembler, generator)


@pytest.fixture
def app(pipeline):
    config = ConversationConfig.from_yaml().model_copy(update={"cookie_secure": True})
    return create_app(pipeline, SessionService(InMemorySessionRepository(), config), chat_requests_per_minute=1000)


@pytest.fixture
def new_client(app):
    """Mỗi client có cookie jar riêng, tương đương một trình duyệt."""
    return lambda: TestClient(app, base_url="https://testserver")


@pytest.fixture
def client(new_client):
    return new_client()


def test_first_chat_creates_session_and_returns_answer_with_sources(client):
    response = client.post("/api/chat", json={"message": "  Một tín chỉ là mấy tiết? "})

    assert response.status_code == 200
    body = response.json()
    assert body.pop("conversation_id")
    assert body == {
        "answer": "Câu trả lời",
        "status": "success",
        "sources": [{"title": "Quy chế", "article": "Điều 3", "clause": "Khoản 1", "pages": [65, 66]}],
    }
    cookie = response.headers["set-cookie"]
    assert "HttpOnly" in cookie and "Secure" in cookie and "SameSite=lax" in cookie


def test_failed_generation_returns_no_sources(client, pipeline):
    pipeline.answer_generator.generate_rag.return_value = _generation("Xin lỗi", "rate_limit")

    body = client.post("/api/chat", json={"message": "Hỏi"}).json()

    assert (body["status"], body["sources"]) == ("rate_limit", [])


def test_follow_up_uses_same_conversation_and_history_is_readable(client, pipeline):
    conv_id = client.post("/api/chat", json={"message": "Câu 1"}).json()["conversation_id"]
    client.post("/api/chat", json={"message": "Câu 2", "conversation_id": conv_id})

    history = pipeline.qu_processor.process.call_args.args[0].history
    assert [m.content for m in history] == ["Câu 1", "Câu trả lời"]
    messages = client.get(f"/api/conversations/{conv_id}/messages").json()
    assert [(m["role"], m["content"]) for m in messages] == [
        ("user", "Câu 1"), ("assistant", "Câu trả lời"), ("user", "Câu 2"), ("assistant", "Câu trả lời"),
    ]
    assert [(c["conversation_id"], c["title"]) for c in client.get("/api/conversations").json()] == [(conv_id, "Câu 1")]


def test_reloaded_history_keeps_sources(client):
    chat = client.post("/api/chat", json={"message": "Hỏi"}).json()

    messages = client.get(f"/api/conversations/{chat['conversation_id']}/messages").json()

    assert chat["sources"]
    assert [m["sources"] for m in messages] == [[], chat["sources"]]


def test_responses_never_contain_session_token(client):
    chat = client.post("/api/chat", json={"message": "Hỏi"})
    conv_id = chat.json()["conversation_id"]
    token = client.cookies[COOKIE]

    for response in (chat, client.get("/api/conversations"), client.get(f"/api/conversations/{conv_id}/messages")):
        assert token not in response.text


def test_other_browser_cannot_use_conversation(client, new_client):
    conv_id = client.post("/api/chat", json={"message": "Bí mật"}).json()["conversation_id"]
    stranger = new_client()
    stranger.post("/api/chat", json={"message": "Chào"})

    assert stranger.get(f"/api/conversations/{conv_id}/messages").status_code == 404
    assert stranger.post("/api/chat", json={"message": "x", "conversation_id": conv_id}).status_code == 404
    assert conv_id not in stranger.get("/api/conversations").text
    stranger.delete(f"/api/conversations/{conv_id}")
    assert client.get(f"/api/conversations/{conv_id}/messages").status_code == 200


@pytest.mark.parametrize("cookie", [None, "A" * 43])
def test_existing_conversations_require_valid_session(client, cookie):
    if cookie:
        client.cookies.set(COOKIE, cookie)
    conv_id = str(uuid4())

    assert client.get("/api/conversations").status_code == 401
    assert client.get(f"/api/conversations/{conv_id}/messages").status_code == 401
    assert client.delete(f"/api/conversations/{conv_id}").status_code == 401
    assert client.post("/api/chat", json={"message": "x", "conversation_id": conv_id}).status_code == 401


def test_delete_conversation_is_idempotent(client):
    conv_id = client.post("/api/chat", json={"message": "Hỏi"}).json()["conversation_id"]

    assert client.delete(f"/api/conversations/{conv_id}").status_code == 204
    assert client.delete(f"/api/conversations/{conv_id}").status_code == 204
    assert client.get(f"/api/conversations/{conv_id}/messages").status_code == 404


@pytest.mark.parametrize(
    "body",
    [{"message": "   "}, {"message": "x" * 101}, {}, {"message": "x", "conversation_id": "a/messages/b"},
     {"message": "x", "owner_id": "người khác"}],
)
def test_invalid_input_is_rejected_before_creating_session(client, pipeline, body):
    response = client.post("/api/chat", json=body)

    assert response.status_code == 422
    assert "set-cookie" not in response.headers
    pipeline.qu_processor.process.assert_not_called()


def test_non_json_post_is_rejected(client):
    """Form cross-site chỉ gửi được text/plain; nếu chấp nhận, nó có thể ghi đè cookie của nạn nhân."""
    response = client.post("/api/chat", content='{"message": "x"}', headers={"content-type": "text/plain"})

    assert response.status_code == 422


def test_concurrent_message_in_same_conversation_is_rejected(client, pipeline):
    conv_id = client.post("/api/chat", json={"message": "Câu 1"}).json()["conversation_id"]
    started, release = threading.Event(), threading.Event()

    def slow(*_):
        started.set()
        release.wait(5)
        return _generation()

    pipeline.answer_generator.generate_rag.side_effect = slow
    body = {"message": "Câu 2", "conversation_id": conv_id}
    first = []
    thread = threading.Thread(target=lambda: first.append(client.post("/api/chat", json=body)))
    thread.start()
    assert started.wait(5)
    second = client.post("/api/chat", json=body)
    release.set()
    thread.join(5)

    assert (first[0].status_code, second.status_code) == (200, 409)
    assert client.post("/api/chat", json=body).status_code == 200


def test_unexpected_error_hides_details_from_client_and_log(client, pipeline, caplog):
    caplog.set_level(logging.INFO)
    client.post("/api/chat", json={"message": "Hỏi"})
    token = client.cookies[COOKIE]
    pipeline.answer_generator.generate_rag.side_effect = RuntimeError(f"403 documents/sessions/{token}")

    response = client.post("/api/chat", json={"message": "Hỏi"})

    assert response.status_code == 500
    assert token not in response.text and "RuntimeError" not in response.text
    assert "RuntimeError" in caplog.text and token not in caplog.text


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def _understood_as(pipeline, intent, status="success"):
    pipeline.qu_processor.process.side_effect = lambda qu_input: QueryUnderstandingResult(
        original_query=qu_input.current_query, rewritten_query=qu_input.current_query, intent=intent,
        confidence=0.0, reason="x", model="mock", status=status, latency_ms=1.0, fallback=status != "success",
    )


@pytest.fixture
def real_generator(pipeline):
    """AnswerGenerator thật với config thật; chỉ giả lập lời gọi LLM."""
    client = MagicMock(model="mock")
    client.llm.invoke.return_value = MagicMock(content="Câu trả lời", response_metadata={})
    config = AnswerGeneratorConfig(**load_app_config()["generation"])
    pipeline.answer_generator = AnswerGenerator(client, config)
    return pipeline.answer_generator


@pytest.mark.parametrize("status", ["auth_error", "rate_limit", "timeout", "server_error", "schema_error", "error"])
def test_llm_outage_is_not_disguised_as_clarification(client, pipeline, real_generator, status):
    _understood_as(pipeline, "AMBIGUOUS", status)

    body = client.post("/api/chat", json={"message": "Điều kiện tốt nghiệp?"}).json()

    assert (body["status"], body["answer"]) == (status, real_generator.config.fallback_answer)


@pytest.mark.parametrize("status", ["success", "low_confidence_fallback", "disabled"])
def test_ambiguous_question_asks_for_clarification(client, pipeline, real_generator, status):
    _understood_as(pipeline, "AMBIGUOUS", status)

    body = client.post("/api/chat", json={"message": "Nó thì sao?"}).json()

    assert (body["status"], body["answer"]) == ("success", real_generator.config.clarification_template)


def test_general_follow_up_sees_previous_messages(client, pipeline, real_generator):
    _understood_as(pipeline, "GENERAL")
    conv_id = client.post("/api/chat", json={"message": "Viết code"}).json()["conversation_id"]

    client.post("/api/chat", json={"message": "Giải thích", "conversation_id": conv_id})

    sent = real_generator.llm_client.llm.invoke.call_args.args[0]
    assert [m.content for m in sent[1:]] == ["Viết code", "Câu trả lời", "Giải thích"]


@pytest.mark.parametrize("quote", ["", '"'])
def test_no_info_answer_has_no_sources(client, real_generator, quote):
    answer = quote + real_generator.config.no_info_answer + quote
    real_generator.llm_client.llm.invoke.return_value.content = answer

    assert client.post("/api/chat", json={"message": "Hỏi"}).json()["sources"] == []


def test_failed_first_question_still_gives_browser_its_session(client, pipeline):
    pipeline.retrieval_pipeline.retrieve.side_effect = RuntimeError("Qdrant down")

    response = client.post("/api/chat", json={"message": "Câu bị lỗi"})

    assert response.status_code == 500
    cookie = response.headers["set-cookie"]
    assert "HttpOnly" in cookie and "Secure" in cookie
    assert [c["title"] for c in client.get("/api/conversations").json()] == ["Câu bị lỗi"]


def test_conversation_cannot_be_deleted_while_answering(client, pipeline):
    conv_id = client.post("/api/chat", json={"message": "Câu 1"}).json()["conversation_id"]
    statuses = []

    def delete_meanwhile(*_):
        statuses.append(client.delete(f"/api/conversations/{conv_id}").status_code)
        return _generation()

    pipeline.answer_generator.generate_rag.side_effect = delete_meanwhile
    chat = client.post("/api/chat", json={"message": "Câu 2", "conversation_id": conv_id})

    assert (chat.status_code, statuses) == (200, [409])
    assert client.delete(f"/api/conversations/{conv_id}").status_code == 204


def test_chat_is_rate_limited_per_ip_before_creating_session(app, new_client, monkeypatch):
    app.state.chat_rate_limiter = RateLimiter(2)
    now = [60.0]
    monkeypatch.setattr("src.api.concurrency.time.monotonic", lambda: now[0])
    assert [new_client().post("/api/chat", json={"message": "x"}).status_code for _ in range(2)] == [200, 200]

    blocked = new_client().post("/api/chat", json={"message": "x"})

    assert blocked.status_code == 429 and blocked.headers["retry-after"] == "60"
    assert "set-cookie" not in blocked.headers
    other_ip = TestClient(app, base_url="https://testserver", client=("10.0.0.9", 1))
    assert other_ip.post("/api/chat", json={"message": "x"}).status_code == 200
    now[0] += 60
    assert new_client().post("/api/chat", json={"message": "x"}).status_code == 200
