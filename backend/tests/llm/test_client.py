import httpx
import pytest
from groq import AuthenticationError, InternalServerError, RateLimitError

from src.llm.client import GroqClient
from src.llm.config import LLMConfig
from src.query_understanding.schemas import QueryUnderstandingOutput

CONFIG = {
    "provider": "groq",
    "model": "m",
    "temperature": 0.0,
    "timeout_seconds": 10.0,
    "max_retries": 2,
    "max_wait_seconds": 5.0,
    "structured_output_method": "json_schema",
    "structured_output_strict": True,
}


def _error(status, retry_after=None):
    headers = {} if retry_after is None else {"Retry-After": str(retry_after)}
    return httpx.Response(status, headers=headers, json={"error": {"message": "lỗi"}})


def _ok(content="xin chào"):
    message = {"role": "assistant", "content": content}
    return httpx.Response(200, json={
        "id": "1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
    })


@pytest.fixture
def groq(monkeypatch):
    """Groq giả ở tầng mạng, để SDK thật tự quyết định retry. replies[key] là các phản hồi lần lượt."""
    slept, calls, replies = [], [], {}
    monkeypatch.setattr("time.sleep", slept.append)

    def handle(self, request):
        key = request.headers["Authorization"].removeprefix("Bearer ")
        calls.append(key)
        queue = replies[key]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)

    def build(**by_key):
        replies.update(by_key)
        return GroqClient(LLMConfig(**CONFIG, api_keys=tuple(by_key)))

    build.slept, build.calls = slept, calls
    return build


def test_exhausted_key_switches_to_next_key_without_waiting(groq):
    client = groq(k1=[_error(429, 3)], k2=[_ok()])

    assert client.llm.invoke("hi").content == "xin chào"
    assert (groq.calls, groq.slept) == (["k1", "k2"], [])


def test_rejected_key_switches_to_next_key(groq):
    client = groq(k1=[_error(401)], k2=[_ok()])

    assert client.llm.invoke("hi").content == "xin chào"


def test_structured_output_also_switches_key(groq):
    content = '{"rewritten_query": "q", "intent": "GENERAL", "confidence": 0.9, "reason": "r"}'
    client = groq(k1=[_error(429, 60)], k2=[_ok(content)])

    assert client.with_structured_output(QueryUnderstandingOutput).invoke("hi").intent == "GENERAL"


@pytest.mark.parametrize("retry_after", [45, "không phải số"])
def test_long_wait_fails_fast_when_every_key_is_exhausted(groq, retry_after):
    header = 45 if retry_after == 45 else "Wed, 21 Oct 2099 07:28:00 GMT"
    client = groq(k1=[_error(429, header)], k2=[_error(429, header)])

    with pytest.raises(RateLimitError):
        client.llm.invoke("hi")
    assert (groq.calls, groq.slept) == (["k1", "k2"], [])


def test_last_key_still_waits_when_wait_is_short(groq):
    client = groq(k1=[_error(429, 3), _ok()])

    assert client.llm.invoke("hi").content == "xin chào"
    assert groq.slept == [3.0]


def test_server_error_retries_same_key_instead_of_switching(groq):
    client = groq(k1=[_error(500)], k2=[_ok()])

    with pytest.raises(InternalServerError):
        client.llm.invoke("hi")
    assert groq.calls == ["k1"] * 3


def test_single_rejected_key_raises(groq):
    with pytest.raises(AuthenticationError):
        groq(k1=[_error(401)]).llm.invoke("hi")


def test_rotation_log_does_not_contain_the_key(groq, caplog):
    groq(k1secret=[_error(429, 60)], k2=[_ok()]).llm.invoke("hi")

    assert "Groq key #1" in caplog.text
    assert "k1secret" not in caplog.text


def test_keys_are_read_from_comma_separated_env(monkeypatch):
    values = {k: v for k, v in CONFIG.items()}
    monkeypatch.setenv("GROQ_API_KEY", " a, b ,,")
    assert LLMConfig.from_config(values).api_keys == ("a", "b")

    monkeypatch.setenv("GROQ_API_KEY", " , ")
    with pytest.raises(ValueError):
        LLMConfig.from_config(values)
