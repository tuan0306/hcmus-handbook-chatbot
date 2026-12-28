from pathlib import Path
from uuid import uuid4

import pytest
import yaml

from src import api_client, config
from src.api_client import BackendError


def test_constants_match_backend_config():
    backend = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "backend" / "config.yaml").read_text(encoding="utf-8")
    )

    assert config.COOKIE_NAME == backend["conversation"]["cookie_name"]
    assert config.MAX_MESSAGE_CHARS == backend["query_understanding"]["max_query_chars"]


def test_first_question_starts_session_that_later_visit_can_reuse(new_client):
    client = new_client()
    reply = client.ask("Một tín chỉ là mấy tiết?", None)

    assert reply["answer"] == "- Trả lời: **Một tín chỉ là mấy tiết?**"
    assert "HttpOnly" in client.set_cookie and client.token in client.set_cookie
    later = new_client(client.token)
    assert [c["title"] for c in later.list_conversations()] == ["Một tín chỉ là mấy tiết?"]
    messages = later.get_messages(reply["conversation_id"])
    assert [(m["role"], m["sources"]) for m in messages] == [("user", []), ("assistant", reply["sources"])]
    assert reply["sources"]


def test_users_sharing_the_connection_pool_do_not_share_sessions(new_client):
    first, second = new_client(), new_client()
    conversation_id = first.ask("Bí mật", None)["conversation_id"]

    with pytest.raises(BackendError) as no_session:
        second.list_conversations()
    second.ask("Chào", None)
    with pytest.raises(BackendError) as not_owner:
        second.get_messages(conversation_id)

    assert (no_session.value.status, not_owner.value.status) == (401, 404)
    assert first.token != second.token


def test_rejected_token_is_forgotten_so_next_question_starts_over(new_client):
    client = new_client("A" * 43)
    with pytest.raises(BackendError):
        client.list_conversations()

    assert client.token is None
    assert client.ask("Hỏi lại", None)["answer"]


def test_malformed_browser_cookie_is_ignored(new_client):
    assert new_client("mã độc\r\nX-Evil: 1").token is None


def test_failed_first_question_keeps_the_new_session(new_client):
    client = new_client()

    with pytest.raises(BackendError) as error:
        client.ask("Câu này gây lỗi", None)

    assert (error.value.status, str(error.value)) == (500, "Hệ thống gặp lỗi, vui lòng thử lại sau.")
    assert [c["title"] for c in client.list_conversations()] == ["Câu này gây lỗi"]


def test_rate_limit_is_per_real_user_ip_and_tells_how_long_to_wait(new_client, new_ip):
    ip = new_ip()
    for _ in range(30):
        new_client(ip=ip).ask("x", None)

    with pytest.raises(BackendError) as error:
        new_client(ip=ip).ask("x", None)

    assert error.value.status == 429 and "giây" in str(error.value)
    assert new_client().ask("x", None)["answer"]


def test_delete_conversation(new_client):
    client = new_client()
    conversation_id = client.ask("Xóa tôi", None)["conversation_id"]

    client.delete_conversation(conversation_id)

    assert client.list_conversations() == []


def test_conversation_id_cannot_change_the_requested_path(new_client):
    with pytest.raises(BackendError) as error:
        new_client().get_messages("../../health?")

    assert error.value.status == 404


def test_unreachable_backend_and_timeout_have_readable_messages(new_client, monkeypatch):
    client = new_client()
    client.ask("Mở phiên", None)
    monkeypatch.setattr(api_client, "CHAT_TIMEOUT_SECONDS", 0.5)
    with pytest.raises(BackendError, match="quá lâu"):
        client.ask("Câu trả lời chậm", None)

    monkeypatch.setattr(api_client, "BACKEND_URL", "http://127.0.0.1:9")
    with pytest.raises(BackendError, match="kết nối"):
        client.list_conversations()
    assert client.token


def test_missing_uuid_conversation_is_not_found(new_client):
    client = new_client()
    client.ask("Mở phiên", None)

    with pytest.raises(BackendError) as error:
        client.get_messages(str(uuid4()))

    assert error.value.status == 404
