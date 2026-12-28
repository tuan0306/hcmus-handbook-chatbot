import time

import pytest

from src import api_client
from src.chat_session import ChatSession


@pytest.fixture
def chat(new_client):
    chat = ChatSession(new_client())
    chat.load_conversations()
    return chat


def _contents(chat):
    return [m["content"] for m in chat.messages]


def test_conversation_can_be_reopened_in_a_new_tab(chat, new_client):
    chat.ask("Câu 1")
    chat.ask("Câu 2")

    tab = ChatSession(new_client(chat.client.token))
    tab.load_conversations()
    tab.open(tab.conversations[0]["conversation_id"])

    assert _contents(tab) == ["Câu 1", "- Trả lời: **Câu 1**", "Câu 2", "- Trả lời: **Câu 2**"]
    assert tab.messages[1]["sources"] == chat.messages[1]["sources"] != []
    assert (tab.error, tab.is_unanswered) == (None, False)


def test_new_visitor_has_no_conversations_and_no_error(chat):
    assert (chat.conversations, chat.error) == ([], None)


def test_question_saved_before_a_server_error_stays_visible(chat):
    chat.ask("Câu này gây lỗi")

    assert _contents(chat) == ["Câu này gây lỗi"]
    assert chat.conversation_id and chat.is_unanswered
    assert (chat.draft, chat.error) == (None, "Hệ thống gặp lỗi, vui lòng thử lại sau.")


def test_question_that_never_reached_the_backend_returns_to_the_input(chat, monkeypatch):
    chat.ask("Câu 1")
    monkeypatch.setattr(api_client, "BACKEND_URL", "http://127.0.0.1:9")

    chat.ask("Câu 2")

    assert _contents(chat) == ["Câu 1", "- Trả lời: **Câu 1**"]
    assert chat.draft == "Câu 2" and "kết nối" in chat.error


def test_repeated_question_that_was_not_saved_is_not_mistaken_for_the_old_one(chat, monkeypatch):
    chat.ask("x")
    chat.start_new()
    chat.load_conversations()
    monkeypatch.setattr(api_client.BackendClient, "ask", _refuse)

    chat.ask("x")

    assert (chat.conversation_id, chat.messages, chat.draft) == (None, [], "x")


def _refuse(*_):
    raise api_client.BackendError(429, "Quá nhiều câu hỏi")


def test_answer_finished_after_a_timeout_is_found_by_reloading(chat, monkeypatch):
    chat.ask("Câu 1")
    monkeypatch.setattr(api_client, "CHAT_TIMEOUT_SECONDS", 0.5)

    chat.ask("Câu trả lời chậm")

    assert chat.is_unanswered and "quá lâu" in chat.error
    time.sleep(3)
    chat.reload()
    assert _contents(chat)[-1] == "- Trả lời: **Câu trả lời chậm**"


def test_expired_session_restarts_and_keeps_the_question(chat, new_client):
    chat.ask("Câu 1")
    chat.client = new_client("A" * 43)

    chat.ask("Câu 2")

    assert (chat.conversation_id, chat.messages, chat.draft) == (None, [], "Câu 2")
    chat.ask(chat.draft)
    assert (_contents(chat), chat.draft, chat.error) == (["Câu 2", "- Trả lời: **Câu 2**"], None, None)


def test_deleting_the_open_conversation_clears_the_screen(chat):
    chat.ask("Câu 1")

    chat.delete(chat.conversation_id)
    chat.load_conversations()

    assert (chat.conversation_id, chat.messages, chat.conversations) == (None, [], [])


@pytest.mark.parametrize("conversation_id", ["không-phải-uuid", "00000000-0000-4000-8000-000000000000"])
def test_unknown_conversation_link_opens_a_blank_chat(chat, conversation_id):
    chat.ask("Câu 1")

    chat.open(conversation_id)

    assert (chat.conversation_id, chat.messages) == (None, [])
    assert "Không tìm thấy" in chat.error
