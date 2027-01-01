"""Giao diện chạy bằng AppTest, và route trao cookie của app ASGI."""

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src import idle, session_cookie

SCRIPT = "from src.ui.main import main\nmain()"


@pytest.fixture
def page(new_client):
    """Trang của một người dùng mới, có IP riêng."""
    from src.chat_session import ChatSession

    def open_page(token=None, **query):
        app = AppTest.from_string(SCRIPT, default_timeout=30)
        app.session_state["chat"] = ChatSession(new_client(token))
        for key, value in query.items():
            app.query_params[key] = value
        return app.run()

    return open_page


def _texts(app):
    return " ".join(e.value for kind in ("markdown", "text", "caption", "error", "info") for e in app.get(kind))


def test_ask_then_see_answer_with_sources_and_history(page):
    app = page()
    app.chat_input[0].set_value("Hình thức đào tạo?").run()

    assert not app.exception
    text = _texts(app)
    assert "Hình thức đào tạo?" in text and "- Trả lời: **Hình thức đào tạo?**" in text
    assert "Khoản 1" in text and "trang 65, 66" in text
    assert any("Hình thức đào tạo" in b.label for b in app.sidebar.button)
    assert app.query_params["c"] == app.session_state["chat"].conversation_id


def test_blank_question_is_not_sent(page):
    app = page()
    app.chat_input[0].set_value("   ").run()

    assert app.session_state["chat"].messages == [] and not app.error


def test_error_is_shown_and_unanswered_question_can_be_reloaded(page):
    app = page()
    app.chat_input[0].set_value("Câu này gây lỗi").run()

    assert [e.value for e in app.error] == ["Hệ thống gặp lỗi, vui lòng thử lại sau."]
    assert "chưa có câu trả lời" in _texts(app)


def test_start_new_and_delete_conversation(page):
    app = page()
    app.chat_input[0].set_value("Câu 1").run()
    app.sidebar.button(key="new").click().run()
    assert app.session_state["chat"].messages == [] and "c" not in app.query_params

    [conversation] = app.session_state["chat"].conversations
    app.sidebar.button(key=f"delete-{conversation['conversation_id']}").click().run()

    assert app.session_state["chat"].conversations == [] and not app.exception


def test_titles_cannot_inject_markdown(page):
    app = page()
    app.chat_input[0].set_value("![x](http://evil) :red[a] $b$").run()

    [label] = [b.label for b in app.sidebar.button if "evil" in b.label]
    assert "![x](" not in label and ":red[" not in label and "$b$" not in label


@pytest.fixture
def browser():
    return TestClient(Starlette(routes=[session_cookie.route]))


def test_cookie_code_works_once_and_keeps_backend_attributes(browser):
    header = "hcmus_session=abc; HttpOnly; Max-Age=60; Path=/; SameSite=lax; Secure"
    code = session_cookie.issue_code(header)

    first = browser.post("/session/cookie", headers={session_cookie.CODE_HEADER: code})
    second = browser.post("/session/cookie", headers={session_cookie.CODE_HEADER: code})

    assert (first.status_code, first.headers["set-cookie"], first.content) == (204, header, b"")
    assert second.status_code == 404 and "set-cookie" not in second.headers
    assert not session_cookie.is_pending(code)


def test_cookie_needs_a_valid_unexpired_code(browser, monkeypatch):
    code = session_cookie.issue_code("hcmus_session=abc")
    monkeypatch.setattr(session_cookie, "CODE_TTL_SECONDS", -1)
    expired = session_cookie.issue_code("hcmus_session=def")

    assert browser.post("/session/cookie").status_code == 404
    assert browser.get("/session/cookie", headers={session_cookie.CODE_HEADER: code}).status_code == 405
    assert browser.post("/session/cookie", headers={session_cookie.CODE_HEADER: expired}).status_code == 404


def test_every_page_carries_security_headers():
    from app import app

    headers = TestClient(app).get("/_stcore/health").headers

    assert headers["content-security-policy"] == "frame-ancestors 'none'"
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["referrer-policy"] == "same-origin"
    assert headers["strict-transport-security"] == "max-age=31536000"


def test_idle_tab_moves_to_a_page_without_websocket(page):
    from app import app

    scripts = [html.proto.body for html in page().get("html")]
    assert any(f"location.replace('{idle.PATH}'" in script for script in scripts)

    paused = TestClient(app).get(idle.PATH, params={"c": "<script>alert(1)</script>"})
    assert paused.status_code == 200 and "Tiếp tục" in paused.text
    assert "alert(1)" not in paused.text


def test_each_delete_popover_has_its_own_identity(page):
    app = page()
    for question in ("Câu một", "Câu hai"):
        app.button(key="new").click().run()
        app.chat_input[0].set_value(question).run()

    ids = [popover.proto.id for popover in app.sidebar.get("popover")]
    assert len(ids) == 2 and all(ids) and ids[0] != ids[1]
