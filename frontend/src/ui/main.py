import streamlit as st

from .. import idle, session_cookie
from ..api_client import BackendClient
from ..chat_session import ChatSession
from ..config import COOKIE_NAME
from .chat import render_chat
from .sidebar import render_sidebar


def main() -> None:
    st.set_page_config(page_title="Sổ tay Sinh viên HCMUS", page_icon=":material/school:")
    if "chat" not in st.session_state:
        st.session_state.chat = ChatSession(
            BackendClient(st.context.cookies.get(COOKIE_NAME), st.context.ip_address)
        )
        # Mở lại cuộc trò chuyện đang xem sau khi tải lại trang.
        if conversation_id := st.query_params.get("c"):
            st.session_state.chat.open(conversation_id)

    chat: ChatSession = st.session_state.chat
    chat.load_conversations()
    _sync_url(chat)
    render_sidebar(chat)
    _hand_cookie_to_browser(chat.client)
    idle.watch()
    render_chat(chat)


def show_unexpected_error(_: Exception) -> bool:
    st.error("Giao diện gặp lỗi, vui lòng tải lại trang.")
    return True


def _sync_url(chat: ChatSession) -> None:
    if chat.conversation_id:
        st.query_params["c"] = chat.conversation_id
    else:
        st.query_params.pop("c", None)


def _hand_cookie_to_browser(client: BackendClient) -> None:
    """Mỗi tab trao cookie một lần: phiên mới thì trình duyệt nhận token, phiên cũ thì cookie được gia hạn."""
    state = st.session_state
    if client.set_cookie and state.get("cookie_token") != client.token:
        state.cookie_token = client.token
        state.cookie_code = session_cookie.issue_code(client.set_cookie)
    # Script có thể bị rerun trước khi trình duyệt kịp chạy, nên giữ lại tới khi mã được dùng.
    if "cookie_code" in state and session_cookie.is_pending(state.cookie_code):
        st.html(
            f"<script>fetch('{session_cookie.PATH}', {{method: 'POST', "
            f"headers: {{'{session_cookie.CODE_HEADER}': '{state.cookie_code}'}}}})</script>",
            unsafe_allow_javascript=True,
        )
