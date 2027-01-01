import streamlit as st

from ..chat_session import ChatSession
from .text import escape_markdown


def render_sidebar(chat: ChatSession) -> None:
    with st.sidebar:
        st.button(
            "Cuộc trò chuyện mới", key="new", icon=":material/add:", width="stretch", on_click=chat.start_new
        )
        st.caption("Lịch sử chỉ xem được trên trình duyệt này.")
        for conversation in chat.conversations or []:
            _render_conversation(chat, conversation)


def _render_conversation(chat: ChatSession, conversation: dict) -> None:
    conversation_id = conversation["conversation_id"]
    title = conversation["title"] or "Chưa có tiêu đề"
    open_column, delete_column = st.columns([5, 1], gap="small", vertical_alignment="center")
    open_column.button(
        escape_markdown(title),
        key=f"open-{conversation_id}",
        type="secondary" if conversation_id == chat.conversation_id else "tertiary",
        width="stretch",
        on_click=chat.open,
        args=(conversation_id,),
    )
    # Thiếu key thì xóa xong, trạng thái đang mở dính sang hội thoại kế tiếp và phải bấm thùng rác hai lần.
    with delete_column.popover(
        "",
        key=f"confirm-{conversation_id}",
        icon=":material/delete:",
        type="tertiary",
        help="Xóa cuộc trò chuyện",
    ):
        st.write("Xóa vĩnh viễn cuộc trò chuyện này?")
        st.button("Xóa", key=f"delete-{conversation_id}", type="primary", on_click=chat.delete, args=(conversation_id,))
