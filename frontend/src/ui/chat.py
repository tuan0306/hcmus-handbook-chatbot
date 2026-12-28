from typing import Any

import streamlit as st

from ..chat_session import ChatSession
from ..config import MAX_MESSAGE_CHARS
from .text import describe_source, escape_markdown


def render_chat(chat: ChatSession) -> None:
    st.title("Hỏi đáp Sổ tay Sinh viên HCMUS")
    st.caption("Câu trả lời do AI tạo, hãy đối chiếu với nguồn trích dẫn trước khi áp dụng.")

    for message in chat.messages:
        _render_message(message)
    if chat.is_unanswered:
        st.info("Câu hỏi này chưa có câu trả lời.")
        st.button("Tải lại", key="reload", icon=":material/refresh:", on_click=chat.reload)
    if chat.error:
        st.error(chat.error)
        chat.error = None

    if chat.draft:
        st.session_state.question = chat.draft
        chat.draft = None
    question = st.chat_input(
        "Nhập câu hỏi của bạn", key="question", max_chars=MAX_MESSAGE_CHARS, submit_mode="disable"
    )
    if question and question.strip():
        _ask(chat, question.strip())


def _ask(chat: ChatSession, question: str) -> None:
    _render_message({"role": "user", "content": question, "sources": []})
    with st.chat_message("assistant"), st.spinner("Đang tìm câu trả lời..."):
        chat.ask(question)
    st.rerun()


def _render_message(message: dict[str, Any]) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.text(message["content"])
            return
        st.markdown(message["content"])
        if message["sources"]:
            with st.expander("Nguồn trích dẫn", icon=":material/menu_book:"):
                st.markdown("\n".join(f"- {escape_markdown(describe_source(s))}" for s in message["sources"]))
