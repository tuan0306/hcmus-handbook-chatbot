"""Trạng thái chat của một tab, không phụ thuộc Streamlit."""

from dataclasses import dataclass, field
from typing import Any, Optional

from .api_client import BackendClient, BackendError

# Backend lấy chừng này ký tự đầu của câu hỏi làm tiêu đề hội thoại mới.
_TITLE_CHARS = 80


@dataclass
class ChatSession:
    """Các thao tác không ném BackendError mà ghi thông báo vào error.

    Đọc st.session_state có thể làm Streamlit dừng script giữa chừng nếu người dùng vừa bấm chỗ khác;
    gom trạng thái vào một object giúp ask() ghi xong kết quả trước khi điều đó xảy ra.
    """

    client: BackendClient
    conversation_id: Optional[str] = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    conversations: Optional[list[dict[str, Any]]] = None  # None: cần tải lại
    error: Optional[str] = None
    draft: Optional[str] = None  # Câu hỏi chưa gửi được, để trả lại ô nhập

    @property
    def is_unanswered(self) -> bool:
        return bool(self.messages) and self.messages[-1]["role"] == "user"

    def load_conversations(self) -> None:
        if self.conversations is not None:
            return
        if self.client.token is None:
            self.conversations = []
            return
        try:
            self.conversations = self.client.list_conversations()
        except BackendError as exc:
            self.error = self.error or str(exc)

    def start_new(self) -> None:
        self.conversation_id, self.messages = None, []

    def open(self, conversation_id: str) -> None:
        try:
            self.messages = self.client.get_messages(conversation_id)
            self.conversation_id = conversation_id
        except BackendError as exc:
            self.error = str(exc)
            if exc.status in (401, 404):
                self.start_new()
                self.conversations = None

    def reload(self) -> None:
        if self.conversation_id:
            self.open(self.conversation_id)

    def delete(self, conversation_id: str) -> None:
        try:
            self.client.delete_conversation(conversation_id)
        except BackendError as exc:
            self.error = str(exc)
            return
        self.conversations = None
        if conversation_id == self.conversation_id:
            self.start_new()

    def ask(self, question: str) -> None:
        self.draft = self.error = None
        try:
            reply = self.client.ask(question, self.conversation_id)
        except BackendError as exc:
            self._recover(question)
            self.error = str(exc)
        else:
            self.conversation_id = reply["conversation_id"]
            self.messages.append({"role": "user", "content": question, "sources": []})
            self.messages.append({"role": "assistant", "content": reply["answer"], "sources": reply["sources"]})
        self.conversations = None

    def _recover(self, question: str) -> None:
        """Backend lưu câu hỏi trước khi trả lời, nên sau lỗi phải đọc lại xem nó đã được lưu chưa."""
        count_before = len(self.messages)
        try:
            # Chưa có danh sách cũ để so thì không phân biệt được hội thoại mới với hội thoại trùng tiêu đề.
            if self.conversation_id is None and self.client.token and self.conversations is not None:
                known_ids = {c["conversation_id"] for c in self.conversations}
                self.conversation_id = next(
                    (
                        c["conversation_id"]
                        for c in self.client.list_conversations()
                        if c["conversation_id"] not in known_ids and c["title"] == question[:_TITLE_CHARS]
                    ),
                    None,
                )
            if self.conversation_id:
                self.messages = self.client.get_messages(self.conversation_id)
        except BackendError as exc:
            if exc.status in (401, 404):
                self.start_new()
        asked = [m["content"] for m in self.messages[count_before:] if m["role"] == "user"]
        if question not in asked:
            self.draft = question
