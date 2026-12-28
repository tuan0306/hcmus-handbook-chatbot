import threading
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence
from .schemas import Conversation, Message, RoleType, Source
from .conversation_repository import ConversationRepository

class InMemoryConversationRepository(ConversationRepository):
    """Triển khai ConversationRepository trên bộ nhớ RAM với khóa luồng an toàn, số thứ tự nguyên tử và idempotency."""

    def __init__(self):
        self._conversations: Dict[str, Conversation] = {}
        self._lock = threading.Lock()

    def create_conversation(self, owner_id: str, title: Optional[str] = None) -> str:
        with self._lock:
            conv_id = str(uuid.uuid4())
            now = datetime.now(timezone.utc)
            self._conversations[conv_id] = Conversation(
                conversation_id=conv_id,
                owner_id=owner_id,
                title=title,
                created_at=now,
                updated_at=now,
                last_message_at=None,
                last_sequence_number=0,
                messages=[],
            )
            return conv_id

    def get_conversation(self, conversation_id: str, owner_id: str) -> Optional[Conversation]:
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv and conv.owner_id == owner_id:
                return conv
            return None

    def get_recent_messages(self, conversation_id: str, limit: int, owner_id: str) -> Optional[List[Message]]:
        """Trả về None nếu cuộc hội thoại không tồn tại hoặc sai owner_id, ngược lại trả về List[Message]."""
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if not conv or conv.owner_id != owner_id:
                return None
            
            sorted_msgs = sorted(conv.messages, key=lambda m: m.sequence_number)
            if limit <= 0:
                return []
            return sorted_msgs[-limit:]

    def append_message(
        self,
        conversation_id: str,
        role: RoleType,
        content: str,
        owner_id: str,
        request_id: Optional[str] = None,
        sources: Sequence[Source] = (),
    ) -> Message:
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if not conv or conv.owner_id != owner_id:
                raise ValueError("Cuộc hội thoại không tồn tại hoặc không có quyền truy cập")

            # Kiểm tra idempotency nguyên tử và phát hiện xung đột nội dung
            if request_id:
                for msg in conv.messages:
                    if msg.request_id == request_id:
                        if msg.role != role or msg.content != content:
                            raise ValueError(
                                "Xung đột Idempotency: request_id đã được sử dụng cho nội dung hoặc role khác"
                            )
                        return msg

            now = datetime.now(timezone.utc)
            seq_num = conv.last_sequence_number + 1
            msg_id = str(uuid.uuid4())
            
            msg = Message(
                message_id=msg_id,
                role=role,
                content=content,
                created_at=now,
                sequence_number=seq_num,
                request_id=request_id,
                sources=list(sources),
            )
            
            conv.messages.append(msg)
            conv.last_sequence_number = seq_num
            conv.updated_at = now
            conv.last_message_at = now
            
            return msg

    def list_conversations(self, owner_id: str, limit: int = 20) -> List[Conversation]:
        with self._lock:
            user_convs = [
                c for c in self._conversations.values() if c.owner_id == owner_id
            ]
            # Sắp xếp theo last_message_at giảm dần (dự phòng theo created_at)
            user_convs.sort(
                key=lambda c: c.last_message_at or c.created_at,
                reverse=True,
            )
            return user_convs[:limit]

    def delete_conversation(self, conversation_id: str, owner_id: str) -> bool:
        with self._lock:
            conv = self._conversations.get(conversation_id)
            if conv and conv.owner_id == owner_id:
                del self._conversations[conversation_id]
                return True
            return False
