import uuid
from datetime import datetime, timezone
from typing import List, Optional, Dict
from .schemas import Conversation, Message, RoleType
from .repository import ConversationRepository

class InMemoryConversationRepository(ConversationRepository):
    def __init__(self):
        self._conversations: Dict[str, Conversation] = {}

    def create_conversation(self, owner_id: str) -> str:
        conv_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        self._conversations[conv_id] = Conversation(
            conversation_id=conv_id,
            owner_id=owner_id,
            created_at=now,
            updated_at=now
        )
        return conv_id

    def get_conversation(self, conversation_id: str, owner_id: str) -> Optional[Conversation]:
        conv = self._conversations.get(conversation_id)
        if conv and conv.owner_id == owner_id:
            return conv
        return None

    def get_recent_messages(self, conversation_id: str, limit: int, owner_id: str) -> List[Message]:
        conv = self.get_conversation(conversation_id, owner_id)
        if not conv:
            return []
        
        sorted_msgs = sorted(conv.messages, key=lambda m: m.sequence_number)
        
        if limit <= 0:
            return []
        return sorted_msgs[-limit:]

    def append_message(self, conversation_id: str, role: RoleType, content: str, owner_id: str) -> Message:
        conv = self.get_conversation(conversation_id, owner_id)
        if not conv:
            raise ValueError("Conversation not found or unauthorized")

        now = datetime.now(timezone.utc)
        seq_num = len(conv.messages) + 1
        
        msg = Message(
            role=role,
            content=content,
            created_at=now,
            sequence_number=seq_num
        )
        
        conv.messages.append(msg)
        conv.updated_at = now
        conv.last_message_at = now
        
        return msg
