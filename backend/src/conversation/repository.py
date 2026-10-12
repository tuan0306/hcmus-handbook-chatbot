from abc import ABC, abstractmethod
from typing import List, Optional
from .schemas import Conversation, Message, RoleType

class ConversationRepository(ABC):
    @abstractmethod
    def create_conversation(self, owner_id: str) -> str:
        pass

    @abstractmethod
    def get_conversation(self, conversation_id: str, owner_id: str) -> Optional[Conversation]:
        pass

    @abstractmethod
    def get_recent_messages(self, conversation_id: str, limit: int, owner_id: str) -> List[Message]:
        pass

    @abstractmethod
    def append_message(self, conversation_id: str, role: RoleType, content: str, owner_id: str) -> Message:
        pass
