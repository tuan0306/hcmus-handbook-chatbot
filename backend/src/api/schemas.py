"""Hợp đồng request/response của API.

Response cố ý không có owner_id, vì owner_id chính là session token.
"""

from datetime import datetime
from typing import Annotated, List, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, StringConstraints

from src.conversation.schemas import RoleType


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    conversation_id: Optional[UUID] = None


class Source(BaseModel):
    title: Optional[str]
    article: Optional[str]
    clause: Optional[str]
    pages: List[int]


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    status: str
    sources: List[Source]


class ConversationSummary(BaseModel):
    conversation_id: str
    title: Optional[str]
    last_message_at: Optional[datetime]


class MessageItem(BaseModel):
    role: RoleType
    content: str
    created_at: datetime
