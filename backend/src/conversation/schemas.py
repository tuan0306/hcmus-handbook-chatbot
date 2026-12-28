from datetime import datetime
from typing import List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

RoleType = Literal["user", "assistant"]
SessionStatus = Literal["active", "revoked", "expired"]

class Source(BaseModel):
    """Một điều khoản trong Sổ tay mà câu trả lời dựa vào."""
    model_config = ConfigDict(extra="forbid")

    title: Optional[str]
    article: Optional[str]
    clause: Optional[str]
    pages: List[int]

class Message(BaseModel):
    """Mô hình dữ liệu của một tin nhắn trong cuộc hội thoại."""
    model_config = ConfigDict(extra="forbid")
    
    message_id: Optional[str] = None
    role: RoleType
    content: str
    created_at: datetime
    sequence_number: int
    request_id: Optional[str] = None
    sources: List[Source] = Field(default_factory=list)

class Conversation(BaseModel):
    """Mô hình dữ liệu của một cuộc hội thoại."""
    model_config = ConfigDict(extra="forbid")
    
    conversation_id: str
    owner_id: str  # Ánh xạ tới session_id của người dùng ẩn danh
    created_at: datetime
    updated_at: datetime
    last_message_at: Optional[datetime] = None
    title: Optional[str] = None
    last_sequence_number: int = 0
    messages: List[Message] = Field(default_factory=list)

class Session(BaseModel):
    """Mô hình dữ liệu của một phiên làm việc ẩn danh (anonymous session)."""
    model_config = ConfigDict(extra="forbid")
    
    session_id: str
    created_at: datetime
    last_seen_at: datetime
    expires_at: datetime
    status: SessionStatus = "active"
