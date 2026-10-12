from typing import Literal, List, Optional
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field

RoleType = Literal["user", "assistant"]

class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    role: RoleType
    content: str
    created_at: datetime
    sequence_number: int

class Conversation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    conversation_id: str
    owner_id: str
    created_at: datetime
    updated_at: datetime
    last_message_at: Optional[datetime] = None
    messages: List[Message] = Field(default_factory=list)
