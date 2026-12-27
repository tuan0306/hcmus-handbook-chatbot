from typing import Literal, List
from pydantic import BaseModel, ConfigDict, Field, field_validator
from src.conversation.schemas import Message

IntentType = Literal["HANDBOOK_RELATED", "GENERAL", "AMBIGUOUS"]

class QueryUnderstandingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    current_query: str
    history: List[Message] = Field(default_factory=list)

class QueryUnderstandingOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rewritten_query: str = Field(min_length=1)
    intent: IntentType
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1)

    @field_validator("rewritten_query")
    @classmethod
    def validate_rewritten_query(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("rewritten_query không được rỗng hoặc chỉ chứa khoảng trắng.")
        return stripped

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("reason không được rỗng hoặc chỉ chứa khoảng trắng.")
        # reason chỉ để chẩn đoán, nên cắt bớt thay vì bỏ cả kết quả phân tích.
        return stripped[:500]

class QueryUnderstandingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    original_query: str
    rewritten_query: str
    intent: IntentType
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    model: str
    status: str
    latency_ms: float = Field(ge=0.0)
    fallback: bool = False
