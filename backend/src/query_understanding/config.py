from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class QueryUnderstandingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    max_query_chars: int = Field(gt=0)
    history_max_messages: int = Field(gt=0)
    history_max_chars: int = Field(gt=0)
    confidence_threshold: float = Field(ge=0.0, le=1.0)
    fallback_policy: Literal["safe_original_query", "empty_query"]
    ambiguous_policy: Literal["conservative_retrieval", "direct_llm", "clarification"]

