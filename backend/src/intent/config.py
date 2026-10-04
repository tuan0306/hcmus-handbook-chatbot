from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class IntentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    max_query_chars: int = Field(gt=0)
    confidence_threshold: float = Field(ge=0.0, le=1.0)
    ambiguous_policy: Literal[
        "conservative_retrieval", "direct_llm", "clarification"
    ]
