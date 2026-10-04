from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


IntentType = Literal["HANDBOOK_RELATED", "GENERAL", "AMBIGUOUS"]


class IntentOutputSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: IntentType
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1, max_length=500)


class IntentRoutingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: IntentType
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    model: str
    status: str
    latency_ms: float = Field(ge=0.0)
    fallback: bool = False
