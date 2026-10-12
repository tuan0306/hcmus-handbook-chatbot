from pydantic import BaseModel, ConfigDict, Field


class SiblingExpansionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool
    trigger_phrases: list[str] = Field(min_length=1)


class ContextAssemblyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_context_tokens: int = Field(gt=0)
    chars_per_token: float = Field(gt=0.0)
    chunk_separator: str = Field(min_length=1)
    include_chunk_id: bool
    sibling_expansion: SiblingExpansionConfig

