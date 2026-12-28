import os
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field


class LLMConfig(BaseModel):
    """Cấu hình runtime cho LLM provider."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["groq"]
    model: str
    temperature: float = Field(ge=0.0, le=1.0)
    timeout_seconds: float = Field(gt=0.0)
    max_retries: int = Field(ge=0, le=5)
    max_wait_seconds: float = Field(ge=0.0)
    structured_output_method: Literal["json_schema", "function_calling", "json_mode"]
    structured_output_strict: bool
    api_keys: tuple[str, ...] = Field(min_length=1, repr=False)

    @classmethod
    def from_config(cls, config: dict) -> "LLMConfig":
        load_dotenv()
        api_keys = tuple(key.strip() for key in os.getenv("GROQ_API_KEY", "").split(",") if key.strip())
        if not api_keys:
            raise ValueError("Thiếu GROQ_API_KEY trong environment.")

        values = dict(config)
        values["api_keys"] = api_keys
        return cls(**values)