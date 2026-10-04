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
    structured_output_method: Literal["json_schema", "function_calling", "json_mode"]
    structured_output_strict: bool
    api_key: str

    @classmethod
    def from_config(cls, config: dict) -> "LLMConfig":
        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("Thiếu GROQ_API_KEY trong environment.")

        values = dict(config)
        values["api_key"] = api_key
        return cls(**values)