from typing import Type

from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from pydantic import BaseModel

from .config import LLMConfig


class GroqClient:
    """Adapter mỏng quanh ChatGroq, không tự định nghĩa response envelope."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self.model = config.model
        self.llm = ChatGroq(
            model=config.model,
            temperature=config.temperature,
            timeout=config.timeout_seconds,
            max_retries=config.max_retries,
            api_key=config.api_key,
        )

    def with_structured_output(self, schema: Type[BaseModel]) -> Runnable:
        """Tạo runnable trả trực tiếp về Pydantic object đã validate."""
        return self.llm.with_structured_output(
            schema,
            method=self.config.structured_output_method,
            strict=self.config.structured_output_strict,
        )