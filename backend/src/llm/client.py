import logging
from typing import Type

import httpx
from groq import AuthenticationError, DefaultHttpxClient, PermissionDeniedError, RateLimitError
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from pydantic import BaseModel

from .config import LLMConfig

logger = logging.getLogger(__name__)

# Lỗi gắn với riêng một key. Lỗi máy chủ hay timeout thì đổi key cũng không giúp được.
_KEY_ERRORS = (RateLimitError, AuthenticationError, PermissionDeniedError)


def _key_http_client(position: int, max_wait_seconds: float) -> httpx.Client:
    """SDK tự ngủ theo Retry-After (tới 60s mỗi lần); chặn lại khi phải chờ lâu hơn max_wait_seconds."""

    def on_response(response: httpx.Response) -> None:
        if response.status_code in (401, 403, 429):
            logger.warning("Groq key #%d bị từ chối (HTTP %d).", position, response.status_code)
        if response.status_code == 429:
            try:
                can_wait = float(response.headers.get("retry-after", "inf")) <= max_wait_seconds
            except ValueError:
                can_wait = False
            if not can_wait:
                response.headers["x-should-retry"] = "false"

    return DefaultHttpxClient(event_hooks={"response": [on_response]})


class GroqClient:
    """Adapter mỏng quanh ChatGroq: thử lần lượt từng key, chỉ key cuối mới được chờ quota."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self.model = config.model
        last = len(config.api_keys)
        self._llms = [
            ChatGroq(
                model=config.model,
                temperature=config.temperature,
                timeout=config.timeout_seconds,
                max_retries=config.max_retries,
                api_key=api_key,
                http_client=_key_http_client(position, config.max_wait_seconds if position == last else 0),
            )
            for position, api_key in enumerate(config.api_keys, 1)
        ]
        self.llm = self._with_key_rotation(self._llms)

    @staticmethod
    def _with_key_rotation(runnables: list[Runnable]) -> Runnable:
        first, *rest = runnables
        return first.with_fallbacks(rest, exceptions_to_handle=_KEY_ERRORS) if rest else first

    def with_structured_output(self, schema: Type[BaseModel]) -> Runnable:
        """Tạo runnable trả trực tiếp về Pydantic object đã validate."""
        return self._with_key_rotation([
            llm.with_structured_output(
                schema,
                method=self.config.structured_output_method,
                strict=self.config.structured_output_strict,
            )
            for llm in self._llms
        ])
