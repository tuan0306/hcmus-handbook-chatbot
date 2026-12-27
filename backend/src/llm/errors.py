import json

from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError


def classify_llm_error(exc: Exception) -> str:
    """Quy lỗi khi gọi LLM về một status chung cho mọi thành phần."""
    if isinstance(exc, TimeoutError):
        return "timeout"

    if isinstance(exc, (ValidationError, OutputParserException, json.JSONDecodeError)):
        return "schema_error"

    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return "rate_limit"
    if isinstance(status_code, int) and status_code >= 500:
        return "server_error"

    text = f"{exc} {exc.__class__.__name__}".lower()
    if "timeout" in text:
        return "timeout"
    if "rate limit" in text or "too many requests" in text:
        return "rate_limit"
    if "authentication" in text or "unauthorized" in text or "api key" in text:
        return "auth_error"
    if (
        isinstance(exc, (TypeError, ValueError))
        or "schema" in text
        or "structured output" in text
        or "parsing" in text
        or "validation" in text
    ):
        return "schema_error"
    return "error"
