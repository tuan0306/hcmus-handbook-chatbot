import time
import logging
import json

from pydantic import ValidationError
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from src.llm.client import GroqClient
from .schemas import (
    QueryUnderstandingInput,
    QueryUnderstandingOutput,
    QueryUnderstandingResult,
)
from .config import QueryUnderstandingConfig
from .prompts import SYSTEM_PROMPT, format_conversation_history

logger = logging.getLogger(__name__)


class QueryUnderstandingProcessor:
    """Xử lý đồng thời Context-aware Query Rewrite và Intent Routing trong một lần gọi LLM."""

    def __init__(self, config: QueryUnderstandingConfig, llm_client: GroqClient):
        self.config = config
        self.llm_client = llm_client
        self._structured_llm = llm_client.with_structured_output(QueryUnderstandingOutput)

    def _get_fallback_query(self, query: str) -> str:
        if self.config.fallback_policy == "safe_original_query":
            return query
        return ""

    def _resolve_ambiguous_intent(self) -> str:
        if self.config.ambiguous_policy == "conservative_retrieval":
            return "HANDBOOK_RELATED"
        elif self.config.ambiguous_policy == "direct_llm":
            return "GENERAL"
        return "AMBIGUOUS"

    def _validation_result(self, original_query: str, reason: str) -> QueryUnderstandingResult:
        return QueryUnderstandingResult(
            original_query=original_query,
            rewritten_query=self._get_fallback_query(original_query),
            intent="AMBIGUOUS",
            confidence=0.0,
            reason=reason,
            model="validation",
            status="validation_error",
            latency_ms=0.0,
            fallback=True,
        )

    @staticmethod
    def _classify_error(exc: Exception) -> str:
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

    def process(self, input_data: QueryUnderstandingInput) -> QueryUnderstandingResult:
        if not isinstance(input_data.current_query, str):
            return self._validation_result(str(input_data.current_query), "Query phải là chuỗi.")

        query = input_data.current_query.strip()
        if not query:
            return self._validation_result(input_data.current_query, "Query rỗng.")

        if len(query) > self.config.max_query_chars:
            return self._validation_result(
                input_data.current_query,
                f"Query vượt quá giới hạn độ dài cho phép ({self.config.max_query_chars} ký tự).",
            )

        if not self.config.enabled:
            fallback_intent = self._resolve_ambiguous_intent()
            return QueryUnderstandingResult(
                original_query=input_data.current_query,
                rewritten_query=self._get_fallback_query(input_data.current_query),
                intent=fallback_intent,
                confidence=0.0,
                reason="Query understanding đang bị tắt theo cấu hình.",
                model="disabled",
                status="disabled",
                latency_ms=0.0,
                fallback=True,
            )

        start_time = time.perf_counter()

        # Áp dụng giới hạn cửa sổ lịch sử hội thoại
        total_chars = 0
        valid_history = []
        for msg in reversed(input_data.history[-self.config.history_max_messages:]):
            if total_chars + len(msg.content) <= self.config.history_max_chars:
                valid_history.insert(0, msg)
                total_chars += len(msg.content)
            else:
                continue

        history_formatted = format_conversation_history(valid_history)

        try:
            messages = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=f"Lịch sử hội thoại:\n{history_formatted}\n\nCâu hỏi hiện tại:\n{query}"),
            ]
            output = self._structured_llm.invoke(messages)
            latency_ms = (time.perf_counter() - start_time) * 1000.0

            if not isinstance(output, QueryUnderstandingOutput):
                raise TypeError("Structured output không trả về QueryUnderstandingOutput.")

            # Kiểm tra ngưỡng confidence
            if output.confidence < self.config.confidence_threshold:
                fallback_intent = self._resolve_ambiguous_intent()
                return QueryUnderstandingResult(
                    original_query=input_data.current_query,
                    rewritten_query=self._get_fallback_query(input_data.current_query),
                    intent=fallback_intent,
                    confidence=output.confidence,
                    reason=f"Confidence {output.confidence:.2f} < threshold {self.config.confidence_threshold:.2f}.",
                    model=getattr(self.llm_client, "model", "unknown"),
                    status="low_confidence_fallback",
                    latency_ms=latency_ms,
                    fallback=True,
                )

            return QueryUnderstandingResult(
                original_query=input_data.current_query,
                rewritten_query=output.rewritten_query,
                intent=output.intent,
                confidence=output.confidence,
                reason=output.reason,
                model=getattr(self.llm_client, "model", "unknown"),
                status="success",
                latency_ms=latency_ms,
                fallback=False,
            )

        except Exception as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            status = self._classify_error(exc)
            logger.error(f"Query Understanding error ({status}): {exc}", exc_info=True)
            fallback_intent = self._resolve_ambiguous_intent()
            return QueryUnderstandingResult(
                original_query=input_data.current_query,
                rewritten_query=self._get_fallback_query(input_data.current_query),
                intent=fallback_intent,
                confidence=0.0,
                reason="Không thể phân tích câu hỏi do lỗi dịch vụ.",
                model=getattr(self.llm_client, "model", "unknown"),
                status=status,
                latency_ms=latency_ms,
                fallback=True,
            )

