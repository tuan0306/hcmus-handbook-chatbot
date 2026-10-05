import time

from src.llm.client import GroqClient
from langchain_core.messages import HumanMessage,SystemMessage
from .config import IntentConfig
from .prompts import INTENT_ROUTER_SYSTEM_PROMPT
from .schemas import IntentOutputSchema, IntentRoutingResult, IntentType


class IntentRouter:
    """Phân loại query trước khi quyết định có chạy Retrieval hay không."""

    def __init__(self, llm_client: GroqClient, config: IntentConfig):
        self.llm_client = llm_client
        self.config = config
        self._structured_llm = llm_client.with_structured_output(IntentOutputSchema)

    def _validation_result(self, reason: str) -> IntentRoutingResult:
        return IntentRoutingResult(
            intent="AMBIGUOUS",
            confidence=0.0,
            reason=reason,
            model="validation",
            status="validation_error",
            latency_ms=0.0,
            fallback=True,
        )

    def _apply_confidence_policy(self, raw_intent: IntentType, confidence: float) -> IntentType:
        if raw_intent == "AMBIGUOUS":
            return "AMBIGUOUS"
        if confidence >= self.config.confidence_threshold:
            return raw_intent
        return "AMBIGUOUS"

    def route(self, query: str) -> IntentRoutingResult:
        if not isinstance(query, str):
            return self._validation_result("Query phải là chuỗi.")

        query = query.strip()
        if not query:
            return self._validation_result("Query rỗng.")

        if len(query) > self.config.max_query_chars:
            return self._validation_result("Query vượt quá giới hạn độ dài cho phép.")

        if not self.config.enabled:
            return IntentRoutingResult(
                intent="AMBIGUOUS",
                confidence=0.0,
                reason="Intent routing đang bị tắt theo cấu hình.",
                model="disabled",
                status="disabled",
                latency_ms=0.0,
                fallback=True,
            )

        start_time = time.perf_counter()
        try:
            parsed = self._structured_llm.invoke([
                SystemMessage(content=INTENT_ROUTER_SYSTEM_PROMPT),
                HumanMessage(content=query),
            ])
            latency_ms = (time.perf_counter() - start_time) * 1000.0

            if not isinstance(parsed, IntentOutputSchema):
                raise TypeError("Structured output không trả về IntentOutputSchema.")

            return IntentRoutingResult(
                intent=self._apply_confidence_policy(parsed.intent, parsed.confidence),
                confidence=parsed.confidence,
                reason=parsed.reason,
                model=self.llm_client.model,
                status="success",
                latency_ms=latency_ms,
                fallback=False,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return IntentRoutingResult(
                intent="AMBIGUOUS",
                confidence=0.0,
                reason="Intent routing thất bại; cần áp dụng ambiguous policy ở application layer.",
                model=self.llm_client.model,
                status=self._classify_error(exc),
                latency_ms=latency_ms,
                fallback=True,
            )

    @staticmethod
    def _classify_error(exc: Exception) -> str:
        status_code = getattr(exc, "status_code", None)
        if status_code == 429:
            return "rate_limit"
        if isinstance(status_code, int) and status_code >= 500:
            return "server_error"

        text = str(exc).lower()
        if "timeout" in text:
            return "timeout"
        if "rate limit" in text or "too many requests" in text:
            return "rate_limit"
        if "authentication" in text or "unauthorized" in text or "api key" in text:
            return "auth_error"
        if "schema" in text or "structured output" in text or "parsing" in text:
            return "schema_error"
        return "error"