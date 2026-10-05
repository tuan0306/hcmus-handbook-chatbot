import time
import logging
import traceback
from langchain_core.messages import HumanMessage, SystemMessage
from src.llm.client import GroqClient
from src.context.schemas import AssembledContext
from .config import AnswerGeneratorConfig
from .schemas import GenerationResult
from .prompts import RAG_SYSTEM_PROMPT, DIRECT_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

class AnswerGenerator:
    """Sinh câu trả lời từ LLM với 3 nhánh: RAG, Direct, và Clarification."""
    
    def __init__(self, llm_client: GroqClient, config: AnswerGeneratorConfig):
        self.llm_client = llm_client
        self.config = config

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
        return "error"

    def _handle_error(self, exc: Exception, branch: str, latency_ms: float) -> GenerationResult:
        status = self._classify_error(exc)
        if status == "auth_error":
            raise exc
            
        logger.error(f"Generation error in branch {branch}: {str(exc)}\n{traceback.format_exc()}")
        return GenerationResult(
            answer=self.config.fallback_answer,
            branch=branch,
            model=self.llm_client.model,
            status=status,
            latency_ms=latency_ms,
            usage={},
            fallback=True
        )

    def generate_rag(self, query: str, assembled_context: AssembledContext) -> GenerationResult:
        if not self.config.enabled:
            return GenerationResult(
                answer=self.config.fallback_answer, branch="rag", model="disabled",
                status="disabled", latency_ms=0.0, usage={}, fallback=True
            )

        start_time = time.perf_counter()

        try:
            sys_prompt = RAG_SYSTEM_PROMPT.format(
                context=assembled_context.context_str,
                no_info_answer=self.config.no_info_answer
            )
            messages = [
                SystemMessage(content=sys_prompt),
                HumanMessage(content=query)
            ]
            
            response = self.llm_client.llm.invoke(messages)
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            
            usage = {}
            if hasattr(response, "response_metadata") and "token_usage" in response.response_metadata:
                usage = response.response_metadata["token_usage"]

            return GenerationResult(
                answer=response.content,
                branch="rag",
                model=self.llm_client.model,
                status="success",
                latency_ms=latency_ms,
                usage=usage,
                fallback=False
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return self._handle_error(exc, "rag", latency_ms)

    def generate_direct(self, query: str) -> GenerationResult:
        if not self.config.enabled:
            return GenerationResult(
                answer=self.config.fallback_answer, branch="direct", model="disabled",
                status="disabled", latency_ms=0.0, usage={}, fallback=True
            )

        start_time = time.perf_counter()
        try:
            sys_prompt = DIRECT_SYSTEM_PROMPT
            messages = [
                SystemMessage(content=sys_prompt),
                HumanMessage(content=query)
            ]
            
            response = self.llm_client.llm.invoke(messages)
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            
            usage = {}
            if hasattr(response, "response_metadata") and "token_usage" in response.response_metadata:
                usage = response.response_metadata["token_usage"]

            return GenerationResult(
                answer=response.content,
                branch="direct",
                model=self.llm_client.model,
                status="success",
                latency_ms=latency_ms,
                usage=usage,
                fallback=False
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return self._handle_error(exc, "direct", latency_ms)

    def clarify(self) -> GenerationResult:
        # Nhánh Ambiguous: Trả về template trực tiếp, không gọi LLM
        return GenerationResult(
            answer=self.config.clarification_template,
            branch="clarification",
            model="none",
            status="success",
            latency_ms=0.0,
            usage={},
            fallback=False
        )
