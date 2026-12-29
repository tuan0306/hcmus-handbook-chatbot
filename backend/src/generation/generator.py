import re
import time
import logging
import traceback
from dataclasses import replace
from typing import Optional, Sequence

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from src.conversation.schemas import Message
from src.llm.client import GroqClient
from src.llm.errors import classify_llm_error
from src.context.schemas import AssembledContext
from .config import AnswerGeneratorConfig
from .schemas import GenerationResult
from .prompts import CITATION_LABEL, RAG_SYSTEM_PROMPT, DIRECT_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

# Dòng cuối do prompt yêu cầu; LLM có thể in đậm, đổi chữ hoa hoặc dùng dấu cách hẹp U+202F.
_CITATION_LINE = re.compile(
    r"(?:^|\n)[ \t*_]*" + CITATION_LABEL.replace(" ", r"\s") + r"[\s*_]*:([^\n]*)\s*$", re.IGNORECASE
)
# Người dùng không thấy các đoạn, nên dẫn chiếu tới số đoạn (kể cả kiểu 【...】 riêng của gpt-oss) phải bỏ đi.
_WORDED_REFERENCE = r"theo\s[^.,;()\n]{0,20}(?:trong|tại|ở)\sđoạn\s\d+"
_INLINE_REFERENCE = re.compile(
    r"[^\S\n]*(?:【[^】]*】|[\[(]Đoạn\s\d[^\])]*[\])]|[–—-]\s*Đoạn\s\d+"
    rf"|\({_WORDED_REFERENCE}\)|(?:[–—-]\s*)?{_WORDED_REFERENCE})",
    re.IGNORECASE,
)


def _split_citations(answer: str) -> tuple[str, Optional[list[int]]]:
    """Tách dòng khai số đoạn đã dùng khỏi câu trả lời; trả None nếu không có dòng đó."""
    match = _CITATION_LINE.search(answer)
    text = _INLINE_REFERENCE.sub("", answer[: match.start()] if match else answer).strip()
    if match is None:
        return text, None
    return text, list(dict.fromkeys(map(int, re.findall(r"\d+", match[1]))))


class AnswerGenerator:
    """Sinh câu trả lời từ LLM với 3 nhánh: RAG, Direct, và Clarification."""
    
    def __init__(self, llm_client: GroqClient, config: AnswerGeneratorConfig):
        self.llm_client = llm_client
        self.config = config

    def failure(self, status: str, branch: str = "fallback", latency_ms: float = 0.0) -> GenerationResult:
        """Câu xin lỗi cố định, kèm status để client biết đây không phải câu trả lời thật."""
        return GenerationResult(
            answer=self.config.fallback_answer,
            branch=branch,
            model=self.llm_client.model,
            status=status,
            latency_ms=latency_ms,
            usage={},
            fallback=True
        )

    def _generate(self, branch: str, system_prompt: str, query: str, history: Sequence[Message]) -> GenerationResult:
        if not self.config.enabled:
            return GenerationResult(
                answer=self.config.fallback_answer, branch=branch, model="disabled",
                status="disabled", latency_ms=0.0, usage={}, fallback=True
            )

        start_time = time.perf_counter()
        try:
            response = self.llm_client.llm.invoke([
                SystemMessage(content=system_prompt),
                *(HumanMessage(content=m.content) if m.role == "user" else AIMessage(content=m.content) for m in history),
                HumanMessage(content=query),
            ])
            if not response.content.strip():
                raise RuntimeError("LLM trả về câu trả lời rỗng.")

            usage = {}
            if hasattr(response, "response_metadata") and "token_usage" in response.response_metadata:
                usage = response.response_metadata["token_usage"]

            return GenerationResult(
                answer=response.content,
                branch=branch,
                model=self.llm_client.model,
                status="success",
                latency_ms=(time.perf_counter() - start_time) * 1000.0,
                usage=usage,
                fallback=False
            )
        except Exception as exc:
            status = classify_llm_error(exc)
            if status == "auth_error":
                raise

            logger.error(f"Generation error in branch {branch}: {str(exc)}\n{traceback.format_exc()}")
            return self.failure(status, branch, (time.perf_counter() - start_time) * 1000.0)

    def generate_rag(self, query: str, assembled_context: AssembledContext) -> GenerationResult:
        system_prompt = RAG_SYSTEM_PROMPT.format(
            context=assembled_context.context_str,
            no_info_answer=self.config.no_info_answer,
            citation_label=CITATION_LABEL,
        )
        result = self._generate("rag", system_prompt, query, history=())
        if result.status != "success":
            return result
        answer, cited_blocks = _split_citations(result.answer)
        if not answer:
            return self.failure("error", "rag", result.latency_ms)
        return replace(result, answer=answer, cited_blocks=cited_blocks)

    def generate_direct(self, query: str, history: Sequence[Message] = ()) -> GenerationResult:
        return self._generate("direct", DIRECT_SYSTEM_PROMPT, query, history)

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
