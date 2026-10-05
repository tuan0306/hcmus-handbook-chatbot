from dataclasses import dataclass

@dataclass(frozen=True)
class GenerationResult:
    answer: str                # Câu trả lời cuối cùng
    branch: str                # "rag", "direct", "clarification", "fallback"
    model: str                 # Model đã dùng
    status: str                # "success", "error", "timeout", "rate_limit"
    latency_ms: float          # Thời gian sinh câu trả lời
    usage: dict                # Token usage từ API (prompt_tokens, completion_tokens)
    fallback: bool             # True nếu xảy ra fallback
