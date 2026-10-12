from dataclasses import dataclass
from typing import Optional

from src.query_understanding.schemas import QueryUnderstandingResult
from src.retrieval.pipeline.retrieval_pipeline import RetrievalResult
from src.context.schemas import AssembledContext
from src.generation.schemas import GenerationResult

@dataclass(frozen=True)
class ApplicationResult:
    conversation_id: str
    original_query: str
    query_understanding: QueryUnderstandingResult
    retrieval: Optional[RetrievalResult]
    context: Optional[AssembledContext]
    generation: GenerationResult
    total_latency_ms: float

    @property
    def answer(self) -> str:
        """Shortcut property lấy trực tiếp câu trả lời từ generation result"""
        return self.generation.answer
