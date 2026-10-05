from src.retrieval.pipeline.retrieval_pipeline import RetrievalResult, PipelineHit
from .schemas import AssembledContext
from .config import ContextAssemblyConfig

class ContextAssembler:
    """Xây dựng chuỗi context từ kết quả Retrieval để cung cấp cho Answer Generator."""

    def __init__(self, config: ContextAssemblyConfig):
        self.config = config

    def _estimate_tokens(self, text: str) -> int:
        return int(len(text) / self.config.chars_per_token)

    def _format_chunk(self, hit: PipelineHit) -> str:
        if self.config.include_chunk_id:
            return f"[Chunk ID: {hit.chunk_id}]\nNội dung: {hit.content}"
        return hit.content

    def assemble(self, retrieval_result: RetrievalResult) -> AssembledContext:
        hits = retrieval_result.hits
        if not hits:
            return AssembledContext(
                context_str="",
                chunk_ids=[],
                truncated=False,
                estimated_tokens=0
            )

        formatted_chunks = []
        chunk_ids = []
        total_estimated_tokens = 0
        truncated = False

        for i, hit in enumerate(hits):
            formatted = self._format_chunk(hit)
            tokens = self._estimate_tokens(formatted)
            
            # Thêm separator token estimate nếu không phải chunk đầu tiên
            sep_tokens = self._estimate_tokens(self.config.chunk_separator) if i > 0 else 0
            
            # Không bao giờ bỏ qua chunk đầu tiên (rank 1 phải luôn có mặt)
            if i == 0:
                formatted_chunks.append(formatted)
                chunk_ids.append(hit.chunk_id)
                total_estimated_tokens += tokens
            else:
                if total_estimated_tokens + tokens + sep_tokens > self.config.max_context_tokens:
                    truncated = True
                    break
                
                formatted_chunks.append(formatted)
                chunk_ids.append(hit.chunk_id)
                total_estimated_tokens += tokens + sep_tokens

        context_str = self.config.chunk_separator.join(formatted_chunks)

        return AssembledContext(
            context_str=context_str,
            chunk_ids=chunk_ids,
            truncated=truncated,
            estimated_tokens=self._estimate_tokens(context_str)
        )
