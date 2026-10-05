from pydantic import BaseModel

class ContextAssemblyConfig(BaseModel):
    max_context_tokens: int = 3000       # Giới hạn token tối đa cho context
    chars_per_token: float = 3.5         # Heuristic ước tính: 1 token ≈ 3.5 ký tự tiếng Việt
    chunk_separator: str = "\n\n---\n\n" # Separator giữa các chunk
    include_chunk_id: bool = False        # Có in chunk_id vào context không
