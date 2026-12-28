from dataclasses import dataclass, field


@dataclass(frozen=True)
class AssembledContext:
    context_str: str                                             # Chuỗi context đã format sẵn để đưa vào prompt của LLM
    blocks: list[list[str]]                                      # blocks[n - 1] là các chunk_id của "[Đoạn n]", theo thứ tự văn bản
    truncated: bool                                              # True nếu có đoạn (gốc hoặc bù) bị bỏ lại do vượt max_context_tokens
    estimated_tokens: int                                        # Ước tính token bằng heuristic (len / chars_per_token)
    expanded_chunk_ids: list[str] = field(default_factory=list)  # Các đoạn được bù thêm cho đủ danh sách

    @property
    def chunk_ids(self) -> list[str]:
        """Mọi chunk có mặt trong context_str, theo đúng thứ tự xuất hiện."""
        return [chunk_id for block in self.blocks for chunk_id in block]

    @property
    def chunk_count(self) -> int:
        return len(self.chunk_ids)
