from dataclasses import dataclass

@dataclass(frozen=True)
class AssembledContext:
    context_str: str           # Chuỗi context đã format sẵn để nhồi vào prompt
    chunk_ids: list[str]       # Danh sách chunk_id được dùng
    truncated: bool            # True nếu bị cắt bớt do vượt max_context_tokens
    estimated_tokens: int      # Ước tính token (dùng để log)

    @property
    def chunk_count(self) -> int:
        """Shortcut đếm số lượng chunk"""
        return len(self.chunk_ids)
