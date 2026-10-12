from dataclasses import dataclass, field

@dataclass(frozen=True)
class AssembledContext:
    context_str: str                                                # Chuỗi context đã format sẵn để nhồi vào prompt của LLM
    chunk_ids: list[str]                                            # Danh sách chunk_id thực sự được dùng trong context_str (theo đúng thứ tự xuất hiện)
    truncated: bool                                                 # True nếu có chunk (gốc hoặc mở rộng) bị bỏ lại do vượt max_context_tokens (ở cấp độ nguyên chunk)
    estimated_tokens: int                                           # Ước tính token bằng heuristic (len / chars_per_token) dùng để kiểm soát ngân sách và log
    original_hit_chunk_ids: list[str] = field(default_factory=list) # Danh sách ID của toàn bộ các hit retrieval gốc ban đầu (kể cả hit bị loại do ngân sách)
    expanded_chunk_ids: list[str] = field(default_factory=list)     # Danh sách ID các child chunks thực sự được bổ sung thành công vào context
    chunk_count_before_expansion: int = 0                           # Số lượng chunk gốc được giữ lại sau Giai đoạn 1 (trước khi bắt đầu mở rộng)
    chunk_count_after_expansion: int = 0                            # Tổng số chunk ứng viên lý thuyết sau khi tìm thấy child points (trước khi lọc ngân sách)

    expansion_complete: bool = True                                 # True nếu toàn bộ child chunks đủ điều kiện đều được thêm (hoặc không cần mở rộng)
    expansion_truncated: bool = False                               # True nếu mở rộng bị dừng giữa chừng do thiếu ngân sách token
    expanded_parent_groups: list[str] = field(default_factory=list) # Danh sách parent groups (source_file::article::clause) được xem xét mở rộng

    @property
    def chunk_count(self) -> int:
        """Số lượng chunk thực tế có mặt trong context_str."""
        return len(self.chunk_ids)

    @property
    def original_chunk_ids(self) -> list[str]:
        """Danh sách chunk gốc thực sự được giữ lại và có mặt trong context_str."""
        expanded_set = set(self.expanded_chunk_ids)
        return [cid for cid in self.chunk_ids if cid not in expanded_set]
