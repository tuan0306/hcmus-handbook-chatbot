from dataclasses import dataclass
from typing import Optional, Sequence
import re

from src.retrieval.dense.dense_retriever import RetrievedChunk


@dataclass(frozen=True, slots=True)
class TableDetectionEvidence:
    best_table_rank: Optional[int]
    table_ratio_5: float
    table_ratio_10: float
    table_ratio_20: float
    table_ratio_30: float
    table_rank_mass: float
    top_table_group_id: Optional[str]
    top_table_group_count: int
    top_table_group_rank_mass: float
    table_group_count: int
    metadata_richness: bool
    lexical_evidence: bool
    threshold: float
    reason: str


@dataclass(frozen=True, slots=True)
class TableDetectionResult:
    is_table_related: bool
    confidence: float
    candidate_group_ids: tuple[str, ...]
    evidence: TableDetectionEvidence


@dataclass(frozen=True, slots=True)
class TableDetectionConfig:
    min_rank_mass_threshold: float = 0.55
    lexical_boost: float = 0.10
    metadata_boost: float = 0.05
    max_k: int = 30

    def __post_init__(self) -> None:
        """Kiểm tra và đảm bảo các giá trị cấu hình hợp lệ sau khi khởi tạo."""
        if not 0.0 < self.min_rank_mass_threshold <= 1.0:
            raise ValueError("min_rank_mass_threshold phải nằm trong (0, 1].")
        if self.lexical_boost < 0.0:
            raise ValueError("lexical_boost không được âm.")
        if self.metadata_boost < 0.0:
            raise ValueError("metadata_boost không được âm.")
        if self.max_k <= 0:
            raise ValueError("max_k phải lớn hơn 0.")


class TableDetector:
    # Các từ quá phổ biến trong câu hỏi học vụ, không đủ mạnh để chứng minh
    # rằng câu hỏi thực sự đang hỏi dữ liệu dạng bảng.
    _GENERIC_TABLE_TOKENS = frozenset(
        {
            "sinh",
            "viên",
            "trường",
            "học",
            "họcphần",
            "kỳ",
            "ngành",
            "chương",
            "trình",
            "điểm",
            "loại",
            "mức",
            "kết",
            "quả",
            "bao",
            "nhiêu",
            "nào",
            "gì",
            "này",
            "được",
            "cần",
            "phải",
        }
    )

    def __init__(self, config: Optional[TableDetectionConfig] = None):
        """Khởi tạo TableDetector với cấu hình cho trước."""
        self.config = config or TableDetectionConfig()

    @staticmethod
    def _normalize_text(text: str) -> set[str]:
        """Chuẩn hóa văn bản bằng cách chuyển thành chữ thường và tách từ."""
        if not text:
            return set()
        return set(re.findall(r"\w+", text.lower(), flags=re.UNICODE))

    @staticmethod
    def _is_table_chunk(chunk: RetrievedChunk) -> bool:
        """Kiểm tra xem một chunk có phải là dữ liệu bảng hoặc phần tiếp theo của bảng hay không."""
        return bool(chunk.is_table or chunk.is_table_continuation)

    def detect(self, query: str, candidates: Sequence[RetrievedChunk]) -> TableDetectionResult:
        """Phân tích và quyết định xem truy vấn có cần xử lý dưới dạng bảng hay không, 
        dựa trên danh sách các ứng viên kết quả truy xuất hiện tại.
        """
        
        if not candidates:
            return self._empty_result("no_candidates")

        top_k = sorted(candidates, key=lambda chunk: chunk.rank)[: self.config.max_k]
        table_chunks = [chunk for chunk in top_k if self._is_table_chunk(chunk)]
        table_ratios = self._calculate_table_ratios(top_k)

        if not table_chunks:
            return TableDetectionResult(
                is_table_related=False,
                confidence=0.0,
                candidate_group_ids=(),
                evidence=TableDetectionEvidence(
                    best_table_rank=None,
                    table_ratio_5=table_ratios[5],
                    table_ratio_10=table_ratios[10],
                    table_ratio_20=table_ratios[20],
                    table_ratio_30=table_ratios[30],
                    table_rank_mass=0.0,
                    top_table_group_id=None,
                    top_table_group_count=0,
                    top_table_group_rank_mass=0.0,
                    table_group_count=0,
                    metadata_richness=False,
                    lexical_evidence=False,
                    threshold=self.config.min_rank_mass_threshold,
                    reason="no_table_candidates",
                ),
            )

        best_table_rank = min(chunk.rank for chunk in table_chunks)
        table_rank_mass = sum(1.0 / chunk.rank for chunk in table_chunks)

        groups: dict[str, list[RetrievedChunk]] = {}
        for chunk in table_chunks:
            if chunk.table_group_id is None:
                continue
            groups.setdefault(chunk.table_group_id, []).append(chunk)

        top_group_id: Optional[str] = None
        top_group_mass = 0.0
        top_group_count = 0
        top_group_chunks: list[RetrievedChunk] = []
        for group_id, chunks in groups.items():
            mass = sum(1.0 / chunk.rank for chunk in chunks)
            if mass > top_group_mass:
                top_group_id = group_id
                top_group_mass = mass
                top_group_count = len(chunks)
                top_group_chunks = chunks

        table_group_count = len(groups)
        metadata_richness = self._has_rich_metadata(top_group_chunks)
        lexical_evidence = self._has_lexical_evidence(query, top_group_chunks)

        # Ưu tiên mức độ tập trung theo nhóm (group concentration) khi có dữ liệu metadata của nhóm.
        # Nếu tất cả các candidate bảng đều không thuộc nhóm nào, ta sử dụng tổng trọng số rank của tất cả các ứng viên bảng.
        base_evidence = top_group_mass if groups else table_rank_mass

        # Rank cao chỉ cho biết bảng được truy xuất tốt, chưa đủ để kết luận
        # câu hỏi có ý định hỏi dữ liệu dạng bảng. Khi thiếu lexical evidence,
        # giảm ảnh hưởng của một bảng đơn lẻ hoặc một nhóm bảng tập trung mạnh.
        if not lexical_evidence:
            if best_table_rank == 1 and top_group_count <= 1:
                base_evidence = min(base_evidence, 0.45)
            elif top_group_count > 1:
                base_evidence *= 0.60

        confidence = base_evidence
        if lexical_evidence:
            confidence += self.config.lexical_boost
        if metadata_richness:
            confidence += self.config.metadata_boost
        confidence = min(max(confidence, 0.0), 1.0)

        is_table_related = confidence >= self.config.min_rank_mass_threshold
        reason = self._build_reason(
            is_table_related=is_table_related,
            best_table_rank=best_table_rank,
            top_group_count=top_group_count,
            top_group_id=top_group_id,
            table_group_count=table_group_count,
            lexical_evidence=lexical_evidence,
            metadata_richness=metadata_richness,
        )

        candidate_group_ids = (top_group_id,) if top_group_id is not None else ()
        evidence = TableDetectionEvidence(
            best_table_rank=best_table_rank,
            table_ratio_5=table_ratios[5],
            table_ratio_10=table_ratios[10],
            table_ratio_20=table_ratios[20],
            table_ratio_30=table_ratios[30],
            table_rank_mass=table_rank_mass,
            top_table_group_id=top_group_id,
            top_table_group_count=top_group_count,
            top_table_group_rank_mass=top_group_mass,
            table_group_count=table_group_count,
            metadata_richness=metadata_richness,
            lexical_evidence=lexical_evidence,
            threshold=self.config.min_rank_mass_threshold,
            reason=reason,
        )

        return TableDetectionResult(
            is_table_related=is_table_related,
            confidence=confidence,
            candidate_group_ids=candidate_group_ids,
            evidence=evidence,
        )

    def _calculate_table_ratios(self, candidates: Sequence[RetrievedChunk]) -> dict[int, float]:
        """Tính toán tỷ lệ các chunk liên quan đến bảng trong top 5, 10, 20 và 30."""
        ratios: dict[int, float] = {}
        for k in (5, 10, 20, 30):
            window = candidates[:k]
            if not window:
                ratios[k] = 0.0
                continue
            ratios[k] = sum(self._is_table_chunk(c) for c in window) / len(window)
        return ratios

    def _has_rich_metadata(self, chunks: Sequence[RetrievedChunk]) -> bool:
        """Kiểm tra xem nhóm chunk ứng viên bảng có chứa metadata phong phú (tiêu đề, cột, số lượng phần) hay không."""
        return any(
            bool(c.table_title)
            and bool(c.table_columns)
            and c.table_part_index is not None
            and c.table_part_count is not None
            for c in chunks
        )

    def _has_lexical_evidence(self, query: str, chunks: Sequence[RetrievedChunk]) -> bool:
        """Kiểm tra lexical overlap có ý nghĩa giữa truy vấn và metadata của bảng.

        Chỉ các token mang thông tin mới được dùng làm bằng chứng. Một token
        quá phổ biến như "điểm", "sinh viên" hoặc "trường" không đủ mạnh để
        cộng điểm cho một bảng chỉ vì truy vấn và metadata cùng nói về học vụ.
        """
        query_tokens = self._normalize_text(query)
        if not query_tokens:
            return False

        meaningful_query_tokens = query_tokens - self._GENERIC_TABLE_TOKENS
        if not meaningful_query_tokens:
            return False

        for chunk in chunks:
            table_tokens = set()
            if chunk.table_title:
                table_tokens.update(self._normalize_text(chunk.table_title))
            for column in chunk.table_columns or ():
                table_tokens.update(self._normalize_text(column))

            overlap = meaningful_query_tokens.intersection(table_tokens)
            if len(overlap) >= 2:
                return True

            # Một token chuyên biệt (ví dụ IELTS, VSTEP) vẫn có thể là bằng chứng
            # mạnh dù chỉ xuất hiện một lần.
            if any(len(token) >= 5 for token in overlap):
                return True

        return False

    def _build_reason(
        self,
        *,
        is_table_related: bool,
        best_table_rank: int,
        top_group_count: int,
        top_group_id: Optional[str],
        table_group_count: int,
        lexical_evidence: bool,
        metadata_richness: bool,
    ) -> str:
        """Xây dựng chuỗi lý do giải thích cho quyết định của hệ thống nhận diện bảng."""
        if not is_table_related:
            return "table_candidates_scattered_across_groups" if table_group_count > 1 else "weak_table_evidence"
        if top_group_id is not None and top_group_count > 1:
            return "multiple_table_parts_same_group_in_top"
        if best_table_rank == 1:
            return "top_rank_is_table"
        if lexical_evidence or metadata_richness:
            return "table_evidence_with_metadata_or_lexical_overlap"
        return "strong_table_rank_mass"

    def _empty_result(self, reason: str) -> TableDetectionResult:
        """Khởi tạo một kết quả mặc định (không tìm thấy bảng) với lý do tương ứng."""
        return TableDetectionResult(
            is_table_related=False,
            confidence=0.0,
            candidate_group_ids=(),
            evidence=TableDetectionEvidence(
                best_table_rank=None,
                table_ratio_5=0.0,
                table_ratio_10=0.0,
                table_ratio_20=0.0,
                table_ratio_30=0.0,
                table_rank_mass=0.0,
                top_table_group_id=None,
                top_table_group_count=0,
                top_table_group_rank_mass=0.0,
                table_group_count=0,
                metadata_richness=False,
                lexical_evidence=False,
                threshold=self.config.min_rank_mass_threshold,
                reason=reason,
            ),
        )
