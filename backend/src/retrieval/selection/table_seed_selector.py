from dataclasses import dataclass
from typing import Optional, Sequence
import re

from src.retrieval.dense.dense_retriever import RetrievedChunk
from src.retrieval.detection.table_detector import TableDetectionResult


@dataclass(frozen=True, slots=True)
class TableSeedSelectionConfig:
    max_seed_groups: int = 3

    def __post_init__(self) -> None:
        """Kiểm tra và đảm bảo các giá trị cấu hình hợp lệ sau khi khởi tạo."""
        if self.max_seed_groups <= 0:
            raise ValueError("max_seed_groups phải lớn hơn 0.")


@dataclass(frozen=True, slots=True)
class TableSeedEvidence:
    group_id: str
    best_rank: int
    candidate_count: int
    rank_mass: float
    detector_supported: bool
    metadata_support: bool
    lexical_support: bool


@dataclass(frozen=True, slots=True)
class TableSeed:
    chunk_id: str
    rank: int
    score: float
    table_group_id: str
    table_part_index: Optional[int]
    table_part_count: Optional[int]
    is_table: bool
    is_table_continuation: bool
    chunk: RetrievedChunk


@dataclass(frozen=True, slots=True)
class TableSeedSelectionResult:
    selected_seeds: tuple[TableSeed, ...]
    selected_group_ids: tuple[str, ...]
    eligible_table_candidate_count: int
    eligible_group_count: int
    ranked_group_ids: tuple[str, ...]
    ranked_group_evidence: tuple[TableSeedEvidence, ...]
    skipped_no_group: tuple[str, ...]  # chunk_ids bị skip vì không có group
    skipped_by_seed_group_budget: tuple[str, ...]  # group_ids bị skip do quá budget
    reason: str


class TableSeedSelector:
    # Các token quá phổ biến trong truy vấn học vụ không đủ mạnh để
    # chứng minh rằng một logical table group thực sự phù hợp.
    _GENERIC_TABLE_TOKENS = frozenset(
        {
            "sinh", "viên", "trường", "học", "họcphần", "kỳ",
            "ngành", "chương", "trình", "điểm", "loại", "mức",
            "kết", "quả", "bao", "nhiêu", "nào", "gì", "này",
            "được", "cần", "phải",
        }
    )

    def __init__(self, config: Optional[TableSeedSelectionConfig] = None):
        """Khởi tạo TableSeedSelector với cấu hình cho trước."""
        self.config = config or TableSeedSelectionConfig()

    @staticmethod
    def _normalize_text(text: str) -> set[str]:
        """Chuẩn hóa văn bản bằng cách chuyển thành chữ thường và tách từ."""
        if not text:
            return set()
        return set(re.findall(r"\w+", text.lower(), flags=re.UNICODE))

    def _has_lexical_evidence(self, query: str, chunks: Sequence[RetrievedChunk]) -> bool:
        """Kiểm tra sự trùng khớp từ vựng giữa truy vấn và tiêu đề hoặc tên cột của các bảng."""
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
            if any(len(token) >= 5 for token in overlap):
                return True
        return False

    def select(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        detection: TableDetectionResult,
    ) -> TableSeedSelectionResult:
        """Lựa chọn các seed đại diện cho từng nhóm bảng để truyền vào bộ mở rộng."""
        
        if not detection.is_table_related:
            return self._empty_result("detector_not_table_related")
            
        eligible_chunks: list[RetrievedChunk] = []
        skipped_no_group: list[str] = []
        seen_chunk_ids: set[str] = set()
        
        for chunk in candidates:
            if chunk.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk.chunk_id)

            if chunk.is_table or chunk.is_table_continuation:
                if chunk.table_group_id is None:
                    skipped_no_group.append(chunk.chunk_id)
                else:
                    eligible_chunks.append(chunk)

        if not eligible_chunks:
            return self._empty_result(
                "no_valid_table_seed", 
                skipped_no_group=tuple(skipped_no_group)
            )

        groups: dict[str, list[RetrievedChunk]] = {}
        for chunk in eligible_chunks:
            # chunk.table_group_id is guaranteed to be str here
            assert chunk.table_group_id is not None
            groups.setdefault(chunk.table_group_id, []).append(chunk)

        group_evidences: list[TableSeedEvidence] = []
        for group_id, chunks in groups.items():
            best_rank = min(c.rank for c in chunks)
            rank_mass = sum(1.0 / c.rank for c in chunks)
            metadata_support = any(bool(c.table_title) or bool(c.table_columns) for c in chunks)
            lexical_support = self._has_lexical_evidence(query, chunks)
            detector_supported = (group_id == detection.evidence.top_table_group_id)

            evidence = TableSeedEvidence(
                group_id=group_id,
                best_rank=best_rank,
                candidate_count=len(chunks),
                rank_mass=rank_mass,
                detector_supported=detector_supported,
                metadata_support=metadata_support,
                lexical_support=lexical_support,
            )
            group_evidences.append(evidence)

        # Ranking groups
        # Tiêu chí:
        # 1. detector_supported (True > False)
        # 2. best_rank (nhỏ hơn thì tốt hơn)
        # 3. rank_mass (lớn hơn thì tốt hơn)
        # 4. candidate_count (lớn hơn thì tốt hơn)
        # 5. metadata_support (True > False)
        # 6. lexical_support (True > False)
        # 7. group_id (alphabetic để tie-break)
        
        group_evidences.sort(
            key=lambda e: (
                not e.detector_supported,
                e.best_rank,
                -e.rank_mass,
                -e.candidate_count,
                not e.metadata_support,
                not e.lexical_support,
                e.group_id
            )
        )
        
        ranked_group_ids = tuple(e.group_id for e in group_evidences)
        
        selected_groups = group_evidences[:self.config.max_seed_groups]
        skipped_by_budget = [e.group_id for e in group_evidences[self.config.max_seed_groups:]]
        
        selected_seeds: list[TableSeed] = []
        selected_group_ids: list[str] = []
        
        for group_ev in selected_groups:
            chunks = groups[group_ev.group_id]
            
            # Chọn 1 representative seed
            # 1. rank nhỏ hơn
            # 2. metadata đầy đủ hơn (có title và columns)
            # 3. table_part_index nhỏ hơn
            # 4. chunk_index nhỏ hơn
            # 5. chunk_id ổn định
            
            def seed_key(c: RetrievedChunk):
                has_meta = bool(c.table_title) and bool(c.table_columns)
                part_idx = c.table_part_index if c.table_part_index is not None else float('inf')
                return (
                    c.rank,
                    not has_meta,
                    part_idx,
                    c.chunk_index,
                    c.chunk_id
                )
                
            best_chunk = min(chunks, key=seed_key)
            
            seed = TableSeed(
                chunk_id=best_chunk.chunk_id,
                rank=best_chunk.rank,
                score=best_chunk.score,
                table_group_id=best_chunk.table_group_id, # type: ignore
                table_part_index=best_chunk.table_part_index,
                table_part_count=best_chunk.table_part_count,
                is_table=best_chunk.is_table,
                is_table_continuation=best_chunk.is_table_continuation,
                chunk=best_chunk
            )
            
            selected_seeds.append(seed)
            selected_group_ids.append(group_ev.group_id)

        if not selected_seeds:
            return self._empty_result(
                "no_valid_table_seed",
                skipped_no_group=tuple(skipped_no_group)
            )

        reason = "top_detector_group_with_multiple_high_rank_table_parts" if selected_groups[0].candidate_count > 1 else "valid_seed_selected"
        
        return TableSeedSelectionResult(
            selected_seeds=tuple(selected_seeds),
            selected_group_ids=tuple(selected_group_ids),
            eligible_table_candidate_count=len(eligible_chunks),
            eligible_group_count=len(groups),
            ranked_group_ids=ranked_group_ids,
            ranked_group_evidence=tuple(group_evidences),
            skipped_no_group=tuple(skipped_no_group),
            skipped_by_seed_group_budget=tuple(skipped_by_budget),
            reason=reason
        )

    def _empty_result(
        self, 
        reason: str, 
        skipped_no_group: tuple[str, ...] = ()
    ) -> TableSeedSelectionResult:
        """Khởi tạo một kết quả rỗng (không chọn được seed nào)."""
        return TableSeedSelectionResult(
            selected_seeds=(),
            selected_group_ids=(),
            eligible_table_candidate_count=0,
            eligible_group_count=0,
            ranked_group_ids=(),
            ranked_group_evidence=(),
            skipped_no_group=skipped_no_group,
            skipped_by_seed_group_budget=(),
            reason=reason
        )
