from typing import Optional
from src.retrieval.pipeline.retrieval_pipeline import RetrievalResult, PipelineHit
from .schemas import AssembledContext
from .config import ContextAssemblyConfig
from .hierarchy_index import ClauseHierarchyIndex, HierarchyEntry


class ContextAssembler:
    """Xây dựng chuỗi context từ kết quả Retrieval để cung cấp cho Answer Generator."""

    def __init__(
        self,
        config: ContextAssemblyConfig,
        hierarchy_index: Optional[ClauseHierarchyIndex] = None,
    ):
        self.config = config
        self.hierarchy_index = hierarchy_index

    def _estimate_tokens(self, text: str) -> int:
        return int(len(text) / self.config.chars_per_token)

    def _format_chunk(self, hit: PipelineHit) -> str:
        if self.config.include_chunk_id:
            return f"[Chunk ID: {hit.chunk_id}]\nNội dung: {hit.content}"
        return hit.content

    def _format_expanded_chunk(self, entry: HierarchyEntry) -> str:
        text = entry.raw_content if entry.raw_content else entry.content
        if self.config.include_chunk_id:
            return f"[Chunk ID: {entry.chunk_id} (bổ sung)]\nNội dung: {text}"
        return text

    def _is_list_intro_trigger(self, content: str) -> bool:
        if not self.config.sibling_expansion.enabled:
            return False
        clean_content = " ".join(content.lower().split())
        return any(
            phrase.lower() in clean_content
            for phrase in self.config.sibling_expansion.trigger_phrases
        )

    def assemble(self, retrieval_result: RetrievalResult) -> AssembledContext:
        hits = retrieval_result.hits
        if not hits:
            return AssembledContext(
                context_str="",
                chunk_ids=[],
                truncated=False,
                estimated_tokens=0,
                original_hit_chunk_ids=[],
                expanded_chunk_ids=[],
                chunk_count_before_expansion=0,
                chunk_count_after_expansion=0,
                expansion_complete=True,
                expansion_truncated=False,
                expanded_parent_groups=[],
            )

        original_hit_chunk_ids = [hit.chunk_id for hit in hits]
        retrieval_chunk_ids_set = set(original_hit_chunk_ids)

        sep_len = len(self.config.chunk_separator)

        # ---------------------------------------------------------
        # Giai đoạn 1: Đưa các chunk gốc vào context trước
        # Ưu tiên bảo toàn các chunk gốc theo thứ tự rank hiện có.
        # Không để bất kỳ child chunk nào chiếm ngân sách trước.
        # ---------------------------------------------------------
        kept_original_hits: list[PipelineHit] = []
        kept_original_formatted: list[str] = []
        seen_original_ids: set[str] = set()

        current_chars = 0
        original_truncated = False

        for hit in hits:
            if hit.chunk_id in seen_original_ids:
                continue

            formatted = self._format_chunk(hit)
            chunk_len = len(formatted)

            if not kept_original_hits:
                # Rank 1 luôn luôn có mặt
                kept_original_hits.append(hit)
                kept_original_formatted.append(formatted)
                seen_original_ids.add(hit.chunk_id)
                current_chars = chunk_len
            else:
                new_chars = current_chars + sep_len + chunk_len
                new_tokens = int(new_chars / self.config.chars_per_token)
                if new_tokens > self.config.max_context_tokens:
                    original_truncated = True
                    break

                kept_original_hits.append(hit)
                kept_original_formatted.append(formatted)
                seen_original_ids.add(hit.chunk_id)
                current_chars = new_chars

        chunk_count_before_expansion = len(kept_original_hits)

        # ---------------------------------------------------------
        # Giai đoạn 2: Mở rộng bằng ngân sách còn dư
        # Duyệt các chunk gốc được giữ lại theo thứ tự rank.
        # Chỉ xét mở rộng nếu thỏa điều kiện trigger.
        # ---------------------------------------------------------
        expanded_children_by_parent: dict[str, list[tuple[str, str]]] = {
            hit.chunk_id: [] for hit in kept_original_hits
        }
        all_expanded_chunk_ids: list[str] = []
        expanded_parent_groups: list[str] = []
        total_potential_children = 0

        expansion_triggered = False
        expansion_truncated = False

        can_expand = (
            self.config.sibling_expansion.enabled
            and self.hierarchy_index is not None
        )

        if can_expand:
            for hit in kept_original_hits:
                entry = self.hierarchy_index.get_entry(hit.chunk_id)
                if not (entry and entry.article and entry.clause):
                    continue

                check_text = entry.content or hit.content
                if not self._is_list_intro_trigger(check_text):
                    continue

                expansion_triggered = True
                group_id = (
                    f"{entry.source_file}::{entry.article}::{entry.clause}"
                    if entry.source_file
                    else f"{entry.article}::{entry.clause}"
                )
                if group_id not in expanded_parent_groups:
                    expanded_parent_groups.append(group_id)

                child_points = self.hierarchy_index.get_child_points(entry)
                eligible_children = [
                    child
                    for child in child_points
                    if child.chunk_id not in retrieval_chunk_ids_set
                    and child.chunk_id not in all_expanded_chunk_ids
                ]
                total_potential_children += len(eligible_children)

                for child in eligible_children:
                    formatted_child = self._format_expanded_chunk(child)
                    child_len = len(formatted_child)

                    new_chars = current_chars + sep_len + child_len
                    new_tokens = int(new_chars / self.config.chars_per_token)

                    if new_tokens <= self.config.max_context_tokens:
                        expanded_children_by_parent[hit.chunk_id].append((
                            child.chunk_id,
                            formatted_child,
                        ))
                        all_expanded_chunk_ids.append(child.chunk_id)
                        current_chars = new_chars
                    else:
                        expansion_truncated = True
                        break

        # Xác định trạng thái expansion completeness
        if expansion_triggered:
            expansion_complete = len(all_expanded_chunk_ids) == total_potential_children
            expansion_truncated = len(all_expanded_chunk_ids) < total_potential_children
        else:
            expansion_complete = True
            expansion_truncated = False

        # Tổng hợp các chunk vào context_str
        final_items: list[tuple[str, str]] = []
        for hit, formatted_hit in zip(kept_original_hits, kept_original_formatted):
            final_items.append((hit.chunk_id, formatted_hit))
            for child_id, formatted_child in expanded_children_by_parent.get(hit.chunk_id, []):
                final_items.append((child_id, formatted_child))

        chunk_ids = [item[0] for item in final_items]
        formatted_chunks = [item[1] for item in final_items]
        context_str = self.config.chunk_separator.join(formatted_chunks)

        chunk_count_after_expansion = (chunk_count_before_expansion + total_potential_children)
        overall_truncated = original_truncated or expansion_truncated

        return AssembledContext(
            context_str=context_str,
            chunk_ids=chunk_ids,
            truncated=overall_truncated,
            estimated_tokens=self._estimate_tokens(context_str),
            original_hit_chunk_ids=original_hit_chunk_ids,
            expanded_chunk_ids=all_expanded_chunk_ids,
            chunk_count_before_expansion=chunk_count_before_expansion,
            chunk_count_after_expansion=chunk_count_after_expansion,
            expansion_complete=expansion_complete,
            expansion_truncated=expansion_truncated,
            expanded_parent_groups=expanded_parent_groups,
        )


