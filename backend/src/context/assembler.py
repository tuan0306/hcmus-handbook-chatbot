from typing import Optional

from src.retrieval.pipeline.retrieval_pipeline import RetrievalResult

from .config import ContextAssemblyConfig
from .hierarchy_index import ClauseHierarchyIndex
from .schemas import AssembledContext


class ContextAssembler:
    """Xây dựng chuỗi context từ kết quả Retrieval để cung cấp cho Answer Generator.

    Context gồm các khối "[Đoạn n]". Một danh sách (Khoản có điểm con, hoặc Điều có câu dẫn kết thúc bằng ":")
    là một khối liền theo thứ tự văn bản, vì LLM hay đọc sót hoặc ghép nhầm khi các mục nằm rời rạc.
    """

    def __init__(
        self,
        config: ContextAssemblyConfig,
        hierarchy_index: Optional[ClauseHierarchyIndex] = None,
    ):
        self.config = config
        self.hierarchy_index = hierarchy_index

    def assemble(self, retrieval_result: RetrievalResult) -> AssembledContext:
        contents = {hit.chunk_id: hit.content for hit in retrieval_result.hits}
        truncated = False

        # Đoạn tìm được luôn vào trước; đoạn hạng 1 được giữ dù vượt ngân sách.
        kept: list[str] = []
        for chunk_id in contents:
            if kept and not self._fits([*kept, chunk_id], contents):
                truncated = True
                break
            kept.append(chunk_id)

        # Ngân sách còn lại dùng để bù các mục thiếu của những danh sách đã trúng.
        expanded: list[str] = []
        for hit_id in kept:
            for entry in self._list_of(hit_id):
                if entry.chunk_id in kept or entry.chunk_id in expanded:
                    continue
                if not self._fits([*kept, *expanded, entry.chunk_id], contents):
                    truncated = True
                    break
                expanded.append(entry.chunk_id)

        blocks = self._blocks([*kept, *expanded])
        context_str = self._render(blocks, contents)
        return AssembledContext(
            context_str=context_str,
            blocks=blocks,
            truncated=truncated,
            estimated_tokens=self._estimate_tokens(context_str),
            expanded_chunk_ids=expanded,
        )

    def _list_of(self, chunk_id: str):
        if self.hierarchy_index is None or not self.config.sibling_expansion.enabled:
            return []
        return self.hierarchy_index.get_list(chunk_id)

    def _blocks(self, chunk_ids: list[str]) -> list[list[str]]:
        """Gom các đoạn cùng danh sách; khối đứng ở vị trí của đoạn đầu tiên gặp trong chunk_ids."""
        blocks: list[list[str]] = []
        placed: set[str] = set()
        for chunk_id in chunk_ids:
            if chunk_id in placed:
                continue
            block = [e.chunk_id for e in self._list_of(chunk_id) if e.chunk_id in chunk_ids] or [chunk_id]
            blocks.append(block)
            placed.update(block)
        return blocks

    def _render(self, blocks: list[list[str]], contents: dict[str, str]) -> str:
        rendered = []
        for number, block in enumerate(blocks, 1):
            parts = [f"[Đoạn {number}]"]
            for position, chunk_id in enumerate(block):
                entry = self.hierarchy_index.get_entry(chunk_id) if self.hierarchy_index else None
                # Đoạn đầu mang tiêu đề, các đoạn sau chỉ cần nội dung.
                if position > 0:
                    text = entry.raw_content or entry.content
                else:
                    text = contents[chunk_id] if chunk_id in contents else entry.content
                parts.append(self.hierarchy_index.complete_table_header(chunk_id, text) if entry else text)
            rendered.append("\n".join(parts))
        return self.config.chunk_separator.join(rendered)

    def _fits(self, chunk_ids: list[str], contents: dict[str, str]) -> bool:
        text = self._render(self._blocks(chunk_ids), contents)
        return self._estimate_tokens(text) <= self.config.max_context_tokens

    def _estimate_tokens(self, text: str) -> int:
        return int(len(text) / self.config.chars_per_token)
