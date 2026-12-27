from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True, slots=True)
class HierarchyEntry:
    chunk_id: str
    source_file: str
    doc_title: Optional[str]
    chapter: Optional[str]
    article: Optional[str]
    clause: Optional[str]
    point: Optional[str]
    chunk_index: int
    content: str
    raw_content: Optional[str] = None
    page_numbers: tuple[int, ...] = ()


class ClauseHierarchyIndex:
    """
    Index phân cấp cấu trúc văn bản được nạp một lần lúc startup,
    hỗ trợ tra cứu nhanh metadata của chunk và các điểm con (sibling points) cùng Khoản.
    """

    def __init__(
        self,
        entries_by_id: dict[str, HierarchyEntry],
        children_by_group: dict[tuple[str, str, str, str], list[HierarchyEntry]],
    ) -> None:
        self._entries_by_id = entries_by_id
        self._children_by_group = children_by_group

    @classmethod
    def from_processed_chunks(cls, file_path: Path | str) -> ClauseHierarchyIndex:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file processed chunks: {path}")

        entries_by_id: dict[str, HierarchyEntry] = {}
        children_by_group: dict[tuple[str, str, str, str], list[HierarchyEntry]] = {}

        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                chunk_id = data.get("chunk_id")
                if not chunk_id:
                    continue

                entry = HierarchyEntry(
                    chunk_id=chunk_id,
                    source_file=data.get("source_file", ""),
                    doc_title=data.get("doc_title"),
                    chapter=data.get("chapter"),
                    article=data.get("article"),
                    clause=data.get("clause"),
                    point=data.get("point"),
                    chunk_index=int(data.get("chunk_index", 0)),
                    content=data.get("content", ""),
                    raw_content=data.get("raw_content"),
                    page_numbers=tuple(data.get("page_numbers") or ()),
                )
                entries_by_id[chunk_id] = entry

                # Chỉ gom vào nhóm con nếu chunk có point (điểm con a, b, c...)
                if entry.article and entry.clause and entry.point:
                    group_key = (
                        entry.source_file,
                        entry.doc_title or "",
                        entry.article,
                        entry.clause,
                    )
                    children_by_group.setdefault(group_key, []).append(entry)

        # Sắp xếp các điểm con theo chunk_index tăng dần để giữ nguyên trật tự văn bản gốc
        for group_key in children_by_group:
            children_by_group[group_key].sort(key=lambda item: item.chunk_index)

        return cls(entries_by_id=entries_by_id, children_by_group=children_by_group)

    def get_entry(self, chunk_id: str) -> Optional[HierarchyEntry]:
        """Lấy thông tin phân cấp của chunk theo chunk_id."""
        return self._entries_by_id.get(chunk_id)

    def get_child_points(self, entry: HierarchyEntry) -> list[HierarchyEntry]:
        """
        Lấy các điểm con (a, b, c...) thuộc cùng Khoản và Điều của văn bản.
        """
        if not entry.article or not entry.clause:
            return []

        group_key = (
            entry.source_file,
            entry.doc_title or "",
            entry.article,
            entry.clause,
        )
        return list(self._children_by_group.get(group_key, []))
