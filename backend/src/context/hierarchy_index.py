from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


_TABLE_SEPARATOR = re.compile(r"^\|(?: --- \|)+$", re.MULTILINE)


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
    table_group_id: Optional[str] = None


class ClauseHierarchyIndex:
    """
    Index phân cấp cấu trúc văn bản được nạp một lần lúc startup,
    hỗ trợ tra cứu nhanh metadata của chunk và danh sách (Khoản, Điều hoặc văn bản không chia Điều) chứa nó.
    """

    def __init__(self, entries: Iterable[HierarchyEntry]) -> None:
        ordered = sorted(entries, key=lambda entry: entry.chunk_index)
        self._entries_by_id = {entry.chunk_id: entry for entry in ordered}

        articles: dict[tuple, list[HierarchyEntry]] = {}
        clauses: dict[tuple, list[HierarchyEntry]] = {}
        for entry in ordered:
            articles.setdefault(_article_key(entry), []).append(entry)
            if entry.article and entry.clause:
                clauses.setdefault((*_article_key(entry), entry.clause), []).append(entry)

        self._lists_by_id: dict[str, list[HierarchyEntry]] = {}
        # Điều ghi sau để ghi đè Khoản: danh sách cấp Điều đã bao gồm mọi Khoản và điểm của nó.
        for members in clauses.values():
            if any(member.point for member in members):
                self._lists_by_id.update((member.chunk_id, members) for member in members)
        for members in articles.values():
            intro = [member for member in members if not member.clause]
            if len(intro) == len(members):
                continue
            if members[0].article:
                is_list = bool(intro) and _text(intro[-1]).rstrip().endswith(":")
            else:
                # Văn bản ngắn chỉ có Khoản (đối tượng, mức hỗ trợ, thủ tục): tách ra thì không biết mức nào của ai.
                is_list = not any(member.table_group_id for member in members)
            if is_list:
                self._lists_by_id.update((member.chunk_id, members) for member in members)

        self._second_headers: dict[str, str] = {}
        seen_tables: set[str] = set()
        for entry in ordered:
            if entry.table_group_id and entry.table_group_id not in seen_tables:
                seen_tables.add(entry.table_group_id)
                if second_header := _second_table_header(_text(entry)):
                    self._second_headers[entry.table_group_id] = second_header

    @classmethod
    def from_processed_chunks(cls, file_path: Path | str) -> ClauseHierarchyIndex:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file processed chunks: {path}")

        entries: list[HierarchyEntry] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                chunk_id = data.get("chunk_id")
                if not chunk_id:
                    continue

                entries.append(HierarchyEntry(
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
                    table_group_id=data.get("table_group_id"),
                ))
        return cls(entries)

    def get_entry(self, chunk_id: str) -> Optional[HierarchyEntry]:
        """Lấy thông tin phân cấp của chunk theo chunk_id."""
        return self._entries_by_id.get(chunk_id)

    def get_list(self, chunk_id: str) -> list[HierarchyEntry]:
        """Toàn bộ danh sách chứa chunk, theo thứ tự văn bản và gồm cả câu dẫn; rỗng nếu chunk không thuộc danh sách."""
        return self._lists_by_id.get(chunk_id, [])

    def complete_table_header(self, chunk_id: str, text: str) -> str:
        """Bù dòng tiêu đề thứ hai cho các phần sau của bảng bị cắt, vì ingestion chỉ lặp lại dòng đầu."""
        entry = self.get_entry(chunk_id)
        second_header = self._second_headers.get(entry.table_group_id) if entry else None
        if second_header is None or second_header in text:
            return text
        return _TABLE_SEPARATOR.sub(lambda separator: f"{separator[0]}\n{second_header}", text, count=1)


def _second_table_header(text: str) -> Optional[str]:
    """Dòng ngay dưới tiêu đề là tiêu đề phụ khi ô đầu trống và nó đặt tên cho cột còn trống ở dòng trên."""
    lines = [line for line in text.splitlines() if line.startswith("|")]
    if len(lines) < 3:
        return None
    header, row = ([cell.strip() for cell in line.split("|")[1:-1]] for line in (lines[0], lines[2]))
    names_blank_column = any(name and not above for above, name in zip(header, row))
    return lines[2] if not row[0] and names_blank_column else None


def _article_key(entry: HierarchyEntry) -> tuple:
    return entry.source_file, entry.doc_title, entry.chapter, entry.article


def _text(entry: HierarchyEntry) -> str:
    return entry.raw_content or entry.content
