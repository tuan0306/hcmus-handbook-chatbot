from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re
from typing import Iterable, Optional, Union
from uuid import NAMESPACE_URL, uuid5

from src.ingestion.contact_filter import ContactFilter
from src.ingestion.pdf_parser import PDFParser, RichBlock
from src.ingestion.schema import Chunk
from src.ingestion.state_machine import AdaptiveStateMachine, DocumentState
from src.ingestion.table_extractor import BBox, TableExtractor
from src.ingestion.zone_detector import ZoneDetector, ZoneType

@dataclass(frozen=True)
class TextSegment:
    # Một phần body text gắn với đúng một trang nguồn
    text: str
    page_num: int

@dataclass(frozen=True)
class TextSlice:
    # Một đoạn kết quả sau khi splitter cắt văn bản
    text: str
    start: int
    end: int

@dataclass(frozen=True)
class SegmentSpan:
    # Vị trí của một TextSegment trong chuỗi body đã ghép
    start: int
    end: int
    page_num: int

@dataclass(frozen=True)
class PendingContactEntry:
    # Một block đang được xem xét để đưa vào Contact Card
    block: RichBlock
    state: DocumentState
    body_text:str
    zone:ZoneType

@dataclass(frozen=True)
class BlockEvent:
    y0:float
    block:RichBlock

@dataclass(frozen=True)
class CaptionEvent:
    y0:float
    block:RichBlock

@dataclass(frozen=True)
class TableEvent:
    y0:float
    markdown:str
    bbox:BBox
    caption:str=""

@dataclass(frozen=True)
class TableGroupContext:
    group_id: str
    title: str
    columns: tuple[str, ...]
    last_page_num: int
    part_index: int
    last_bbox: BBox
    last_page_height: float
    state_identity: tuple[Optional[str], ...]

PageEvent=Union[BlockEvent,CaptionEvent,TableEvent]

class DeterministicTextSplitter:
    PARAGRAPH_SEPARATORS=("\n\n","\r\n\r\n")
    SENTENCE_ENDINGS=(". ", "? ", "! ", "… ")
    SOFT_ENDINGS=("; ", ": ", "\n", " ")

    def __init__(self,min_chars=700,max_chars=1000,overlap_chars=120):
        if min_chars < 1:
            raise ValueError("min_chars phải lớn hơn hoặc bằng 1")

        if max_chars < min_chars:
            raise ValueError("max_chars phải lớn hơn hoặc bằng min_chars")

        if overlap_chars < 0:
            raise ValueError("overlap_chars không được là số âm")

        if overlap_chars >= max_chars:
            raise ValueError("overlap_chars phải nhỏ hơn max_chars")
        
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
    
    @staticmethod
    def _trim_bounds(text:str,start:int,end:int):
        # Loại khoảng trắng ở hai đầu nhưng vẫn bảo toàn offset thật.
        while start<end and text[start].isspace():
            start+=1
        while start<end and text[end-1].isspace():
            end-=1
        return start,end
    
    @staticmethod
    def _find_last_separator(text,separators: Iterable[str],search_start:int,search_end:int):
        # Tìm vị trí kết thúc của separator xuất hiện cuối cùng trong khoảng
        best_end:Optional[int]=None

        for separator in separators:
            position=text.rfind(separator,search_start,search_end)
            if position==-1:
                continue
            candidate_end=position+len(separator)
            if best_end is None or candidate_end>best_end:
                best_end=candidate_end
        
        return best_end
    
    def _choose_split_end(self,text,start:int,hard_end:int):
        # Chọn điểm ngắt tốt nhất không vượt hard_end
        if hard_end>=len(text):
            return len(text)
        
        preferred_start=min(hard_end,start+self.min_chars)
        separator_groups = (
            self.PARAGRAPH_SEPARATORS,
            self.SENTENCE_ENDINGS,
            self.SOFT_ENDINGS
        )

        for separators in separator_groups:
            candidate=self._find_last_separator(
                text=text,
                separators=separators,
                search_start=preferred_start,
                search_end=hard_end,
            )
            if candidate is not None and candidate>start:
                return candidate
        
        # Nếu không tìm thấy biên sau min_chars, cho phép tìm trong toàn bộ
        candidate=self._find_last_separator(text,self.SOFT_ENDINGS,search_start=start+1,search_end=hard_end)
        if candidate is not None and candidate>start:
            return candidate
        
        return hard_end
    
    def split(self,text:str):
        if text is None:
            raise ValueError("text không được là None")
        
        if not text.strip():
            return []
        
        slices:list[TextSlice]=[]
        start=0
        text_length=len(text)

        while start<text_length:
            hard_end=min(start+self.max_chars,text_length)
            split_end=self._choose_split_end(text,start=start,hard_end=hard_end)
            if split_end<=start:
                split_end=hard_end
            
            clean_start,clean_end=self._trim_bounds(text,start,split_end)
            if clean_start<clean_end:
                slices.append(
                    TextSlice(
                        text=text[clean_start:clean_end],
                        start=clean_start,
                        end=clean_end,
                    )
                )

            if split_end>=text_length:
                break

            next_start=split_end-self.overlap_chars
            if self.overlap_chars>0 and next_start>start:
                # Lùi tối đa 40 ký tự về whitespace gần nhất
                boundary_search_start=max(start+1,next_start-40)
                boundary=max(
                    text.rfind(" ",boundary_search_start,next_start+1),
                    text.rfind("\n",boundary_search_start,next_start+1),
                    text.rfind("\t",boundary_search_start,next_start+1),
                )
                if boundary>=boundary_search_start:
                    next_start=boundary+1
            if next_start<=start:
                next_start=split_end

            start=next_start
        
        return slices
    

class IngestionPipeline:
    TABLE_CAPTION_MAX_GAP = 45.0
    TABLE_CAPTION_MAX_BLOCKS = 2
    TABLE_CAPTION_PATTERN = re.compile(
        r"^(?:bảng(?:\s+\d+(?:\.\d+)*)?|\d+(?:\.\d+)*[.)])\s+",
        re.IGNORECASE | re.UNICODE,
    )
    NON_DESCRIPTIVE_TABLE_TITLE_PATTERN=re.compile(
        r"^(?:[a-zđ]|\d+)[.)]$",
        re.IGNORECASE|re.UNICODE,
    )
    NON_CONTENT_LABEL_PATTERN=re.compile(
        r"^TRÍCH\s+LƯỢC$",
        re.IGNORECASE|re.UNICODE,
    )

    def __init__(self,pdf_path,min_chunk_chars:int=700,max_chunk_chars:int=1000,overlap_chars:int=120,
    parser: Optional[PDFParser] = None,
    zone_detector: Optional[ZoneDetector] = None,
    state_machine: Optional[AdaptiveStateMachine] = None,
    contact_filter: Optional[ContactFilter] = None,
    table_extractor: Optional[TableExtractor] = None,
    excluded_pages: Optional[dict[int,str]] = None,
    page_texts: Optional[dict[int,str]] = None):

        self.pdf_path=Path(pdf_path)
        if parser is None and not self.pdf_path.exists():
            raise FileNotFoundError(f"Không tìm thấy PDF đầu vào: {self.pdf_path}")
        
        self._owns_parser=parser is None
        self.parser=parser or PDFParser(self.pdf_path)
        self.zone_detector = zone_detector or ZoneDetector()
        self.state_machine = state_machine or AdaptiveStateMachine()
        self.contact_filter = contact_filter or ContactFilter()
        self.table_extractor = table_extractor or TableExtractor()
        self.excluded_pages={
            int(page_num):str(reason).strip()
            for page_num,reason in (excluded_pages or {}).items()
        }
        if any(page_num<1 for page_num in self.excluded_pages):
            raise ValueError("excluded_pages chỉ được chứa page number >= 1")
        if any(not reason for reason in self.excluded_pages.values()):
            raise ValueError("Mỗi excluded page phải có lý do không rỗng")
        # Nội dung chép tay cho trang là ảnh hoặc hỏng phông, dùng thay cho chữ đọc từ PDF.
        self.page_texts=page_texts or {}

        self.text_splitter=DeterministicTextSplitter(
            min_chars=min_chunk_chars,
            max_chars=max_chunk_chars,
            overlap_chars=overlap_chars
        )

        self._chunks:list[Chunk]=[]
        self._body_segments:list[TextSegment] = []
        self._body_state:Optional[DocumentState] = None
        self._body_zone:Optional[ZoneType] = None

        self._contact_entries:list[PendingContactEntry] = []
        self._contact_directory_active=False
        self._last_table_context: Optional[TableGroupContext] = None
    
    @property
    def source_file(self):
        return self.pdf_path.name
    
    @staticmethod
    def _state_identity(state:DocumentState):
        return (
            state.doc_title,
            state.chapter,
            state.article,
            state.clause,
            state.point,
        )
    
    @staticmethod
    def _copy_state(state:DocumentState):
        # Tạo snapshot để tránh state machine thay đổi metadata của buffer cũ
        return replace(state)
    
    def _reset_runtime(self):
        self._chunks = []

        self._body_segments = []
        self._body_state = None
        self._body_zone = None

        self._contact_entries = []
        self._contact_directory_active=False
        self._last_table_context = None

        self.zone_detector.reset()

        self.state_machine.state = DocumentState()
        self.state_machine.reset_trackers()
    
    def _next_chunk_index(self):
        return len(self._chunks)
    
    @staticmethod
    def _compose_content(header_prefix:str,raw_content:str):
        normalized_prefix=header_prefix.strip()
        normalized_raw=raw_content.strip()
        parts=[]
        if normalized_prefix:
            parts.append(normalized_prefix)
        if normalized_raw:
            parts.append(normalized_raw)
        return "\n".join(parts)
    
    @staticmethod
    def _make_header_prefix(state: DocumentState) -> str:
        components = [
            state.doc_title,
            state.chapter,
            state.article,
            state.clause,
            state.point,
        ]

        values = [
            component.strip()
            for component in components
            if component and component.strip()
        ]

        return f"[{' - '.join(values)}]" if values else ""
    
    def _build_chunk(
        self,*,raw_content: str,page_numbers: Iterable[int],
        zone: ZoneType,state: DocumentState,header_prefix: str,
        is_table: bool = False,is_contact_card: bool = False,
        table_group_id: Optional[str] = None,
        table_part_index: Optional[int] = None,
        is_table_continuation: bool = False,
        table_title: Optional[str] = None,
        table_columns: tuple[str, ...] = (),
    ):
        # Factory chung cho Body Chunk và Table Chunk
        normalized_raw=raw_content.strip()
        if not normalized_raw:
            raise ValueError("Không thể tạo Chunk từ raw_content rỗng")
        
        normalized_pages=tuple(sorted({int(page) for page in page_numbers}))

        if not normalized_pages:
            raise ValueError("Không thể tạo Chunk khi không có page_numbers")
        
        content=self._compose_content(header_prefix,raw_content)
        return Chunk(
            chunk_id="",
            content=content,
            raw_content=normalized_raw,
            header_prefix=header_prefix.strip(),
            zone=zone,
            page_numbers=normalized_pages,
            doc_title=state.doc_title,
            chapter=state.chapter,
            article=state.article,
            clause=state.clause,
            point=state.point,
            source_file=self.source_file,
            chunk_index=self._next_chunk_index(),
            is_table=is_table,
            is_contact_card=is_contact_card,
            table_group_id=table_group_id,
            table_part_index=table_part_index,
            is_table_continuation=is_table_continuation,
            table_title=table_title,
            table_columns=table_columns,
        )

    # BODY BUFFER
    def _body_identity_changed(self,zone:ZoneType,state:DocumentState):
        # Kiểm tra block mới còn thuộc body buffer hiện tại hay không

        if not self._body_segments:
            return False
        
        if self._body_zone!=zone:
            return True

        if self._body_state is None:
            return True
        
        return self._state_identity(state)!=self._state_identity(self._body_state)

    @staticmethod
    def _pages_for_slice(text_slice:TextSlice,spans:list[SegmentSpan]):
        # Xác định mảnh chữ vừa bị cắt ra (TextSlice) lấy từ trang số mấy trong file gốc
        pages={
            span.page_num
            for span in spans
            if span.start<text_slice.end and span.end>text_slice.start
        }

        if not pages:
            raise RuntimeError("Không ánh xạ được TextSlice về page_numbers")
        
        return tuple(sorted(pages))

    @staticmethod
    def _join_segments(segments:list[TextSegment]):
        # Nối body segments và tạo bản đồ offset sang page_num

        text_parts:list[str]=[]
        spans:list[SegmentSpan]=[]
        cursor=0

        for segment in segments:
            if text_parts:
                separator="\n"
                text_parts.append(separator)
                cursor+=len(separator)
            
            segment_start=cursor
            cursor+=len(segment.text)

            text_parts.append(segment.text)

            spans.append(
                SegmentSpan(
                    start=segment_start,
                    end=cursor,
                    page_num=segment.page_num
                )
            )
        
        return "".join(text_parts),spans


    def _flush_body(self):
        # Chuyển toàn bộ body buffer thành một hoặc nhiều Chunk
        if not self._body_segments:
            return
        
        if self._body_state is None or self._body_zone is None:
            raise RuntimeError("Body buffer có dữ liệu nhưng thiếu state hoặc zone")
        
        repaired_segments:list[TextSegment]=[]
        for segment in self._body_segments:
            if repaired_segments and repaired_segments[-1].page_num==segment.page_num:
                previous=repaired_segments.pop()
                repaired_segments.append(TextSegment(
                    text=f"{previous.text}\n{segment.text}",
                    page_num=segment.page_num,
                ))
            else:
                repaired_segments.append(segment)

        repaired_segments=[
            TextSegment(
                text=self.contact_filter.repair_known_formula_layouts(segment.text),
                page_num=segment.page_num,
            )
            for segment in repaired_segments
        ]
        joined_text,spans=self._join_segments(repaired_segments)

        text_slices=self.text_splitter.split(joined_text)

        for text_slice in text_slices:
            page_numbers=self._pages_for_slice(text_slice=text_slice,spans=spans)
            header_prefix = self._make_header_prefix(self._body_state)
            chunk=self._build_chunk(
                raw_content=text_slice.text,
                page_numbers=page_numbers,
                zone=self._body_zone,
                state=self._body_state,
                header_prefix=header_prefix
            )

            self._chunks.append(chunk)

        self._body_segments = []
        self._body_state = None
        self._body_zone = None
    
    def _append_body(
        self,
        *,
        text: str,
        page_num: int,
        zone: ZoneType,
        state: DocumentState
    ):
        # Thêm text vào body buffer

        normalized_text=self.contact_filter.normalize_text(text)
        if not normalized_text:
            return
        if self.NON_CONTENT_LABEL_PATTERN.fullmatch(normalized_text):
            return
        
        if page_num<1:
            raise ValueError("TextSegment.page_num phải lớn hơn hoặc bằng 1")
        
        if self._body_identity_changed(zone,state):
            self._flush_body()
        
        if not self._body_segments:
            self._body_state=self._copy_state(state)
            self._body_zone=zone
        
        self._body_segments.append(
            TextSegment(
                text=normalized_text,
                page_num=page_num
            )
        )

    # CONTACT BUFFER

    def _contact_raw_size(self,entries: list[PendingContactEntry]):
        # Độ dài dự kiến của Contact Card sau khi nối các block
        
        parts=self.contact_filter._deduplicate_consecutive([
            entry.block.text
            for entry in entries
            if entry.block.text.strip()
        ])

        return len("\n".join(parts))
    
    def _contact_same_context(self,entry:PendingContactEntry):
        # Contact group phải cùng trang, zone và phân cấp
        
        if not self._contact_entries:
            return True
        
        first=self._contact_entries[0]

        return (
            first.block.page_num==entry.block.page_num
            and first.zone==entry.zone
            and self._state_identity(first.state)==self._state_identity(entry.state))
        
    def _is_contact_continuation(self,entry:PendingContactEntry):
        # Đánh giá block có thể nối vào contact group hiện tại hay không

        if not self._contact_entries:
            return False

        if not self._contact_same_context(entry):
            return False
        
        block=entry.block

        if self.contact_filter.is_contact_candidate(block,zone=entry.zone,inside_contact_group=True,):
            return True
        
        if self.contact_filter.has_contact_keyword(block,zone=entry.zone):
            return True
        
        previous_block=self._contact_entries[-1].block
        vertical_gap=block.y0-previous_block.y1
        normalized_text=self.contact_filter.normalize_text(block.text)

        is_short_bridge=(
            bool(normalized_text) 
            and len(normalized_text)<=100
            and 0<=vertical_gap<=35
        )

        return is_short_bridge
    
    def _fallback_contact_to_body(self,entries:list[PendingContactEntry]):
        # Trả các entry không tạo được Contact Card về luồng body

        for entry in entries:
            self._append_body(
                text=entry.body_text,
                page_num=entry.block.page_num,
                zone=entry.zone,
                state=entry.state,
            )
    
    def _flush_contact(self):
        # Tạo Atomic Contact Card từ contact buffer

        if not self._contact_entries:
            return
        
        entries=self._contact_entries
        self._contact_entries=[]

        first=entries[0]

        blocks=[entry.block for entry in entries]

        contains_signals=(
            self.contact_filter.contains_contact_signal(
                blocks,
                inside_contact_group=True,
            )
            or (
                self._contact_directory_active
                and any(
                    self.contact_filter.has_contact_keyword(block)
                    for block in blocks
                )
            )
        )

        if not contains_signals:
            self._fallback_contact_to_body(entries)
            return
        
        header_prefix=self._make_header_prefix(first.state)
        
        try:
            chunk=self.contact_filter.build_contact_chunk(
                blocks=blocks,
                zone=first.zone,
                header_prefix=header_prefix,
                doc_title=first.state.doc_title,
                chapter=first.state.chapter,
                article=first.state.article,
                clause=first.state.clause,
                point=first.state.point,
                source_file=self.source_file,
                chunk_index=self._next_chunk_index(),
                allow_contextual_signal=self._contact_directory_active,
                max_raw_chars=(
                    self.contact_filter.MAX_CONTACT_DIRECTORY_RAW_CHARS
                    if self._contact_directory_active
                    else self.contact_filter.MAX_CONTACT_RAW_CHARS
                ),
            )
        except ValueError:
            # Không làm mất dữ liệu nếu heuristic gom nhóm chưa phù hợp
            self._fallback_contact_to_body(entries)
            return
        
        self._chunks.append(chunk)

    def _handle_contact_or_body(
        self,
        *,
        block: RichBlock,
        zone: ZoneType,
        state: DocumentState,
        body_text: str,
        force_contact: bool=False,
    ):
        # Điều phối một block vào contact buffer hoặc body buffer
        entry=PendingContactEntry(
            block=block,
            state=self._copy_state(state),
            body_text=body_text,
            zone=zone
        )

        is_header=self.contact_filter.is_contact_header(block,zone=zone)
        is_candidate=self.contact_filter.is_contact_candidate(block,zone=zone,inside_contact_group=bool(self._contact_entries))

        effective_max=(
            self.contact_filter.MAX_CONTACT_DIRECTORY_RAW_CHARS
            if force_contact
            else self.contact_filter.MAX_CONTACT_RAW_CHARS
        )
        block_size=len(self.contact_filter.normalize_text(block.text))
        fits_atomic_contact=(block_size<=effective_max)

        if self._contact_entries:
            can_continue=(fits_atomic_contact and self._is_contact_continuation(entry))
            if can_continue:
                proposed_entries=self._contact_entries+[entry]
                proposed_size=self._contact_raw_size(proposed_entries)

                if proposed_size<=effective_max:
                    self._contact_entries.append(entry)
                    return
            self._flush_contact()
        
        if fits_atomic_contact and (force_contact or is_header or is_candidate):
            self._flush_body()
            self._contact_entries=[entry]
            return
        
        self._append_body(
            text=body_text,
            page_num=block.page_num,
            zone=zone,
            state=state
        )

    # TABLE HANDLING

    def _block_overlaps_any_table(self,block:RichBlock,table_bboxes:list[BBox]):
        # Loại text block nằm trong bbox bảng để tránh duplicate

        return any(
            self.table_extractor.is_block_inside_table(
                block_bbox=block.bbox,
                table_bbox=table_bbox
            )
            for table_bbox in table_bboxes
        )

    @staticmethod
    def _has_horizontal_overlap(block: RichBlock, table_bbox: BBox):
        overlap_width = max(
            0.0,
            min(block.x1, table_bbox[2]) - max(block.x0, table_bbox[0]),
        )
        block_width = max(0.0, block.x1 - block.x0)

        if block_width <= 0:
            return False

        return (overlap_width / block_width) >= 0.50

    def _is_table_caption_candidate(self,block: RichBlock,table_bbox: BBox,):
        text = self.contact_filter.normalize_text(block.text)

        if not text or len(text) > 250:
            return False

        vertical_gap = table_bbox[1] - block.y1

        if not 0.0 <= vertical_gap <= self.TABLE_CAPTION_MAX_GAP:
            return False

        if not self._has_horizontal_overlap(block, table_bbox):
            return False

        normalized_case = text.casefold()

        return (
            block.is_full_bold
            or block.first_line_is_bold
            or bool(self.TABLE_CAPTION_PATTERN.search(text))
            or text.endswith(":")
            or normalized_case.endswith("như sau")
            or normalized_case.endswith("như sau:")
        )

    def _find_table_caption_blocks(self,blocks: list[RichBlock],table_bbox: BBox,used_block_ids: set[int]):
        candidates = [
            block
            for block in blocks
            if id(block) not in used_block_ids
            and self._is_table_caption_candidate(block, table_bbox)
        ]

        candidates.sort(key=lambda block: (block.y0, block.x0))

        selected = candidates[-self.TABLE_CAPTION_MAX_BLOCKS:]

        if len(selected) == 2:
            first, second = selected
            internal_gap = second.y0 - first.y1

            if not 0.0 <= internal_gap <= 20.0:
                selected = [second]

        return selected
    
    @staticmethod
    def _event_sort_key(event:PageEvent):
        # Sắp xếp event theo y0

        event_priority=(0 if isinstance(event,TableEvent) else 1)
        return event.y0,event_priority
    
    def _build_page_events(self,blocks:list[RichBlock],tables:list[tuple[str,BBox]]):
        # Hợp nhất RichBlock và table thành một timeline theo chiều dọc

        table_bboxes=[bbox for _,bbox in tables]
        caption_blocks_by_table: dict[int, list[RichBlock]] = {}
        used_caption_block_ids: set[int] = set()

        for table_index, (_, table_bbox) in enumerate(sorted(tables, key=lambda item: item[1][1])):
            caption_blocks = self._find_table_caption_blocks(
                blocks=blocks,
                table_bbox=table_bbox,
                used_block_ids=used_caption_block_ids,
            )
            caption_blocks_by_table[table_index] = caption_blocks
            used_caption_block_ids.update(id(block) for block in caption_blocks)

        events:list[PageEvent]=[]

        for block in blocks:
            if id(block) in used_caption_block_ids:
                events.append(CaptionEvent(y0=block.y0, block=block))
                continue

            if self._block_overlaps_any_table(block=block,table_bboxes=table_bboxes):
                continue

            events.append(BlockEvent(y0=block.y0,block=block))

        if not tables:
            # Giữ nguyên thứ tự đọc theo cột của PDFParser; xếp lại theo y0 sẽ trộn hai cột.
            return events
        
        sorted_tables = sorted(tables, key=lambda item: item[1][1])

        for table_index, (markdown, bbox) in enumerate(sorted_tables):
            caption = "\n".join(
                self.contact_filter.normalize_text(block.text)
                for block in caption_blocks_by_table.get(table_index, [])
            )
            events.append(
                TableEvent(
                    y0=bbox[1],
                    markdown=markdown,
                    bbox=bbox,
                    caption=caption,
                )
            )

        return sorted(events,key=self._event_sort_key)
    
    @staticmethod
    def _split_markdown_row(row: str):
        return tuple(
            cell.strip()
            for cell in re.split(r"(?<!\\)\|", row.strip().strip("|"))
        )

    @classmethod
    def _table_columns(cls, markdown: str):
        for line in markdown.splitlines():
            if line.strip():
                return cls._split_markdown_row(line)
        return ()

    @classmethod
    def _is_markdown_separator(cls, row: str):
        cells = cls._split_markdown_row(row)
        return bool(cells) and all(
            re.fullmatch(r":?-{3,}:?", cell) is not None
            for cell in cells
        )

    @staticmethod
    def _render_markdown_row(cells: tuple[str, ...]):
        return "| " + " | ".join(cells) + " |"

    @classmethod
    def _with_canonical_table_header(cls,markdown: str,columns: tuple[str, ...],):
        lines = [line.strip() for line in markdown.splitlines() if line.strip()]
        if not lines or not columns:
            return markdown.strip()

        current_columns = cls._split_markdown_row(lines[0])
        if current_columns == columns:
            return "\n".join(lines)

        # Một số trang tiếp diễn không lặp header. TableExtractor khi đó có thể
        # coi dòng dữ liệu đầu tiên là header; giữ dòng ấy làm dữ liệu.
        if len(lines) > 1 and cls._is_markdown_separator(lines[1]):
            data_lines = [lines[0], *lines[2:]]
        else:
            data_lines = lines

        header = cls._render_markdown_row(columns)
        separator = cls._render_markdown_row(tuple("---" for _ in columns))
        return "\n".join((header, separator, *data_lines))

    @classmethod
    def _table_title(cls,event: TableEvent, state: DocumentState):
        if event.caption.strip():
            caption_title=event.caption.splitlines()[0].strip()
            first_alpha=next((char for char in caption_title if char.isalpha()),"")
            starts_with_lowercase=bool(first_alpha and first_alpha.islower())
            if (
                not starts_with_lowercase
                and not cls.NON_DESCRIPTIVE_TABLE_TITLE_PATTERN.fullmatch(caption_title)
            ):
                return caption_title

        for value in (state.point,state.clause,state.article,state.chapter,state.doc_title,):
            if value and value.strip():
                hierarchy_title=value.strip()
                if not cls.NON_DESCRIPTIVE_TABLE_TITLE_PATTERN.fullmatch(hierarchy_title):
                    return hierarchy_title
        return "Bảng"

    def _is_table_continuation(
        self,
        *,
        event: TableEvent,
        page_num: int,
        page_height: float,
        state: DocumentState,
        columns: tuple[str, ...],
    ):
        previous = self._last_table_context
        if previous is None or event.caption.strip():
            return False
        if page_num != previous.last_page_num + 1:
            return False
        if event.bbox[1] > page_height * 0.20:
            return False
        if previous.last_bbox[3] < previous.last_page_height * 0.75:
            return False
        if not columns or len(columns) != len(previous.columns):
            return False
        if abs(event.bbox[0] - previous.last_bbox[0]) > 24.0:
            return False
        if abs(event.bbox[2] - previous.last_bbox[2]) > 24.0:
            return False
        return self._state_identity(state) == previous.state_identity

    def _emit_table(self,*,event: TableEvent,page_num: int,page_height: float,):
        # Xuất một bảng thành Atomic Table Chunk

        self._flush_contact()
        self._flush_body()

        zone=self.zone_detector.current_zone
        state=self.state_machine.snapshot_state()
        table_state = state
        detected_columns = self._table_columns(event.markdown)
        is_continuation = self._is_table_continuation(
            event=event,
            page_num=page_num,
            page_height=page_height,
            state=state,
            columns=detected_columns,
        )

        if is_continuation:
            previous = self._last_table_context
            assert previous is not None
            group_id = previous.group_id
            title = previous.title
            columns = previous.columns
            part_index = previous.part_index + 1
            markdown = self._with_canonical_table_header(event.markdown, columns)
        else:
            title = self._table_title(event, state)
            columns = detected_columns
            part_index = 1
            markdown = event.markdown.strip()
            identity = "|".join(
                (
                    self.source_file,
                    "table",
                    str(page_num),
                    title,
                    *columns,
                )
            )
            group_id = str(uuid5(NAMESPACE_URL, identity))

        if zone == ZoneType.INTRO_ZONE and event.caption:
            caption_title = event.caption.splitlines()[0].strip()
            table_state = DocumentState(
                doc_title=(state.doc_title or self.contact_filter.DEFAULT_DOC_TITLE),
                article=caption_title,
                page_num=page_num,
            )

        header_prefix=self._make_header_prefix(table_state)
        display_caption = (
            title
            if is_continuation
            else (event.caption.strip() or title)
        )
        raw_content = "\n".join(
            part
            for part in (display_caption, markdown)
            if part
        )

        chunk=self._build_chunk(
            raw_content=raw_content,
            page_numbers=(page_num,),
            zone=zone,
            state=table_state,
            header_prefix=header_prefix,
            is_table=True,
            table_group_id=group_id,
            table_part_index=part_index,
            is_table_continuation=is_continuation,
            table_title=title,
            table_columns=columns,
        )

        self._chunks.append(chunk)
        self._last_table_context = TableGroupContext(
            group_id=group_id,
            title=title,
            columns=columns,
            last_page_num=page_num,
            part_index=part_index,
            last_bbox=event.bbox,
            last_page_height=page_height,
            state_identity=self._state_identity(state),
        )

    def _finalize_table_part_counts(self):
        counts: dict[str, int] = {}
        for chunk in self._chunks:
            if chunk.is_table and chunk.table_group_id:
                counts[chunk.table_group_id] = counts.get(chunk.table_group_id, 0) + 1

        for chunk in self._chunks:
            if chunk.is_table and chunk.table_group_id:
                chunk.table_part_count = counts[chunk.table_group_id]
    
    # PAGE/BLOCK PROCESSING

    def _handle_block(self,block:RichBlock):
        # Cập nhật zone, state rồi điều phối block

        if (self._contact_directory_active and self.contact_filter.is_contact_directory_end(block)):
            self._flush_contact()
            self._flush_body()
            self._contact_directory_active=False

        zone,zone_changed=self.zone_detector.update_zone(block)

        if zone_changed:
            self._flush_contact()
            self._flush_body()
        
        previous_identity=self._state_identity(self.state_machine.state)
        state,body_text,_=self.state_machine.process_block(block,zone)
        state_changed=(self._state_identity(state)!=previous_identity)

        previous_doc=previous_identity[0]
        is_title_continuation=bool(
            previous_doc
            and state.doc_title
            and state.doc_title.startswith(previous_doc)
        )
        if (
            self._contact_directory_active
            and state_changed
            and not body_text
            and not is_title_continuation
        ):
            self._flush_contact()
            self._contact_directory_active=False

        if self.contact_filter.is_contact_directory_header(block):
            self._flush_body()
            self._contact_directory_active=True

        # Tiêu đề danh bạ đã nằm đầy đủ trong header_prefix. Không đưa các
        # block tiêu đề (kể cả continuation) vào raw contact content.
        if self._contact_directory_active and not body_text:
            return

        self._handle_contact_or_body(
            block=block,
            zone=zone,
            state=state,
            body_text=body_text,
            force_contact=self._contact_directory_active,
        )

    @staticmethod
    def _page_text_blocks(text: str,page_num: int):
        # "# " là tên đơn vị, "## " là mục, còn lại mỗi đoạn cách nhau một dòng trống là một khối.
        blocks=[]
        for index,paragraph in enumerate(re.split(r"\n\s*\n",text.strip())):
            body=paragraph.lstrip("#").strip()
            level=len(paragraph)-len(paragraph.lstrip("#"))
            font_size={0:9.0,1:24.0,2:14.0}[level]
            blocks.append(RichBlock(
                text=body,
                page_num=page_num,
                bbox=(40.0,20.0*index,380.0,20.0*index+15.0),
                max_font_size=font_size,
                bold_char_ratio=1.0 if level else 0.0,
                is_full_bold=bool(level),
                first_line_is_bold=bool(level),
                is_uppercase=body.isupper(),
                lines_data=[
                    {"text":line,"max_font_size":font_size,"is_bold":bool(level),"bold_char_ratio":1.0 if level else 0.0}
                    for line in body.splitlines()
                ],
            ))
        return blocks

    def _handle_caption_block(self, block: RichBlock):
        # Caption vẫn phải đi qua zone/state machine để bảo toàn hierarchy, nhưng không đi vào body vì text sẽ được prepend vào Table Chunk.
        zone, zone_changed = self.zone_detector.update_zone(block)

        if zone_changed:
            self._flush_contact()
            self._flush_body()

        self.state_machine.process_block(block, zone)

    def _process_page(self,page,page_num: int):
       # Xử lý một trang PDF

        # Ở đầu trang, zone hiện tại quyết định có cần sort hai cột không.
        # Trang chuyển tiếp vẫn bắt đầu bằng INTRO_ZONE và ZoneDetector sẽ đổi zone ở đúng block trigger.
        apply_column_sort = (self.zone_detector.current_zone== ZoneType.INTRO_ZONE)

        blocks = self.parser.extract_rich_blocks_from_page(
            page=page,
            page_num=page_num,
            apply_column_sort=apply_column_sort,
        )

        tables = self.table_extractor.extract_tables_from_page(
            page=page,
            page_num=page_num,
        )

        events = self._build_page_events(
            blocks=blocks,
            tables=tables,
        )

        for event in events:
            if isinstance(event, BlockEvent):
                self._handle_block(event.block)
            elif isinstance(event, CaptionEvent):
                self._handle_caption_block(event.block)
            else:
                self._emit_table(
                    event=event,
                    page_num=page_num,
                    page_height=float(page.rect.height),
                )

    # PUBLIC API
    def run(self):
        self._reset_runtime()
        self.parser.build_header_footer_blacklist()

        for page_num,page in enumerate(self.parser.doc,start=1):
            if page_num in self.excluded_pages:
                self._flush_contact()
                self._flush_body()
                self._last_table_context=None
                continue

            if page_num in self.page_texts:
                for block in self._page_text_blocks(self.page_texts[page_num],page_num):
                    self._handle_block(block)
                continue

            if self.parser.is_skip_page(page,page_num):
                continue

            self._process_page(page=page,page_num=page_num)
        
        self._flush_contact()
        self._flush_body()
        self._finalize_table_part_counts()

        return list(self._chunks)
    
    def close(self) -> None:
        # Đóng PDF nếu pipeline là đối tượng đã tạo parser.

        if not self._owns_parser:
            return

        document = getattr(self.parser,"doc",None)

        if document is not None and not document.is_closed:
            document.close()

    def __enter__(self) -> "IngestionPipeline":
        return self

    def __exit__(self,exc_type,exc_value,traceback):
        self.close()
