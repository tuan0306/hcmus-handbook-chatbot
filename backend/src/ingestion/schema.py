from dataclasses import dataclass, asdict
from typing import Optional
from uuid import UUID, uuid5, NAMESPACE_URL

from src.ingestion.zone_detector import ZoneType

@dataclass
class Chunk:
    chunk_id:str
    content:str
    raw_content:str
    header_prefix:str
    zone: ZoneType
    page_numbers: tuple[int, ...]

    doc_title: Optional[str] = None
    chapter: Optional[str] = None
    article: Optional[str] = None
    clause: Optional[str] = None
    point: Optional[str] = None
    source_file:Optional[str]=None
    chunk_index:Optional[int]=None

    is_table:bool=False
    is_contact_card:bool=False

    table_group_id: Optional[str] = None
    table_part_index: Optional[int] = None
    table_part_count: Optional[int] = None
    is_table_continuation: bool = False
    table_title: Optional[str] = None
    table_columns: tuple[str, ...] = ()

    char_count:int= 0
    token_estimate:int= 0

    def __post_init__(self):
        self.chunk_id = str(self.chunk_id).strip()
        self.content = str(self.content).strip()
        if self.raw_content is None:
            raise ValueError("Chunk.raw_content không được là None")

        if self.header_prefix is None:
            self.header_prefix = ""

        if not self.content:
            raise ValueError("Chunk.content không được rỗng")

        if not self.raw_content:
            raise ValueError("Chunk.raw_content không được rỗng")

        try:
            normalized_pages = tuple(
                sorted({int(page) for page in self.page_numbers})
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("Chunk.page_numbers phải là một iterable số nguyên") from exc

        if not normalized_pages or any(page < 1 for page in normalized_pages):
            raise ValueError("Chunk.page_numbers phải chứa ít nhất một số trang >= 1")

        self.page_numbers = normalized_pages

        if not isinstance(self.zone,ZoneType):
            self.zone=ZoneType(self.zone)

        if self.chunk_index is not None:
            if self.chunk_index < 0:
                raise ValueError("Chunk.chunk_index không được là số âm")

        if self.is_table and self.is_contact_card:
            raise ValueError("Một Chunk không thể đồng thời là table và contact card")

        if (self.is_table or self.is_contact_card) and len(self.page_numbers) != 1:
            raise ValueError("Table và contact card phải nằm trọn trong một trang")

        if self.is_table_continuation and not self.is_table:
            raise ValueError("is_table_continuation chỉ hợp lệ với Table Chunk")

        has_table_metadata = any((
            self.table_group_id,
            self.table_part_index is not None,
            self.table_part_count is not None,
            self.table_title,
            self.table_columns,
        ))
        if has_table_metadata and not self.is_table:
            raise ValueError("Table metadata is only valid for a Table Chunk")

        if self.is_table_continuation and (
            not self.table_group_id
            or self.table_part_index is None
            or self.table_part_index < 2
        ):
            raise ValueError(
                "Table continuation requires table_group_id and table_part_index >= 2"
            )

        if self.table_part_index is not None and self.table_part_index < 1:
            raise ValueError("table_part_index phải lớn hơn hoặc bằng 1")

        if self.table_part_count is not None:
            if self.table_part_count < 1:
                raise ValueError("table_part_count phải lớn hơn hoặc bằng 1")
            if (
                self.table_part_index is not None
                and self.table_part_index > self.table_part_count
            ):
                raise ValueError("table_part_index không được lớn hơn table_part_count")

        self.table_title = (
            str(self.table_title).strip()
            if self.table_title is not None
            else None
        )
        self.table_columns = tuple(
            str(column).strip()
            for column in self.table_columns
        )

        if not self.chunk_id:
            index_identity=(str(self.chunk_index) if self.chunk_index is not None else "none")
            identity="|".join([
                self.source_file or "",
                ",".join(map(str, self.page_numbers)),
                index_identity,
                self.zone.value,
                self.raw_content,
            ])

            self.chunk_id=str(uuid5(NAMESPACE_URL,identity))
        else:
            try:
                self.chunk_id = str(UUID(self.chunk_id))
            except (TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"Chunk.chunk_id không hợp lệ: {self.chunk_id!r}") from exc
        
        self.char_count=len(self.content)

        word_count=len(self.content.split())
        self.token_estimate = max(1, round(word_count * 1.3))

    def to_dict(self):
        data=asdict(self)
        data['zone']=self.zone.value
        data['page_numbers']=list(self.page_numbers)
        data['page_num']=self.page_num
        data['page_start']=self.page_start
        data['page_end']=self.page_end
        data['page_label']=self.page_label
        data['table_columns']=list(self.table_columns)
        return data

    @property
    def page_num(self):
        return self.page_numbers[0]

    @property
    def page_start(self):
        return self.page_numbers[0]

    @property
    def page_end(self):
        return self.page_numbers[-1]

    @property
    def page_label(self):
        if len(self.page_numbers) == 1:
            return str(self.page_start)

        contiguous = self.page_numbers == tuple(
            range(self.page_start, self.page_end + 1)
        )
        if contiguous:
            return f"{self.page_start}-{self.page_end}"

        return ", ".join(map(str, self.page_numbers))

    def to_qdrant_payload(self):
        payload=self.to_dict()
        payload.pop('chunk_id',None)
        return payload
