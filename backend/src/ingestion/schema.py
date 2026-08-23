from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any
from uuid import UUID, uuid5, NAMESPACE_URL

from src.ingestion.zone_detector import ZoneType

@dataclass
class Chunk:
    chunk_id:str
    content:str
    raw_content:str
    header_prefix:str
    zone: ZoneType
    page_num: int

    doc_title: Optional[str] = None
    chapter: Optional[str] = None
    article: Optional[str] = None
    clause: Optional[str] = None
    point: Optional[str] = None

    source_file:Optional[str]=None
    chunk_index:Optional[int]=None

    is_table:bool=False
    is_contact_card:bool=False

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

        if self.page_num < 1:
            raise ValueError("Chunk.page_num phải lớn hơn hoặc bằng 1")

        if not isinstance(self.zone,ZoneType):
            self.zone=ZoneType(self.zone)

        if self.chunk_index is not None:
            if self.chunk_index < 0:
                raise ValueError("Chunk.chunk_index không được là số âm")

        if self.is_table and self.is_contact_card:
            raise ValueError("Một Chunk không thể đồng thời là table và contact card")

        if not self.chunk_id:
            index_identity=(str(self.chunk_index) if self.chunk_index is not None else "none")
            identity="|".join([
                self.source_file or "",
                str(self.page_num),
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
        return data

    def to_qdrant_payload(self):
        payload=self.to_dict()
        payload.pop('chunk_id',None)
        return payload 