import re
import unicodedata
from typing import Iterable, Optional, TypedDict

from src.ingestion.pdf_parser import RichBlock
from src.ingestion.schema import Chunk
from src.ingestion.zone_detector import ZoneType

class ContactSignals(TypedDict):
    has_email:bool
    has_phone:bool
    has_website:bool
    has_contact_header:bool
    has_contact_keyword:bool

class ContactFilter:
    DEFAULT_DOC_TITLE="SỔ TAY SINH VIÊN HCMUS"

    MAX_CONTACT_RAW_CHARS = 300
    MAX_CONTACT_DIRECTORY_RAW_CHARS = 1500

    EMAIL_PATTERN = re.compile(
        r"(?<![\w.+-])"
        r"[a-zA-Z0-9._%+-]+"
        r"@"
        r"(?:[a-zA-Z0-9-]+\.)+"
        r"[a-zA-Z]{2,}"
        r"(?![\w.-])",
        re.IGNORECASE,
    )

    PHONE_PATTERN = re.compile(
        r"""
        (?<!\d)
        (?:
            # Tổng đài, ví dụ 1900.05.55.59
            1900(?:[\s.\-]*\d{2}){3}|

            # Số bàn có mã vùng trong ngoặc:
            # (028) 3835 4266
            \(\s*0?\d{2,3}\s*\)(?:[\s.\-]*\d{2,4}){2,3}|

            # Số Việt Nam:
            # 0903 123 456
            # +84 903 123 456
            # 84 28 3835 4266
            (?:\+84|84|0)[\s.\-]*\d{2,3}(?:[\s.\-]*\d{3,4}){2}
        )
        (?!\d)
        """,
        re.IGNORECASE | re.VERBOSE,
    )

    WEBSITE_PATTERN = re.compile(
        r"""
        (?<![@\w.-])
        (?:https?://|www\.)
        [a-zA-Z0-9-]+
        (?:\.[a-zA-Z0-9-]+)+
        (?::\d{2,5})?
        (?:/[^\s<>\[\]()]*)?
        """,
        re.IGNORECASE | re.VERBOSE,
    )

    BARE_DOMAIN_PATTERN = re.compile(
        r"""
        (?<![@\w.-])
        (?:[a-zA-Z0-9-]+\.)+
        (?:edu\.vn|gov\.vn|com\.vn|org\.vn|vn|com|org|net)
        (?:/[^\s<>\[\]()]*)?
        (?![\w.-])
        """,
        re.IGNORECASE | re.VERBOSE,
    )

    CONTACT_HEADER_PATTERN = re.compile(
        r"""
        ^\s*
        (?:thông\s+tin\s+liên\s+hệ|thông\s+tin\s+chung|liên\s+hệ|
            văn\s+phòng|địa\s+chỉ|điện\s+thoại|số\s+điện\s+thoại|hotline|
            đường\s+dây\s+nóng|email|e-mail|website|trang\s+web|fanpage|
            cơ\s+sở\s+\d+|trạm\s+y\s+tế|thư\s+viện
        )
        \s*:?
        """,
        re.IGNORECASE | re.UNICODE | re.VERBOSE,
    )

    CONTACT_DIRECTORY_HEADER_PATTERN = re.compile(
        r"^\s*(?:danh\s+mục|danh\s+sách)\s+(?:số\s+)?(?:điện\s+thoại|liên\s+hệ)\b",
        re.IGNORECASE | re.UNICODE,
    )
    CONTACT_DIRECTORY_END_PATTERN = re.compile(
        r"^\s*(?:LƯU\s+Ý|CẢNH\s+BÁO|KHUYẾN\s+CÁO|NỘI\s+QUY)\b",
        re.IGNORECASE | re.UNICODE,
    )

    CONTACT_KEYWORD_PATTERN = re.compile(
        r"""
        \b
        (?:hotline|liên\s+hệ|điện\s+thoại|số\s+điện\s+thoại|số\s+máy|
            máy\s+lẻ|đường\s+dây\s+nóng|email|e-mail|website|trang\s+web|
            fanpage|địa\s+chỉ|văn\s+phòng|tổ\s+bảo\s+vệ|xe\s+buýt
        )
        \b
        """,
        re.IGNORECASE | re.UNICODE | re.VERBOSE,
    )

    @staticmethod
    def normalize_text(text:str):
        if not text:
            return ""

        normalized=unicodedata.normalize("NFKC",text,)
        normalized=(
            normalized
            .replace("\u00a0"," ")
            .replace("\u200b","")
            .replace("\ufeff","")
            # Glyph từ font Symbol/Wingdings trong PDF nguồn.
            .replace("\uf0b7","•")
            .replace("\uf0e5","∑")
        )
        lines=[]

        for line in normalized.splitlines():
            clean_line=" ".join(line.split())

            if clean_line:
                lines.append(clean_line)

        result="\n".join(lines)
        # Hai signature công thức bị PyMuPDF làm vỡ theo thứ tự glyph
        return ContactFilter.repair_known_formula_layouts(result)

    @staticmethod
    def repair_known_formula_layouts(text:str):
        result=text
        result=result.replace(
            "N\n∑\nn. a A\ni i\n= = N\n1 i\n∑\nn\ni\nTrong đó:\n=\n1 i",
            "A = (∑ từ i=1 đến N của n_i × a_i) / "
            "(∑ từ i=1 đến N của n_i)\nTrong đó:",
        )
        result=result.replace(
            "N\ni ∑\nr R\n= = 1\ni\nN\nTrong đó:",
            "R = (∑ từ i=1 đến N của r_i) / N\nTrong đó:",
        )
        return result

    @classmethod
    def _first_non_empty_line(cls, text: str):
        normalized = cls.normalize_text(text)
        lines = normalized.splitlines()
        return lines[0] if lines else ""

    def extract_signals(self,text:str)->ContactSignals:
        normalized=self.normalize_text(text)
        first_line=self._first_non_empty_line(normalized)

        has_prefix_website=bool(self.WEBSITE_PATTERN.search(normalized))
        has_bare_domain=bool(self.BARE_DOMAIN_PATTERN.search(normalized))
        return {
            "has_email":bool(self.EMAIL_PATTERN.search(normalized)),
            "has_phone":bool(self.PHONE_PATTERN.search(normalized)),
            "has_website":has_prefix_website or has_bare_domain,
            "has_contact_header":bool(self.CONTACT_HEADER_PATTERN.search(first_line)),
            "has_contact_keyword":bool(self.CONTACT_KEYWORD_PATTERN.search(normalized)),
        }

    def is_contact_candidate(self,block: RichBlock,zone: Optional[ZoneType] = None,inside_contact_group: bool = False,):
        del zone
        text=self.normalize_text(block.text)
        if not text:
            return False
        
        signals=self.extract_signals(text)

        has_strong_signal=(signals["has_email"] or signals["has_phone"])
        has_contextual_website=(
            signals["has_website"]
            and (
                signals["has_contact_header"]
                or signals["has_contact_keyword"]
                or inside_contact_group
            )
        )

        return has_strong_signal or has_contextual_website

    def is_contact_header(self,block:RichBlock,zone: Optional[ZoneType] = None):
        del zone

        first_line=self._first_non_empty_line(block.text)
        if not first_line:
            return False
        
        return bool(self.CONTACT_HEADER_PATTERN.search(first_line))

    def is_contact_directory_header(self,block:RichBlock):
        first_line=self._first_non_empty_line(block.text)
        return bool(
            first_line
            and self.CONTACT_DIRECTORY_HEADER_PATTERN.search(first_line)
        )

    def is_contact_directory_end(self,block:RichBlock):
        first_line=self._first_non_empty_line(block.text)
        return bool(
            first_line
            and self.CONTACT_DIRECTORY_END_PATTERN.search(first_line)
        )
    
    def has_contact_keyword(self,block:RichBlock,zone:Optional[ZoneType]=None):
        del zone
        text=self.normalize_text(block.text)
        if not text:
            return False
        return bool(self.CONTACT_KEYWORD_PATTERN.search(text))

    def contains_contact_signal(self,blocks:Iterable[RichBlock],inside_contact_group: bool = False,):
        return any(
            self.is_contact_candidate(block,inside_contact_group=inside_contact_group,)
            for block in blocks
        )

    @classmethod
    def _deduplicate_consecutive(cls,parts:list[str]):
        result=[]

        for part in parts:
            normalized=cls.normalize_text(part)
            if not normalized:
                continue

            if result and result[-1]==normalized:
                continue

            result.append(normalized)
        
        return result

    def build_contact_chunk(
        self,
        blocks: list[RichBlock],
        zone: ZoneType,
        header_prefix: str,
        doc_title: Optional[str] = None,
        chapter: Optional[str] = None,
        article: Optional[str] = None,
        clause: Optional[str] = None,
        point: Optional[str] = None,
        source_file: Optional[str] = None,
        chunk_index: Optional[int] = None,
        allow_contextual_signal: bool = False,
        max_raw_chars: Optional[int] = None,
    ):
        if not blocks:
            raise ValueError("Không thể tạo Contact Chunk từ danh sách block rỗng")
        
        if not isinstance(zone,ZoneType):
            zone=ZoneType(zone)
        
        page_numbers={block.page_num for block in blocks}

        if len(page_numbers)!=1:
            raise ValueError(
                "Contact Chunk không được chứa block từ nhiều trang: "
                f"{sorted(page_numbers)}"
            )
        
        has_strong_signal=self.contains_contact_signal(
            blocks,
            inside_contact_group=True,
        )
        has_contextual_signal=(
            allow_contextual_signal
            and any(self.has_contact_keyword(block) for block in blocks)
        )
        if not (has_strong_signal or has_contextual_signal):
            raise ValueError("Contact Chunk phải chứa ít nhất một email, số điện thoại hoặc website")

        raw_parts=self._deduplicate_consecutive([block.text for block in blocks if block.text and block.text.strip()])

        if not raw_parts:
            raise ValueError("Các block không chứa nội dung để tạo Contact Chunk")
        
        raw_content="\n".join(raw_parts)

        effective_max=(
            self.MAX_CONTACT_RAW_CHARS
            if max_raw_chars is None
            else int(max_raw_chars)
        )
        if effective_max<1:
            raise ValueError("max_raw_chars phải >= 1")

        if len(raw_content) > effective_max:
            raise ValueError(
                "Contact Card vượt quá giới hạn "
                f"{effective_max} ký tự "
                f"({len(raw_content)} ký tự). "
                "Chunker phải chia contact group trước khi build."
            )

        normalized_prefix=self.normalize_text(header_prefix)

        content_parts=[]

        if normalized_prefix:
            content_parts.append(normalized_prefix)

        content_parts.append(raw_content)
        content="\n".join(content_parts)
        page_num = next(iter(page_numbers))

        if zone == ZoneType.INTRO_ZONE:
            effective_doc_title = (doc_title or self.DEFAULT_DOC_TITLE)
        else:
            if not doc_title:
                raise ValueError("Contact Card trong POLICY_ZONE phải có doc_title")
            effective_doc_title = doc_title
        
        return Chunk(
            chunk_id="",
            content=content,
            raw_content=raw_content,
            header_prefix=normalized_prefix,
            zone=zone,
            page_numbers=(page_num,),
            doc_title=effective_doc_title,
            chapter=chapter,
            article=article,
            clause=clause,
            point=point,
            source_file=source_file,
            chunk_index=chunk_index,
            is_contact_card=True,
            is_table=False
        )
