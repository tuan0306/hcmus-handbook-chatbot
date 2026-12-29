from dataclasses import dataclass, replace
import re
from typing import Optional
from src.ingestion.pdf_parser import RichBlock
from src.ingestion.zone_detector import ZoneType

@dataclass
class DocumentState:
    doc_title: Optional[str]=None   # Cấp 1: Tên Văn bản / Quy chế / Chính sách / Phụ lục
    chapter: Optional[str]=None     # Cấp 2: Chương (Chương I, Chương II...)
    article: Optional[str]=None     # Cấp 3: Điều luật hoặc Mục La Mã (I., II...)
    clause: Optional[str]=None      # Cấp 4: Khoản (Khoản 1, 1., 2... hoặc 1. Nguyên tắc chung)
    point: Optional[str]=None       # Cấp 5: Điểm con (a), b), c)...)
    page_num: int=1

    def reset_all(self):
        self.doc_title = None
        self.chapter = None
        self.article = None
        self.clause = None
        self.point = None

    def reset_below_doc(self):
        self.chapter = None
        self.article = None
        self.clause = None
        self.point = None

    def reset_below_chapter(self):
        self.article = None
        self.clause = None
        self.point = None

    def reset_below_article(self):
        self.clause = None
        self.point = None

    def reset_below_clause(self):
        self.point=None
    
class AdaptiveStateMachine:
    ALPHA_SECTION_PATTERN=re.compile(
        r"^[A-ZĐ]/\s+",
        re.IGNORECASE | re.UNICODE,
    )
    DOC_TITLE_TRIGGER=re.compile(
        r"^(QUY CHẾ|QUY ĐỊNH|NỘI QUY|THÔNG TIN|HƯỚNG DẪN THỰC HIỆN|HƯỚNG DẪN ĐÁNH GIÁ|ĐIỀU LỆ|PHỤ LỤC|PHỤC LỤC|BẢNG PHỤ LỤC|DANH MỤC|LƯU Ý|CHÍNH SÁCH)\b",
        re.IGNORECASE | re.UNICODE
    )

    CHAPTER_PATTERN=re.compile(
        r"^(CHƯƠNG\s+[IVXLCDM\d]+)([\:\.\-]?\s*(.*))?$",
        re.IGNORECASE | re.UNICODE
    )

    ARTICLE_PATTERN=re.compile(
        r"^(ĐIỀU\s+\d+)([\:\.\-]?\s*(.*))?$",
        re.IGNORECASE | re.UNICODE
    )

    ROMAN_SECTION_PATTERN = re.compile(
        r"^((?:I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII|XIII|XIV|XV|XVI|XVII|XVIII|XIX|XX)[\.\)])\s*(.*)$",
        re.IGNORECASE | re.UNICODE
    )

    CLAUSE_PATTERN=re.compile(
        r"^(Khoản\s+\d{1,2}|\d{1,2}[\.\)])\s*(.*)$",
        re.IGNORECASE | re.UNICODE
    )

    POINT_PATTERN = re.compile(
        r"^([a-zđ]\))\s*(.*)$",
        re.IGNORECASE | re.UNICODE
    )

    INLINE_CLAUSE_PATTERN = re.compile(
        r"[\.\:\-]\s+(\d{1,2}[\.\)]|Khoản\s+\d{1,2})\s+",
        re.IGNORECASE
    )

    ENTITY_HEADER_PATTERN = re.compile(
        r"^(PHÒNG|KHOA|BAN|TRUNG TÂM|TRẠM|VIỆN|ĐOÀN|HỘI|THƯ VIỆN|BỘ MÔN|DỊCH VỤ|CƠ SỞ|KÝ TÚC XÁ|HỌC BỔNG|HOẠT ĐỘNG|HƯỚNG DẪN|THỦ TỤC|TIỆN ÍCH)\b",
        re.IGNORECASE | re.UNICODE
    )

    # Hai lịch năm học chỉ khác nhau ở dòng này; để nó làm clause thì "HỌC KỲ 1" sẽ ghi đè mất.
    CALENDAR_PROGRAM_PATTERN = re.compile(
        r"^ĐẠI HỌC HỆ CHÍNH QUY - CHƯƠNG TRÌNH\b",
        re.IGNORECASE | re.UNICODE
    )

    # Bản tóm tắt quy định nằm trong phần giới thiệu nhưng tiêu đề chỉ cỡ 9-10pt.
    SUMMARY_TITLE_PATTERN = re.compile(r"^TÓM TẮT QUY ĐỊNH\b", re.IGNORECASE | re.UNICODE)

    def __init__(self):
        self.state=DocumentState()
        # Theo dõi nối dòng Tiêu đề Văn bản
        self.last_title_y1=-1.0
        self.last_title_page=-1
        # Theo dõi nối dòng Tiêu đề Chương
        self.last_chapter_y1 = -1.0
        self.last_chapter_page = -1
        self.last_article_y1=-1.0
        self.last_article_page=-1
        self.last_clause_y1=-1.0
        self.last_clause_page=-1

    def reset_trackers(self):
        self.last_title_y1 = -1.0
        self.last_title_page = -1
        self.last_chapter_y1 = -1.0
        self.last_chapter_page = -1
        self.last_article_y1=-1.0
        self.last_article_page=-1
        self.last_clause_y1=-1.0
        self.last_clause_page=-1

    def clean_text(self,text):
        return " ".join(text.strip().split())

    def snapshot_state(self) -> DocumentState:
        """Trả về snapshot bất biến của DocumentState."""
        return replace(self.state)

    def is_new_doc_title(self, block: RichBlock) -> bool:
        text_clean = block.text.strip()
        if len(text_clean) < 6 or len(text_clean) > 250 or len(text_clean.split()) < 2:
            return False

        first_line = block.lines_data[0]["text"] if block.lines_data else block.text
        has_keyword = bool(self.DOC_TITLE_TRIGGER.search(first_line.strip()))
        is_heading_style = (
            (block.max_font_size >= 13.5)
            or (block.is_full_bold and block.max_font_size >= 12.0)
            or (block.is_full_bold and block.is_uppercase and block.max_font_size >= 11.0)
        )
        return has_keyword and is_heading_style

    def extract_inline_heading(self,text):
        text_clean=text.strip()
        art_match=self.ARTICLE_PATTERN.search(text_clean)
        roman_match=self.ROMAN_SECTION_PATTERN.search(text_clean) if not art_match else None
        if not art_match and not roman_match:
            return None,text

        match=art_match or roman_match
        unit_prefix=match.group(1).strip()
        if art_match and match.group(3):
            rest=match.group(3).strip()
        elif roman_match and match.group(2):
            rest=match.group(2).strip()
        else:
            rest=""

        if not rest:
            return unit_prefix,""

        inline_match=self.INLINE_CLAUSE_PATTERN.search(rest)
        if inline_match:
            split_pos=inline_match.start()
            unit_name=rest[:split_pos].strip(" .:-")
            body_part=rest[split_pos:].lstrip(" .:-")
            if art_match:
                full_heading=f"{unit_prefix}: {unit_name}" if unit_name else unit_prefix
            else:
                full_heading=f"{unit_prefix} {unit_name}" if unit_name else unit_prefix
            return full_heading,body_part

        if art_match:
            return f"{unit_prefix}: {rest}" if rest else unit_prefix,""
        else:
            return f"{unit_prefix} {rest}" if rest else unit_prefix,""

    def get_header_prefix(self):
        components=[]

        if self.state.doc_title:
            components.append(self.state.doc_title)
        if self.state.chapter:
            components.append(self.state.chapter)
        if self.state.article:
            components.append(self.state.article)
        if self.state.clause:
            components.append(self.state.clause)
        if self.state.point:
            components.append(self.state.point)

        if not components:
            return ""
        
        return f"[{' - '.join(components)}]"

    def process_block(self,block:RichBlock,zone:ZoneType):
        self.state.page_num=block.page_num
        text_clean=self.clean_text(block.text)

        if zone==ZoneType.INTRO_ZONE:
            self.state.doc_title="SỔ TAY SINH VIÊN HCMUS"
            self.state.chapter=None

            words = text_clean.split()
            first_line = block.lines_data[0]["text"] if block.lines_data else text_clean
            is_entity_header = bool(self.ENTITY_HEADER_PATTERN.search(first_line.strip()))

            is_intro_article = (
                block.is_full_bold and block.max_font_size >= 17.5 and is_entity_header
            ) or (block.max_font_size >= 20.0 and block.is_full_bold)

            is_intro_clause=(
                block.is_full_bold and
                12<=block.max_font_size<17.5 and
                len(words)<=15 and not text_clean.endswith(('.',':',';',','))
            )

            in_summary=bool(self.SUMMARY_TITLE_PATTERN.search(self.state.article or ""))
            is_numbered=bool(self.CLAUSE_PATTERN.search(text_clean))
            if block.is_full_bold and block.is_uppercase and in_summary and not self.state.clause and block.max_font_size<12:
                self.state.article=f"{self.state.article} {text_clean}"
                return self.snapshot_state(), "", self.get_header_prefix()

            is_intro_article=is_intro_article or (
                block.is_full_bold and bool(self.SUMMARY_TITLE_PATTERN.search(text_clean))
            )
            is_intro_clause=is_intro_clause or (in_summary and block.is_full_bold and is_numbered)

            if is_intro_article:
                self.state.article=text_clean
                self.state.reset_below_article()
                return self.snapshot_state(), "", self.get_header_prefix()

            elif is_intro_clause and self.state.article and self.CALENDAR_PROGRAM_PATTERN.search(text_clean):
                self.state.article=f"{self.state.article} - {text_clean}"
                self.state.reset_below_article()
                return self.snapshot_state(), "", self.get_header_prefix()

            elif is_intro_clause:
                # "1. Kiến thức" chỉ có nghĩa khi đi cùng mục cha ("CHUẨN ĐẦU RA").
                parent=re.sub(r"(^| - )\d+\. .*$","",self.state.clause or "") if is_numbered else ""
                self.state.clause=f"{parent} - {text_clean}" if parent else text_clean
                self.state.reset_below_clause()
                return self.snapshot_state(), "", self.get_header_prefix()
            
            return self.snapshot_state(), text_clean, self.get_header_prefix()

        # VÙNG POLICY_ZONE:
        # 1. Nối dòng Tiêu đề Văn bản bị ngắt dòng
        
        if block.page_num == self.last_title_page and 0 <= (block.y0 - self.last_title_y1) <= 60:
            if block.max_font_size >= 11.0 and (block.is_full_bold or block.is_uppercase):
                if (
                    not self.CHAPTER_PATTERN.search(text_clean)
                    and not self.ARTICLE_PATTERN.search(text_clean)
                    and not self.CLAUSE_PATTERN.search(text_clean)
                    and not self.ALPHA_SECTION_PATTERN.search(text_clean)
                ):
                    if self.state.doc_title:
                        self.state.doc_title = f"{self.state.doc_title} {text_clean}"
                        self.last_title_y1 = block.y1
                        return self.snapshot_state(), "", self.get_header_prefix()
        self.last_title_y1 = -1.0

        # 2. Nối dòng Tiêu đề CHƯƠNG bị ngắt dòng
        if block.page_num == self.last_chapter_page and 0 <= (block.y0 - self.last_chapter_y1) <= 60:
            if (block.max_font_size >= 11.0) and (block.is_full_bold or block.is_uppercase):
                if not self.ARTICLE_PATTERN.search(text_clean) and not self.CLAUSE_PATTERN.search(text_clean):
                    if self.state.chapter:
                        self.state.chapter = f"{self.state.chapter}: {text_clean}"
                        self.last_chapter_y1 = block.y1
                        return self.snapshot_state(), "", self.get_header_prefix()
        self.last_chapter_y1 = -1.0

        # Nối dòng tiêu đề Khoản/Phân mục in đậm bị PyMuPDF tách block.
        if block.page_num==self.last_clause_page and 0<=(block.y0-self.last_clause_y1)<=60:
            if block.max_font_size>=11.0 and (block.is_full_bold or block.first_line_is_bold):
                if not self.ARTICLE_PATTERN.search(text_clean) and not self.CLAUSE_PATTERN.search(text_clean):
                    if self.state.clause:
                        self.state.clause=f"{self.state.clause} {text_clean}"
                        self.last_clause_y1=block.y1
                        return self.snapshot_state(),"",self.get_header_prefix()
        self.last_clause_y1=-1.0

        # Nối dòng tiêu đề Điều/Mục La Mã in đậm bị tách block.
        if block.page_num==self.last_article_page and 0<=(block.y0-self.last_article_y1)<=60:
            if block.max_font_size>=11.0 and (block.is_full_bold or block.first_line_is_bold):
                if not self.ARTICLE_PATTERN.search(text_clean) and not self.CLAUSE_PATTERN.search(text_clean):
                    if self.state.article:
                        self.state.article=f"{self.state.article} {text_clean}"
                        self.last_article_y1=block.y1
                        return self.snapshot_state(),"",self.get_header_prefix()
        self.last_article_y1=-1.0

        # 3. Phát hiện Tiêu đề CHƯƠNG mới
        chap_match = self.CHAPTER_PATTERN.search(text_clean)
        if chap_match and ((block.is_full_bold or block.is_uppercase) and block.max_font_size >= 12.0):
            self.state.reset_below_doc()
            chap_num=chap_match.group(1).strip()
            chap_name=chap_match.group(3).strip() if chap_match.group(3) else ""
            if chap_name:
                self.state.chapter=f"{chap_num}: {chap_name}"
            else:
                self.state.chapter=chap_num
            
            self.last_chapter_y1 = block.y1
            self.last_chapter_page = block.page_num
            return self.snapshot_state(), "", self.get_header_prefix()

        # 4. Phát hiện VĂN BẢN MỚI (chỉ xét khi không phải là Chapter continuation hay Chapter title)
        if self.is_new_doc_title(block):
            self.state.reset_all()
            self.reset_trackers()
            self.state.doc_title = text_clean
            self.last_title_y1 = block.y1
            self.last_title_page = block.page_num
            return self.snapshot_state(), "", self.get_header_prefix()

        # 5. Phát hiện Tiêu đề ĐIỀU hoặc MỤC LA MÃ 
        is_article = bool(self.ARTICLE_PATTERN.search(text_clean)) and ((block.is_full_bold or block.first_line_is_bold) and block.max_font_size >= 11.5)
        is_roman = bool(self.ROMAN_SECTION_PATTERN.search(text_clean)) and ((block.is_full_bold or block.first_line_is_bold) and block.max_font_size >= 11.5)
        if is_roman or is_article:
            heading_title,remaining_body=self.extract_inline_heading(text_clean)
            if heading_title:
                self.state.reset_below_chapter()
                self.state.article=heading_title
                self.last_article_y1=block.y1
                self.last_article_page=block.page_num
                if remaining_body:
                    cl_match=self.CLAUSE_PATTERN.search(remaining_body)
                    if cl_match:
                        self.state.clause=cl_match.group(1)
                        body_after_clause=cl_match.group(2).strip()

                        pt_match=self.POINT_PATTERN.search(body_after_clause)
                        if pt_match:
                            self.state.point = pt_match.group(1)
                            return self.snapshot_state(), pt_match.group(2).strip(), self.get_header_prefix()
                        else:
                            return self.snapshot_state(), body_after_clause, self.get_header_prefix()
                    else:
                        return self.snapshot_state(), remaining_body, self.get_header_prefix()
                else:
                    return self.snapshot_state(), "", self.get_header_prefix()

        # 6. Phát hiện KHOẢN / Phân mục con 
        clause_match = self.CLAUSE_PATTERN.search(text_clean)
        if clause_match:
            self.state.reset_below_article()
            words=text_clean.split()
            ends_with_punct = text_clean.endswith(('.', ':', ';', ',')) or text_clean.lower().endswith('như sau')
            is_title_clause = (
                not ends_with_punct
                and len(words)<=15
                and (
                    block.is_full_bold
                    or (
                        block.first_line_is_bold
                        and block.max_font_size>=11.0
                    )
                )
            )
            if is_title_clause:
                self.state.clause = text_clean
                self.last_clause_y1=block.y1
                self.last_clause_page=block.page_num
                return self.snapshot_state(), "", self.get_header_prefix()
            else:
                self.state.clause=clause_match.group(1)

        # 7. Phát hiện điểm (a), b), c), d), đ)...)
        point_match = self.POINT_PATTERN.search(text_clean)
        if point_match:
            self.state.point=point_match.group(1)
        
        return self.snapshot_state(), text_clean, self.get_header_prefix()
