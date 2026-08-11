from enum import Enum
import re
from typing import Optional, Tuple
from src.ingestion.pdf_parser import RichBlock

class ZoneType(str,Enum):
    INTRO_ZONE="INTRO_ZONE"
    APPENDIX_ZONE="APPENDIX_ZONE"
    POLICY_ZONE="POLICY_ZONE"

class ZoneDetector:
    POLICY_PATTERN=re.compile(
        r"^(QUY CHẾ|QUY ĐỊNH|NỘI QUY|HƯỚNG DẪN THỰC HIỆN|HƯỚNG DẪN ĐÁNH GIÁ|ĐIỀU LỆ|THÔNG TIN)\b",
        re.IGNORECASE | re.UNICODE
    )

    APPENDIX_PATTERN=re.compile(
        r"^(PHỤ LỤC|PHỤC LỤC|BẢNG PHỤ LỤC)\b",
        re.IGNORECASE | re.UNICODE
    )

    def __init__(self):
        self.current_zone=ZoneType.INTRO_ZONE
        self.last_transition_page=1

    def is_policy_trigger(self,block:RichBlock):
        text_clean = block.text.strip()
        if len(text_clean) < 6 or len(text_clean) > 200 or len(text_clean.split()) < 2:
            return False

        first_line=block.lines_data[0]["text"] if block.lines_data else block.text

        has_policy_keyword=bool(self.POLICY_PATTERN.search(first_line.strip()))
        is_heading_style=(block.max_font_size>=13.5) or (block.is_full_bold and block.max_font_size>=11.0) or (block.is_uppercase and block.is_full_bold)

        return has_policy_keyword and is_heading_style

    def is_appendix_trigger(self,block:RichBlock):
        text_clean = block.text.strip()
        if len(text_clean) < 6 or len(text_clean) > 200 or len(text_clean.split()) < 2:
            return False

        first_line=block.lines_data[0]["text"] if block.lines_data else block.text
        has_keyword=bool(self.APPENDIX_PATTERN.search(first_line.strip()))
        is_heading_style=(block.max_font_size>=13.5) or (block.is_full_bold and block.max_font_size>=11.0)

        return has_keyword and is_heading_style
        
    def update_zone(self,block:RichBlock):
        previous_zone=self.current_zone

        if self.is_appendix_trigger(block):
            self.current_zone=ZoneType.APPENDIX_ZONE
            self.last_transition_page=block.page_num
        
        elif self.is_policy_trigger(block):
            self.current_zone=ZoneType.POLICY_ZONE
            self.last_transition_page=block.page_num

        zone_changed=(self.current_zone != previous_zone)
        return self.current_zone,zone_changed

    def reset(self):
        self.current_zone = ZoneType.INTRO_ZONE
        self.last_transition_page = 1
    