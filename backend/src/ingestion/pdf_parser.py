from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
import fitz
from collections import Counter

@dataclass
class RichBlock:
    text: str
    page_num: int
    bbox: Tuple[float,float,float,float]
    max_font_size: float
    bold_char_ratio: float # Tỷ lệ ký tự in đậm trên tổng ký tự (0.0 -> 1.0)
    is_full_bold: bool # True nếu >= 70% ký tự trong block là in đậm
    first_line_is_bold: bool # True nếu dòng đầu tiên của block in đậm
    is_uppercase: bool # True nếu toàn bộ text là chữ in hoa
    lines_data: List[Dict[str,Any]]

    def __post_init__(self):
        self.text=self.text.strip()

    @property
    def x0(self):
        return self.bbox[0]
    
    @property
    def y0(self):
        return self.bbox[1]

    @property
    def x1(self):
        return self.bbox[2]

    @property
    def y1(self):
        return self.bbox[3]

    def __repr__(self):
        snippet = self.text[:30] + "..." if len(self.text) > 30 else self.text
        bold_tag = "FULL_BOLD" if self.is_full_bold else (f"BOLD:{self.bold_char_ratio:.1f}" if self.bold_char_ratio > 0 else "REGULAR")
        return f"<Block P.{self.page_num} | Y:{self.y0:.1f} | {bold_tag} | '{snippet}'>"

class PDFParser:
    # Chữ nhỏ hơn mức này là chữ ẩn còn sót của bản thiết kế, người đọc không thấy.
    MIN_VISIBLE_FONT_SIZE=2.0

    def __init__(self,pdf_path):
        self.pdf_path=pdf_path
        self.doc=fitz.open(pdf_path)
        self.header_footer_blacklist=set()

    @staticmethod
    def is_page_number_line(text, bbox, page_height, footer_margin=70.0):
        #Nhận diện số trang thuần số nằm trong vùng footer.

        normalized=str(text).strip()
        if not normalized.isdigit() or len(normalized)>4:
            return False

        try:
            _,y0,_,y1=(float(value) for value in bbox[:4])
            height=float(page_height)
        except (TypeError,ValueError,IndexError):
            return False

        if height<=0:
            return False

        return y0>=height-footer_margin or y1>=height-50.0
    
    def build_header_footer_blacklist(self,threshold_pages=15):
        line_counter=Counter()

        for page in self.doc:
            page_height=page.rect.height  
            text_instances=set()
            blocks=page.get_text("dict").get("blocks",[])

            for b in blocks:
                if b.get("type")!=0:
                    continue

                b_y0=b.get("bbox",[0,0,0,0])[1]
                b_y1=b.get("bbox",[0,0,0,0])[3]

                is_header_zone=b_y0<=50
                is_footer_zone=b_y1>=(page_height-50)

                if not (is_header_zone or is_footer_zone):
                    continue

                lines=b.get("lines",[])
                for l in lines:
                    spans=l.get("spans",[])
                    line_text=""
                    for s in spans:
                        line_text+=s.get("text","")
                    line_text=line_text.strip()
                    if len(line_text)>=3 and not line_text.isdigit():
                        text_instances.add(line_text)
            
            for line in text_instances:
                line_counter[line]+=1
        
        self.header_footer_blacklist={line for line,count in line_counter.items() if count>=threshold_pages}

        return self.header_footer_blacklist

    def is_skip_page(self,page:fitz.Page,page_num:int):
        text=page.get_text("text").strip()

        if len(text)<50:
            return True

        if page_num<=2 and len(text)<150:
            return True

        blocks=page.get_text("dict").get("blocks",[])

        for b in blocks:
            if b.get("type")!=0:
                continue

            lines=b.get("lines",[])
            for l in lines:
                spans=l.get("spans",[])
                line_text=""
                max_span_font=0
                for s in spans:
                    line_text=line_text+" "+s.get("text","")
                    max_span_font=max(max_span_font,s.get("size",0))
                line_text=line_text.strip()
                
                if "MỤC LỤC" in line_text.upper() and max_span_font>=14:
                    return True

        return False

    @staticmethod
    def _split_merged_block(block,x_mid):
        # PyMuPDF đôi khi dính hai tiêu đề ngang hàng của hai cột, hoặc dính tiêu đề với thân bài, vào một block.
        lines=[line for line in block.get("lines",[]) if any(span["text"].strip() for span in line["spans"])]
        left=[line for line in lines if line["bbox"][2]<=x_mid+10]
        right=[line for line in lines if line["bbox"][0]>=x_mid-10]
        columns=[left,right] if left and right and len(left)+len(right)==len(lines) else [lines]

        parts=[]
        for column in columns:
            heading_size=0
            for line in column:
                spans=[span for span in line["spans"] if span["text"].strip()]
                if not all(span["flags"]&16 and span["size"]>=12 for span in spans):
                    break
                heading_size+=1
            # Biểu tượng mạng xã hội ("f") cũng đậm và to nhưng không phải tiêu đề.
            if sum(len(span["text"].strip()) for line in column[:heading_size] for span in line["spans"])<4:
                heading_size=0
            parts.extend(part for part in (column[:heading_size],column[heading_size:]) if part)

        return [
            {**block,"lines":part,"bbox":(
                min(line["bbox"][0] for line in part),
                min(line["bbox"][1] for line in part),
                max(line["bbox"][2] for line in part),
                max(line["bbox"][3] for line in part),
            )}
            for part in parts
        ] if len(parts)>1 else [block]

    def extract_rich_blocks_from_page(self,page:fitz.Page,page_num,apply_column_sort=False):
        page_dict=page.get_text("dict")
        page_width=page.rect.width
        page_height=page.rect.height
        raw_blocks=page_dict.get("blocks",[])
        if apply_column_sort:
            raw_blocks=[
                part
                for block in raw_blocks
                for part in self._split_merged_block(block,page_width/2)
            ]
        extracted_blocks=[]

        for b in raw_blocks:
            if b.get("type")!=0:
                continue

            block_text_parts=[]
            max_font_size=0.0
            total_block_chars=0.0
            bold_block_chars=0.0
            lines_data=[]

            lines=b.get("lines",[])
            for l in lines:
                spans=l.get("spans",[])
                line_text_parts = []
                line_total_chars = 0
                line_bold_chars = 0
                line_max_font = 0.0

                for s in spans:
                    span_text=s.get("text","")
                    if not span_text or s.get("size",0.0)<self.MIN_VISIBLE_FONT_SIZE:
                        continue

                    font_size=round(s.get("size", 0.0), 1)
                    line_max_font=max(font_size,line_max_font)
                    max_font_size=max(max_font_size,font_size)

                    font_flags=s.get("flags",0)
                    font_name=str(s.get("font","")).lower()
                    is_span_bold=bool(
                        (font_flags & 16) or ("bold" in font_name) or
                        (font_name.endswith("-b")) or (font_name.endswith("-bold"))
                    )

                    span_char_count=len(span_text.strip())
                    line_total_chars+=span_char_count
                    if is_span_bold:
                        line_bold_chars+=span_char_count
                    
                    line_text_parts.append(span_text)
                
                line_full_text="".join(line_text_parts).strip()

                if self.is_page_number_line(
                    line_full_text,
                    l.get("bbox",b.get("bbox",(0,0,0,0))),
                    page_height,
                ):
                    continue

                # Bỏ qua nếu dòng này nằm trong blacklist Header/Footer
                if line_full_text in self.header_footer_blacklist:
                    continue

                if line_full_text:
                    block_text_parts.append(line_full_text)
                    total_block_chars+=line_total_chars
                    bold_block_chars+=line_bold_chars

                    line_is_bold=(line_bold_chars/line_total_chars>=0.7) if line_total_chars>0 else False

                    lines_data.append({
                        "text":line_full_text,
                        "max_font_size":line_max_font,
                        "is_bold":line_is_bold,
                        "bold_char_ratio":round(line_bold_chars / line_total_chars, 2) if line_total_chars > 0 else 0.0
                    })
            
            full_block_text="\n".join(block_text_parts).strip()
            if not full_block_text:
                continue

            bold_char_ratio=round(bold_block_chars/total_block_chars,2) if total_block_chars>0 else 0.0
            is_full_bold=bold_char_ratio>=0.7
            first_line_is_bold=lines_data[0]["is_bold"] if lines_data else False

            rich_block=RichBlock(
                text=full_block_text,
                page_num=page_num,
                bbox=tuple(b.get("bbox",(0,0,0,0))),
                max_font_size=max_font_size,
                bold_char_ratio=bold_char_ratio,
                is_full_bold=is_full_bold,
                first_line_is_bold=first_line_is_bold,
                is_uppercase=full_block_text.isupper(),
                lines_data=lines_data
            )

            extracted_blocks.append(rich_block)
        
        if apply_column_sort:
            return self._column_wise_y_sort(extracted_blocks,page_width)
        
        return sorted(extracted_blocks,key=lambda block: block.y0)

    def _column_wise_y_sort(self,blocks: List[RichBlock],page_width: float):
        if not blocks:
            return []

        x_mid = page_width / 2.0
        center_margin = max(20.0, page_width * 0.04)
        top_header_limit = 150.0

        sorted_by_y = sorted(
            blocks,
            key=lambda block: (block.y0, block.x0)
        )

        max_page_content_y = max(block.y1 for block in blocks)

        def block_width(block: RichBlock):
            return max(0.0, block.x1 - block.x0)

        def block_center_x(block: RichBlock):
            return (block.x0 + block.x1) / 2.0

        def crosses_center(block: RichBlock):
            return block.x0 < x_mid - 5.0 and block.x1 > x_mid + 5.0

        def strongly_crosses_center(block: RichBlock):
            return (
                block.x0 <= x_mid - center_margin
                and block.x1 >= x_mid + center_margin
            )

        def has_heading_style(block: RichBlock):
            return (
                block.is_full_bold
                or block.first_line_is_bold
                or block.max_font_size >= 13.5
            )

        def is_top_header(block: RichBlock):
            return (
                block.y0 <= top_header_limit
                and crosses_center(block)
                and has_heading_style(block)
                # Tiêu đề cột trái nằm phía trên thì khối này là mục con của nó.
                and not any(
                    other.y1 <= block.y0 and block_center_x(other) < x_mid and has_heading_style(other)
                    for other in blocks
                )
            )

        def is_full_width_divider(block: RichBlock):
            width_ratio = block_width(block) / page_width

            strong_center_divider = (
                strongly_crosses_center(block)
                and (
                    has_heading_style(block)
                    or width_ratio >= 0.60
                )
            )

            centered_heading = (
                crosses_center(block)
                and has_heading_style(block)
                and width_ratio >= 0.25
            )

            return strong_center_divider or centered_heading

        def is_footer(block: RichBlock) -> bool:
            distance_from_bottom = max_page_content_y - block.y1
            center_distance = abs(block_center_x(block) - x_mid)

            text = block.text.strip()
            is_short_text = len(text) <= 30
            is_centered = center_distance <= page_width * 0.15
            is_near_bottom = distance_from_bottom <= 15.0

            return is_short_text and is_centered and is_near_bottom

        def sort_subband(subband: List[RichBlock]):
            if not subband:
                return []

            if len(subband) == 1:
                return subband
            
            left_blocks=[b for b in subband if block_center_x(b)<x_mid]
            right_blocks=[b for b in subband if block_center_x(b)>=x_mid]

            if not left_blocks or not right_blocks:
                return sorted(subband,key=lambda b: (b.y0,b.y1))
            
            def has_y_overlap(b1: RichBlock, b2: RichBlock):
                return min(b1.y1,b2.y1)>max(b1.y0,b2.y0)+2

            has_parallel_columns=any(
                has_y_overlap(l,r)
                for l in left_blocks
                for r in right_blocks
            )

            if not has_parallel_columns:
                return sorted(subband,key=lambda b: (b.y0,b.x0))

            sorted_subband=sorted(subband,key=lambda b: (b.y0,b.x0))
            micro_bands: List[List[RichBlock]]=[]
            curr_band: List[RichBlock]=[sorted_subband[0]]
            curr_max_y1=sorted_subband[0].y1

            for b in sorted_subband[1:]:
                # Dải chỉ có tiêu đề thì thuộc về nội dung bên dưới nó, không đứng riêng.
                only_headings=all(c.is_full_bold for c in curr_band)
                if only_headings or b.y0<curr_max_y1+6.0:
                    curr_band.append(b)
                    curr_max_y1=max(curr_max_y1,b.y1)
                else:
                    micro_bands.append(curr_band)
                    curr_band=[b]
                    curr_max_y1=b.y1
            
            micro_bands.append(curr_band)

            res=[]
            for band in micro_bands:
                b_left=[b for b in band if block_center_x(b)<x_mid]
                b_right=[b for b in band if block_center_x(b)>=x_mid]

                if b_left and b_right and any(has_y_overlap(l,r) for l in b_left for r in b_right):
                    b_left.sort(key=lambda b: (b.y0,b.x0))
                    b_right.sort(key=lambda b: (b.y0,b.x0))
                    res.extend(b_left+b_right)
                else:
                    res.extend(sorted(band,key=lambda b: (b.y0,b.x0)))
            
            return res
        headers: List[RichBlock] = []
        footers: List[RichBlock] = []
        content_blocks: List[RichBlock] = []

        # Tách header/footer trước.
        for block in sorted_by_y:
            if is_footer(block):
                footers.append(block)
            elif is_top_header(block):
                headers.append(block)
            else:
                content_blocks.append(block)

        headers.sort(key=lambda block: (block.y0, block.x0))
        footers.sort(key=lambda block: (block.y0, block.x0))

        result: List[RichBlock] = []
        result.extend(headers)

        current_subband: List[RichBlock] = []

        def flush_subband() -> None:
            if not current_subband:
                return

            result.extend(sort_subband(current_subband))
            current_subband.clear()

        # Divider giữa trang chia nội dung thành các sub-band độc lập.
        for block in content_blocks:
            if is_full_width_divider(block):
                flush_subband()
                result.append(block)
            else:
                current_subband.append(block)

        flush_subband()
        result.extend(footers)

        return result
