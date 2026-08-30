import logging
import unicodedata
from typing import TypeAlias

import fitz

logger = logging.getLogger(__name__)

BBox: TypeAlias=tuple[float,float,float,float,]
ExtractedTable: TypeAlias=tuple[str,BBox]

class TableExtractor:
    def __init__(self,block_overlap_threshold=0.50,min_table_width_ratio= 0.25):
        if not 0.0<=block_overlap_threshold<=1.0:
            raise ValueError("block_overlap_threshold phải nằm trong khoảng [0.0, 1.0]")

        if not 0.0 <= min_table_width_ratio <= 1.0:
            raise ValueError("min_table_width_ratio phải nằm trong khoảng [0.0, 1.0]")
        
        self.block_overlap_threshold=block_overlap_threshold
        self.min_table_width_ratio= min_table_width_ratio
    
    @staticmethod
    def normalize_cell(value:object):
        if value is None:
            return ""
                   
        text=unicodedata.normalize("NFKC",str(value))
        text=(text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", ""))

        text=" ".join(text.split())

        return text.replace("|","\\|")
    
    @staticmethod
    def normalize_bbox(bbox:object)->BBox:
        try:
            values=tuple(bbox)
        except TypeError as exc:
            raise ValueError(f"BBox không hợp lệ: {bbox!r}") from exc

        if len(values)<4:
            raise ValueError(f"BBox phải có đúng 4 phần tử: {values!r}")

        try:
            x0,y0,x1,y1=(float(value) for value in values)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"BBox chứa giá trị không hợp lệ: {values!r}") from exc
        
        if x1<x0 or y1<y0:
            raise ValueError(f"BBox có tọa độ đảo ngược: {values!r}")

        return x0,y0,x1,y1
    
    def grid_to_markdown(self,grid:object):
        if not grid:
            return ""
        
        normalized_rows: list[list[str]] = []

        for raw_row in grid:
            if raw_row is None:
                continue

            try:
                row=[self.normalize_cell(cell) for cell in raw_row]
            except TypeError:
                logger.warning("Bỏ qua table row không iterable: %r",raw_row,)
                continue

            normalized_rows.append(row)
        
        if not normalized_rows:
            return ""
        
        column_count=max(len(row) for row in normalized_rows)

        if column_count==0:
            return ""
        
        for row in normalized_rows:
            if len(row)<column_count:
                row.extend([""]*(column_count-len(row)))
            
            elif len(row)>column_count:
                del row[column_count:]
        
        if not any(cell for row in normalized_rows for cell in row):
            return ""
        
        header=list(normalized_rows[0])

        if not any(header):
            header=[f"Cột {index + 1}" for index in range(column_count)]
        
        markdown_lines=[
            "| "+" | ".join(header)+" |",
            "| "+" | ".join(["---"]*column_count)+" |",
        ]

        for row in normalized_rows[1:]:
            markdown_lines.append("| "+" | ".join(row)+" |")
        
        return "\n".join(markdown_lines).strip()

    def extract_tables_from_page(self,page:fitz.Page,page_num:int):
        if page_num<1:
            raise ValueError("page_num phải lớn hơn hoặc bằng 1")
        
        try:
            table_finder=page.find_tables(
                vertical_strategy="lines_strict",
                horizontal_strategy="lines_strict"
            )
        except Exception as exc:
            logger.warning("Không thể chạy find_tables() tại trang %s: %s",page_num,exc,)
            return []
        
        tables=getattr(table_finder,"tables",None)

        if not tables:
            return []
        
        result:list[ExtractedTable]=[]

        for table_index,table in enumerate(tables,start=1):
            try:
                bbox=self.normalize_bbox(table.bbox)
                table_width=bbox[2]-bbox[0]
                page_width = float(page.rect.width)

                if page_width <= 0:
                    logger.warning(
                        "Bỏ qua table candidate vì trang %s có chiều rộng không hợp lệ: %s",
                        page_num,
                        page_width,
                    )
                    continue

                width_ratio = table_width / page_width
                if width_ratio<self.min_table_width_ratio:
                    logger.debug("Bỏ candidate table nhỏ tại trang %s, ""table index %s: width_ratio=%.3f",page_num,table_index,width_ratio)
                    continue
                grid=table.extract()

                markdown=self.grid_to_markdown(grid)

                if not markdown:
                    logger.debug("Bỏ qua bảng rỗng tại trang %s, ""table index %s",page_num,table_index,)
                    continue

                result.append((markdown,bbox))
            except Exception as exc:
                logger.warning("Không thể xử lý bảng %s tại trang %s: %s",table_index,page_num,exc,)
                continue
        
        return result
    
    @staticmethod
    def bbox_intersection_area(first_bbox:BBox,second_bbox:BBox):
        first_x0, first_y0, first_x1, first_y1=(first_bbox)
        second_x0, second_y0, second_x1, second_y1=(second_bbox)
        intersection_x0=max(first_x0,second_x0)
        intersection_y0=max(first_y0,second_y0)
        intersection_x1=min(first_x1,second_x1)
        intersection_y1 = min(first_y1,second_y1)

        width=max(0.0,intersection_x1-intersection_x0)
        height = max(0.0,intersection_y1 - intersection_y0)
        return width*height

    @staticmethod
    def bbox_area(bbox: BBox):
        x0, y0, x1, y1 = bbox

        width = max(0.0,x1 - x0)
        height = max(0.0,y1 - y0)
        return width * height

    def block_table_overlap_ratio(self,block_bbox:BBox,table_bbox:BBox):
        normalized_block_bbox=self.normalize_bbox(block_bbox)
        normalized_table_bbox=self.normalize_bbox(table_bbox)

        block_area=self.bbox_area(normalized_block_bbox)
        if block_area<=0:
            return 0.0
        
        intersection_area=self.bbox_intersection_area(normalized_block_bbox,normalized_table_bbox)
        return intersection_area/block_area
    
    def is_block_inside_table(self, block_bbox: BBox, table_bbox: BBox, overlap_threshold: float | None = None):
        threshold = self.block_overlap_threshold if overlap_threshold is None else overlap_threshold
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("overlap_threshold phải nằm trong khoảng [0.0, 1.0]")
        
        overlap_ratio=self.block_table_overlap_ratio(block_bbox,table_bbox)
        return overlap_ratio>=threshold
    
    
