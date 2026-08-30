import sys
from pathlib import Path
import pytest
import fitz

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from src.ingestion.table_extractor import TableExtractor
from src.ingestion.chunker import (
    BlockEvent,
    CaptionEvent,
    IngestionPipeline,
    TableEvent,
)
from src.ingestion.pdf_parser import RichBlock
from src.ingestion.state_machine import DocumentState
from src.ingestion.zone_detector import ZoneType


def create_caption_block(
    text: str,
    *,
    y0: float,
    y1: float,
    is_bold: bool = False,
) -> RichBlock:
    return RichBlock(
        text=text,
        page_num=1,
        bbox=(40.0, y0, 380.0, y1),
        max_font_size=10.0,
        bold_char_ratio=1.0 if is_bold else 0.0,
        is_full_bold=is_bold,
        first_line_is_bold=is_bold,
        is_uppercase=text.isupper(),
        lines_data=[],
    )


def test_chunker_associates_table_caption_without_duplicate_body():
    pipeline = IngestionPipeline("mock.pdf", parser=object())
    heading = create_caption_block(
        "2. Chuẩn ngoại ngữ đầu ra",
        y0=250.0,
        y1=270.0,
        is_bold=True,
    )
    lead = create_caption_block(
        "Các chứng chỉ được công nhận như sau:",
        y0=273.0,
        y1=295.0,
    )
    unrelated = create_caption_block(
        "Nội dung bình thường ở phía trên.",
        y0=180.0,
        y1=210.0,
    )
    table_bbox = (35.0, 300.0, 390.0, 500.0)

    events = pipeline._build_page_events(
        blocks=[unrelated, heading, lead],
        tables=[("| A |\n| --- |", table_bbox)],
    )

    table_events = [event for event in events if isinstance(event, TableEvent)]
    block_events = [event for event in events if isinstance(event, BlockEvent)]
    caption_events = [event for event in events if isinstance(event, CaptionEvent)]

    assert len(table_events) == 1
    assert table_events[0].caption == (
        "2. Chuẩn ngoại ngữ đầu ra\n"
        "Các chứng chỉ được công nhận như sau:"
    )
    assert [event.block for event in block_events] == [unrelated]
    assert [event.block for event in caption_events] == [heading, lead]

def test_unit_init_threshold_validation():
    print("\nTEST 1: Unit Test Khởi tạo & Kiểm tra Ngưỡng Overlap")
    
    # Hợp lệ
    extractor_default = TableExtractor()
    assert extractor_default.block_overlap_threshold == 0.50
    
    extractor_custom = TableExtractor(block_overlap_threshold=0.75)
    assert extractor_custom.block_overlap_threshold == 0.75
    
    extractor_zero = TableExtractor(block_overlap_threshold=0.0)
    assert extractor_zero.block_overlap_threshold == 0.0
    
    extractor_one = TableExtractor(block_overlap_threshold=1.0)
    assert extractor_one.block_overlap_threshold == 1.0
    
    # Ngoại lệ
    with pytest.raises(ValueError, match="block_overlap_threshold"):
        TableExtractor(block_overlap_threshold=-0.1)
        
    with pytest.raises(ValueError, match="block_overlap_threshold"):
        TableExtractor(block_overlap_threshold=1.05)

    with pytest.raises(ValueError, match="min_table_width_ratio"):
        TableExtractor(min_table_width_ratio=-0.1)

    with pytest.raises(ValueError, match="min_table_width_ratio"):
        TableExtractor(min_table_width_ratio=1.01)
        
    print("PASS Unit Test Khởi tạo & Validation ngưỡng!")

def test_unit_normalize_cell():
    print("\nTEST 2: Unit Test Chuẩn hóa Ô Bảng")
    
    # None
    assert TableExtractor.normalize_cell(None) == ""
    
    # NFKC Normalization & Ký tự ẩn
    raw_text = "  Sinh  viên\u00a0\u200bHCMUS\ufeff  "
    normalized = TableExtractor.normalize_cell(raw_text)
    assert normalized == "Sinh viên HCMUS"
    
    # Xuống dòng & khoảng trắng lặp
    multiline = "Dòng 1\n  Dòng 2 \t Dòng 3  "
    assert TableExtractor.normalize_cell(multiline) == "Dòng 1 Dòng 2 Dòng 3"
    
    # Escape Ký tự Pipe | trong Markdown
    pipe_text = "Điểm | Thang 10 | Xếp loại"
    escaped = TableExtractor.normalize_cell(pipe_text)
    assert escaped == "Điểm \\| Thang 10 \\| Xếp loại"
    
    # Kiểu dữ liệu số
    assert TableExtractor.normalize_cell(100) == "100"
    assert TableExtractor.normalize_cell(9.5) == "9.5"
    
    print("PASS Unit Test Chuẩn hóa ô bảng!")

def test_unit_normalize_bbox():
    print("\nTEST 3: Unit Test Chuẩn hóa & Kiểm tra BBox")
    
    # Hợp lệ
    bbox_tuple = (10, 20.5, 100, 200.0)
    assert TableExtractor.normalize_bbox(bbox_tuple) == (10.0, 20.5, 100.0, 200.0)
    
    bbox_list_str = ["10.0", "20.0", "100.0", "200.0"]
    assert TableExtractor.normalize_bbox(bbox_list_str) == (10.0, 20.0, 100.0, 200.0)
    
    # Ngoại lệ - Không iterable
    with pytest.raises(ValueError, match="BBox không hợp lệ"):
        TableExtractor.normalize_bbox(12345)
        
    # Ngoại lệ - Thiếu phần tử
    with pytest.raises(ValueError, match="BBox phải có đúng 4 phần tử"):
        TableExtractor.normalize_bbox((10, 20, 30))
        
    # Ngoại lệ - Ký tự không phải số
    with pytest.raises(ValueError, match="BBox chứa giá trị không hợp lệ"):
        TableExtractor.normalize_bbox(("10", "abc", "100", "200"))
        
    # Ngoại lệ - Tọa độ đảo ngược (x1 < x0 hoặc y1 < y0)
    with pytest.raises(ValueError, match="BBox có tọa độ đảo ngược"):
        TableExtractor.normalize_bbox((100, 20, 10, 200))
        
    with pytest.raises(ValueError, match="BBox có tọa độ đảo ngược"):
        TableExtractor.normalize_bbox((10, 200, 100, 20))
        
    print("PASS Unit Test Chuẩn hóa & Validation BBox!")

def test_unit_grid_to_markdown():
    print("\nTEST 4: Unit Test Chuyển đổi Grid sang Markdown Table")
    
    extractor = TableExtractor()
    
    # Grid rỗng hoặc None
    assert extractor.grid_to_markdown(None) == ""
    assert extractor.grid_to_markdown([]) == ""
    assert extractor.grid_to_markdown([[], []]) == ""
    assert extractor.grid_to_markdown([[None, None], ["", "  "]]) == ""
    
    # Grid tiêu chuẩn
    grid = [
        ["STT", "Hành vi vi phạm", "Hình thức"],
        ["1", "Thi hộ", "Buộc thôi học"],
        ["2", "Gian lận", "Cảnh cáo"]
    ]
    md = extractor.grid_to_markdown(grid)
    expected_lines = [
        "| STT | Hành vi vi phạm | Hình thức |",
        "| --- | --- | --- |",
        "| 1 | Thi hộ | Buộc thôi học |",
        "| 2 | Gian lận | Cảnh cáo |"
    ]
    assert md == "\n".join(expected_lines)
    
    # Grid hàng có độ dài không đều (Padding tự động theo max column = 3)
    uneven_grid = [
        ["Cột A", "Cột B"],
        ["Val 1"],                        # Thiếu cột 2, 3 -> padding ""
        ["Val 2", "Val 3", "Val 4"]        # 3 cột -> max column count = 3
    ]
    md_uneven = extractor.grid_to_markdown(uneven_grid)
    # Với 3 cột: mỗi dòng có 3 + 1 = 4 dấu pipe |. 4 dòng (1 header + 1 sep + 2 data) -> 4 * 4 = 16 pipes.
    assert md_uneven.count("|") == 4 * 4
    assert "| Val 1 |  |  |" in md_uneven
    assert "| Val 2 | Val 3 | Val 4 |" in md_uneven
    
    # Grid không có Header (hàng đầu tiên rỗng)
    no_header_grid = [
        ["", None],
        ["Dữ liệu 1", "Dữ liệu 2"]
    ]
    md_no_header = extractor.grid_to_markdown(no_header_grid)
    assert "| Cột 1 | Cột 2 |" in md_no_header
    assert "| Dữ liệu 1 | Dữ liệu 2 |" in md_no_header
    
    print("PASS Unit Test Chuyển đổi Grid sang Markdown Table!")

def test_unit_geometric_overlap():
    print("\nTEST 5: Unit Test Tính toán Hình học & Overlap BBox")
    
    extractor = TableExtractor(block_overlap_threshold=0.50)
    
    # Diện tích BBox
    box_a = (0.0, 0.0, 10.0, 10.0) # Area = 100.0
    assert TableExtractor.bbox_area(box_a) == 100.0
    
    # Giao nhau 100% (Block nằm hoàn toàn trong Table)
    table_box = (0.0, 0.0, 100.0, 100.0)
    block_inside = (10.0, 10.0, 30.0, 30.0) # Area = 400.0
    
    ratio_inside = extractor.block_table_overlap_ratio(block_inside, table_box)
    assert ratio_inside == 1.0
    assert extractor.is_block_inside_table(block_inside, table_box) is True
    
    # Giao nhau 50%
    block_half = (50.0, 0.0, 150.0, 100.0) # Width 100, Height 100 -> Area 10,000. Overlap with (0..100) is (50..100) -> Area 5000 -> 50%
    ratio_half = extractor.block_table_overlap_ratio(block_half, table_box)
    assert abs(ratio_half - 0.50) < 1e-5
    assert extractor.is_block_inside_table(block_half, table_box) is True
    
    # Giao nhau 25% (nhỏ hơn ngưỡng 50%)
    block_quarter = (75.0, 0.0, 175.0, 100.0) # Overlap is (75..100) -> 25%
    ratio_quarter = extractor.block_table_overlap_ratio(block_quarter, table_box)
    assert abs(ratio_quarter - 0.25) < 1e-5
    assert extractor.is_block_inside_table(block_quarter, table_box) is False
    
    # Giao nhau với ngưỡng tùy chỉnh trong tham số hàm (Custom overlap_threshold)
    assert extractor.is_block_inside_table(block_quarter, table_box, overlap_threshold=0.20) is True
    assert extractor.is_block_inside_table(block_quarter, table_box, overlap_threshold=0.30) is False
    
    # Tọa độ không giao nhau
    block_outside = (200.0, 200.0, 300.0, 300.0)
    assert extractor.block_table_overlap_ratio(block_outside, table_box) == 0.0
    assert extractor.is_block_inside_table(block_outside, table_box) is False
    
    # Ngoại lệ custom overlap_threshold không hợp lệ
    with pytest.raises(ValueError, match="overlap_threshold"):
        extractor.is_block_inside_table(block_inside, table_box, overlap_threshold=1.5)
        
    print("PASS Unit Test Tính toán Hình học & Overlap BBox!")

def test_unit_extract_tables_page_validation():
    print("\nTEST 6: Unit Test Validation page_num trong extract_tables_from_page")
    
    extractor = TableExtractor()
    doc = fitz.open() # Document rỗng
    page = doc.new_page()
    
    # page_num < 1 -> ValueError
    with pytest.raises(ValueError, match="page_num phải lớn hơn hoặc bằng 1"):
        extractor.extract_tables_from_page(page, page_num=0)
        
    # Trang rỗng không có bảng -> Trả về []
    tables = extractor.extract_tables_from_page(page, page_num=1)
    assert tables == []
    
    doc.close()
    print("PASS Unit Test Validation page_num!")

@pytest.fixture(scope="module")
def real_pdf_doc():
    pdf_path = (backend_dir.parent/ "data"/ "raw"/ "STSV2025_ONLINE.pdf")

    assert pdf_path.exists(), (f"Không tìm thấy PDF tại: {pdf_path}")
    doc = fitz.open(pdf_path)

    try:
        yield doc
    finally:
        doc.close()

@pytest.mark.parametrize(
    "page_num",
    [
        1,   # Trang bìa/artwork
        51,  # Artwork và font custom
        61,  # Chương I, Điều 1
        62,  # Body quy chế
        65,  # Điều 4 và các Điểm
    ],
)
def test_real_pdf_known_non_table_pages(real_pdf_doc,page_num: int):
    extractor = TableExtractor(
        block_overlap_threshold=0.50,
        min_table_width_ratio=0.25,
    )

    page = real_pdf_doc[page_num - 1]

    tables = extractor.extract_tables_from_page(
        page,
        page_num=page_num,
    )

    assert tables == [], (
        f"Trang {page_num} không có bảng thật nhưng "
        f"TableExtractor phát hiện {len(tables)} bảng.\n"
        f"Markdown candidates:\n"
        + "\n\n".join(
            markdown
            for markdown, _ in tables
        )
    )

@pytest.mark.parametrize(
    (
        "page_num",
        "expected_keywords",
    ),
    [
        (
            54,
            [
                "Tên chứng chỉ",
                "Nơi cấp chứng chỉ",
                "Mức điểm tối thiểu",
                "IELTS",
                "TOEFL",
            ],
        ),
        (
            115,
            [
                "Nội dung vi phạm",
                "Hình thức xử lý",
                "Tổ chức học, thi, kiểm tra thay",
                "buộc thôi học",
            ],
        ),
        (
            128,
            [
                "Nội dung",
                "Mức điểm",
                "Tham gia học tập",
                "Điểm trung bình tích lũy",
            ],
        ),
        (
            150,
            [
                "Học thay",
                "Thi, kiểm tra thay",
                "Đình chỉ 01 năm",
                "khóa luận tốt nghiệp",
            ],
        ),
    ],
)
def test_real_pdf_known_table_pages_semantically(real_pdf_doc,page_num: int,expected_keywords: list[str]):
    min_width_ratio = 0.25

    extractor = TableExtractor(block_overlap_threshold=0.50,min_table_width_ratio=min_width_ratio)
    page = real_pdf_doc[page_num - 1]

    tables = extractor.extract_tables_from_page(page,page_num=page_num)

    assert tables, (f"Không phát hiện được bảng thật tại trang {page_num}")

    combined_markdown = "\n\n".join(
        markdown
        for markdown, _ in tables
    )

    for keyword in expected_keywords:
        assert keyword.casefold() in (
            combined_markdown.casefold()
        ), (
            f"Bảng tại trang {page_num} thiếu keyword "
            f"{keyword!r}.\n"
            f"Markdown thực tế:\n"
            f"{combined_markdown[:3000]}"
        )

    page_width = float(page.rect.width)

    assert page_width > 0

    for markdown, bbox in tables:
        assert markdown.strip()
        assert markdown.startswith("| ")
        assert "\n| ---" in markdown

        assert len(bbox) == 4
        assert bbox[2] > bbox[0]
        assert bbox[3] > bbox[1]

        table_width = bbox[2] - bbox[0]
        width_ratio = table_width / page_width

        assert width_ratio >= min_width_ratio, (f"Bảng trang {page_num} có width ratio quá nhỏ: {width_ratio:.3f}")

def test_pipeline_groups_adjacent_multi_page_table_and_restores_header():
    pipeline = IngestionPipeline("mock.pdf", parser=object())
    pipeline.zone_detector.current_zone = ZoneType.POLICY_ZONE
    pipeline.state_machine.state = DocumentState(
        doc_title="Sổ tay sinh viên",
        article="Điều 10. Xử lý vi phạm",
        page_num=1,
    )

    columns = ("STT", "Nội dung vi phạm", "Hình thức xử lý")
    pipeline._emit_table(
        event=TableEvent(
            y0=440.0,
            markdown=(
                "| STT | Nội dung vi phạm | Hình thức xử lý |\n"
                "| --- | --- | --- |\n"
                "| 1 | Vi phạm lần đầu | Nhắc nhở |"
            ),
            bbox=(25.0, 440.0, 407.0, 570.0),
            caption="Bảng xử lý vi phạm",
        ),
        page_num=1,
        page_height=600.0,
    )

    pipeline.state_machine.state.page_num = 2
    pipeline._emit_table(
        event=TableEvent(
            y0=28.0,
            markdown=(
                "| 2 | Vi phạm lần hai | Cảnh cáo |\n"
                "| --- | --- | --- |\n"
                "| 3 | Vi phạm nghiêm trọng | Đình chỉ |"
            ),
            bbox=(25.0, 28.0, 407.0, 520.0),
        ),
        page_num=2,
        page_height=600.0,
    )
    pipeline._finalize_table_part_counts()

    first, second = pipeline._chunks
    assert first.table_group_id == second.table_group_id
    assert (first.table_part_index, second.table_part_index) == (1, 2)
    assert first.table_part_count == second.table_part_count == 2
    assert not first.is_table_continuation
    assert second.is_table_continuation
    assert second.table_title == "Bảng xử lý vi phạm"
    assert second.table_columns == columns
    assert "| STT | Nội dung vi phạm | Hình thức xử lý |" in second.raw_content
    assert "| 2 | Vi phạm lần hai | Cảnh cáo |" in second.raw_content


if __name__ == "__main__":
    print("BẮT ĐẦU KIỂM THỬ MODULE TABLE EXTRACTOR (table_extractor.py)")
    
    raise SystemExit(pytest.main([__file__,"-v","-s",]))
    
    print("   TẤT CẢ UNIT & INTEGRATION TEST CHO TABLE EXTRACTOR ĐÃ PASS 100%!")
