from dataclasses import replace
from pathlib import Path
import sys

import pymupdf

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.ingestion.pdf_parser import PDFParser, RichBlock


def test_page_number_line_filter_is_geometry_aware():
    page_height=595.0

    assert PDFParser.is_page_number_line(
        "148",
        (206.0,532.5,390.0,557.6),
        page_height,
    )
    assert PDFParser.is_page_number_line(
        "5",
        (208.0,574.8,213.0,585.6),
        page_height,
    )

    # Số trong nội dung hoặc cell bảng không phải footer.
    assert not PDFParser.is_page_number_line(
        "148",
        (206.0,300.0,220.0,315.0),
        page_height,
    )
    assert not PDFParser.is_page_number_line(
        "Điều 148",
        (206.0,574.8,260.0,585.6),
        page_height,
    )

def read_page(tmp_path, *items):
    """Dựng một trang PDF thật từ các mục (x, y, cỡ chữ, đậm, chữ) rồi đọc lại theo cột."""
    document = pymupdf.open()
    page = document.new_page(width=421, height=595)
    for x, y, size, bold, text in items:
        page.insert_text((x, y), text, fontsize=size, fontname="hebo" if bold else "helv")
    path = tmp_path / "page.pdf"
    document.save(path)
    document.close()
    parser = PDFParser(path)
    blocks = parser.extract_rich_blocks_from_page(parser.doc[0], 1, apply_column_sort=True)
    parser.doc.close()
    return blocks


def test_hidden_text_is_not_extracted(tmp_path):
    blocks = read_page(tmp_path, (40, 100, 9, False, "Noi dung nhin thay"), (300, 330, 0.1, False, "Chu an cua trang khac"))

    assert [block.text for block in blocks] == ["Noi dung nhin thay"]


def test_side_by_side_headings_stay_with_their_own_column(tmp_path):
    """Trang 50: PyMuPDF gộp "1. Kiến thức" và "2. Kỹ năng mềm" vào một block vắt ngang hai cột."""
    left = [(30, 160 + 11 * row, 9, False, f"Trai {row}") for row in range(3)]
    right = [(222, 160 + 11 * row, 9, False, f"Phai {row}") for row in range(3)]
    merged = {
        "type": 0,
        "bbox": (30, 130, 310, 145),
        "lines": [
            {"bbox": (30, 130, 95, 145), "spans": [{"text": "1. Kien thuc", "size": 12.0, "flags": 16, "font": "x"}]},
            {"bbox": (222, 130, 310, 145), "spans": [{"text": "2. Ky nang", "size": 12.0, "flags": 16, "font": "x"}]},
        ],
    }
    assert [part["bbox"] for part in PDFParser._split_merged_block(merged, 210.5)] == [
        (30, 130, 95, 145),
        (222, 130, 310, 145),
    ]

    blocks = read_page(tmp_path, (30, 142, 12, True, "1. Kien thuc"), (222, 142, 12, True, "2. Ky nang"), *left, *right)

    text = "\n".join(block.text for block in blocks).splitlines()
    assert text == ["1. Kien thuc", "Trai 0", "Trai 1", "Trai 2", "2. Ky nang", "Phai 0", "Phai 1", "Phai 2"]


def test_heading_glued_to_its_body_becomes_a_separate_block():
    def line(y, text, size, flags):
        return {"bbox": (30, y, 200, y + size), "spans": [{"text": text, "size": size, "flags": flags, "font": "x"}]}

    body = line(120, "- Co van hoa nghe nghiep", 9.0, 0)
    heading = {"type": 0, "bbox": (30, 100, 200, 130), "lines": [line(100, "3. Thai do", 12.0, 16), body]}
    icon = {"type": 0, "bbox": (30, 100, 200, 130), "lines": [line(100, "f", 16.0, 16), body]}

    assert [len(part["lines"]) for part in PDFParser._split_merged_block(heading, 210.5)] == [1, 1]
    assert PDFParser._split_merged_block(icon, 210.5) == [icon]


def styled_block(text, bbox, bold=False, size=9.0):
    return replace(create_mock_block(text, bbox), is_full_bold=bold, first_line_is_bold=bold, max_font_size=size)


def column_order(*blocks):
    return [block.text for block in PDFParser.__new__(PDFParser)._column_wise_y_sort(list(blocks), 421.0)]


def test_unit_title_is_read_before_the_other_column():
    """Trang 13: cột phải bắt đầu cao hơn tên đơn vị ở cột trái nên từng mang tên đơn vị của trang trước."""
    assert column_order(
        styled_block("SẢN PHẨM", (212, 47, 291, 67), bold=True, size=16.0),
        replace(styled_block("thân phải", (210, 79, 400, 545)), first_line_is_bold=True),
        styled_block("THƯ VIỆN", (30, 128, 136, 158), bold=True, size=24.0),
        styled_block("thân trái", (29, 161, 199, 328)),
    ) == ["THƯ VIỆN", "thân trái", "SẢN PHẨM", "thân phải"]


def test_line_blocks_of_two_columns_are_not_interleaved():
    """Trang 23: mỗi dòng là một block, lệch nhau vài điểm giữa hai cột."""
    left = [styled_block(f"T{row}", (30, 100 + 12 * row, 200, 110 + 12 * row)) for row in range(4)]
    right = [styled_block(f"P{row}", (222, 101 + 12 * row, 400, 111 + 12 * row)) for row in range(4)]

    assert column_order(*left, *right) == ["T0", "T1", "T2", "T3", "P0", "P1", "P2", "P3"]


def test_sub_heading_does_not_jump_above_its_title():
    """Trang 22: tên học bổng vắt ngang trang từng bị xếp trước chữ "HỌC BỔNG"."""
    assert column_order(
        styled_block("HỌC BỔNG", (30, 71, 120, 94), bold=True, size=18.0),
        styled_block("Học bổng theo Quyết định 622", (31, 108, 353, 142), bold=True, size=14.0),
        styled_block("thân", (32, 146, 225, 209)),
    ) == ["HỌC BỔNG", "Học bổng theo Quyết định 622", "thân"]


def create_mock_block(text: str, bbox: tuple, page_num: int = 1) -> RichBlock:
    """Helper tạo RichBlock giả lập để phục vụ Unit Test."""
    return RichBlock(
        text=text,
        page_num=page_num,
        bbox=bbox,
        max_font_size=12.0,
        bold_char_ratio=0.0,
        is_full_bold=False,
        first_line_is_bold=False,
        is_uppercase=False,
        lines_data=[]
    )

def test_column_sort_unit_scenarios():
    """Unit test kiểm thử các kịch bản Column Sorting độc lập không cần file PDF thật."""
    print("\n--- [UNIT TEST] Kiểm thử thuật toán Column Sorting & Micro-Banding ---")
    parser = PDFParser.__new__(PDFParser)
    page_width = 600.0 # x_mid = 300.0

    # Scenario 1: Có tiêu đề giao trục ở giữa trang
    b_head = create_mock_block("HEADER", (50, 20, 550, 50))
    b_left1 = create_mock_block("LEFT_1", (50, 100, 280, 200))
    b_right1 = create_mock_block("RIGHT_1", (320, 100, 550, 200))
    b_mid_title = create_mock_block("MID_TITLE", (50, 250, 550, 280)) # Full-width giữa trang
    b_left2 = create_mock_block("LEFT_2", (50, 300, 280, 400))
    b_right2 = create_mock_block("RIGHT_2", (320, 300, 550, 400))
    b_foot = create_mock_block("FOOTER", (50, 750, 550, 780))

    raw_blocks = [b_right2, b_mid_title, b_left1, b_foot, b_right1, b_head, b_left2]
    sorted_blocks = parser._column_wise_y_sort(raw_blocks, page_width)
    result_texts = [b.text for b in sorted_blocks]

    expected_order = [
        "HEADER",
        "LEFT_1",
        "RIGHT_1",
        "MID_TITLE", # Phải nằm đúng giữa Sub-band 1 và Sub-band 2
        "LEFT_2",
        "RIGHT_2",
        "FOOTER"
    ]
    assert result_texts == expected_order, f"FAIL Scenario 1: Thu được {result_texts}"
    print("  ✓ Scenario 1: Tiêu đề giao trục giữa trang sắp xếp chính xác!")

    # Scenario 2: Đoạn văn ngắn/ngày tháng nằm giữa 1 cột
    block_a = create_mock_block("BLOCK_A_LEFT", (50, 100, 280, 140))
    block_b_date = create_mock_block("BLOCK_B_DATE", (310, 150, 480, 170)) # Lệch phải nhẹ, ngắn
    block_c = create_mock_block("BLOCK_C_LEFT", (50, 200, 280, 250))

    sorted_hole = parser._column_wise_y_sort([block_a, block_b_date, block_c], page_width)
    result_hole = [b.text for b in sorted_hole]
    assert result_hole == ["BLOCK_A_LEFT", "BLOCK_B_DATE", "BLOCK_C_LEFT"], f"FAIL Scenario 2: Lỗi 'hố đen'! Thu được: {result_hole}"
    print("  ✓ Scenario 2: Kịch bản 'Hố đen' (đoạn ngắn/ngày tháng) xử lý chính xác theo trật tự Y!")

    # Scenario 3: Bảo toàn 100% số lượng khối
    assert len(sorted_blocks) == len(raw_blocks), "FAIL Scenario 3: Làm mất khối văn bản khi sort!"
    print("  ✓ Scenario 3: Bảo toàn 100% số lượng khối văn bản!")


def test_pdf_parser():
    # 1. Chạy các Unit Test độc lập trước
    test_column_sort_unit_scenarios()

    pdf_path = BACKEND_DIR.parent / "data" / "raw" / "STSV2025_ONLINE.pdf"
    print(f"\nBẮT ĐẦU KIỂM THỬ INTEGRATION TRÊN PDF THẬT: {pdf_path.name}")

    parser = PDFParser(pdf_path)
    total_pages = len(parser.doc)

    print(f"\n[TEST 1] Kiểm tra nạp tài liệu:")
    print(f"  -> Tổng số trang: {total_pages} trang")
    assert total_pages > 0, "File PDF không có trang nào"

    print(f"\n[TEST 2] Quét và xây dựng Header/Footer Blacklist:")
    blacklist = parser.build_header_footer_blacklist(threshold_pages=5)
    print(f"  -> Phát hiện {len(blacklist)} dòng text rác lặp lại:")
    for noise in blacklist:
        print(f"     [NOISE]: '{noise}'")

    print(f"\n[TEST 3] Kiểm tra lọc trang Noise (Skip Page Detection):")
    skipped_pages = []
    for i, page in enumerate(parser.doc):
        page_num = i + 1
        if parser.is_skip_page(page, page_num):
            skipped_pages.append(page_num)
    print(f"  -> Tổng số trang được đánh dấu Skip ({len(skipped_pages)} trang): {skipped_pages}")
    assert len(skipped_pages) > 0, "Bộ lọc không phát hiện được trang bìa/mục lục nào"

    print(f"\n[TEST 4] Kiểm tra RichBlock & Character-Weighted Bold Tracking:")
    sample_pages = [5, 15, 45]
    for p_num in sample_pages:
        if p_num <= total_pages:
            page = parser.doc[p_num - 1]
            blocks = parser.extract_rich_blocks_from_page(page, p_num, apply_column_sort=False)
            print(f"\n  * [Trang {p_num}] Trích xuất được {len(blocks)} khối văn bản:")
            for b in blocks[:3]:
                print(f"     {b}")

    print(f"\n[TEST 5] Kiểm tra Column-Wise Y-Sorting với Assertions trên trang PDF thật:")
    intro_page_num = 15
    if intro_page_num <= total_pages:
        intro_page = parser.doc[intro_page_num - 1]
        raw_blocks = parser.extract_rich_blocks_from_page(intro_page, intro_page_num, apply_column_sort=False)
        sorted_blocks = parser.extract_rich_blocks_from_page(intro_page, intro_page_num, apply_column_sort=True)
        print(f"  -> Trang {intro_page_num} sau khi phân dải cột có {len(sorted_blocks)} khối văn bản:")
        for idx, b in enumerate(sorted_blocks, 1):
            snippet = b.text[:45].replace('\n', ' ')
            print(f"     [{idx:02d}] {b} (X0: {b.x0:.1f}, X1: {b.x1:.1f})")
            print(f"          Snippet: '{snippet}'")
        
        # Assert 1: Số lượng block trước và sau khi sort phải bằng nhau
        assert len(sorted_blocks) == len(raw_blocks), "Lỗi: Sorting làm thay đổi/mất số lượng khối!"
        # Assert 2: Tổng độ dài ký tự không bị thay đổi
        raw_char_count = sum(len(b.text) for b in raw_blocks)
        sorted_char_count = sum(len(b.text) for b in sorted_blocks)
        assert raw_char_count == sorted_char_count, "Lỗi: Sorting làm mất ký tự văn bản!"
        print("\n  ✓ Assertions cho trang PDF thật thành công (Bảo toàn 100% dữ liệu & khối)!")

    print(f"\nTẤT CẢ CÁC BÀI TEST CHO PDF PARSER ĐÃ PASS HOÀN HẢO!")
