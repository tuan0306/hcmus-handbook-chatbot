from pathlib import Path
import os
import sys
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
from src.ingestion.pdf_parser import RichBlock, PDFParser
from src.ingestion.zone_detector import ZoneDetector, ZoneType

def create_mock_block(text: str, font_size: float, is_full_bold: bool, is_upper: bool = False, page_num: int = 1):
    return RichBlock(
        text=text,
        page_num=page_num,
        bbox=(50.0, 100.0, 500.0, 120.0),
        max_font_size=font_size,
        bold_char_ratio=1.0 if is_full_bold else 0.0,
        is_full_bold=is_full_bold,
        first_line_is_bold=is_full_bold,
        is_uppercase=is_upper or text.isupper(),
        lines_data=[
            {"text": text, 
            "max_font_size": font_size, 
            "is_bold": is_full_bold, 
            "bold_char_ratio": 1.0 if is_full_bold else 0.0
            }
        ]
    )

def test_unit_zone_detector():
    print("\nPHẦN 1: UNIT TEST CÁC TRIGGER CỦA ZONE DETECTOR")

    detector=ZoneDetector()

    print("\n[TEST 1.1] Kiểm tra Policy Trigger:")
    b_pol_1 = create_mock_block("QUY CHẾ ĐÀO TẠO TRÌNH ĐỘ ĐẠI HỌC", font_size=16.0, is_full_bold=True)
    b_pol_2 = create_mock_block("QUY ĐỊNH ĐÁNH GIÁ KẾT QUẢ RÈN LUYỆN", font_size=14.0, is_full_bold=True)
    b_pol_3 = create_mock_block("NỘI QUY CƠ QUAN", font_size=14.0, is_full_bold=True)
    b_body = create_mock_block("Theo quy định tại Điều 15, sinh viên vi phạm sẽ bị cảnh báo học vụ.", font_size=9.0, is_full_bold=False)
    assert detector.is_policy_trigger(b_pol_1) is True, "Không bắt được Quy chế Đào tạo!"
    assert detector.is_policy_trigger(b_pol_2) is True, "Không bắt được Quy định Rèn luyện!"
    assert detector.is_policy_trigger(b_pol_3) is True, "Không bắt được Nội quy cơ quan!"
    assert detector.is_policy_trigger(b_body) is False, "Bắt nhầm text thân bài thành Tiêu đề!"
    print("  -> PASS: Bắt trúng toàn bộ Tiêu đề Quy chế/Nội quy và từ chối chính xác văn bản thường!")

    # 2. Test Appendix Trigger (Phụ lục Bảng biểu)
    print("\n[TEST 1.2] Kiểm tra Appendix Trigger:")
    b_app_1 = create_mock_block("PHỤ LỤC I: CHUẨN ĐẦU RA NGOẠI NGỮ", font_size=14.0, is_full_bold=True)
    b_app_body = create_mock_block("Sinh viên nộp chứng chỉ theo phụ lục I trước ngày 15/12.", font_size=9.0, is_full_bold=False)
    assert detector.is_appendix_trigger(b_app_1) is True, "Không bắt được Phụ lục I!"
    assert detector.is_appendix_trigger(b_app_body) is False, "Bắt nhầm câu văn nhắc tới phụ lục!"
    print("  -> PASS: Phân biệt chính xác Tiêu đề Phụ lục vs Đoạn văn nhắc tới phụ lục!")
    
    # 3. Test Cỗ máy Chuyển Vùng Thời Gian Thực & Cờ zone_changed
    print("\n[TEST 1.3] Kiểm tra luồng chuyển vùng thời gian thực:")
    detector.reset()
    assert detector.current_zone == ZoneType.INTRO_ZONE
    # Lần 1: Gặp Quy chế Đào tạo -> Chuyển sang POLICY_ZONE và zone_changed = True
    zone, changed = detector.update_zone(b_pol_1)
    assert zone == ZoneType.POLICY_ZONE and changed is True, "Lỗi chuyển sang POLICY_ZONE!"
    # Lần 2: Đọc tiếp body text trong Quy chế -> Vẫn ở POLICY_ZONE nhưng zone_changed = False
    zone, changed = detector.update_zone(b_body)
    assert zone == ZoneType.POLICY_ZONE and changed is False, "Cờ zone_changed bị bật sai khi đọc body text!"
    # Lần 3: Gặp Phụ lục Bảng biểu -> Chuyển sang APPENDIX_ZONE và zone_changed = True
    zone, changed = detector.update_zone(b_app_1)
    assert zone == ZoneType.APPENDIX_ZONE and changed is True, "Lỗi chuyển sang APPENDIX_ZONE!"
    # Lần 4: Gặp Quy định mới tiếp theo -> Quay lại POLICY_ZONE và zone_changed = True
    zone, changed = detector.update_zone(b_pol_2)
    assert zone == ZoneType.POLICY_ZONE and changed is True, "Lỗi chuyển lại POLICY_ZONE từ Phụ lục!"
    print("  -> PASS: Luồng chuyển vùng và cờ sự kiện zone_changed hoạt động hoàn hảo")

def test_integration_on_real_pdf():
    print("\nPHẦN 2: INTEGRATION TEST TRÊN FILE PDF THẬT")

    pdf_path = BACKEND_DIR.parent / "data" / "raw" / "STSV2025_ONLINE.pdf"

    parser=PDFParser(pdf_path)
    detector=ZoneDetector()

    print(f"Quét 179 trang của {pdf_path.name} để phát hiện ranh giới Zone...")

    transitions_log = []
    zone_stats = {ZoneType.INTRO_ZONE: 0, ZoneType.POLICY_ZONE: 0, ZoneType.APPENDIX_ZONE: 0}

    for page_idx,page in enumerate(parser.doc):
        page_num=page_idx+1
        if parser.is_skip_page(page,page_num):
            continue

        is_intro=(detector.current_zone==ZoneType.INTRO_ZONE)
        blocks=parser.extract_rich_blocks_from_page(page,page_num,apply_column_sort=is_intro)

        for b in blocks:
            old_zone=detector.current_zone
            current_zone,changed=detector.update_zone(b)
            zone_stats[current_zone]+=1

            if changed:
                transitions_log.append({
                    "from_zone":old_zone.value,
                    "to_zone":current_zone.value,
                    "page_num":page_num,
                    "trigger_text": b.text[:60] + "..." if len(b.text) > 60 else b.text
                })

    print(f"\n-> TỔNG KẾT NHẬT KÝ CHUYỂN VÙNG ({len(transitions_log)} lần chuyển vùng):")
    for log in transitions_log:
        print(f"  * [Trang {log['page_num']:03d}] {log['from_zone']} ---> {log['to_zone']}")
        print(f"      Khối kích hoạt: '{log['trigger_text']}'")
    print("\n-> PHÂN PHỐI SỐ LƯỢNG BLOCK THEO TỪNG VÙNG:")
    for z, count in zone_stats.items():
        print(f"  - {z.value}: {count} blocks")
    assert len(transitions_log) > 0, "Không phát hiện được bất kỳ lần chuyển vùng nào trên tài liệu thật"


if __name__ == "__main__":
    test_unit_zone_detector()
    test_integration_on_real_pdf()