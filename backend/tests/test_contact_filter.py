from pathlib import Path
import sys
from dataclasses import fields

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import pytest
from src.ingestion.pdf_parser import PDFParser, RichBlock
from src.ingestion.zone_detector import ZoneDetector, ZoneType
from src.ingestion.schema import Chunk
from src.ingestion.contact_filter import ContactFilter


def create_mock_block(
    text: str,
    page_num: int = 7,
    bbox: tuple = (50.0, 100.0, 300.0, 150.0),
    max_font_size: float = 10.0,
    is_full_bold: bool = False,
):
    return RichBlock(
        text=text,
        page_num=page_num,
        bbox=bbox,
        max_font_size=max_font_size,
        bold_char_ratio=1.0 if is_full_bold else 0.0,
        is_full_bold=is_full_bold,
        first_line_is_bold=is_full_bold,
        is_uppercase=text.isupper(),
        lines_data=[]
    )

# 1. Chuẩn hóa chuỗi & Trích xuất Dấu hiệu (Signals)
def test_unit_normalize_and_first_line():
    """Kiểm tra chuẩn hóa Unicode NFKC, xóa ký tự ẩn và bóc tách dòng đầu tiên."""
    filter_app = ContactFilter()

    # Chuỗi chứa BOM (\ufeff), zero-width space (\u200b), non-breaking space (\u00a0)
    raw_text = "\ufeff\u200bĐịa chỉ:\u00a0 227  Nguyễn   Văn Cừ  \n\n  Phòng  B.02 "
    normalized = filter_app.normalize_text(raw_text)

    assert "227 Nguyễn Văn Cừ" in normalized, "Lỗi chuẩn hóa khoảng trắng dư thừa"
    assert "\u00a0" not in normalized and "\ufeff" not in normalized, "Lỗi không xóa ký tự ẩn"

    first_line = filter_app._first_non_empty_line(raw_text)
    assert first_line == "Địa chỉ: 227 Nguyễn Văn Cừ", f"Lỗi bóc tách dòng đầu: '{first_line}'"
    print("PASS Unit 1: Chuẩn hóa NFKC & Bóc tách dòng đầu tiên")


def test_unit_extract_signals():
    """Kiểm tra nhận diện Regex tín hiệu: Email, SĐT (Bàn/Di động), Website, Header, Keyword."""
    filter_app = ContactFilter()

    # 1. Email & SĐT bàn có mã vùng
    sig1 = filter_app.extract_signals("Email: pdt_khtn@hcmus.edu.vn - SĐT: (028) 6288 4499 (ext 1200)")
    assert sig1["has_email"] is True, "Không bắt được Email hcmus.edu.vn"
    assert sig1["has_phone"] is True, "Không bắt được SĐT bàn (028) 6288 4499"

    for landline in (
        "(028) 38 355 272",
        "(028) 62 884 499",
        "(028) 6288 4499",
    ):
        assert filter_app.extract_signals(landline)["has_phone"], (
            f"Không bắt được số điện thoại bàn: {landline}"
        )

    assert filter_app.extract_signals("1900.05.55.59")["has_phone"]

    # 2. SĐT di động & Website / Bare domain
    sig2 = filter_app.extract_signals("Hotline: 0968 918 018 - Website: https://hcmus.edu.vn/tuyen-sinh")
    assert sig2["has_phone"] is True, "Không bắt được SĐT di động 0968 918 018"
    assert sig2["has_website"] is True, "Không bắt được Website URL"
    assert sig2["has_contact_keyword"] is True, "Không bắt được keyword 'Hotline'"

    # 3. Contact Header
    sig3 = filter_app.extract_signals("Thông tin liên hệ:\nPhòng Công tác Sinh viên")
    assert sig3["has_contact_header"] is True, "Không bắt được Header 'Thông tin liên hệ:'"

    # 4. Văn bản quy định thông thường (Negative test)
    sig_neg = filter_app.extract_signals("Sinh viên phải tích lũy đủ số tín chỉ theo quy định của khóa học.")
    assert not any(sig_neg.values()), "Bắt nhầm tín hiệu trong văn bản thường!"

    for non_phone in (
        "MSSV 23123456",
        "Quyết định số 1234 5678",
        "Năm học 2025 - 2026",
    ):
        assert not filter_app.extract_signals(non_phone)["has_phone"], (
            f"Bắt nhầm số điện thoại trong: {non_phone}"
        )
    print("PASS Unit 2: Nhận diện tín hiệu Regex (Email, SĐT, Website, Header, Keyword)")


def test_normalize_pdf_symbol_glyphs_and_contact_directory_boundaries():
    filter_app=ContactFilter()

    assert filter_app.normalize_text("\uf0b7 Mục một\n\uf0e5 ni") == "• Mục một\n∑ ni"
    assert filter_app.is_contact_directory_header(
        create_mock_block("DANH MỤC ĐIỆN THOẠI CÁC ĐƠN VỊ")
    )
    assert filter_app.is_contact_directory_end(
        create_mock_block("LƯU Ý SINH VIÊN VỀ AN TOÀN")
    )

    broken_average=(
        "N\n\uf0e5\nn. a A\ni i\n= = N\n1 i\n\uf0e5\nn\ni\n"
        "Trong đó:\n=\n1 i"
    )
    assert filter_app.normalize_text(broken_average).startswith(
        "A = (∑ từ i=1 đến N của n_i × a_i)"
    )


def test_unit_is_contact_candidate():
    """Kiểm tra logic lọc ứng viên Contact Card."""
    filter_app = ContactFilter()

    b_email = create_mock_block("Gửi đơn về email: congtacsinhvien@hcmus.edu.vn")
    b_domain_context = create_mock_block("Website: fit.hcmus.edu.vn")
    b_domain_bare = create_mock_block("Truy cập fit.hcmus.edu.vn để xem chi tiết")
    b_normal = create_mock_block("Quy chế đào tạo trình độ đại học áp dụng từ năm 2025.")

    # Email là Strong signal -> Candidate ngay lập tức
    assert filter_app.is_contact_candidate(b_email) is True
    # Domain có keyword 'Website:' -> Contextual Candidate
    assert filter_app.is_contact_candidate(b_domain_context) is True
    # Bare domain không có keyword/header và không nằm trong group -> Không phải Candidate
    assert filter_app.is_contact_candidate(b_domain_bare, inside_contact_group=False) is False
    # Bare domain nằm trong nhóm Contact Card -> Contextual Candidate
    assert filter_app.is_contact_candidate(b_domain_bare, inside_contact_group=True) is True
    # Văn bản thường -> False
    assert filter_app.is_contact_candidate(b_normal) is False
    print("PASS Unit 3: Phân loại ứng viên Contact Card (Strong & Contextual)")


def test_unit_deduplicate_consecutive():
    """Kiểm tra khử trùng lặp các dòng text kề nhau."""
    parts = ["Phòng B.02", "Phòng B.02", "  Phòng B.02  ", "SĐT: 028.62884499"]
    dedup = ContactFilter._deduplicate_consecutive(parts)
    assert len(dedup) == 2, f"Lỗi deduplicate: {dedup}"
    assert dedup == ["Phòng B.02", "SĐT: 028.62884499"]
    print("PASS Unit 4: Khử trùng lặp nội dung block kề nhau")


# 2. UNIT TESTS: Tạo Contact Chunk & Kiểm tra Ràng buộc
def test_unit_build_contact_chunk_success():
    """Kiểm tra tạo thành công Contact Chunk trong INTRO_ZONE và POLICY_ZONE."""
    filter_app = ContactFilter()

    blocks = [
        create_mock_block("PHÒNG ĐÀO TẠO", page_num=7, is_full_bold=True),
        create_mock_block("Phòng B.02 - SĐT: (028) 62884499 (ext 1200)", page_num=7),
        create_mock_block("Email: pdt_khtn@hcmus.edu.vn", page_num=7)
    ]
    prefix = "[SỔ TAY SINH VIÊN HCMUS - PHÒNG ĐÀO TẠO]"

    # 1. Tạo trong INTRO_ZONE (Sử dụng DEFAULT_DOC_TITLE)
    chunk_intro = filter_app.build_contact_chunk(
        blocks=blocks,
        zone=ZoneType.INTRO_ZONE,
        header_prefix=prefix,
        article="PHÒNG ĐÀO TẠO"
    )

    assert isinstance(chunk_intro, Chunk)
    assert chunk_intro.is_contact_card is True
    assert chunk_intro.is_table is False
    assert chunk_intro.doc_title == "SỔ TAY SINH VIÊN HCMUS"
    assert chunk_intro.article == "PHÒNG ĐÀO TẠO"
    assert chunk_intro.page_num == 7
    assert chunk_intro.page_numbers == (7,)
    assert chunk_intro.page_start == 7
    assert chunk_intro.page_end == 7
    assert chunk_intro.page_label == "7"
    assert chunk_intro.header_prefix == prefix
    assert "pdt_khtn@hcmus.edu.vn" in chunk_intro.content
    assert chunk_intro.char_count == len(chunk_intro.content)
    assert chunk_intro.token_estimate > 0

    # 2. Tạo trong POLICY_ZONE (Yêu cầu phải có doc_title truyền vào)
    chunk_policy = filter_app.build_contact_chunk(
        blocks=blocks,
        zone=ZoneType.POLICY_ZONE,
        header_prefix="[QUY CHẾ XỬ LÝ KỶ LUẬT]",
        doc_title="QUY CHẾ XỬ LÝ KỶ LUẬT"
    )
    assert chunk_policy.doc_title == "QUY CHẾ XỬ LÝ KỶ LUẬT"
    assert chunk_policy.to_dict()["page_numbers"] == [7]
    print("PASS Unit 5: Khởi tạo Contact Chunk hợp lệ trong Intro & Policy Zone")


def test_unit_build_contact_chunk_exceptions():
    """Kiểm tra bắt lỗi ngoại lệ (Exceptions) đối với các tham số đầu vào vi phạm quy tắc."""
    filter_app = ContactFilter()
    b_valid = create_mock_block("Email: fit@hcmus.edu.vn", page_num=10)
    b_no_signal = create_mock_block("Đoạn văn không chứa thông tin liên hệ.", page_num=10)
    b_p11 = create_mock_block("SĐT: 0903123456", page_num=11)

    # 1. Danh sách block rỗng
    with pytest.raises(ValueError, match="Không thể tạo Contact Chunk từ danh sách block rỗng"):
        filter_app.build_contact_chunk([], ZoneType.INTRO_ZONE, "")

    # 2. Chứa block từ nhiều trang khác nhau
    with pytest.raises(ValueError, match="Contact Chunk không được chứa block từ nhiều trang"):
        filter_app.build_contact_chunk([b_valid, b_p11], ZoneType.INTRO_ZONE, "")

    # 3. Không chứa tín hiệu liên hệ nào
    with pytest.raises(ValueError, match="Contact Chunk phải chứa ít nhất một email"):
        filter_app.build_contact_chunk([b_no_signal], ZoneType.INTRO_ZONE, "")

    # 4. Vượt quá giới hạn ký tự tối đa (300 ký tự)
    long_text = "Email: test@hcmus.edu.vn " + ("Nội dung liên hệ dài... " * 20)
    b_long = create_mock_block(long_text, page_num=10)
    with pytest.raises(ValueError, match="Contact Card vượt quá giới hạn 300 ký tự"):
        filter_app.build_contact_chunk([b_long], ZoneType.INTRO_ZONE, "")

    # 5. POLICY_ZONE nhưng thiếu doc_title
    with pytest.raises(ValueError, match="Contact Card trong POLICY_ZONE phải có doc_title"):
        filter_app.build_contact_chunk([b_valid], ZoneType.POLICY_ZONE, "", doc_title=None)

    print("PASS Unit 6: Bắt lỗi ngoại lệ đầy đủ (Empty, Multi-page, No-signal, Overflow, Missing-doc)")


def test_unit_schema_multi_page_metadata():
    """Body chunk được phép chứa nhiều trang và vẫn giữ page_num tương thích."""
    chunk = Chunk(
        chunk_id="",
        content="Nội dung của cùng một mục đi xuyên trang.",
        raw_content="Nội dung của cùng một mục đi xuyên trang.",
        header_prefix="",
        zone=ZoneType.POLICY_ZONE,
        page_numbers=(11, 10, 11),
    )

    assert chunk.page_num == 10
    assert "page_num" not in {field.name for field in fields(Chunk)}
    assert chunk.page_numbers == (10, 11)
    assert chunk.page_start == 10
    assert chunk.page_end == 11
    assert chunk.page_label == "10-11"

    payload = chunk.to_qdrant_payload()
    assert payload["page_numbers"] == [10, 11]
    assert payload["page_start"] == 10
    assert payload["page_end"] == 11

    with pytest.raises(ValueError, match="phải nằm trọn trong một trang"):
        Chunk(
            chunk_id="",
            content="| A |\n| --- |",
            raw_content="| A |\n| --- |",
            header_prefix="",
            zone=ZoneType.POLICY_ZONE,
            page_numbers=(10, 11),
            is_table=True,
        )


# 3. INTEGRATION TEST: Quét PDF Thật
def test_integration_real_pdf_contact_cards():
    pdf_path = BACKEND_DIR.parent / "data" / "raw" / "STSV2025_ONLINE.pdf"
    assert pdf_path.exists(), f"Không tìm thấy file PDF tại: {pdf_path}"

    parser = PDFParser(pdf_path)
    parser.build_header_footer_blacklist()
    detector = ZoneDetector()
    filter_app = ContactFilter()

    contact_chunks = []
    current_group = []

    for page_num, page in enumerate(parser.doc, 1):
        if parser.is_skip_page(page, page_num):
            continue

        blocks = parser.extract_rich_blocks_from_page(page, page_num, apply_column_sort=True)

        for block in blocks:
            zone, _ = detector.update_zone(block)

            # Chỉ tìm Contact Card trong INTRO_ZONE
            if zone == ZoneType.INTRO_ZONE:
                if filter_app.is_contact_candidate(block):
                    current_group.append(block)
                else:
                    if current_group:
                        # Thử build Contact Chunk từ nhóm block liên hệ kề nhau
                        try:
                            chunk = filter_app.build_contact_chunk(
                                blocks=current_group,
                                zone=ZoneType.INTRO_ZONE,
                                header_prefix="[SỔ TAY SINH VIÊN HCMUS]",
                            )
                            contact_chunks.append(chunk)
                        except ValueError:
                            pass # Bỏ qua nếu nhóm vượt 300 ký tự hoặc không đạt chuẩn
                        current_group = []

    # Xử lý nhóm còn sót ở cuối
    if current_group:
        try:
            chunk = filter_app.build_contact_chunk(
                blocks=current_group,
                zone=ZoneType.INTRO_ZONE,
                header_prefix="[SỔ TAY SINH VIÊN HCMUS]",
            )
            contact_chunks.append(chunk)
        except ValueError:
            pass

    print(f"\nINTEGRATION TEST TRÊN PDF THẬT")
    print(f"  -> Tổng số Contact Chunks trích xuất thành công: {len(contact_chunks)}")

    assert len(contact_chunks) > 0, "Lỗi: Không trích xuất được Contact Chunk nào từ PDF thật!"

    # Verification 3 sample Chunks đầu tiên
    for idx, chk in enumerate(contact_chunks[:3], 1):
        assert chk.is_contact_card is True
        assert chk.zone == ZoneType.INTRO_ZONE.value
        assert chk.chunk_id != ""
        print(f"  * [Sample {idx}] P.{chk.page_num} | ID: {chk.chunk_id[:12]}... | Len: {chk.char_count} chars")
        print(f"    Raw content snippet: {repr(chk.raw_content[:70])}")

    print("PASS Integration Test: Quét PDF thật & sinh Contact Chunks hợp lệ 100%")
