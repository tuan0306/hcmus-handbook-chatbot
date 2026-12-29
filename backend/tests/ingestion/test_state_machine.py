from pathlib import Path
import sys
BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
from src.ingestion.pdf_parser import RichBlock, PDFParser
from src.ingestion.zone_detector import ZoneDetector, ZoneType
from src.ingestion.state_machine import AdaptiveStateMachine

def create_mock_block(
    text: str,
    font_size: float = 12.0,
    is_full_bold: bool = False,
    is_first_bold: bool = False,
    y0: float = 100.0,
    y1: float = 120.0,
    page_num: int = 1
):
    return RichBlock(
        text=text,
        page_num=page_num,
        bbox=(50.0, y0, 500.0, y1),
        max_font_size=font_size,
        bold_char_ratio=1.0 if is_full_bold else 0.0,
        is_full_bold=is_full_bold,
        first_line_is_bold=is_first_bold or is_full_bold,
        is_uppercase=text.isupper(),
        lines_data=[{
            "text": text,
            "max_font_size": font_size,
            "is_bold": is_full_bold,
            "bold_char_ratio": 1.0 if is_full_bold else 0.0
        }]
    )


def test_policy_numbered_sentence_is_not_misclassified_as_clause_title():
    sm=AdaptiveStateMachine()
    first=create_mock_block(
        "1. Được nhập học đúng ngành đã trúng tuyển theo quy định của ĐHQG-",
        font_size=10.0,
        is_full_bold=False,
    )

    state,body,_=sm.process_block(first,ZoneType.POLICY_ZONE)

    assert state.clause=="1."
    assert body==first.text


def test_policy_bold_short_clause_title_is_still_recognized():
    sm=AdaptiveStateMachine()
    heading=create_mock_block(
        "2. Tiêu chuẩn xét khen thưởng",
        font_size=11.5,
        is_full_bold=True,
    )

    state,body,_=sm.process_block(heading,ZoneType.POLICY_ZONE)

    assert state.clause==heading.text
    assert body==""


def test_policy_heading_starts_a_new_document():
    """Ba chính sách trợ cấp từng mang chung tiêu đề "THÔNG TIN TRỢ CẤP XÃ HỘI" nên mức hỗ trợ bị lẫn nhau."""
    sm=AdaptiveStateMachine()
    sm.process_block(create_mock_block("THÔNG TIN TRỢ CẤP XÃ HỘI",is_full_bold=True,page_num=1),ZoneType.POLICY_ZONE)
    sm.process_block(create_mock_block("3. Thủ tục, hồ sơ:",is_full_bold=True,page_num=1,y0=300,y1=320),ZoneType.POLICY_ZONE)

    heading=create_mock_block("CHÍNH SÁCH SINH VIÊN KHUYẾT TẬT",is_full_bold=True,page_num=2,y0=28,y1=44)
    state,body,_=sm.process_block(heading,ZoneType.POLICY_ZONE)

    assert (state.doc_title,state.clause,body)==("CHÍNH SÁCH SINH VIÊN KHUYẾT TẬT",None,"")


def test_policy_word_inside_a_sentence_is_not_a_heading():
    sm=AdaptiveStateMachine()
    sm.process_block(create_mock_block("THÔNG TIN TRỢ CẤP XÃ HỘI",is_full_bold=True),ZoneType.POLICY_ZONE)

    sentence=create_mock_block("chính sách ưu tiên tuyển sinh và hỗ trợ học tập",y0=300,y1=320)
    state,body,_=sm.process_block(sentence,ZoneType.POLICY_ZONE)

    assert (state.doc_title,body)==("THÔNG TIN TRỢ CẤP XÃ HỘI",sentence.text)


def test_calendar_program_stays_in_the_header_of_every_semester():
    """Hai lịch năm học chỉ khác nhau ở tên chương trình, nên tên này phải đi theo mọi học kỳ."""
    sm=AdaptiveStateMachine()
    for text,size in (
        ("KẾ HOẠCH NĂM HỌC 2025 - 2026",24.0),
        ("ĐẠI HỌC HỆ CHÍNH QUY - CHƯƠNG TRÌNH ĐỀ ÁN",14.0),
        ("(Dự kiến)",14.0),
        ("HỌC KỲ 1",12.0),
        ("HỌC KỲ 2",12.0),
    ):
        state,body,_=sm.process_block(create_mock_block(text,font_size=size,is_full_bold=True),ZoneType.INTRO_ZONE)
        assert body==""

    assert state.article=="KẾ HOẠCH NĂM HỌC 2025 - 2026 - ĐẠI HỌC HỆ CHÍNH QUY - CHƯƠNG TRÌNH ĐỀ ÁN"
    assert state.clause=="HỌC KỲ 2"


def test_numbered_intro_heading_keeps_its_parent():
    """Thiếu mục cha thì "1. Kiến thức" không cho biết đó là chuẩn đầu ra."""
    sm=AdaptiveStateMachine()
    clauses=[
        sm.process_block(create_mock_block(text,font_size=size,is_full_bold=True),ZoneType.INTRO_ZONE)[0].clause
        for text,size in (("KHOA VẬT LÝ",24),("CHUẨN ĐẦU RA",14),("1. Kiến thức",12),("2. Kỹ năng mềm",12),("CƠ HỘI VIỆC LÀM",14))
    ]

    assert clauses==[None,"CHUẨN ĐẦU RA","CHUẨN ĐẦU RA - 1. Kiến thức","CHUẨN ĐẦU RA - 2. Kỹ năng mềm","CƠ HỘI VIỆC LÀM"]


def test_small_print_regulation_summary_gets_its_own_headings():
    """Trang 54: tiêu đề chỉ cỡ 9-10pt nên từng nằm dưới "KHOA VẬT LÝ"."""
    sm=AdaptiveStateMachine()
    sm.process_block(create_mock_block("KHOA VẬT LÝ",font_size=24,is_full_bold=True),ZoneType.INTRO_ZONE)
    title=("TÓM TẮT QUY ĐỊNH VỀ CHUẨN TRÌNH ĐỘ NGOẠI NGỮ VÀ TỔ CHỨC","HỌC NGOẠI NGỮ DÀNH CHO SINH VIÊN")
    for text in title:
        state,body,_=sm.process_block(create_mock_block(text,font_size=9.9,is_full_bold=True),ZoneType.INTRO_ZONE)
        assert body==""
    assert (state.article,state.clause)==(" ".join(title),None)

    state,body,_=sm.process_block(create_mock_block("3. Hiệu lực của chứng chỉ",font_size=9.2,is_full_bold=True),ZoneType.INTRO_ZONE)
    assert (state.clause,body)==("3. Hiệu lực của chứng chỉ","")

    state,body,_=sm.process_block(create_mock_block("b) Đối với chương trình đại trà:",font_size=8.5,is_full_bold=True),ZoneType.INTRO_ZONE)
    assert (state.clause,body)==("3. Hiệu lực của chứng chỉ","b) Đối với chương trình đại trà:")


def test_phone_number_prefix_is_not_promoted_to_clause():
    sm=AdaptiveStateMachine()
    block=create_mock_block(
        "0903.651.531, email: hoattdt@yahoo.com",
        font_size=10.0,
    )

    state,body,_=sm.process_block(block,ZoneType.POLICY_ZONE)

    assert state.clause is None
    assert body==block.text


def test_policy_multiblock_article_heading_is_joined_without_body_fragment():
    sm=AdaptiveStateMachine()
    first=create_mock_block(
        "Điều 10. Đánh giá đồ án tốt nghiệp, khóa luận tốt nghiệp/thực tập tốt",
        font_size=12.0,
        is_full_bold=True,
        y0=100.0,
        y1=120.0,
    )
    continuation=create_mock_block(
        "nghiệp/dự án tốt nghiệp",
        font_size=12.0,
        is_full_bold=True,
        y0=125.0,
        y1=145.0,
    )

    sm.process_block(first,ZoneType.POLICY_ZONE)
    state,body,_=sm.process_block(continuation,ZoneType.POLICY_ZONE)

    assert state.article.endswith("nghiệp/dự án tốt nghiệp")
    assert body==""


def test_policy_multiblock_clause_heading_is_joined_without_body_fragment():
    sm=AdaptiveStateMachine()
    first=create_mock_block(
        "4. Giáo dục kỹ năng: Kỹ năng sống, kỹ năng nghề nghiệp, việc làm và",
        font_size=12.0,
        is_full_bold=True,
        y0=100.0,
        y1=120.0,
    )
    continuation=create_mock_block(
        "khởi nghiệp",
        font_size=12.0,
        is_full_bold=True,
        y0=125.0,
        y1=145.0,
    )

    sm.process_block(first,ZoneType.POLICY_ZONE)
    state,body,_=sm.process_block(continuation,ZoneType.POLICY_ZONE)

    assert state.clause.endswith("khởi nghiệp")
    assert body==""

def test_unit_state_machine():
    print("\nPHẦN 1: UNIT TEST ADAPTIVE STATE MACHINE")
    sm = AdaptiveStateMachine()
    
    # 1. Test Bắt Đơn Vị trong VÙNG INTRO
    print("\n[TEST 1.1] Kiểm tra Bắt Thực thể Đơn vị trong INTRO_ZONE (Khoa / Phòng ban):")
    b_intro_entity = create_mock_block("KHOA CÔNG NGHỆ THÔNG TIN", font_size=24.0, is_full_bold=True, page_num=16)
    b_intro_body = create_mock_block("Văn phòng khoa đặt tại Tòa nhà I, Cơ sở 1 Nguyễn Văn Cừ.", font_size=10.0, is_full_bold=False, page_num=16)
    sm.process_block(b_intro_entity, ZoneType.INTRO_ZONE)
    state, body, prefix_intro = sm.process_block(b_intro_body, ZoneType.INTRO_ZONE)
    assert state.doc_title == "SỔ TAY SINH VIÊN HCMUS", f"Lỗi doc_title Intro: '{state.doc_title}'"
    assert state.article == "KHOA CÔNG NGHỆ THÔNG TIN", f"Lỗi bắt thực thể Khoa trong Intro: '{state.article}'"
    assert prefix_intro == "[SỔ TAY SINH VIÊN HCMUS - KHOA CÔNG NGHỆ THÔNG TIN]", f"Lỗi Header Intro: '{prefix_intro}'"
    print(f"  -> PASS Bắt Thực thể Intro: {state.article}")
    print(f"  -> PASS Header Intro: {prefix_intro}")
    
    # 2. Test Nối Dòng Tiêu Đề Chương ('Chương I' + 'NHỮNG QUY ĐỊNH CHUNG' & Trang 88 'QUY ĐỊNH CHUNG'):
    print("\n[TEST 1.2] Kiểm tra Nối Dòng Tiêu Đề Chương ('Chương I' + 'NHỮNG QUY ĐỊNH CHUNG' & Trang 88 'QUY ĐỊNH CHUNG'):")
    b_doc = create_mock_block("QUY CHẾ ĐÀO TẠO TRÌNH ĐỘ ĐẠI HỌC", font_size=16.0, is_full_bold=True)
    b_chap_l1 = create_mock_block("Chương I", font_size=13.0, is_full_bold=True, y0=50.0, y1=70.0)
    b_chap_l2 = create_mock_block("NHỮNG QUY ĐỊNH CHUNG", font_size=13.0, is_full_bold=True, y0=80.0, y1=100.0)
    b_art = create_mock_block("Điều 1. Phạm vi điều chỉnh và đối tượng áp dụng", font_size=12.0, is_full_bold=True)
    b_clause = create_mock_block("1. Quy chế này quy định việc đào tạo...", font_size=10.0, is_full_bold=False)
    sm.process_block(b_doc, ZoneType.POLICY_ZONE)
    sm.process_block(b_chap_l1, ZoneType.POLICY_ZONE)
    _, body_chap, _ = sm.process_block(b_chap_l2, ZoneType.POLICY_ZONE)
    sm.process_block(b_art, ZoneType.POLICY_ZONE)
    state, _, prefix_chap = sm.process_block(b_clause, ZoneType.POLICY_ZONE)
    assert state.chapter == "Chương I: NHỮNG QUY ĐỊNH CHUNG", f"Lỗi nối dòng Chương: Nhận được '{state.chapter}'"
    assert body_chap == "", f"Lỗi: Tên chương dòng 2 bị rơi xuống làm body text: '{body_chap}'"
    assert prefix_chap == "[QUY CHẾ ĐÀO TẠO TRÌNH ĐỘ ĐẠI HỌC - Chương I: NHỮNG QUY ĐỊNH CHUNG - Điều 1: Phạm vi điều chỉnh và đối tượng áp dụng - 1.]", f"Lỗi Header Prefix: '{prefix_chap}'"
    print(f"  -> PASS Nối Dòng Chương: {state.chapter}")

    # Test trường hợp Trang 88: Block 1 = 'Chương I', Block 2 = 'QUY ĐỊNH CHUNG' (chứa từ khóa QUY ĐỊNH)
    b_p88_c1 = create_mock_block("Chương I", font_size=13.0, is_full_bold=True, y0=50.0, y1=70.0, page_num=88)
    b_p88_c2 = create_mock_block("QUY ĐỊNH CHUNG", font_size=13.0, is_full_bold=True, y0=80.0, y1=100.0, page_num=88)
    sm_p88 = AdaptiveStateMachine()
    sm_p88.process_block(b_doc, ZoneType.POLICY_ZONE)
    sm_p88.process_block(b_p88_c1, ZoneType.POLICY_ZONE)
    state_p88, _, _ = sm_p88.process_block(b_p88_c2, ZoneType.POLICY_ZONE)
    assert state_p88.chapter == "Chương I: QUY ĐỊNH CHUNG", f"Lỗi trang 88: 'QUY ĐỊNH CHUNG' bị nuốt thành doc_title thay vì nối vào chapter! Nhận được chapter='{state_p88.chapter}'"
    assert state_p88.doc_title == "QUY CHẾ ĐÀO TẠO TRÌNH ĐỘ ĐẠI HỌC", "Lỗi: doc_title bị reset nhầm!"
    print(f"  -> PASS Sửa Lỗi Trang 88 (Chương I + QUY ĐỊNH CHUNG): {state_p88.chapter}")
    
    # 3. Test Bóc Tách Inline Clause trong Tiêu Đề ĐIỀU
    print("\n[TEST 1.3] Kiểm tra Bóc tách Inline Clause trong Tiêu đề Điều:")
    b_inline_art = create_mock_block(
        "Điều 15. Thi kết thúc học phần. 1. Mỗi học phần được tổ chức một kỳ thi chính.",
        font_size=12.0,
        is_first_bold=True
    )
    state, body_art, prefix_art = sm.process_block(b_inline_art, ZoneType.POLICY_ZONE)
    assert state.article == "Điều 15: Thi kết thúc học phần", f"Lỗi tách inline Điều: Nhận được '{state.article}'"
    assert state.clause == "1.", f"Lỗi tách Khoản inline: Nhận được '{state.clause}'"
    assert "Mỗi học phần được tổ chức" in body_art, f"Lỗi mất nội dung thân bài: '{body_art}'"
    print(f"  -> PASS Inline Article: article='{state.article}', clause='{state.clause}'")
    print(f"  -> PASS Header Inline Article: {prefix_art}")
    
    # 4. Test Bóc Tách Inline Clause & Point trên CÙNG 1 DÒNG
    print("\n[TEST 1.4] Kiểm tra Bóc tách Inline Cả Điều + Khoản 1 + Điểm a trên cùng 1 dòng:")
    b_inline_all = create_mock_block(
        "Điều 8. Xử lý kỷ luật. 1. a) Sinh viên mang tài liệu vào phòng thi bị đình chỉ.",
        font_size=12.0,
        is_first_bold=True
    )
    state, body_all, prefix_all = sm.process_block(b_inline_all, ZoneType.POLICY_ZONE)
    assert state.article == "Điều 8: Xử lý kỷ luật", f"Lỗi tách Điều: '{state.article}'"
    assert state.clause == "1.", f"Lỗi tách Khoản: '{state.clause}'"
    assert state.point == "a)", f"Lỗi tách Điểm: '{state.point}'"
    assert prefix_all == "[QUY CHẾ ĐÀO TẠO TRÌNH ĐỘ ĐẠI HỌC - Chương I: NHỮNG QUY ĐỊNH CHUNG - Điều 8: Xử lý kỷ luật - 1. - a)]", f"Lỗi Header All: '{prefix_all}'"
    print(f"  -> PASS Inline 3 Cấp (Điều -> 1. -> a)): {prefix_all}")
    
    # 5. Test Bóc Tách Inline Clause trong Tiêu Đề MỤC LA MÃ
    print("\n[TEST 1.5] Kiểm tra Bóc tách Inline Clause trong Mục La Mã (I., II.):")
    b_doc_nq = create_mock_block("NỘI QUY CƠ QUAN", font_size=15.0, is_full_bold=True)
    b_inline_roman = create_mock_block(
        "I. ĐỐI TƯỢNG ÁP DỤNG. 1. Cá nhân đang làm việc tại Trường ĐH KHTN.",
        font_size=12.0,
        is_full_bold=True
    )
    sm.process_block(b_doc_nq, ZoneType.POLICY_ZONE)
    state, body_roman, prefix_roman = sm.process_block(b_inline_roman, ZoneType.POLICY_ZONE)
    assert state.article == "I. ĐỐI TƯỢNG ÁP DỤNG", f"Lỗi tách inline Mục La Mã: Nhận được '{state.article}'"
    assert state.clause == "1.", f"Lỗi tách Khoản inline trong La Mã: Nhận được '{state.clause}'"
    assert prefix_roman == "[NỘI QUY CƠ QUAN - I. ĐỐI TƯỢNG ÁP DỤNG - 1.]", f"Lỗi Header La Mã: '{prefix_roman}'"
    print(f"  -> PASS Inline Roman Section: article='{state.article}', clause='{state.clause}'")
    print(f"  -> PASS Header La Mã Inline: {prefix_roman}")
    
    # 6. Test Phụ Lục
    print("\n[TEST 1.6] Kiểm tra Phụ Lục Đa Tầng (Tiêu đề Phụ lục -> 1. Nguyên tắc chung):")
    b_app_title = create_mock_block("PHỤ LỤC: MỘT SỐ NỘI DUNG VI PHẠM VÀ KHUNG XỬ LÝ KỶ LUẬT", font_size=14.0, is_full_bold=True)
    b_app_sec1 = create_mock_block("1. Nguyên tắc chung", font_size=12.0, is_full_bold=True)
    b_app_text = create_mock_block("Hình thức xử lý kỷ luật bao gồm: Khiển trách, cảnh cáo, buộc thôi học.", font_size=10.0, is_full_bold=False)
    sm.process_block(b_app_title, ZoneType.POLICY_ZONE)
    sm.process_block(b_app_sec1, ZoneType.POLICY_ZONE)
    state, _, prefix_app = sm.process_block(b_app_text, ZoneType.POLICY_ZONE)
    assert "PHỤ LỤC" in str(state.doc_title), f"Lỗi doc_title Phụ lục: '{state.doc_title}'"
    assert state.clause == "1. Nguyên tắc chung", f"Lỗi clause Phụ lục: '{state.clause}'"
    assert prefix_app == "[PHỤ LỤC: MỘT SỐ NỘI DUNG VI PHẠM VÀ KHUNG XỬ LÝ KỶ LUẬT - 1. Nguyên tắc chung]", f"Lỗi Header Phụ lục: '{prefix_app}'"
    print(f"  -> PASS Header Phụ Lục: {prefix_app}")

def test_integration_state_machine_on_real_pdf():
    print("\nPHẦN 2: INTEGRATION TEST STATE MACHINE TRÊN PDF THẬT ===")

    pdf_path = BACKEND_DIR.parent / "data" / "raw" / "STSV2025_ONLINE.pdf"

    parser=PDFParser(pdf_path)
    detector=ZoneDetector()
    sm=AdaptiveStateMachine()

    sample_headers=[]
    intro_entities = set()
    intro_sample_headers = []
    
    total_policy_blocks = 0
    blocks_with_doc = 0
    blocks_with_chapter = 0
    blocks_with_clause = 0
    blocks_with_point = 0
    blocks_with_article = 0

    for page_idx,page in enumerate(parser.doc):
        page_num=page_idx+1

        if parser.is_skip_page(page,page_num):
            continue

        is_intro=(detector.current_zone==ZoneType.INTRO_ZONE)
        blocks=parser.extract_rich_blocks_from_page(page,page_num,apply_column_sort=is_intro)

        for b in blocks:
            current_zone,_=detector.update_zone(b)
            state,body,prefix=sm.process_block(b,current_zone)

            if current_zone==ZoneType.INTRO_ZONE:
                if state.article:
                    intro_entities.add(state.article)
                if body and prefix and len(intro_sample_headers) < 15 and prefix not in intro_sample_headers:
                    intro_sample_headers.append(prefix)
            
            else:
                total_policy_blocks+=1
                if state.doc_title:
                    blocks_with_doc += 1
                if state.chapter:
                    blocks_with_chapter += 1
                if state.article:
                    blocks_with_article += 1
                if state.clause:
                    blocks_with_clause += 1
                if state.point:
                    blocks_with_point += 1
                
                if body and prefix and len(sample_headers)<20 and prefix not in sample_headers:
                    sample_headers.append(prefix)
    
    print(f"-> Thống kê vùng INTRO_ZONE: Nhận diện được {len(intro_entities)} Khoa/Phòng ban!")
    print(f"->               INTRO_ZONE: Nhận diện được {(intro_entities)}")
    print(f"-> Thống kê vùng POLICY_ZONE ({total_policy_blocks} blocks):")
    print(f"  - Khối có Doc Title: {blocks_with_doc / total_policy_blocks * 100:.1f}% ({blocks_with_doc}/{total_policy_blocks})")
    print(f"  - Khối có Chapter: {blocks_with_chapter} blocks")
    print(f"  - Khối có Article / Mục La Mã: {blocks_with_article / total_policy_blocks * 100:.1f}% ({blocks_with_article}/{total_policy_blocks})")
    print(f"  - Khối có Khoản (Clause): {blocks_with_clause} blocks")
    print(f"  - Khối có Điểm (Point): {blocks_with_point} blocks")
    
    print("\n-> MẪU HEADER TRÍCH XUẤT TỪ VÙNG INTRO_ZONE:")
    for header in intro_sample_headers:
        print(f"  * {header}")

    print("\n-> MẪU HEADER TRÍCH XUẤT TỪ VÙNG POLICY_ZONE:")
    for header in sample_headers:
        print(f"  * {header}")
    assert len(intro_entities) >= 15, f"Lỗi: Số lượng thực thể Intro nhận diện quá ít ({len(intro_entities)})"
    assert blocks_with_doc / total_policy_blocks > 0.95, (
        f"Lỗi: Tỷ lệ mất Doc Title vượt quá 5%! Thực tế: {blocks_with_doc}/{total_policy_blocks} "
        f"({blocks_with_doc / total_policy_blocks * 100:.1f}%)"
    )
    print("\nẤT CẢ TEST ADAPTIVE STATE MACHINE ĐÃ PASS HOÀN HẢO! <<<")
