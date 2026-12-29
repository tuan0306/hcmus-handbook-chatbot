from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import sys
from uuid import UUID

import pytest


BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent
PDF_PATH = PROJECT_ROOT / "data" / "raw" / "STSV2025_ONLINE.pdf"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from scripts.indexing.run_ingestion import EXCLUDED_PAGES, load_page_texts  # noqa: E402
from src.ingestion.chunker import (  # noqa: E402
    DeterministicTextSplitter,
    IngestionPipeline,
    SegmentSpan,
    TableEvent,
    TextSegment,
    TextSlice,
)
from src.ingestion.state_machine import DocumentState
from src.ingestion.zone_detector import ZoneType
from src.ingestion.validator import ChunkValidator, ValidationConfig


@pytest.fixture(scope="session")
def real_chunks():
    # Chạy pipeline thật đúng một lần để không nhân thời gian của test suite
    assert PDF_PATH.is_file(), f"Không tìm thấy PDF kiểm thử: {PDF_PATH}"

    with IngestionPipeline(PDF_PATH, excluded_pages=EXCLUDED_PAGES, page_texts=load_page_texts()) as pipeline:
        chunks = pipeline.run()

    assert chunks, "Pipeline PDF thật không sinh chunk"
    return chunks


def test_splitter_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        DeterministicTextSplitter(min_chars=0)
    with pytest.raises(ValueError):
        DeterministicTextSplitter(min_chars=100, max_chars=99)
    with pytest.raises(ValueError):
        DeterministicTextSplitter(overlap_chars=-1)
    with pytest.raises(ValueError):
        DeterministicTextSplitter(max_chars=100, overlap_chars=100)


def test_splitter_is_bounded_progressive_and_offset_exact():
    text = " ".join(
        f"Câu {index} mô tả một quy định học vụ rõ ràng."
        for index in range(120)
    )
    splitter = DeterministicTextSplitter(
        min_chars=180,
        max_chars=260,
        overlap_chars=45,
    )

    slices = splitter.split(text)

    assert len(slices) > 1
    assert all(0 < len(item.text) <= 260 for item in slices)
    assert all(item.text == text[item.start:item.end] for item in slices)
    assert all(left.start < right.start for left, right in zip(slices, slices[1:]))
    assert all(left.end > right.start for left, right in zip(slices, slices[1:]))
    assert slices[0].start == 0
    assert slices[-1].end == len(text)
    assert all(
        not (text[item.start - 1].isalnum() and text[item.start].isalnum())
        for item in slices[1:]
    )


def test_validator_rejects_corrupt_text_and_excluded_page_reference():
    pipeline = IngestionPipeline("mock.pdf", parser=object())
    chunk = pipeline._build_chunk(
        raw_content="Nội dung lỗi \x00 và \x01.",
        page_numbers=(50,),
        zone=ZoneType.POLICY_ZONE,
        state=DocumentState(doc_title="Quy chế", page_num=50),
        header_prefix="[Quy chế]",
    )

    report = ChunkValidator().validate(
        [chunk],
        excluded_pages={50: "CORRUPTED_TEXT_EXTRACTION_REQUIRES_OCR"},
    )
    codes = {issue.code for issue in report.issues}

    assert not report.is_valid
    assert "TEXT_CONTAINS_NULL_CHARACTER" in codes
    assert "TEXT_CONTAINS_CONTROL_CHARACTER" in codes
    assert "CHUNK_REFERENCES_EXCLUDED_PAGE" in codes
    assert report.stats.excluded_pages == {
        "50": "CORRUPTED_TEXT_EXTRACTION_REQUIRES_OCR"
    }


def test_table_title_ignores_marker_only_caption_and_hierarchy():
    event = TableEvent(0.0, "| A |\n| --- |", (0.0, 0.0, 1.0, 1.0), "a)")
    state = DocumentState(
        doc_title="Sổ tay sinh viên",
        article="Điều 7. Quyền của sinh viên",
        clause="7.",
        point="b)",
        page_num=1,
    )

    assert IngestionPipeline._table_title(event, state) == "Điều 7. Quyền của sinh viên"

    fragment_event = TableEvent(
        0.0,
        "| A |\n| --- |",
        (0.0, 0.0, 1.0, 1.0),
        "quả học tập được phân loại như sau:",
    )
    assert IngestionPipeline._table_title(fragment_event, state) == (
        "Điều 7. Quyền của sinh viên"
    )


def test_decorative_excerpt_label_is_not_emitted_as_body():
    pipeline=IngestionPipeline("mock.pdf",parser=object())
    pipeline._append_body(
        text="TRÍCH LƯỢC",
        page_num=1,
        zone=ZoneType.POLICY_ZONE,
        state=DocumentState(doc_title="Quy định",page_num=1),
    )
    pipeline._flush_body()

    assert pipeline._chunks == []


@pytest.mark.parametrize("value", [None, "", "   \n\t"])
def test_splitter_handles_empty_input(value):
    splitter = DeterministicTextSplitter()
    if value is None:
        with pytest.raises(ValueError):
            splitter.split(value)
    else:
        assert splitter.split(value) == []


def test_segment_join_and_page_mapping_are_exact():
    joined, spans = IngestionPipeline._join_segments(
        [
            TextSegment("abc", 10),
            TextSegment("defgh", 12),
            TextSegment("ijk", 13),
        ]
    )

    assert joined == "abc\ndefgh\nijk"
    assert spans == [
        SegmentSpan(0, 3, 10),
        SegmentSpan(4, 9, 12),
        SegmentSpan(10, 13, 13),
    ]
    assert IngestionPipeline._pages_for_slice(TextSlice("c\ndef", 2, 7), spans) == (10, 12)
    assert IngestionPipeline._pages_for_slice(TextSlice("ijk", 10, 13), spans) == (13,)

    with pytest.raises(RuntimeError):
        IngestionPipeline._pages_for_slice(TextSlice("x", 20, 21), spans)


def test_validator_rejects_numeric_only_body_as_page_artifact():
    pipeline=IngestionPipeline("mock.pdf",parser=object())
    chunk=pipeline._build_chunk(
        raw_content="148",
        page_numbers=(150,),
        zone=ZoneType.POLICY_ZONE,
        state=DocumentState(doc_title="Quy chế",page_num=150),
        header_prefix="[Quy chế]",
    )

    report=ChunkValidator().validate([chunk])

    assert not report.is_valid
    assert any(
        issue.code=="SUSPECTED_PAGE_NUMBER_ARTIFACT"
        for issue in report.issues
    )


def test_validator_short_body_issue_contains_review_context():
    pipeline=IngestionPipeline("mock.pdf",parser=object())
    state=DocumentState(doc_title="Quy chế",article="Điều 1",page_num=1)
    chunk=pipeline._build_chunk(
        raw_content="Nội dung ngắn.",
        page_numbers=(1,),
        zone=ZoneType.POLICY_ZONE,
        state=state,
        header_prefix="[Quy chế - Điều 1]",
    )
    validator=ChunkValidator(ValidationConfig(body_extreme_warning_chars=20))

    report=validator.validate([chunk])
    issue=next(item for item in report.issues if item.code=="BODY_EXTREMELY_SHORT")

    assert report.is_valid
    assert issue.details["raw_preview"]=="Nội dung ngắn."
    assert issue.details["article"]=="Điều 1"
    assert issue.details["content_length"]==len(chunk.content)


def test_body_buffer_crosses_page_but_flushes_when_hierarchy_changes():
    pipeline = IngestionPipeline(
        "mock.pdf",
        parser=object(),
        min_chunk_chars=1,
        max_chunk_chars=1000,
        overlap_chars=0,
    )
    first_state = DocumentState(doc_title="Quy chế", article="Điều 1", page_num=1)
    second_state = DocumentState(doc_title="Quy chế", article="Điều 2", page_num=3)

    pipeline._append_body(
        text="Nội dung cuối trang một.",
        page_num=1,
        zone=ZoneType.POLICY_ZONE,
        state=first_state,
    )
    pipeline._append_body(
        text="Nội dung đầu trang hai.",
        page_num=2,
        zone=ZoneType.POLICY_ZONE,
        state=first_state,
    )
    assert pipeline._chunks == []

    pipeline._append_body(
        text="Nội dung điều mới.",
        page_num=3,
        zone=ZoneType.POLICY_ZONE,
        state=second_state,
    )

    assert len(pipeline._chunks) == 1
    assert pipeline._chunks[0].page_numbers == (1, 2)
    assert pipeline._chunks[0].article == "Điều 1"

    pipeline._flush_body()
    assert pipeline._chunks[1].page_numbers == (3,)
    assert pipeline._chunks[1].article == "Điều 2"


@pytest.mark.parametrize(
    ("second_page", "second_bbox", "second_caption", "second_article"),
    [
        (3, (25.0, 20.0, 400.0, 500.0), "", "Điều 1"),
        (2, (25.0, 180.0, 400.0, 500.0), "", "Điều 1"),
        (2, (80.0, 20.0, 460.0, 500.0), "", "Điều 1"),
        (2, (25.0, 20.0, 400.0, 500.0), "Bảng mới", "Điều 1"),
        (2, (25.0, 20.0, 400.0, 500.0), "", "Điều 2"),
    ],
)
def test_table_continuation_rejects_each_broken_condition(
    second_page,
    second_bbox,
    second_caption,
    second_article,
):
    pipeline = IngestionPipeline("mock.pdf", parser=object())
    pipeline.zone_detector.current_zone = ZoneType.POLICY_ZONE
    pipeline.state_machine.state = DocumentState(
        doc_title="Quy chế",
        article="Điều 1",
        page_num=1,
    )
    markdown = "| A | B |\n| --- | --- |\n| 1 | x |"

    pipeline._emit_table(
        event=TableEvent(450.0, markdown, (25.0, 450.0, 400.0, 580.0), "Bảng gốc"),
        page_num=1,
        page_height=600.0,
    )
    pipeline.state_machine.state = DocumentState(
        doc_title="Quy chế",
        article=second_article,
        page_num=second_page,
    )
    pipeline._emit_table(
        event=TableEvent(second_bbox[1], markdown, second_bbox, second_caption),
        page_num=second_page,
        page_height=600.0,
    )

    first, second = pipeline._chunks
    assert first.table_group_id != second.table_group_id
    assert second.table_part_index == 1
    assert not second.is_table_continuation


def test_real_pdf_exact_baseline_distribution(real_chunks):
    counts = Counter(
        "table" if chunk.is_table else "contact" if chunk.is_contact_card else "body"
        for chunk in real_chunks
    )

    assert len(real_chunks) == 844
    assert counts == {"body": 777, "contact": 37, "table": 30}
    assert sum(len(chunk.page_numbers) > 1 for chunk in real_chunks if not chunk.is_table and not chunk.is_contact_card) == 45
    assert max(len(chunk.raw_content) for chunk in real_chunks if not chunk.is_table and not chunk.is_contact_card) == 999


def test_real_pdf_global_chunk_invariants(real_chunks):
    assert [chunk.chunk_index for chunk in real_chunks] == list(range(len(real_chunks)))
    assert len({chunk.chunk_id for chunk in real_chunks}) == len(real_chunks)

    for chunk in real_chunks:
        UUID(chunk.chunk_id)
        assert chunk.content
        assert chunk.raw_content
        assert chunk.char_count == len(chunk.content)
        assert chunk.token_estimate >= 1
        assert chunk.page_numbers == tuple(sorted(set(chunk.page_numbers)))
        assert all(page >= 1 for page in chunk.page_numbers)
        assert chunk.content.endswith(chunk.raw_content)
        assert not set(chunk.page_numbers).intersection(EXCLUDED_PAGES)
        assert "\ufffd" not in chunk.content
        assert not any(
            ord(char) < 32 and char not in "\t\n\r"
            for char in chunk.content
        )

        payload = chunk.to_qdrant_payload()
        assert "chunk_id" not in payload
        assert payload["page_numbers"] == list(chunk.page_numbers)
        assert payload["page_num"] == chunk.page_num
        assert payload["page_start"] == chunk.page_start
        assert payload["page_end"] == chunk.page_end
        assert payload["page_label"] == chunk.page_label


def test_real_pdf_body_invariants(real_chunks):
    body_chunks = [
        chunk
        for chunk in real_chunks
        if not chunk.is_table and not chunk.is_contact_card
    ]

    assert body_chunks
    for chunk in body_chunks:
        assert len(chunk.raw_content) <= 1000
        assert not chunk.raw_content.strip().isdigit()
        assert chunk.table_group_id is None
        assert chunk.table_part_index is None
        assert chunk.table_part_count is None
        assert not chunk.is_table_continuation
        assert chunk.table_title is None
        assert chunk.table_columns == ()


def test_real_pdf_contact_invariants_and_signals(real_chunks):
    pipeline_filter = IngestionPipeline("mock.pdf", parser=object()).contact_filter
    contacts = [chunk for chunk in real_chunks if chunk.is_contact_card]

    assert len(contacts) == 37
    for chunk in contacts:
        assert not chunk.is_table
        assert len(chunk.page_numbers) == 1
        assert len(chunk.raw_content) <= pipeline_filter.MAX_CONTACT_DIRECTORY_RAW_CHARS
        signals = pipeline_filter.extract_signals(chunk.raw_content)
        assert any(signals.values()), f"Contact chunk thiếu tín hiệu: {chunk.raw_content!r}"
        assert chunk.table_group_id is None

    combined="\n".join(chunk.raw_content for chunk in contacts)
    assert "(028) 38 355 272" in combined
    assert "(028) 62 884 499" in combined


def test_real_pdf_contact_directory_has_clean_metadata_and_atomic_routing(real_chunks):
    directory=[
        chunk
        for chunk in real_chunks
        if chunk.doc_title
        and chunk.doc_title.startswith("DANH MỤC ĐIỆN THOẠI")
    ]

    assert directory
    assert all(chunk.is_contact_card for chunk in directory)
    assert all(chunk.clause is None for chunk in directory)
    assert {chunk.page_num for chunk in directory} == {175,176}
    assert "1900.05.55.59" in "\n".join(
        chunk.raw_content for chunk in directory
    )


def test_real_pdf_formula_layouts_are_linearized(real_chunks):
    combined="\n".join(chunk.raw_content for chunk in real_chunks)

    assert "A = (∑ từ i=1 đến N của n_i × a_i)" in combined
    assert "R = (∑ từ i=1 đến N của r_i) / N" in combined
    assert "n. a A\ni i\n= = N" not in combined


def test_real_pdf_multiblock_headings_do_not_leak_as_body_fragments(real_chunks):
    body_texts={
        chunk.raw_content.strip()
        for chunk in real_chunks
        if not chunk.is_table and not chunk.is_contact_card
    }

    assert "nghiệp/dự án tốt nghiệp" not in body_texts
    assert "khởi nghiệp" not in body_texts


def test_real_pdf_logical_table_groups_are_complete(real_chunks):
    tables = [chunk for chunk in real_chunks if chunk.is_table]
    groups = defaultdict(list)
    for chunk in tables:
        groups[chunk.table_group_id].append(chunk)

    assert len(tables) == 30
    assert len(groups) == 9
    assert None not in groups

    multi_page_groups = set()
    for group_id, parts in groups.items():
        ordered = sorted(parts, key=lambda chunk: chunk.table_part_index)
        expected_indexes = list(range(1, len(ordered) + 1))

        assert [chunk.table_part_index for chunk in ordered] == expected_indexes
        assert all(chunk.table_part_count == len(ordered) for chunk in ordered)
        assert not ordered[0].is_table_continuation
        assert all(chunk.is_table_continuation for chunk in ordered[1:])
        assert all(chunk.table_title == ordered[0].table_title for chunk in ordered)
        assert all(chunk.table_columns == ordered[0].table_columns for chunk in ordered)
        assert all(len(chunk.page_numbers) == 1 for chunk in ordered)
        assert [chunk.page_num for chunk in ordered] == list(
            range(ordered[0].page_num, ordered[-1].page_num + 1)
        )

        if len(ordered) > 1:
            multi_page_groups.add(tuple(chunk.page_num for chunk in ordered))

    assert multi_page_groups == {
        (78, 79),
        (114, 115, 116, 117),
        tuple(range(128, 138)),
        tuple(range(149, 158)),
    }


def test_real_pdf_every_table_has_valid_canonical_markdown_header(real_chunks):
    tables = [chunk for chunk in real_chunks if chunk.is_table]

    for chunk in tables:
        markdown_lines = [
            line.strip()
            for line in chunk.raw_content.splitlines()
            if line.strip().startswith("|")
        ]
        assert len(markdown_lines) >= 2
        assert IngestionPipeline._split_markdown_row(markdown_lines[0]) == chunk.table_columns
        assert IngestionPipeline._is_markdown_separator(markdown_lines[1])
        assert len(chunk.table_columns) >= 1


def test_real_pdf_page_150_restores_header_without_losing_first_data_row(real_chunks):
    page_150 = [chunk for chunk in real_chunks if chunk.is_table and chunk.page_num == 150]
    assert len(page_150) == 1

    chunk = page_150[0]
    assert chunk.is_table_continuation
    assert chunk.table_part_index == 2
    assert chunk.table_part_count == 9
    assert chunk.table_columns[0] == "TT"
    assert chunk.table_columns[1] == "Nội dung vi phạm"
    assert "| TT | Nội dung vi phạm |" in chunk.raw_content
    assert "của CSĐT" in chunk.raw_content


def test_real_pdf_each_support_policy_keeps_its_own_title(real_chunks):
    def support_level(title):
        chunks=[chunk for chunk in real_chunks if chunk.doc_title==title]
        assert [chunk.clause for chunk in chunks]==[None,"1.","2.","3."], title
        return " ".join(chunks[2].raw_content.split())

    assert "60% mức lương cơ sở" in support_level("CHÍNH SÁCH SINH VIÊN DÂN TỘC THIỂU SỐ")
    assert "100% mức lương cơ sở" in support_level("CHÍNH SÁCH SINH VIÊN DÂN TỘC THIỂU SỐ RẤT ÍT NGƯỜI")
    assert "80% mức lương cơ sở" in support_level("CHÍNH SÁCH SINH VIÊN KHUYẾT TẬT")
    general=[chunk for chunk in real_chunks if chunk.doc_title=="THÔNG TIN TRỢ CẤP XÃ HỘI"]
    assert [chunk.clause for chunk in general]==["1.","2.","3."]
    assert not any("CHÍNH SÁCH SINH VIÊN" in chunk.raw_content for chunk in real_chunks)


def test_real_pdf_two_calendars_are_distinguishable(real_chunks):
    midterms={
        chunk.article.rsplit(" - ",1)[-1]: chunk.raw_content
        for chunk in real_chunks
        if "KẾ HOẠCH NĂM HỌC" in (chunk.article or "") and chunk.clause=="HỌC KỲ 1"
    }
    assert "24/11 - 30/11/2025: THI GIỮA HK1" in midterms["CHƯƠNG TRÌNH CHUẨN"]
    assert "10/11 - 16/11/2025: THI GIỮA HK1" in midterms["CHƯƠNG TRÌNH ĐỀ ÁN"]
    calendar=[chunk for chunk in real_chunks if "KẾ HOẠCH NĂM HỌC" in (chunk.article or "")]
    assert len(calendar)==6 and all("CHƯƠNG TRÌNH" in chunk.header_prefix for chunk in calendar)


def _pages(chunks, *pages):
    return [chunk for chunk in chunks if set(chunk.page_numbers) & set(pages)]


def test_page_text_replaces_an_unreadable_page():
    class FakeParser:
        doc = [object()]

        def build_header_footer_blacklist(self):
            pass

    pipeline = IngestionPipeline(
        "mock.pdf",
        parser=FakeParser(),
        page_texts={1: "# KHOA HÓA HỌC\n\n## CƠ HỘI DU HỌC\n\nĐoạn một\nvẫn đoạn một.\n\nĐoạn hai."},
    )

    (chunk,) = pipeline.run()

    assert (chunk.article, chunk.clause, chunk.page_numbers) == ("KHOA HÓA HỌC", "CƠ HỘI DU HỌC", (1,))
    assert chunk.raw_content == "Đoạn một vẫn đoạn một.\nĐoạn hai."


def test_real_pdf_physics_outcomes_are_complete(real_chunks):
    outcomes = {chunk.clause: chunk.raw_content for chunk in _pages(real_chunks, 50)}

    assert {chunk.article for chunk in _pages(real_chunks, 50)} == {"KHOA VẬT LÝ - VẬT LÝ KỸ THUẬT"}
    assert [clause.removeprefix("CHUẨN ĐẦU RA - ") for clause in outcomes] == [
        "1. Kiến thức", "2. Kỹ năng mềm", "3. Thái độ", "4. Trách nhiệm nghề nghiệp",
    ]
    assert outcomes["CHUẨN ĐẦU RA - 1. Kiến thức"].startswith("- Vận dụng kiến thức cơ bản")
    assert outcomes["CHUẨN ĐẦU RA - 2. Kỹ năng mềm"].startswith("- Có các kỹ năng nghề nghiệp")


def test_real_pdf_environment_careers_continue_without_hidden_text(real_chunks):
    careers = _pages(real_chunks, 44)

    assert {chunk.article for chunk in careers} == {"KHOA MÔI TRƯỜNG"}
    assert "MEXT (Nhật Bản)" in "\n".join(chunk.raw_content for chunk in careers)
    assert not any("Thẻ Thư viện" in chunk.raw_content for chunk in careers)


def test_real_pdf_language_rules_are_not_filed_under_physics(real_chunks):
    rules = [chunk for chunk in _pages(real_chunks, 54, 55, 56) if not chunk.is_table]

    assert {chunk.article for chunk in rules} == {
        "TÓM TẮT QUY ĐỊNH VỀ CHUẨN TRÌNH ĐỘ NGOẠI NGỮ VÀ TỔ CHỨC HỌC NGOẠI NGỮ DÀNH CHO SINH VIÊN ĐẠI HỌC HỆ CHÍNH QUY"
    }
    assert [clause[:2] for clause in dict.fromkeys(chunk.clause for chunk in rules)] == ["1.", "2.", "3.", "4.", "5.", "6."]


@pytest.mark.parametrize(
    ("snippet", "article"),
    [
        ("HỆ THỐNG MỤC LỤC", "THƯ VIỆN"),
        ("CÔNG NGHỆ GIÁO DỤC: Ngành", "KHOA KHOA HỌC LIÊN NGÀNH"),
        ("Đại học Roskilde", "KHOA HÓA HỌC"),
        ("PINACO", "KHOA HÓA HỌC"),
        ("doantn@hcmus.edu.vn", "ĐOÀN TNCS HỒ CHÍ MINH TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN, ĐHQG-HCM"),
        ("hoisinhvien@hcmus.edu.vn", "HỘI SINH VIÊN VIỆT NAM TRƯỜNG ĐẠI HỌC KHOA HỌC TỰ NHIÊN, ĐHQG-HCM"),
        ("Luyện thi chứng chỉ quốc gia: VSTEP", "TRUNG TÂM NGOẠI NGỮ VÀ BỒI DƯỠNG VĂN HÓA"),
    ],
)
def test_real_pdf_content_is_filed_under_its_own_unit(real_chunks, snippet, article):
    assert {chunk.article for chunk in real_chunks if snippet in chunk.raw_content} == {article}


def test_real_pdf_it_majors_keep_their_specialisations(real_chunks):
    (majors,) = _pages(real_chunks, 19)

    assert majors.clause == "CÁC NGÀNH/CHUYÊN NGÀNH ĐÀO TẠO BẬC ĐẠI HỌC"
    assert "Kỹ thuật phần mềm" in majors.raw_content
    assert {chunk.clause for chunk in _pages(real_chunks, 21)} == {None}


def test_real_pdf_geology_contact_is_not_mixed_with_outcomes(real_chunks):
    (contact,) = [chunk for chunk in _pages(real_chunks, 23) if "khoadiachat@hcmus.edu.vn" in chunk.raw_content]

    assert contact.is_contact_card
    assert "(028) 38 355 271" in contact.raw_content and "ngttgiang@hcmus.edu.vn" in contact.raw_content


def test_real_pdf_zone_boundary_is_not_mixed_inside_body(real_chunks):
    body_chunks = [
        chunk
        for chunk in real_chunks
        if not chunk.is_table and not chunk.is_contact_card
    ]
    assert {chunk.zone for chunk in body_chunks} == {
        ZoneType.INTRO_ZONE,
        ZoneType.POLICY_ZONE,
    }
    assert all(isinstance(chunk.zone, ZoneType) for chunk in body_chunks)
