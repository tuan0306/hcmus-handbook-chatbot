from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import sys
from uuid import UUID

import pytest


BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
PDF_PATH = PROJECT_ROOT / "data" / "raw" / "STSV2025_ONLINE.pdf"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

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


@pytest.fixture(scope="session")
def real_chunks():
    # Chạy pipeline thật đúng một lần để không nhân thời gian của test suite
    assert PDF_PATH.is_file(), f"Không tìm thấy PDF kiểm thử: {PDF_PATH}"

    with IngestionPipeline(PDF_PATH) as pipeline:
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

    assert len(real_chunks) == 867
    assert counts == {"body": 797, "contact": 40, "table": 30}
    assert sum(len(chunk.page_numbers) > 1 for chunk in real_chunks if not chunk.is_table and not chunk.is_contact_card) == 64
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
        assert chunk.table_group_id is None
        assert chunk.table_part_index is None
        assert chunk.table_part_count is None
        assert not chunk.is_table_continuation
        assert chunk.table_title is None
        assert chunk.table_columns == ()


def test_real_pdf_contact_invariants_and_signals(real_chunks):
    pipeline_filter = IngestionPipeline("mock.pdf", parser=object()).contact_filter
    contacts = [chunk for chunk in real_chunks if chunk.is_contact_card]

    assert len(contacts) == 40
    for chunk in contacts:
        assert not chunk.is_table
        assert len(chunk.page_numbers) == 1
        assert len(chunk.raw_content) <= pipeline_filter.MAX_CONTACT_RAW_CHARS
        signals = pipeline_filter.extract_signals(chunk.raw_content)
        assert any(signals.values()), f"Contact chunk thiếu tín hiệu: {chunk.raw_content!r}"
        assert chunk.table_group_id is None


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
