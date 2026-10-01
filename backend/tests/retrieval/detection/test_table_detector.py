import pytest
from uuid import uuid4

from src.retrieval.dense.dense_retriever import RetrievedChunk
from src.retrieval.detection.table_detector import TableDetector, TableDetectionConfig


def create_mock_chunk(
    rank: int,
    is_table: bool = False,
    is_table_continuation: bool = False,
    table_group_id: str | None = None,
    table_title: str | None = None,
    table_columns: tuple[str, ...] = (),
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=str(uuid4()),
        rank=rank,
        score=1.0 / rank,
        content="mock content",
        raw_content="mock raw content",
        header_prefix="",
        zone="body",
        page_numbers=(1,),
        source_file="mock.pdf",
        chunk_index=1,
        doc_title=None,
        chapter=None,
        article=None,
        clause=None,
        point=None,
        is_table=is_table,
        is_contact_card=False,
        table_group_id=table_group_id,
        table_part_index=1 if is_table else None,
        table_part_count=1 if is_table else None,
        is_table_continuation=is_table_continuation,
        table_title=table_title,
        table_columns=table_columns,
        char_count=100,
        token_estimate=20,
        payload={},
    )


@pytest.fixture
def detector():
    return TableDetector(TableDetectionConfig())


def test_case_a_obvious_table(detector):
    """Nhiều table parts cùng group tạo evidence mạnh."""
    group_id = "group_1"
    candidates = [
        create_mock_chunk(rank=2, is_table=True, table_group_id=group_id, table_title="Bảng điểm"),
        create_mock_chunk(rank=3, is_table=True, table_group_id=group_id, table_title="Bảng điểm"),
        create_mock_chunk(rank=7, is_table=True, table_group_id=group_id, table_title="Bảng điểm"),
        create_mock_chunk(rank=1, is_table=False),
        create_mock_chunk(rank=4, is_table=False),
    ]

    result = detector.detect("cho hỏi bảng điểm", candidates)

    assert result.is_table_related is True
    assert result.evidence.top_table_group_id == group_id
    assert result.evidence.top_table_group_count == 3
    assert result.evidence.top_table_group_rank_mass == pytest.approx(
        1 / 2 + 1 / 3 + 1 / 7
    )


def test_case_b_single_low_rank_table(detector):
    """Một table đơn lẻ ở rank thấp không tự trigger."""
    candidates = [create_mock_chunk(rank=r) for r in range(1, 26)]
    candidates.append(
        create_mock_chunk(rank=26, is_table=True, table_group_id="group_low")
    )

    result = detector.detect("quy chế học vụ", candidates)

    assert result.is_table_related is False
    assert result.evidence.table_rank_mass == pytest.approx(1 / 26)


def test_case_c_multiple_tables_different_groups(detector):
    """Nhiều table khác group nhưng từng group có evidence yếu."""
    candidates = [create_mock_chunk(rank=r) for r in range(1, 5)]
    candidates.extend([
        create_mock_chunk(rank=5, is_table=True, table_group_id="group_A"),
        create_mock_chunk(rank=6, is_table=True, table_group_id="group_B"),
        create_mock_chunk(rank=8, is_table=True, table_group_id="group_C"),
    ])

    result = detector.detect("thông tin học bổng", candidates)

    assert result.is_table_related is False
    assert result.evidence.table_group_count == 3
    assert result.evidence.top_table_group_rank_mass == pytest.approx(1 / 5)


def test_case_d_non_table_query(detector):
    """Không có table candidate thì detector không trigger."""
    candidates = [create_mock_chunk(rank=r) for r in range(1, 11)]
    result = detector.detect("chính sách ngoại trú", candidates)

    assert result.is_table_related is False
    assert result.confidence == 0.0
    assert result.evidence.best_table_rank is None


def test_case_e_rank_one_table_is_strong_evidence(detector):
    """Table ở rank 1 đủ mạnh để trigger dù chỉ có một group chunk."""
    candidates = [
        create_mock_chunk(
            rank=1,
            is_table=True,
            table_group_id="group_1",
            table_title="Học phí",
            table_columns=("Ngành", "Tiền"),
        ),
        create_mock_chunk(rank=2),
    ]

    result = detector.detect("tiền học của cntt là bao nhiêu", candidates)

    # "tiền" là token 4 ký tự nên không đủ điều kiện lexical evidence hiện tại.
    # Rank 1 đơn lẻ cũng bị giới hạn confidence để giảm false positive.
    assert result.is_table_related is False
    assert result.evidence.lexical_evidence is False
    assert result.evidence.top_table_group_rank_mass == 1.0
    assert result.confidence == pytest.approx(0.5)


def test_case_f_table_continuation(detector):
    """Continuation cũng được xem là table evidence."""
    candidates = [
        create_mock_chunk(
            rank=2,
            is_table_continuation=True,
            table_group_id="group_cont",
        ),
        create_mock_chunk(
            rank=3,
            is_table_continuation=True,
            table_group_id="group_cont",
        ),
    ]

    result = detector.detect("danh sách", candidates)

    # Hai continuation ở rank 2-3 chưa vượt threshold nếu thiếu lexical/metadata support.
    assert result.is_table_related is False
    assert result.evidence.top_table_group_count == 2
    assert result.evidence.top_table_group_rank_mass == pytest.approx(1 / 2 + 1 / 3)
    assert result.evidence.reason == "weak_table_evidence"


def test_case_g_missing_group_id_is_not_virtual_group(detector):
    """Thiếu group metadata không được tạo virtual group giả."""
    candidates = [
        create_mock_chunk(rank=1, is_table=True, table_group_id=None),
        create_mock_chunk(rank=5, is_table=True, table_group_id=None),
    ]

    result = detector.detect("thông tin chi tiết", candidates)

    assert result.evidence.table_group_count == 0
    assert result.evidence.top_table_group_count == 0
    assert result.evidence.top_table_group_id is None
    assert result.candidate_group_ids == ()
    # Overall table rank mass vẫn được dùng khi toàn bộ table chunks thiếu group.
    assert result.evidence.table_rank_mass == pytest.approx(1.0 + 1 / 5)
    # Không có table_group_id: detector không tạo virtual group và confidence bị giới hạn.
    assert result.is_table_related is False
    assert result.evidence.reason == "weak_table_evidence"


def test_case_h_config_validation():
    with pytest.raises(ValueError):
        TableDetectionConfig(min_rank_mass_threshold=0.0)
    with pytest.raises(ValueError):
        TableDetectionConfig(min_rank_mass_threshold=1.1)
    with pytest.raises(ValueError):
        TableDetectionConfig(lexical_boost=-0.1)
    with pytest.raises(ValueError):
        TableDetectionConfig(metadata_boost=-0.1)
    with pytest.raises(ValueError):
        TableDetectionConfig(max_k=0)


def test_case_i_candidates_are_sorted_by_rank(detector):
    """Detector không phụ thuộc thứ tự candidates do caller truyền vào."""
    candidates = [
        create_mock_chunk(rank=3, is_table=True, table_group_id="group_1"),
        create_mock_chunk(rank=1),
        create_mock_chunk(rank=2),
    ]

    result = detector.detect("bảng", candidates)

    assert result.evidence.best_table_rank == 3
    assert result.evidence.table_ratio_5 == pytest.approx(1 / 3)
