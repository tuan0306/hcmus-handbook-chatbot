from pathlib import Path

import pytest
from uuid import uuid4

from src.retrieval.dense.dense_retriever import RetrievedChunk
from src.retrieval.detection.table_detector import TableDetectionResult, TableDetectionEvidence
from src.retrieval.selection.table_seed_selector import TableSeedSelector, TableSeedSelectionConfig


def create_mock_chunk(
    chunk_id: str | None = None,
    rank: int = 1,
    is_table: bool = False,
    is_table_continuation: bool = False,
    table_group_id: str | None = None,
    table_title: str | None = None,
    table_columns: tuple[str, ...] = (),
    table_part_index: int | None = None,
    chunk_index: int = 1
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id or str(uuid4()),
        rank=rank,
        score=1.0 / rank,
        content="mock content",
        raw_content="mock raw content",
        header_prefix="",
        zone="body",
        page_numbers=(1,),
        source_file="mock.pdf",
        chunk_index=chunk_index,
        doc_title=None,
        chapter=None,
        article=None,
        clause=None,
        point=None,
        is_table=is_table,
        is_contact_card=False,
        table_group_id=table_group_id,
        table_part_index=table_part_index,
        table_part_count=1 if is_table else None,
        is_table_continuation=is_table_continuation,
        table_title=table_title,
        table_columns=table_columns,
        char_count=100,
        token_estimate=20,
        payload={},
    )


def create_mock_detection(
    is_table_related: bool = True,
    top_group_id: str | None = None
) -> TableDetectionResult:
    return TableDetectionResult(
        is_table_related=is_table_related,
        confidence=0.8,
        candidate_group_ids=(top_group_id,) if top_group_id else (),
        evidence=TableDetectionEvidence(
            best_table_rank=1,
            table_ratio_5=0.2,
            table_ratio_10=0.1,
            table_ratio_20=0.05,
            table_ratio_30=0.03,
            table_rank_mass=1.0,
            top_table_group_id=top_group_id,
            top_table_group_count=1,
            top_table_group_rank_mass=1.0,
            table_group_count=1,
            metadata_richness=False,
            lexical_evidence=False,
            threshold=0.25,
            reason="mock"
        )
    )


@pytest.fixture
def selector():
    return TableSeedSelector(TableSeedSelectionConfig(max_seed_groups=3))


def test_1_no_table_candidates(selector):
    """1. Không có table candidate → 0 seed."""
    candidates = [create_mock_chunk(rank=1, is_table=False)]
    detection = create_mock_detection(is_table_related=True)
    
    result = selector.select("query", candidates, detection)
    
    assert len(result.selected_seeds) == 0
    assert result.reason == "no_valid_table_seed"


def test_2_detector_false(selector):
    """2. Detector False → 0 seed."""
    candidates = [create_mock_chunk(rank=1, is_table=True, table_group_id="group_1")]
    detection = create_mock_detection(is_table_related=False)
    
    result = selector.select("query", candidates, detection)
    
    assert len(result.selected_seeds) == 0
    assert result.reason == "detector_not_table_related"


def test_3_table_without_group(selector):
    """3. Table candidate không có group → không làm seed."""
    chunk_id = str(uuid4())
    candidates = [
        create_mock_chunk(chunk_id=chunk_id, rank=1, is_table=True, table_group_id=None)
    ]
    detection = create_mock_detection(is_table_related=True)
    
    result = selector.select("query", candidates, detection)
    
    assert len(result.selected_seeds) == 0
    assert chunk_id in result.skipped_no_group


def test_4_multiple_chunks_one_seed(selector):
    """4. Một group có nhiều table chunks → chỉ 1 representative seed."""
    group_id = "group_1"
    candidates = [
        create_mock_chunk(rank=2, is_table=True, table_group_id=group_id, table_part_index=2),
        create_mock_chunk(rank=3, is_table=True, table_group_id=group_id, table_part_index=3),
        create_mock_chunk(rank=1, is_table=True, table_group_id=group_id, table_part_index=1, table_title="Title"),
    ]
    detection = create_mock_detection(is_table_related=True, top_group_id=group_id)
    
    result = selector.select("query", candidates, detection)
    
    assert len(result.selected_seeds) == 1
    seed = result.selected_seeds[0]
    assert seed.table_group_id == group_id
    assert seed.rank == 1  # Best rank and best metadata


def test_5_deterministic_ranking(selector):
    """5. Nhiều group → deterministic ranking."""
    candidates = [
        create_mock_chunk(rank=1, is_table=True, table_group_id="group_B"),
        create_mock_chunk(rank=2, is_table=True, table_group_id="group_A"),
        create_mock_chunk(rank=3, is_table=True, table_group_id="group_C", table_title="C"),
    ]
    detection = create_mock_detection(is_table_related=True, top_group_id="group_A")
    
    result = selector.select("query", candidates, detection)
    
    # 1. group_A is detector_supported -> should be first
    # 2. group_B has better rank (1) than group_C (3), both unsupported -> group_B second
    # 3. group_C third
    
    assert len(result.selected_seeds) == 3
    assert result.selected_group_ids[0] == "group_A"
    assert result.selected_group_ids[1] == "group_B"
    assert result.selected_group_ids[2] == "group_C"


def test_6_max_seed_groups_budget(selector):
    """6. Vượt max_seed_groups → cắt đúng budget."""
    candidates = [
        create_mock_chunk(rank=1, is_table=True, table_group_id="g1"),
        create_mock_chunk(rank=2, is_table=True, table_group_id="g2"),
        create_mock_chunk(rank=3, is_table=True, table_group_id="g3"),
        create_mock_chunk(rank=4, is_table=True, table_group_id="g4"),
    ]
    detection = create_mock_detection(is_table_related=True)
    
    result = selector.select("query", candidates, detection)
    
    assert len(result.selected_seeds) == 3
    assert "g4" in result.skipped_by_seed_group_budget


def test_7_duplicate_chunk_no_duplicate_seed(selector):
    """7. Duplicate chunk → không tạo duplicate seed."""
    chunk = create_mock_chunk(rank=1, is_table=True, table_group_id="group_1")
    candidates = [chunk, chunk]  # Duplicate in list
    detection = create_mock_detection(is_table_related=True)
    
    result = selector.select("query", candidates, detection)
    
    assert len(result.selected_seeds) == 1
    assert result.selected_seeds[0].chunk_id == chunk.chunk_id


def test_8_table_continuation_is_valid(selector):
    """8. Table continuation có group → hợp lệ."""
    candidates = [
        create_mock_chunk(rank=1, is_table=False, is_table_continuation=True, table_group_id="group_1")
    ]
    detection = create_mock_detection(is_table_related=True)
    
    result = selector.select("query", candidates, detection)
    
    assert len(result.selected_seeds) == 1
    assert result.selected_seeds[0].is_table_continuation is True


def test_9_idempotent_runs(selector):
    """9. Cùng input chạy nhiều lần → cùng seed IDs."""
    candidates = [
        create_mock_chunk(rank=1, is_table=True, table_group_id="g1"),
        create_mock_chunk(rank=2, is_table=True, table_group_id="g1"),
        create_mock_chunk(rank=3, is_table=True, table_group_id="g2"),
    ]
    detection = create_mock_detection(is_table_related=True)
    
    res1 = selector.select("query", candidates, detection)
    res2 = selector.select("query", candidates, detection)
    
    assert [s.chunk_id for s in res1.selected_seeds] == [s.chunk_id for s in res2.selected_seeds]


def test_10_no_gold_schema_import():
    """Production selector không kéo evaluator schema vào process sạch."""
    import subprocess
    import sys

    backend_root = Path(__file__).resolve().parents[3]
    selector_path = (
        backend_root
        / "src"
        / "retrieval"
        / "selection"
        / "table_seed_selector.py"
    )
    content = selector_path.read_text(encoding="utf-8")
    assert "evaluation_schema" not in content
    assert "gold" not in content.lower()

    # Process riêng giúp test không phụ thuộc thứ tự các test khác.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import src.retrieval.selection.table_seed_selector; "
                "assert 'src.retrieval.evaluation_schema' not in sys.modules"
            ),
        ],
        cwd=backend_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
