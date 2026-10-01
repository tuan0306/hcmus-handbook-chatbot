import pytest
from unittest.mock import Mock

from src.retrieval.pipeline.retrieval_pipeline import RetrievalPipeline, RouteType
from src.retrieval.dense.dense_retriever import RetrievedChunk
from src.retrieval.hybrid.hybrid_retriever import HybridRetrievalResult
from src.retrieval.detection.table_detector import TableDetectionResult
from src.retrieval.selection.table_seed_selector import TableSeedSelectionResult, TableSeed, TableSeedEvidence
from src.retrieval.expansion.table_expander import TableExpansionResult, TableExpansionStats, ExpandedCandidate, ExpansionSource
from src.retrieval.reranking.cohere_reranker import CohereRerankResult
from src.retrieval.reranking.base import RerankedItem

@pytest.fixture
def mock_hybrid_retriever():
    hybrid = Mock()
    chunk_1 = Mock(spec=RetrievedChunk)
    chunk_1.chunk_id = "chunk_1"
    chunk_1.rank = 1
    chunk_1.score = 0.9
    chunk_1.content = "Hello"
    chunk_1.table_group_id = "group_1"
    chunk_1.is_table = True
    chunk_1.is_table_continuation = False
    chunk_1.table_part_index = 1
    chunk_1.table_part_count = 2
    chunk_1.chunk_index = 0

    chunk_2 = Mock(spec=RetrievedChunk)
    chunk_2.chunk_id = "chunk_2"
    chunk_2.rank = 2
    chunk_2.score = 0.8
    chunk_2.content = "World"
    chunk_2.table_group_id = None
    chunk_2.is_table = False
    chunk_2.is_table_continuation = False
    chunk_2.table_part_index = None
    chunk_2.table_part_count = None
    chunk_2.chunk_index = 1

    result = Mock(spec=HybridRetrievalResult)
    result.query = "test query"
    result.hits = (chunk_1, chunk_2)
    hybrid.retrieve.return_value = result
    return hybrid

@pytest.fixture
def mock_detector():
    detector = Mock()
    detector.detect.return_value = TableDetectionResult(
        is_table_related=False,
        confidence=0.1,
        candidate_group_ids=(),
        evidence=Mock()
    )
    return detector

@pytest.fixture
def mock_selector():
    selector = Mock()
    chunk = Mock()
    chunk.chunk_id = "chunk_1"
    chunk.rank = 1
    chunk.score = 0.9
    chunk.table_group_id = "group_1"
    chunk.content = "Hello"
    selector.select.return_value = TableSeedSelectionResult(
        selected_seeds=(
            TableSeed(
                chunk_id="chunk_1",
                rank=1,
                score=0.9,
                table_group_id="group_1",
                table_part_index=1,
                table_part_count=2,
                is_table=True,
                is_table_continuation=False,
                chunk=chunk
            ),
        ),
        selected_group_ids=("group_1",),
        eligible_table_candidate_count=1,
        eligible_group_count=1,
        ranked_group_ids=("group_1",),
        ranked_group_evidence=(
            TableSeedEvidence(
                group_id="group_1",
                best_rank=1,
                candidate_count=1,
                rank_mass=1.0,
                detector_supported=True,
                metadata_support=False,
                lexical_support=False
            ),
        ),
        skipped_no_group=(),
        skipped_by_seed_group_budget=(),
        reason="valid_seed_selected"
    )
    return selector

@pytest.fixture
def mock_expander():
    expander = Mock()
    chunk1 = Mock()
    chunk1.chunk_id = "chunk_1"
    chunk1.rank = 1
    chunk1.score = 0.9
    chunk1.table_group_id = "group_1"
    chunk1.content = "Hello"
    
    chunk2 = Mock()
    chunk2.chunk_id = "chunk_2"
    chunk2.rank = 2
    chunk2.score = 0.8
    chunk2.table_group_id = None
    chunk2.content = "World"
    
    chunk3 = Mock()
    chunk3.chunk_id = "chunk_3"
    chunk3.rank = 3
    chunk3.score = 0.7
    chunk3.table_group_id = "group_1"
    chunk3.content = "Sibling"
    
    expander.expand.return_value = TableExpansionResult(
        query="test query",
        base_result=Mock(),
        candidates=(
            ExpandedCandidate(
                chunk=chunk1,
                source=ExpansionSource.BASE_AND_TABLE_SIBLING,
                final_rank=1,
                base_rank=1,
                base_score=0.9,
                seed_chunk_id="chunk_1",
                table_group_id="group_1",
                expansion_reason=None
            ),
            ExpandedCandidate(
                chunk=chunk2,
                source=ExpansionSource.BASE,
                final_rank=2,
                base_rank=2,
                base_score=0.8,
                seed_chunk_id=None,
                table_group_id=None,
                expansion_reason=None
            ),
            ExpandedCandidate(
                chunk=chunk3,
                source=ExpansionSource.TABLE_SIBLING,
                final_rank=3,
                base_rank=None,
                base_score=None,
                seed_chunk_id="chunk_1",
                table_group_id="group_1",
                expansion_reason="added"
            )
        ),
        stats=TableExpansionStats(
            seed_group_count=1,
            seed_chunk_ids=("chunk_1",),
            seed_group_ids=("group_1",),
            queried_group_count=1,
            added_sibling_count=1,
            promoted_base_sibling_count=0,
            duplicate_count=0,
            skipped_by_sibling_budget=0,
            skipped_by_total_budget=0,
            failed_group_ids=(),
            elapsed_seconds=0.1
        )
    )
    return expander

@pytest.fixture
def mock_reranker():
    reranker = Mock()
    reranker.rerank.return_value = CohereRerankResult(
        items=(
            RerankedItem(index=1, relevance_score=0.95), # chunk_2 promoted
            RerankedItem(index=0, relevance_score=0.85)  # chunk_1 demoted
        ),
        cohere_api_latency_ms=150.0,
        rate_limit_wait_ms=0.0,
        retry_wait_ms=0.0,
        retry_count=0
    )
    return reranker

@pytest.fixture
def pipeline(mock_hybrid_retriever, mock_detector, mock_selector, mock_expander, mock_reranker):
    return RetrievalPipeline(
        hybrid_retriever=mock_hybrid_retriever,
        detector=mock_detector,
        selector=mock_selector,
        expander=mock_expander,
        reranker=mock_reranker,
    )

def test_pipeline_non_table_route(pipeline, mock_detector, mock_selector, mock_expander, mock_reranker):
    mock_detector.detect.return_value = TableDetectionResult(is_table_related=False, confidence=0.1, candidate_group_ids=(), evidence=Mock())
    
    result = pipeline.retrieve("test query")
    
    assert result.route == RouteType.COHERE_RERANK
    mock_selector.select.assert_not_called()
    mock_expander.expand.assert_not_called()
    mock_reranker.rerank.assert_called_once()
    
    assert not result.fallback.fallback
    assert len(result.hits) == 2
    assert result.hits[0].chunk_id == "chunk_2"
    assert result.hits[0].source == "cohere_reranked"

def test_pipeline_table_route(pipeline, mock_detector, mock_selector, mock_expander, mock_reranker):
    mock_detector.detect.return_value = TableDetectionResult(is_table_related=True, confidence=0.9, candidate_group_ids=("group_1",), evidence=Mock())
    
    result = pipeline.retrieve("table query")
    
    assert result.route == RouteType.TABLE_EXPANSION
    mock_selector.select.assert_called_once()
    mock_expander.expand.assert_called_once()
    mock_reranker.rerank.assert_not_called()
    
    assert not result.fallback.fallback
    assert len(result.hits) == 3
    assert result.hits[2].chunk_id == "chunk_3"
    assert result.hits[2].source == ExpansionSource.TABLE_SIBLING.value

def test_pipeline_detector_failure_fallback(pipeline, mock_detector, mock_selector, mock_expander, mock_reranker):
    mock_detector.detect.side_effect = Exception("Detector failed")
    
    result = pipeline.retrieve("table query")
    
    assert result.fallback.fallback
    assert result.fallback.failed_component == "Detector"
    
    mock_selector.select.assert_not_called()
    mock_expander.expand.assert_not_called()
    mock_reranker.rerank.assert_not_called()
    
    assert len(result.hits) == 2
    assert result.hits[0].chunk_id == "chunk_1"

def test_pipeline_no_seed_falls_back_to_cohere(pipeline, mock_detector, mock_selector, mock_expander, mock_reranker):
    mock_detector.detect.return_value = TableDetectionResult(
        is_table_related=True, confidence=0.9, candidate_group_ids=("group_1",), evidence=Mock()
    )
    mock_selector.select.return_value = TableSeedSelectionResult(
        selected_seeds=(),
        selected_group_ids=(),
        eligible_table_candidate_count=0,
        eligible_group_count=0,
        ranked_group_ids=(),
        ranked_group_evidence=(),
        skipped_no_group=(),
        skipped_by_seed_group_budget=(),
        reason="no_eligible_seed",
    )

    result = pipeline.retrieve("table query")

    assert result.route == RouteType.COHERE_RERANK
    assert not result.fallback.fallback
    mock_selector.select.assert_called_once()
    mock_expander.expand.assert_not_called()
    mock_reranker.rerank.assert_called_once()
    assert result.rerank is not None
    assert result.hits[0].chunk_id == "chunk_2"
    assert result.hits[0].source == "cohere_reranked"


def test_pipeline_selector_failure_fallback(pipeline, mock_detector, mock_selector, mock_expander, mock_reranker):
    mock_detector.detect.return_value = TableDetectionResult(is_table_related=True, confidence=0.9, candidate_group_ids=("group_1",), evidence=Mock())
    mock_selector.select.side_effect = Exception("Selector failed")
    
    result = pipeline.retrieve("table query")
    
    assert result.fallback.fallback
    assert result.fallback.failed_component == "SeedSelector"
    
    mock_expander.expand.assert_not_called()
    mock_reranker.rerank.assert_not_called()
    
    assert len(result.hits) == 2

def test_pipeline_expansion_failure_fallback(pipeline, mock_detector, mock_expander, mock_reranker):
    mock_detector.detect.return_value = TableDetectionResult(is_table_related=True, confidence=0.9, candidate_group_ids=("group_1",), evidence=Mock())
    mock_expander.expand.side_effect = Exception("Expansion failed")
    
    result = pipeline.retrieve("table query")
    
    assert result.fallback.fallback
    assert result.fallback.failed_component == "TableExpansion"
    
    mock_reranker.rerank.assert_not_called()
    assert len(result.hits) == 2

def test_pipeline_cohere_failure_fallback(pipeline, mock_detector, mock_reranker):
    mock_detector.detect.return_value = TableDetectionResult(is_table_related=False, confidence=0.1, candidate_group_ids=(), evidence=Mock())
    mock_reranker.rerank.side_effect = Exception("Cohere failed")
    
    result = pipeline.retrieve("test query")
    
    assert result.fallback.fallback
    assert result.fallback.failed_component == "CohereReranker"
    
    assert len(result.hits) == 2
    assert result.hits[0].chunk_id == "chunk_1"
