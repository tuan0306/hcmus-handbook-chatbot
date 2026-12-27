import pytest
from src.retrieval.pipeline.retrieval_pipeline import (
    RetrievalResult,
    PipelineHit,
    RouteType,
    PipelineLatency,
    PipelineFallback,
)
from src.context.schemas import AssembledContext
from src.context.config import ContextAssemblyConfig, SiblingExpansionConfig
from src.context.assembler import ContextAssembler
from src.context.hierarchy_index import ClauseHierarchyIndex, HierarchyEntry


def create_mock_hit(chunk_id: str, content: str, rank: int = 1, source: str = "hybrid") -> PipelineHit:
    return PipelineHit(
        chunk_id=chunk_id,
        rank=rank,
        score=0.9,
        table_group_id=None,
        source=source,
        content=content,
    )


def create_mock_retrieval_result(
    hits: list[PipelineHit],
    route: RouteType = RouteType.COHERE_RERANK,
) -> RetrievalResult:
    return RetrievalResult(
        hits=hits,
        route=route,
        detector=None,
        selector=None,
        expansion=None,
        rerank=None,
        fallback=PipelineFallback(),
        latency=PipelineLatency(0, 0, 0, 0, 0, 0, 0, 0, 0),
    )


def make_config(**overrides) -> ContextAssemblyConfig:
    sibling_cfg = overrides.pop("sibling_expansion", None)
    if sibling_cfg is None:
        sibling_cfg = SiblingExpansionConfig(enabled=True)
    elif isinstance(sibling_cfg, dict):
        sibling_cfg = SiblingExpansionConfig(**sibling_cfg)

    values = {
        "max_context_tokens": 1000,
        "chars_per_token": 3.5,
        "chunk_separator": "\n\n---\n\n",
        "include_chunk_id": False,
        "sibling_expansion": sibling_cfg,
    }
    values.update(overrides)
    return ContextAssemblyConfig(**values)


def make_hierarchy_index(entries: list[HierarchyEntry]) -> ClauseHierarchyIndex:
    entries_by_id = {e.chunk_id: e for e in entries}
    children_by_group = {}
    for e in entries:
        if e.article and e.clause and e.point:
            group_key = (e.source_file, e.doc_title or "", e.article, e.clause)
            children_by_group.setdefault(group_key, []).append(e)

    for group_key in children_by_group:
        children_by_group[group_key].sort(key=lambda item: item.chunk_index)

    return ClauseHierarchyIndex(entries_by_id=entries_by_id, children_by_group=children_by_group)


def test_assembler_no_truncation():
    config = make_config(
        max_context_tokens=1000,
        chars_per_token=3.5,
        include_chunk_id=True,
    )
    assembler = ContextAssembler(config)

    hits = [
        create_mock_hit("1", "Hello world"),
        create_mock_hit("2", "Xin chao the gioi", rank=2),
    ]
    retrieval_result = RetrievalResult(
        hits=hits,
        route=RouteType.COHERE_RERANK,
        detector=None,
        selector=None,
        expansion=None,
        rerank=None,
        fallback=PipelineFallback(),
        latency=PipelineLatency(0, 0, 0, 0, 0, 0, 0, 0, 0),
    )

    context = assembler.assemble(retrieval_result)
    assert not context.truncated
    assert context.chunk_count == 2
    assert "Hello world" in context.context_str
    assert "Xin chao the gioi" in context.context_str
    assert "[Chunk ID: 1]" in context.context_str


def test_assembler_truncation():
    config = make_config(
        max_context_tokens=10,
        chars_per_token=1.0,
        include_chunk_id=False,
    )
    assembler = ContextAssembler(config)

    hits = [
        create_mock_hit("1", "Short"),
        create_mock_hit("2", "Another short", rank=2),
    ]
    retrieval_result = RetrievalResult(
        hits=hits,
        route=RouteType.COHERE_RERANK,
        detector=None,
        selector=None,
        expansion=None,
        rerank=None,
        fallback=PipelineFallback(),
        latency=PipelineLatency(0, 0, 0, 0, 0, 0, 0, 0, 0),
    )

    context = assembler.assemble(retrieval_result)
    assert context.truncated
    assert context.chunk_count == 1
    assert "Short" in context.context_str
    assert "Another short" not in context.context_str


# (1) hit câu mở đầu “có đủ các điều kiện sau” bổ sung đúng các điểm con cùng source_file/article/clause
def test_sibling_expansion_triggers_and_appends_child_points():
    parent_entry = HierarchyEntry(
        chunk_id="parent_1",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter="Chương 1",
        article="Điều 17",
        clause="3.",
        point=None,
        chunk_index=10,
        content="Sinh viên được xét tốt nghiệp khi có đủ các điều kiện sau:",
        raw_content="Sinh viên được xét tốt nghiệp khi có đủ các điều kiện sau:",
    )
    child_a = HierarchyEntry(
        chunk_id="child_a",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter="Chương 1",
        article="Điều 17",
        clause="3.",
        point="a)",
        chunk_index=11,
        content="a) Không bị truy cứu trách nhiệm hình sự",
        raw_content="a) Không bị truy cứu trách nhiệm hình sự",
    )
    child_b = HierarchyEntry(
        chunk_id="child_b",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter="Chương 1",
        article="Điều 17",
        clause="3.",
        point="b)",
        chunk_index=12,
        content="b) Tích lũy đủ số tín chỉ",
        raw_content="b) Tích lũy đủ số tín chỉ",
    )

    index = make_hierarchy_index([parent_entry, child_a, child_b])
    assembler = ContextAssembler(make_config(), hierarchy_index=index)

    hits = [create_mock_hit("parent_1", parent_entry.content)]
    res = RetrievalResult(
        hits=hits,
        route=RouteType.COHERE_RERANK,
        detector=None,
        selector=None,
        expansion=None,
        rerank=None,
        fallback=PipelineFallback(),
        latency=PipelineLatency(0, 0, 0, 0, 0, 0, 0, 0, 0),
    )

    context = assembler.assemble(res)
    assert context.chunk_count == 3
    assert "child_a" in context.expanded_chunk_ids
    assert "child_b" in context.expanded_chunk_ids
    assert "a) Không bị truy cứu trách nhiệm hình sự" in context.context_str
    assert "b) Tích lũy đủ số tín chỉ" in context.context_str


# (2) các điểm con được sắp theo chunk_index
def test_sibling_expansion_preserves_chunk_index_order():
    parent_entry = HierarchyEntry(
        chunk_id="parent",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point=None,
        chunk_index=1,
        content="Gồm các trường hợp sau:",
    )
    child_3 = HierarchyEntry(
        chunk_id="c3",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point="c)",
        chunk_index=4,
        content="c) Thứ ba",
    )
    child_1 = HierarchyEntry(
        chunk_id="c1",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point="a)",
        chunk_index=2,
        content="a) Thứ nhất",
    )
    child_2 = HierarchyEntry(
        chunk_id="c2",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point="b)",
        chunk_index=3,
        content="b) Thứ hai",
    )

    # Nạp theo thứ tự lộn xộn (3, 1, 2)
    index = make_hierarchy_index([parent_entry, child_3, child_1, child_2])
    assembler = ContextAssembler(make_config(), hierarchy_index=index)

    hits = [create_mock_hit("parent", parent_entry.content)]
    res = RetrievalResult(
        hits=hits,
        route=RouteType.COHERE_RERANK,
        detector=None,
        selector=None,
        expansion=None,
        rerank=None,
        fallback=PipelineFallback(),
        latency=PipelineLatency(0, 0, 0, 0, 0, 0, 0, 0, 0),
    )

    context = assembler.assemble(res)
    assert context.chunk_ids == ["parent", "c1", "c2", "c3"]
    # Thứ tự văn bản phải là Thứ nhất -> Thứ hai -> Thứ ba
    idx1 = context.context_str.find("Thứ nhất")
    idx2 = context.context_str.find("Thứ hai")
    idx3 = context.context_str.find("Thứ ba")
    assert idx1 < idx2 < idx3


# (3) không lấy chunk từ khoản/điều/tài liệu khác
def test_sibling_expansion_does_not_pull_different_clause_or_doc():
    parent_entry = HierarchyEntry(
        chunk_id="parent",
        source_file="doc_A.pdf",
        doc_title="Quy chế A",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point=None,
        chunk_index=1,
        content="Gồm các điều kiện sau:",
    )
    child_valid = HierarchyEntry(
        chunk_id="child_valid",
        source_file="doc_A.pdf",
        doc_title="Quy chế A",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point="a)",
        chunk_index=2,
        content="a) Điểm A",
    )
    diff_clause = HierarchyEntry(
        chunk_id="diff_clause",
        source_file="doc_A.pdf",
        doc_title="Quy chế A",
        chapter=None,
        article="Điều 1",
        clause="2.",  # Khác clause
        point="a)",
        chunk_index=3,
        content="a) Điểm Khoản 2",
    )
    diff_doc = HierarchyEntry(
        chunk_id="diff_doc",
        source_file="doc_B.pdf",  # Khác doc
        doc_title="Quy chế B",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point="a)",
        chunk_index=4,
        content="a) Điểm Doc B",
    )

    index = make_hierarchy_index([parent_entry, child_valid, diff_clause, diff_doc])
    assembler = ContextAssembler(make_config(), hierarchy_index=index)

    hits = [create_mock_hit("parent", parent_entry.content)]
    res = RetrievalResult(
        hits=hits,
        route=RouteType.COHERE_RERANK,
        detector=None,
        selector=None,
        expansion=None,
        rerank=None,
        fallback=PipelineFallback(),
        latency=PipelineLatency(0, 0, 0, 0, 0, 0, 0, 0, 0),
    )

    context = assembler.assemble(res)
    assert context.chunk_ids == ["parent", "child_valid"]
    assert "Điểm Khoản 2" not in context.context_str
    assert "Điểm Doc B" not in context.context_str


# (4) chunk con đã có thì không bị nhân đôi
def test_sibling_expansion_deduplicates_existing_retrieval_hits():
    parent_entry = HierarchyEntry(
        chunk_id="parent",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point=None,
        chunk_index=1,
        content="Gồm các trường hợp sau:",
    )
    child_a = HierarchyEntry(
        chunk_id="child_a",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point="a)",
        chunk_index=2,
        content="a) Trường hợp 1",
    )

    index = make_hierarchy_index([parent_entry, child_a])
    assembler = ContextAssembler(make_config(), hierarchy_index=index)

    # Retrieval trả về cả parent và child_a ở các rank khác nhau
    hits = [
        create_mock_hit("parent", parent_entry.content, rank=1),
        create_mock_hit("child_a", child_a.content, rank=2),
    ]
    res = RetrievalResult(
        hits=hits,
        route=RouteType.COHERE_RERANK,
        detector=None,
        selector=None,
        expansion=None,
        rerank=None,
        fallback=PipelineFallback(),
        latency=PipelineLatency(0, 0, 0, 0, 0, 0, 0, 0, 0),
    )

    context = assembler.assemble(res)
    # child_a chỉ xuất hiện đúng 1 lần
    assert context.chunk_ids == ["parent", "child_a"]
    assert context.context_str.count("Trường hợp 1") == 1
    # Không tính child_a là expanded vì nó đã là hit gốc
    assert "child_a" not in context.expanded_chunk_ids


def _entry(chunk_id: str, content: str, point: str | None = None, index: int = 0) -> HierarchyEntry:
    return HierarchyEntry(
        chunk_id=chunk_id, source_file="doc.pdf", doc_title="Quy chế", chapter=None, article="Điều 22",
        clause="1.", point=point, chunk_index=index, content=content,
    )


# (5) mọi khoản có điểm con đều được mở rộng, dù câu dẫn được viết thế nào
@pytest.mark.parametrize(
    "intro", ["1. Sinh viên phải có đủ tất cả các điều kiện theo quy định như sau:", "1. Học lại"]
)
def test_clause_with_child_points_is_expanded_whatever_its_wording(intro):
    parent, child = _entry("p", intro), _entry("a", "a) Chi tiết", point="a)", index=1)
    assembler = ContextAssembler(make_config(), hierarchy_index=make_hierarchy_index([parent, child]))

    context = assembler.assemble(create_mock_retrieval_result([create_mock_hit("p", intro)]))

    assert context.chunk_ids == ["p", "a"]


def test_child_point_hit_does_not_pull_its_siblings():
    a, b = _entry("a", "a) Gồm các trường hợp sau", point="a)"), _entry("b", "b) Hai", point="b)", index=1)
    assembler = ContextAssembler(make_config(), hierarchy_index=make_hierarchy_index([a, b]))

    context = assembler.assemble(create_mock_retrieval_result([create_mock_hit("a", a.content)]))

    assert context.chunk_ids == ["a"]


def test_child_hit_dropped_by_budget_is_restored_by_expansion():
    """Điểm con đứng sau một chunk quá lớn bị loại ở giai đoạn 1 vẫn phải được bù khi còn ngân sách."""
    parent, child = _entry("p", "1. Điều kiện như sau:"), _entry("a", "a) Chi tiết", point="a)", index=1)
    config = make_config(max_context_tokens=100, chars_per_token=1.0)
    assembler = ContextAssembler(config, hierarchy_index=make_hierarchy_index([parent, child]))

    context = assembler.assemble(create_mock_retrieval_result([
        create_mock_hit("p", parent.content),
        create_mock_hit("big", "x" * 500, rank=2),
        create_mock_hit("a", child.content, rank=3),
    ]))

    assert context.chunk_ids == ["p", "a"]


# (6) không có metadata/index hợp lệ thì giữ nguyên hành vi
def test_sibling_expansion_no_hierarchy_index_keeps_baseline():
    assembler = ContextAssembler(make_config(), hierarchy_index=None)

    hits = [
        create_mock_hit("parent", "Sinh viên được xét tốt nghiệp khi có đủ các điều kiện sau:"),
    ]
    res = RetrievalResult(
        hits=hits,
        route=RouteType.COHERE_RERANK,
        detector=None,
        selector=None,
        expansion=None,
        rerank=None,
        fallback=PipelineFallback(),
        latency=PipelineLatency(0, 0, 0, 0, 0, 0, 0, 0, 0),
    )

    context = assembler.assemble(res)
    assert context.chunk_ids == ["parent"]
    assert len(context.expanded_chunk_ids) == 0


# (7) feature disabled thì context giống baseline
def test_sibling_expansion_disabled_keeps_baseline():
    config = make_config(sibling_expansion={"enabled": False})
    parent_entry = HierarchyEntry(
        chunk_id="parent",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point=None,
        chunk_index=1,
        content="Gồm các điều kiện sau:",
    )
    child = HierarchyEntry(
        chunk_id="c1",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point="a)",
        chunk_index=2,
        content="a) Chi tiết",
    )
    index = make_hierarchy_index([parent_entry, child])
    assembler = ContextAssembler(config, hierarchy_index=index)

    hits = [create_mock_hit("parent", parent_entry.content)]
    res = RetrievalResult(
        hits=hits,
        route=RouteType.COHERE_RERANK,
        detector=None,
        selector=None,
        expansion=None,
        rerank=None,
        fallback=PipelineFallback(),
        latency=PipelineLatency(0, 0, 0, 0, 0, 0, 0, 0, 0),
    )

    context = assembler.assemble(res)
    assert context.chunk_ids == ["parent"]
    assert len(context.expanded_chunk_ids) == 0


# (8) token budget/truncation được áp dụng sau expansion và metadata phản ánh đúng chunk thực sự được dùng
def test_sibling_expansion_truncation_budget_applied():
    parent_entry = HierarchyEntry(
        chunk_id="parent",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point=None,
        chunk_index=1,
        content="Gồm các điều kiện sau:",
    )
    child_1 = HierarchyEntry(
        chunk_id="c1",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point="a)",
        chunk_index=2,
        content="a) Điểm số 1 rất ngắn",
    )
    child_2 = HierarchyEntry(
        chunk_id="c2",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point="b)",
        chunk_index=3,
        content="b) Điểm số 2 quá dài sẽ bị cắt do token budget nhỏ",
    )

    index = make_hierarchy_index([parent_entry, child_1, child_2])
    # Đặt max_context_tokens vừa đủ cho parent và child_1 (16 tokens), không đủ cho child_2 (cần thêm 18 tokens)
    config = make_config(max_context_tokens=20, chars_per_token=3.0)
    assembler = ContextAssembler(config, hierarchy_index=index)

    hits = [create_mock_hit("parent", parent_entry.content)]
    res = RetrievalResult(
        hits=hits,
        route=RouteType.COHERE_RERANK,
        detector=None,
        selector=None,
        expansion=None,
        rerank=None,
        fallback=PipelineFallback(),
        latency=PipelineLatency(0, 0, 0, 0, 0, 0, 0, 0, 0),
    )

    context = assembler.assemble(res)
    assert context.truncated is True
    assert "c1" in context.chunk_ids
    assert "c2" not in context.chunk_ids
    # expanded_chunk_ids chỉ chứa c1 (chunk thực sự được dùng)
    assert context.expanded_chunk_ids == ["c1"]


# Regression cho nhánh retrieval: xử lý đúng cả Table Expansion và Cohere Rerank
def test_regression_table_expansion_and_cohere_hits():
    parent_entry = HierarchyEntry(
        chunk_id="parent",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point=None,
        chunk_index=1,
        content="Gồm các trường hợp sau:",
    )
    child = HierarchyEntry(
        chunk_id="c1",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point="a)",
        chunk_index=2,
        content="a) Chi tiết",
    )
    index = make_hierarchy_index([parent_entry, child])
    assembler = ContextAssembler(make_config(), hierarchy_index=index)

    for route in [RouteType.TABLE_EXPANSION, RouteType.COHERE_RERANK]:
        hits = [create_mock_hit("parent", parent_entry.content, source="table_expanded" if route == RouteType.TABLE_EXPANSION else "cohere_reranked")]
        res = RetrievalResult(
            hits=hits,
            route=route,
            detector=None,
            selector=None,
            expansion=None,
            rerank=None,
            fallback=PipelineFallback(),
            latency=PipelineLatency(0, 0, 0, 0, 0, 0, 0, 0, 0),
        )
        context = assembler.assemble(res)
        assert context.chunk_ids == ["parent", "c1"]
        assert "c1" in context.expanded_chunk_ids


# Case nghiệp vụ: Điều 17 Khoản 3 điều kiện xét tốt nghiệp
def test_business_case_dieu_17_khoan_3_graduation_conditions():
    parent = HierarchyEntry(
        chunk_id="e59d813d-07d7-5071-b6a2-7effb559990f",
        source_file="STSV2025_ONLINE.pdf",
        doc_title="QUY CHẾ ĐÀO TẠO TRÌNH ĐỘ ĐẠI HỌC",
        chapter="Chương III",
        article="Điều 17: Xét tốt nghiệp và công nhận tốt nghiệp",
        clause="3.",
        point=None,
        chunk_index=294,
        content="3. Sinh viên được xét và công nhận tốt nghiệp khi có đủ các điều kiện sau:",
        raw_content="3. Sinh viên được xét và công nhận tốt nghiệp khi có đủ các điều kiện sau:",
    )
    points = [
        HierarchyEntry(
            chunk_id=f"pt_{letter}",
            source_file="STSV2025_ONLINE.pdf",
            doc_title="QUY CHẾ ĐÀO TẠO TRÌNH ĐỘ ĐẠI HỌC",
            chapter="Chương III",
            article="Điều 17: Xét tốt nghiệp và công nhận tốt nghiệp",
            clause="3.",
            point=f"{letter})",
            chunk_index=295 + i,
            content=f"{letter}) Nội dung điều kiện {letter}",
            raw_content=f"{letter}) Nội dung điều kiện {letter}",
        )
        for i, letter in enumerate(["a", "b", "c", "d", "e", "f"])
    ]

    index = make_hierarchy_index([parent] + points)
    assembler = ContextAssembler(make_config(max_context_tokens=2000), hierarchy_index=index)

    # Retrieval trả về chunk mở đầu Khoản 3 (giống tình huống thực tế của user)
    hits = [create_mock_hit(parent.chunk_id, parent.content)]
    res = RetrievalResult(
        hits=hits,
        route=RouteType.COHERE_RERANK,
        detector=None,
        selector=None,
        expansion=None,
        rerank=None,
        fallback=PipelineFallback(),
        latency=PipelineLatency(0, 0, 0, 0, 0, 0, 0, 0, 0),
    )

    context = assembler.assemble(res)
    assert context.chunk_count == 7  # 1 parent + 6 điểm a-f
    assert len(context.expanded_chunk_ids) == 6
    for letter in ["a", "b", "c", "d", "e", "f"]:
        assert f"Nội dung điều kiện {letter}" in context.context_str


# =====================================================================
# CÁC TEST BẮT BUỘC THEO MỤC 7 CỦA BẢN ĐẶC TẢ REFACTORING
# =====================================================================

# Test 1 — Ưu tiên các chunk gốc
def test_1_prioritize_original_chunks_over_expansion():
    """
    Retrieval trả về A, B, C, D, E. A có child chunks a–f.
    Khi ngân sách đủ cho A–E nhưng chỉ còn một phần ngân sách cho expansion:
    - A–E vẫn được giữ nguyên nếu chúng vừa ngân sách.
    - Các child chunks chỉ được thêm sau khi các chunk gốc đã được chọn.
    - Không có child chunk nào đẩy B–E ra khỏi context.
    """
    # Chars per token = 1.0 để tính toán chính xác
    parent_A = HierarchyEntry(
        chunk_id="A",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 17",
        clause="3.",
        point=None,
        chunk_index=10,
        content="A: có đủ các điều kiện sau:!!",  # 30 chars
    )
    children = [
        HierarchyEntry(
            chunk_id=f"child_{l}",
            source_file="doc.pdf",
            doc_title="Quy chế",
            chapter=None,
            article="Điều 17",
            clause="3.",
            point=f"{l})",
            chunk_index=11 + i,
            content=f"Điểm {l}: noi dung ngan {l}!",  # 25 chars
        )
        for i, l in enumerate(["a", "b", "c", "d", "e", "f"])
    ]
    hit_B = create_mock_hit("B", "B: noi dung chunk retrieval B!", rank=2)  # 30 chars
    hit_C = create_mock_hit("C", "C: noi dung chunk retrieval C!", rank=3)  # 30 chars
    hit_D = create_mock_hit("D", "D: noi dung chunk retrieval D!", rank=4)  # 30 chars
    hit_E = create_mock_hit("E", "E: noi dung chunk retrieval E!", rank=5)  # 30 chars

    # Chi phí A-E:
    # A: 30 chars
    # + sep + B: 7 + 30 = 37 chars
    # + sep + C: 7 + 30 = 37 chars
    # + sep + D: 7 + 30 = 37 chars
    # + sep + E: 7 + 30 = 37 chars
    # Tổng A-E = 30 + 37 * 4 = 178 chars (178 tokens).
    # Chi phí mỗi child: sep + child = 7 + 25 = 32 chars (32 tokens).
    # Đặt max_context_tokens = 178 + 32 * 2 = 242 tokens.
    # -> Vừa đủ cho A-E (178) và đúng 2 child a, b (64 tokens -> tổng 242).
    # Child c cần thêm 32 tokens (tổng 274 > 242) nên không vừa.

    index = make_hierarchy_index([parent_A] + children)
    config = make_config(max_context_tokens=242, chars_per_token=1.0)
    assembler = ContextAssembler(config, hierarchy_index=index)

    hits = [
        create_mock_hit("A", parent_A.content, rank=1),
        hit_B,
        hit_C,
        hit_D,
        hit_E,
    ]
    res = create_mock_retrieval_result(hits)
    context = assembler.assemble(res)

    # 1. Toàn bộ các chunk gốc A, B, C, D, E đều được giữ lại!
    assert context.original_chunk_ids == ["A", "B", "C", "D", "E"]
    for orig_id in ["A", "B", "C", "D", "E"]:
        assert orig_id in context.chunk_ids

    # 2. Chỉ có child_a và child_b được thêm qua expansion
    assert context.expanded_chunk_ids == ["child_a", "child_b"]

    # 3. Không có child chunk nào đẩy B, C, D, E ra khỏi context
    assert context.chunk_ids == ["A", "child_a", "child_b", "B", "C", "D", "E"]

    # 4. Trạng thái metadata
    assert context.truncated is True
    assert context.expansion_truncated is True
    assert context.expansion_complete is False
    assert context.estimated_tokens <= 242


# Test 2 — Không đủ ngân sách cho expansion
def test_2_no_budget_left_for_expansion():
    """
    Khi ngân sách đã được các chunk gốc sử dụng hết:
    - Không thêm child chunk.
    - Context không vượt giới hạn token.
    - Kết quả vẫn đúng với baseline không expansion.
    """
    parent = HierarchyEntry(
        chunk_id="P",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point=None,
        chunk_index=1,
        content="P: có đủ các điều kiện sau:!!",  # 30 chars
    )
    children = [
        HierarchyEntry(
            chunk_id=f"c_{l}",
            source_file="doc.pdf",
            doc_title="Quy chế",
            chapter=None,
            article="Điều 1",
            clause="1.",
            point=f"{l})",
            chunk_index=2 + i,
            content=f"c_{l}: noi dung ngan {l}!",  # 22 chars
        )
        for i, l in enumerate(["a", "b", "c"])
    ]
    hit_B = create_mock_hit("B", "B: chunk retrieval thu hai!!", rank=2)  # 30 chars
    # Chi phí P + B: 30 + 7 + 30 = 67 chars (67 tokens với chars_per_token=1.0)
    # Đặt max_context_tokens = 67 (vừa khít cho P và B, ngân sách còn lại = 0)

    index = make_hierarchy_index([parent] + children)
    config = make_config(max_context_tokens=67, chars_per_token=1.0)
    assembler = ContextAssembler(config, hierarchy_index=index)

    hits = [create_mock_hit("P", parent.content, rank=1), hit_B]
    res = create_mock_retrieval_result(hits)
    context = assembler.assemble(res)

    # Không có child chunk nào được thêm
    assert context.expanded_chunk_ids == []
    assert context.chunk_ids == ["P", "B"]
    assert context.estimated_tokens <= 67
    assert context.expansion_truncated is True
    assert context.expansion_complete is False

    # So sánh với baseline không expansion (hierarchy_index = None)
    assembler_baseline = ContextAssembler(config, hierarchy_index=None)
    baseline_context = assembler_baseline.assemble(res)
    assert context.context_str == baseline_context.context_str
    assert context.chunk_ids == baseline_context.chunk_ids


# Test 3 — Expansion một phần
def test_3_partial_expansion_metadata_and_integrity():
    """
    Khi ngân sách còn đủ cho một số child chunks nhưng không đủ cho toàn bộ:
    - Thêm được các child chunks vừa ngân sách theo thứ tự cấu trúc.
    - Không vượt giới hạn token.
    - Metadata thể hiện expansion chưa đầy đủ.
    - Các chunk gốc không bị loại bỏ để nhường chỗ.
    """
    parent = HierarchyEntry(
        chunk_id="P",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 5",
        clause="2.",
        point=None,
        chunk_index=1,
        content="P: các trường hợp sau:......",  # 28 chars
    )
    children = [
        HierarchyEntry(
            chunk_id=f"p_{l}",
            source_file="doc.pdf",
            doc_title="Quy chế",
            chapter=None,
            article="Điều 5",
            clause="2.",
            point=f"{l})",
            chunk_index=2 + i,
            content=f"p_{l}: diem chi tiet {l}....",  # 26 chars
        )
        for i, l in enumerate(["a", "b", "c", "d", "e", "f"])
    ]
    hit_other = create_mock_hit("Other", "Other: chunk quan trong khac!", rank=2)  # 29 chars

    # P: 28, Other: 7 + 29 = 36. Tổng P + Other = 64.
    # Mỗi child: 7 + 26 = 33 chars.
    # Cho phép 2 children: 64 + 33 * 2 = 130 tokens.
    index = make_hierarchy_index([parent] + children)
    config = make_config(max_context_tokens=130, chars_per_token=1.0)
    assembler = ContextAssembler(config, hierarchy_index=index)

    res = create_mock_retrieval_result([
        create_mock_hit("P", parent.content, rank=1),
        hit_other,
    ])
    context = assembler.assemble(res)

    # Thêm được đúng 2 child đầu tiên theo thứ tự cấu trúc (chunk_index)
    assert context.expanded_chunk_ids == ["p_a", "p_b"]
    assert context.chunk_ids == ["P", "p_a", "p_b", "Other"]
    assert context.original_chunk_ids == ["P", "Other"]
    assert context.estimated_tokens <= 130
    assert context.expansion_complete is False
    assert context.expansion_truncated is True
    assert context.truncated is True


# Test 4 — Child chunk trùng retrieval hit
def test_4_duplicate_child_chunk_in_retrieval_hits():
    """
    Nếu một child chunk đã nằm trong danh sách retrieval gốc:
    - Không thêm duplicate.
    - Không tính token hai lần.
    - Giữ nguyên thông tin về nguồn gốc chunk theo schema hiện có.
    """
    parent = HierarchyEntry(
        chunk_id="parent_chunk",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 10",
        clause="1.",
        point=None,
        chunk_index=1,
        content="Parent: các điều kiện sau:..",
    )
    child_a = HierarchyEntry(
        chunk_id="child_a",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 10",
        clause="1.",
        point="a)",
        chunk_index=2,
        content="child_a: diem dau tien...",
    )
    child_b = HierarchyEntry(
        chunk_id="child_b",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 10",
        clause="1.",
        point="b)",
        chunk_index=3,
        content="child_b: diem thu hai....",
    )

    index = make_hierarchy_index([parent, child_a, child_b])
    config = make_config(max_context_tokens=1000, chars_per_token=1.0)
    assembler = ContextAssembler(config, hierarchy_index=index)

    # Retrieval trả về cả parent và child_a
    hits = [
        create_mock_hit("parent_chunk", parent.content, rank=1),
        create_mock_hit("child_a", child_a.content, rank=2),
        create_mock_hit("extra", "extra hit", rank=3),
    ]
    res = create_mock_retrieval_result(hits)
    context = assembler.assemble(res)

    # child_a xuất hiện đúng 1 lần (với tư cách hit gốc)
    assert context.chunk_ids.count("child_a") == 1
    assert "child_a" in context.original_chunk_ids
    assert "child_a" not in context.expanded_chunk_ids

    # child_b được bổ sung qua expansion
    assert "child_b" in context.expanded_chunk_ids
    assert context.chunk_ids == ["parent_chunk", "child_b", "child_a", "extra"]
    assert context.expansion_complete is True
    assert context.expansion_truncated is False


# Test 5 — Nhiều parent chunks
def test_5_multiple_parent_chunks_rank_order_sharing():
    """
    Nếu nhiều parent chunks cùng đủ điều kiện expansion:
    - Xét parent theo thứ tự rank gốc.
    - Dùng chung ngân sách còn dư.
    - Parent có rank cao hơn được xét trước.
    - Không vượt giới hạn token.
    """
    p1 = HierarchyEntry(
        chunk_id="P1",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point=None,
        chunk_index=1,
        content="P1: các điều kiện sau:......",  # 28
    )
    p1_a = HierarchyEntry(
        chunk_id="p1_a",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point="a)",
        chunk_index=2,
        content="p1_a: chi tiet 1a...........",  # 28
    )
    p2 = HierarchyEntry(
        chunk_id="P2",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 2",
        clause="1.",
        point=None,
        chunk_index=10,
        content="P2: các trường hợp sau:.....",  # 28
    )
    p2_a = HierarchyEntry(
        chunk_id="p2_a",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 2",
        clause="1.",
        point="a)",
        chunk_index=11,
        content="p2_a: chi tiet 2a...........",  # 28
    )
    p2_b = HierarchyEntry(
        chunk_id="p2_b",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 2",
        clause="1.",
        point="b)",
        chunk_index=12,
        content="p2_b: chi tiet 2b khong vua.",  # 28
    )

    index = make_hierarchy_index([p1, p1_a, p2, p2_a, p2_b])

    # Gốc: P1 (28) + sep(7) + P2 (28) = 63 tokens
    # Ngân sách thêm: p1_a (35) + p2_a (35) = 70 tokens. p2_b (35) không vừa.
    # Tổng budget = 63 + 70 = 133 tokens.
    config = make_config(max_context_tokens=133, chars_per_token=1.0)
    assembler = ContextAssembler(config, hierarchy_index=index)

    hits = [
        create_mock_hit("P1", p1.content, rank=1),
        create_mock_hit("P2", p2.content, rank=2),
    ]
    res = create_mock_retrieval_result(hits)
    context = assembler.assemble(res)

    # P1 (rank 1) được mở rộng trước (p1_a), sau đó P2 (rank 2) được mở rộng (p2_a), p2_b bị dừng do thiếu token
    assert context.chunk_ids == ["P1", "p1_a", "P2", "p2_a"]
    assert context.expanded_chunk_ids == ["p1_a", "p2_a"]
    assert len(context.expanded_parent_groups) == 2
    assert context.expansion_complete is False
    assert context.expansion_truncated is True
    assert context.estimated_tokens <= 133


# Test 6 — Sai hierarchy hoặc thiếu metadata
def test_6_invalid_hierarchy_missing_metadata_safe_fallback():
    """
    - Không lấy child chunks từ điều/khoản/tài liệu khác.
    - Không phát sinh exception không cần thiết.
    - Hệ thống fallback an toàn.
    """
    # Parent có trigger phrase nhưng không có trong index
    assembler_no_idx = ContextAssembler(make_config(), hierarchy_index=None)
    res_unknown = create_mock_retrieval_result([
        create_mock_hit("unknown", "có đủ các điều kiện sau:")
    ])
    ctx1 = assembler_no_idx.assemble(res_unknown)
    assert ctx1.chunk_ids == ["unknown"]
    assert ctx1.expanded_chunk_ids == []
    assert ctx1.expansion_complete is True

    # Parent có trong index nhưng thiếu clause / article
    entry_missing_clause = HierarchyEntry(
        chunk_id="no_clause",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause=None,  # Thiếu clause
        point=None,
        chunk_index=1,
        content="có đủ các điều kiện sau:",
    )
    index_missing = make_hierarchy_index([entry_missing_clause])
    assembler_missing = ContextAssembler(make_config(), hierarchy_index=index_missing)
    res_missing = create_mock_retrieval_result([
        create_mock_hit("no_clause", entry_missing_clause.content)
    ])
    ctx2 = assembler_missing.assemble(res_missing)
    assert ctx2.chunk_ids == ["no_clause"]
    assert ctx2.expanded_chunk_ids == []
    assert ctx2.expansion_complete is True


# Test 7 — Feature disabled
def test_7_sibling_expansion_disabled_keeps_baseline():
    """
    Khi expansion bị tắt trong cấu hình:
    - Context phải giữ hành vi baseline.
    - Không có child chunks được thêm ngoài retrieval hits gốc.
    """
    parent = HierarchyEntry(
        chunk_id="P",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point=None,
        chunk_index=1,
        content="có đủ các điều kiện sau:...",
    )
    child = HierarchyEntry(
        chunk_id="c1",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point="a)",
        chunk_index=2,
        content="a) Chi tiet",
    )
    index = make_hierarchy_index([parent, child])
    config = make_config(
        sibling_expansion={"enabled": False}
    )
    assembler = ContextAssembler(config, hierarchy_index=index)

    res = create_mock_retrieval_result([
        create_mock_hit("P", parent.content),
        create_mock_hit("other", "noi dung"),
    ])
    ctx = assembler.assemble(res)
    assert ctx.chunk_ids == ["P", "other"]
    assert ctx.expanded_chunk_ids == []
    assert ctx.expansion_complete is True
    assert ctx.expansion_truncated is False


# Test 8 — Truncation và token accounting
def test_8_truncation_and_token_accounting_integrity():
    """
    - Tổng token ước tính không vượt max_context_tokens.
    - Kiểm tra trường hợp chunk tiếp theo không vừa ngân sách.
    - Kiểm tra metadata truncation và expansion status nhất quán với context thực tế.
    """
    parent = HierarchyEntry(
        chunk_id="P",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point=None,
        chunk_index=1,
        content="P: các trường hợp sau:.....",  # 27 chars
    )
    child = HierarchyEntry(
        chunk_id="C",
        source_file="doc.pdf",
        doc_title="Quy chế",
        chapter=None,
        article="Điều 1",
        clause="1.",
        point="a)",
        chunk_index=2,
        content="C: chi tiet diem 1.........",  # 27 chars
    )

    index = make_hierarchy_index([parent, child])

    # Case A: Budget chỉ vừa parent (27 chars, sep = 7 chars, child cần thêm 34 chars)
    config_tight = make_config(max_context_tokens=30, chars_per_token=1.0)
    assembler_tight = ContextAssembler(config_tight, hierarchy_index=index)
    res = create_mock_retrieval_result([create_mock_hit("P", parent.content)])

    ctx_tight = assembler_tight.assemble(res)
    assert ctx_tight.estimated_tokens <= 30
    assert ctx_tight.chunk_ids == ["P"]
    assert ctx_tight.truncated is True
    assert ctx_tight.expansion_truncated is True
    assert ctx_tight.expansion_complete is False

    # Case B: Budget vừa cả parent và child (27 + 7 + 27 = 61 chars)
    config_fit = make_config(max_context_tokens=65, chars_per_token=1.0)
    assembler_fit = ContextAssembler(config_fit, hierarchy_index=index)
    ctx_fit = assembler_fit.assemble(res)
    assert ctx_fit.estimated_tokens <= 65
    assert ctx_fit.chunk_ids == ["P", "C"]
    assert ctx_fit.truncated is False
    assert ctx_fit.expansion_truncated is False
    assert ctx_fit.expansion_complete is True


# Test 9 — Regression với dữ liệu tốt nghiệp thực tế
def test_9_real_graduation_dieu_17_khoan_3_regression():
    """
    Sử dụng hierarchy index hoặc fixture dựa trên dữ liệu thực tế của Điều 17, Khoản 3,
    với parent và sáu điểm a–f.
    Xác minh rằng:
    - Thứ tự child chunks chính xác.
    - Khi ngân sách đủ, các chunk gốc được giữ trước, sau đó mới mở rộng.
    - Khi ngân sách hạn chế, không mất các chunk gốc để nhường chỗ cho child chunks.
    """
    parent = HierarchyEntry(
        chunk_id="e59d813d-07d7-5071-b6a2-7effb559990f",
        source_file="STSV2025_ONLINE.pdf",
        doc_title="QUY CHẾ ĐÀO TẠO TRÌNH ĐỘ ĐẠI HỌC",
        chapter="Chương III",
        article="Điều 17: Xét tốt nghiệp và công nhận tốt nghiệp",
        clause="3.",
        point=None,
        chunk_index=294,
        content="3. Sinh viên được xét và công nhận tốt nghiệp khi có đủ các điều kiện sau:",
        raw_content="3. Sinh viên được xét và công nhận tốt nghiệp khi có đủ các điều kiện sau:",
    )
    points = [
        HierarchyEntry(
            chunk_id=f"pt_{letter}",
            source_file="STSV2025_ONLINE.pdf",
            doc_title="QUY CHẾ ĐÀO TẠO TRÌNH ĐỘ ĐẠI HỌC",
            chapter="Chương III",
            article="Điều 17: Xét tốt nghiệp và công nhận tốt nghiệp",
            clause="3.",
            point=f"{letter})",
            chunk_index=295 + i,
            content=f"{letter}) Điều kiện chi tiết mục {letter} tốt nghiệp",
            raw_content=f"{letter}) Điều kiện chi tiết mục {letter} tốt nghiệp",
        )
        for i, letter in enumerate(["a", "b", "c", "d", "e", "f"])
    ]
    other_retrieval_hit = create_mock_hit(
        "dieu_18_hit",
        "Điều 18: Thẩm quyền xét tốt nghiệp thuộc Hội đồng trường",
        rank=2,
    )

    index = make_hierarchy_index([parent] + points)

    # 1. Khi ngân sách dồi dào:
    assembler_ample = ContextAssembler(
        make_config(max_context_tokens=3000), hierarchy_index=index
    )
    hits = [create_mock_hit(parent.chunk_id, parent.content, rank=1), other_retrieval_hit]
    res = create_mock_retrieval_result(hits)
    ctx_ample = assembler_ample.assemble(res)

    # Toàn bộ 6 điểm a-f được thêm đúng trật tự cấu trúc ngay sau parent
    expected_order = [parent.chunk_id] + [f"pt_{l}" for l in ["a", "b", "c", "d", "e", "f"]] + ["dieu_18_hit"]
    assert ctx_ample.chunk_ids == expected_order
    assert len(ctx_ample.expanded_chunk_ids) == 6
    assert ctx_ample.chunk_count_before_expansion == 2
    assert ctx_ample.chunk_count_after_expansion == 8
    assert ctx_ample.chunk_count == 8
    assert ctx_ample.expansion_complete is True
    assert ctx_ample.expansion_truncated is False

    # 2. Khi ngân sách bị hạn chế:
    # Đo đạc chi phí để chỉ cho phép parent, hit khác và 2 điểm đầu (a, b)
    # Tính toán chính xác bằng chars_per_token = 1.0:
    sep_len = 7
    cost_originals = len(parent.content) + sep_len + len(other_retrieval_hit.content)
    cost_pt_a = sep_len + len(points[0].content)
    cost_pt_b = sep_len + len(points[1].content)
    limited_budget = cost_originals + cost_pt_a + cost_pt_b

    assembler_limited = ContextAssembler(
        make_config(max_context_tokens=limited_budget, chars_per_token=1.0),
        hierarchy_index=index,
    )
    ctx_limited = assembler_limited.assemble(res)

    # Chunk gốc thứ hai (dieu_18_hit) TUYỆT ĐỐI không bị loại bỏ!
    assert "dieu_18_hit" in ctx_limited.chunk_ids
    assert parent.chunk_id in ctx_limited.chunk_ids
    assert ctx_limited.original_chunk_ids == [parent.chunk_id, "dieu_18_hit"]

    # Chỉ có điểm a và b được thêm, các điểm c-f bị cắt do ngân sách
    assert ctx_limited.expanded_chunk_ids == ["pt_a", "pt_b"]
    assert ctx_limited.chunk_ids == [parent.chunk_id, "pt_a", "pt_b", "dieu_18_hit"]
    assert ctx_limited.chunk_count_before_expansion == 2
    assert ctx_limited.chunk_count_after_expansion == 8
    assert ctx_limited.chunk_count == 4
    assert ctx_limited.expansion_complete is False
    assert ctx_limited.expansion_truncated is True
    assert ctx_limited.truncated is True
    assert ctx_limited.estimated_tokens <= limited_budget


