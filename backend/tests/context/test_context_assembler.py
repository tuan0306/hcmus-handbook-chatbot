import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.context.assembler import ContextAssembler
from src.context.config import ContextAssemblyConfig
from src.context.hierarchy_index import ClauseHierarchyIndex, HierarchyEntry

SEPARATOR = "\n\n---\n\n"


def entry(chunk_id, raw, index, clause="1.", point=None, article="Điều 17", title="Quy chế", source="a.pdf"):
    header = " - ".join(filter(None, [title, article, clause, point]))
    return HierarchyEntry(
        chunk_id=chunk_id, source_file=source, doc_title=title, chapter=None, article=article, clause=clause,
        point=point, chunk_index=index, content=f"[{header}]\n{raw}", raw_content=raw,
    )


def assemble(entries, hits, max_tokens=1000, enabled=True):
    """hits là chunk_id theo thứ hạng; đoạn không có trong entries có nội dung đúng bằng mã của nó."""
    config = ContextAssemblyConfig(
        max_context_tokens=max_tokens, chars_per_token=1.0, chunk_separator=SEPARATOR,
        sibling_expansion={"enabled": enabled},
    )
    index = ClauseHierarchyIndex(entries)
    contents = {e.chunk_id: e.content for e in entries}
    result = SimpleNamespace(
        hits=[SimpleNamespace(chunk_id=i, content=contents.get(i, i)) for i in hits]
    )
    return ContextAssembler(config, index).assemble(result)


LEAD = entry("lead", "1. Có đủ các điều kiện sau:", 1)
A = entry("a", "a) Đủ tín chỉ", 2, point="a)")
B = entry("b", "b) Đạt chuẩn ngoại ngữ", 3, point="b)")
C = entry("c", "c) Không bị kỷ luật", 4, point="c)")
CLAUSE = [LEAD, A, B, C]


def test_no_hits_gives_empty_context():
    context = assemble(CLAUSE, [])

    assert (context.context_str, context.chunk_ids, context.truncated) == ("", [], False)


def test_unrelated_hits_are_numbered_blocks_in_rank_order():
    context = assemble([], ["xin chào", "tạm biệt"])

    assert context.context_str == f"[Đoạn 1]\nxin chào{SEPARATOR}[Đoạn 2]\ntạm biệt"
    assert context.blocks == [["xin chào"], ["tạm biệt"]]


def test_works_without_hierarchy_index():
    config = ContextAssemblyConfig(
        max_context_tokens=100, chars_per_token=1.0, chunk_separator=SEPARATOR, sibling_expansion={"enabled": True}
    )
    result = SimpleNamespace(hits=[SimpleNamespace(chunk_id="x", content="nội dung")])

    assert ContextAssembler(config).assemble(result).context_str == "[Đoạn 1]\nnội dung"


@pytest.mark.parametrize("hit", ["lead", "a", "b", "c"])
def test_hit_on_any_part_brings_the_whole_clause_in_text_order(hit):
    context = assemble([C, B, A, LEAD], [hit])

    assert context.blocks == [["lead", "a", "b", "c"]]
    assert set(context.expanded_chunk_ids) == {"lead", "a", "b", "c"} - {hit}


def test_clause_is_one_block_with_a_single_header():
    context = assemble(CLAUSE, ["b"])

    assert context.context_str == (
        "[Đoạn 1]\n[Quy chế - Điều 17 - 1.]\n1. Có đủ các điều kiện sau:\na) Đủ tín chỉ\n"
        "b) Đạt chuẩn ngoại ngữ\nc) Không bị kỷ luật"
    )


def test_scattered_hits_of_one_clause_are_gathered_at_the_best_rank():
    context = assemble(CLAUSE, ["c", "khác", "a"])

    assert context.blocks == [["lead", "a", "b", "c"], ["khác"]]
    assert context.expanded_chunk_ids == ["lead", "b"]


def test_clause_is_expanded_whatever_its_wording():
    """Có Khoản ghi 'như sau:', có Khoản chỉ ghi tên, có Khoản không có câu dẫn."""
    named = entry("n", "1. Học lại", 1)

    assert assemble([named, A], ["n"]).blocks == [["n", "a"]]
    assert assemble([A, B], ["b"]).blocks == [["a", "b"]]


def test_clause_without_points_is_left_alone():
    context = assemble([entry("x", "1. Một ý", 1), entry("y", "2. Ý khác", 2, clause="2.")], ["x"])

    assert context.blocks == [["x"]]


@pytest.mark.parametrize("other", [{"clause": "2."}, {"article": "Điều 18"}, {"title": "Nội quy"}, {"source": "b.pdf"}])
def test_expansion_stays_in_the_same_clause(other):
    outsider = entry("ngoài", "a) Của nơi khác", 9, point="a)", **other)

    assert assemble([*CLAUSE, outsider], ["a"]).blocks == [["lead", "a", "b", "c"]]


ARTICLE = [
    entry("intro", "Sinh viên không được làm các hành vi sau:", 1, clause=None),
    entry("k1", "1. Đua xe", 2, clause="1."),
    entry("k2", "2. Đánh bạc", 3, clause="2."),
    entry("k2a", "a) Ăn tiền", 4, clause="2.", point="a)"),
]


@pytest.mark.parametrize("hit", ["intro", "k1", "k2a"])
def test_article_level_list_is_taken_whole(hit):
    assert assemble(ARTICLE, [hit]).blocks == [["intro", "k1", "k2", "k2a"]]


def test_article_is_not_a_list_when_its_intro_does_not_end_with_a_colon():
    intro = entry("intro", "Khen thưởng ở cấp trường.", 1, clause=None)

    assert assemble([intro, *ARTICLE[1:]], ["k1"]).blocks == [["k1"]]


POLICY = [
    entry("basis", "Căn cứ Nghị định số 57/2017/NĐ-CP.", 1, article=None, clause=None),
    entry("who", "1. Đối tượng: dân tộc Lô Lô, Chứt", 2, article=None, clause="1."),
    entry("level", "2. Mức hỗ trợ: 100% mức lương cơ sở", 3, article=None, clause="2."),
]


@pytest.mark.parametrize("hit", ["basis", "who", "level"])
def test_short_policy_without_articles_is_taken_whole(hit):
    """Mức hỗ trợ tách khỏi đối tượng thì LLM không biết ai được hưởng mức nào."""
    other = entry("khác", "2. Mức hỗ trợ: 60%", 4, article=None, clause="2.", title="Chính sách khác")

    assert assemble([*POLICY, other], [hit]).blocks == [["basis", "who", "level"]]


def test_document_without_articles_is_left_alone_when_it_has_no_clauses_or_holds_tables():
    preamble = [entry(i, i, n, article=None, clause=None) for n, i in enumerate(["căn cứ", "phạm vi"])]
    tables = [POLICY[0], POLICY[1], replace(POLICY[2], table_group_id="bảng")]

    assert assemble(preamble, ["căn cứ"]).blocks == [["căn cứ"]]
    assert assemble(tables, ["who"]).blocks == [["who"]]


def test_expansion_can_be_disabled():
    context = assemble(CLAUSE, ["lead", "khác"], enabled=False)

    assert context.blocks == [["lead"], ["khác"]]


def test_best_hit_is_always_kept_and_later_ones_must_fit():
    context = assemble([], ["x" * 50, "y"], max_tokens=20)

    assert context.blocks == [["x" * 50]]
    assert context.truncated


def test_hits_have_priority_over_expansion():
    hits_only = assemble(CLAUSE, ["lead", "khác"], enabled=False)

    context = assemble(CLAUSE, ["lead", "khác"], max_tokens=hits_only.estimated_tokens)

    assert context.blocks == [["lead"], ["khác"]]
    assert context.truncated


def test_expansion_stops_at_the_budget_in_text_order():
    full = assemble(CLAUSE, ["lead", "khác"])
    assert not full.truncated

    context = assemble(CLAUSE, ["lead", "khác"], max_tokens=full.estimated_tokens - 1)

    assert context.blocks == [["lead", "a", "b"], ["khác"]]
    assert context.truncated
    assert context.estimated_tokens < full.estimated_tokens


def test_hit_dropped_by_budget_is_restored_by_expansion():
    """Điểm con đứng sau một đoạn quá lớn bị loại vẫn được bù khi còn ngân sách."""
    context = assemble(CLAUSE, ["lead", "x" * 500, "a"], max_tokens=200)

    assert context.blocks == [["lead", "a", "b", "c"]]
    assert context.truncated


def test_repeated_hit_appears_once():
    assert assemble([], ["x", "x"]).chunk_ids == ["x"]


TABLE_HEAD = "| TT | Vi phạm | Hình thức |  |\n| --- | --- | --- | --- |"
SUB_HEADER = "|  |  | Cảnh cáo | Buộc thôi học |"


def table_part(chunk_id, index, body, head=TABLE_HEAD):
    return replace(entry(chunk_id, f"Phụ lục\n{head}\n{body}", index, clause=None), table_group_id="t1")


def test_later_table_parts_get_the_second_header_row_of_the_first_part():
    """Bảng bị cắt chỉ lặp dòng tiêu đề đầu, nên 'Lần 1' ở phần sau không biết thuộc cột nào."""
    first = table_part("p1", 1, f"{SUB_HEADER}\n| 1. | Gây rối | Lần 1 | Lần 2 |")
    later = table_part("p2", 2, "| 17. | Ma túy |  | Lần 1 |")

    context = assemble([first, later], ["p2", "p1"])

    assert f"{TABLE_HEAD}\n{SUB_HEADER}\n| 17. | Ma túy |  | Lần 1 |" in context.context_str
    assert context.context_str.count(SUB_HEADER) == 2


def test_ordinary_first_row_is_not_mistaken_for_a_header():
    head = "|  | Nội dung | Điểm |\n| --- | --- | --- |"
    first = table_part("p1", 1, "| 1. Học tập |  |  |", head)
    later = table_part("p2", 2, "| 1.5. | Đề tài | +15 |", head)

    assert "Học tập" not in assemble([first, later], ["p2"]).context_str


def test_index_is_loaded_from_processed_chunks(tmp_path):
    rows = [
        {"chunk_id": e.chunk_id, "source_file": e.source_file, "doc_title": e.doc_title, "article": e.article,
         "clause": e.clause, "point": e.point, "chunk_index": e.chunk_index, "content": e.content,
         "raw_content": e.raw_content, "page_numbers": [84, 85]}
        for e in reversed(CLAUSE)
    ]
    path = tmp_path / "chunks.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    index = ClauseHierarchyIndex.from_processed_chunks(path)

    assert [e.chunk_id for e in index.get_list("b")] == ["lead", "a", "b", "c"]
    assert index.get_entry("b").page_numbers == (84, 85)
    assert index.get_list("không-có") == []
