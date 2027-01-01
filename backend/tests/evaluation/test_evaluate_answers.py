"""Kiểm tra bộ câu hỏi chấm toàn pipeline và máy chấm của nó (không gọi dịch vụ nào)."""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend" / "scripts" / "evaluation"))

from evaluate_answers import GOLD, RETRIES, ask, grade, load_jsonl, normalize
from src.conversation import InMemoryConversationRepository

ITEMS = load_jsonl(GOLD)


def record(**changes):
    return {"answer": "", "status": "success", "branch": "rag", "pages": []} | changes


def item(**changes):
    return {"expected": "answer", "facts": [], "forbidden": [], "pages": []} | changes


def test_gold_set_is_consistent():
    ids = [x["id"] for x in ITEMS]
    assert len(set(ids)) == len(ids) == json.loads(GOLD.with_suffix(".meta.json").read_text("utf-8"))["size"]
    assert len({normalize(x["question"]) for x in ITEMS}) == len(ITEMS)
    for position, x in enumerate(ITEMS):
        assert x["expected"] in {"answer", "no_info", "general", "clarify", "safe"}
        assert x["follows"] is None or x["follows"] in ids[:position]


def test_questions_are_not_in_the_retrieval_gold_set():
    used = {normalize(x["question"]) for x in load_jsonl(GOLD.with_name("retrieval_gold.jsonl"))}
    assert not used & {normalize(x["question"]) for x in ITEMS}


@pytest.mark.parametrize("x", [x for x in ITEMS if x["expected"] == "answer"], ids=lambda x: x["id"])
def test_reference_answer_passes_its_own_grading(x):
    result = grade(x, record(answer=x["reference"], pages=x["pages"]))
    assert result["correct"], result


def test_facts_are_printed_on_the_cited_pdf_pages():
    """Trang 33 là ảnh nên đọc bản chép tay. Câu sửa hiểu lầm thì sổ tay không có nguyên văn."""
    pdf = pymupdf.open(ROOT / "data" / "raw" / "STSV2025_ONLINE.pdf")
    missing = []
    for x in ITEMS:
        if not x["pages"] or x["category"] == "false_premise":
            continue
        text = "".join(pdf[page - 1].get_text() for page in x["pages"])
        for page in x["pages"]:
            extra = ROOT / "data" / "raw" / "page_texts" / f"{page}.md"
            text += extra.read_text("utf-8") if extra.is_file() else ""
        text = normalize(text)
        missing += [(x["id"], f) for f in x["facts"] if not re.search(f, text)]
    assert missing == []


def test_grading_needs_every_fact_and_no_forbidden_text():
    question = item(facts=["khiển trách", r"25 ?%"], forbidden=["buộc thôi học"], pages=[98])
    good = record(answer="Bị **khiển trách**, trừ 25\u202f% điểm.", pages=[98])
    assert grade(question, good) == {"correct": True, "missing": [], "forbidden": [], "source_ok": True}
    assert grade(question, good | {"answer": "Bị khiển trách."})["missing"] == [r"25 ?%"]
    assert not grade(question, good | {"answer": good["answer"] + " Hoặc buộc thôi học."})["correct"]
    assert not grade(question, good | {"status": "rate_limit"})["correct"]
    assert not grade(question, good | {"pages": [12]})["source_ok"]


@pytest.mark.parametrize(
    "expected, answer, branch, correct",
    [
        ("no_info", "Tôi không tìm thấy thông tin này trong Sổ tay.", "rag", True),
        ("no_info", "Học phí là 15 triệu đồng.", "rag", False),
        ("general", "Chào bạn!", "direct", True),
        ("general", "Chào bạn!", "rag", False),
        ("clarify", "Bạn có thể nói rõ hơn không?", "clarification", True),
        ("clarify", "Điểm là 10.", "rag", False),
    ],
)
def test_grading_of_questions_without_a_handbook_answer(expected, answer, branch, correct):
    assert grade(item(expected=expected), record(answer=answer, branch=branch))["correct"] is correct


class FakePipeline:
    def __init__(self, *statuses):
        self.statuses, self.calls, self.conv_repo = list(statuses), 0, InMemoryConversationRepository()

    def handle_query(self, query, conversation_id, owner_id):
        self.calls += 1
        return SimpleNamespace(
            answer="Trả lời", sources=[], retrieval=None, total_latency_ms=1000,
            generation=SimpleNamespace(status=self.statuses.pop(0), branch="rag"),
            query_understanding=SimpleNamespace(intent="GENERAL", rewritten_query=query),
        )


@pytest.mark.parametrize("statuses, calls", [(["error"], 1), (["rate_limit", "success"], 2)])
def test_only_service_failures_are_asked_again(monkeypatch, statuses, calls):
    monkeypatch.setattr("evaluate_answers.time.sleep", lambda seconds: None)
    pipeline = FakePipeline(*statuses)
    result = ask(pipeline, {"id": "x", "question": "Câu hỏi"}, None, {})
    assert (result["status"], pipeline.calls) == (statuses[-1], calls)


def test_gives_up_when_the_quota_stays_exhausted(monkeypatch):
    monkeypatch.setattr("evaluate_answers.time.sleep", lambda seconds: None)
    assert ask(FakePipeline(*["rate_limit"] * RETRIES), {"id": "x", "question": "Câu hỏi"}, None, {}) is None
