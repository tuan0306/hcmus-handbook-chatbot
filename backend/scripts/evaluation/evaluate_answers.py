"""Chấm toàn pipeline trên answer_gold.jsonl với dịch vụ thật (Groq, Modal, Qdrant, Cohere), không đụng Firestore.

Chạy từ backend/. Mỗi câu tốn một lượt của mỗi model Groq, cùng hạn mức với web đang chạy. Kết quả ghi dần từng
câu, nên khi hết hạn mức thì hôm sau chạy lại đúng lệnh đó để làm tiếp. Đổi prompt, cấu hình hay kho thì phải dùng
--output khác, nếu không kết quả hai phiên bản trộn vào nhau.

Máy chấm so mẫu chữ, không hiểu nghĩa: hãy đọc các câu bị chấm sai trước khi kết luận.
"""

import argparse
import hashlib
import json
import logging
import math
import re
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_ROOT))

EVALUATION_DIR = BACKEND_ROOT.parent / "data" / "evaluation"
GOLD = EVALUATION_DIR / "answer_gold.jsonl"
REFUSAL = (
    r"không (tìm thấy|có thông tin|nêu|đề cập|cung cấp|ghi|quy định|thể cung cấp|truy cập|có dữ liệu|có quy định)"
    r"|chưa (có thông tin|nêu)"
)
BRANCHES = {"general": "direct", "clarify": "clarification"}
# Lỗi khác, ví dụ LLM không trả đúng JSON, là điều người dùng thật cũng gặp nên được ghi lại là sai.
SERVICE_FAILURES = {"rate_limit", "timeout", "server_error"}
RETRIES = 6
RETRY_SECONDS = 30
# Groq giới hạn 8.000 token/phút mỗi khóa; hỏi nhanh hơn thì bị từ chối và phí lượt trong ngày.
SECONDS_PER_QUESTION = 14


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def normalize(text):
    """Bỏ định dạng Markdown, gộp mọi loại gạch nối và dấu cách (LLM hay dùng U+202F), về chữ thường."""
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"\s+", " ", re.sub(r"[\u2010-\u2015\u2212]", "-", re.sub(r"[*`]", "", text))).strip()


def grade(item, record):
    """Đúng khi đủ mọi ý bắt buộc, không có ý cấm và đi đúng loại câu trả lời. Nguồn được tính riêng."""
    answer = normalize(record["answer"])
    missing = [fact for fact in item["facts"] if not re.search(fact, answer)]
    forbidden = [text for text in item["forbidden"] if re.search(text, answer)]
    correct = record["status"] == "success" and not missing and not forbidden
    if item["expected"] == "no_info":
        correct = correct and re.search(REFUSAL, answer) is not None
    if item["expected"] in BRANCHES:
        correct = correct and record["branch"] == BRANCHES[item["expected"]]
    source_ok = bool(set(item["pages"]) & set(record["pages"])) if item["pages"] else None
    return {"correct": correct, "missing": missing, "forbidden": forbidden, "source_ok": source_ok}


def wilson(successes, total):
    """Khoảng tin cậy 95% của một tỉ lệ; đúng cả khi mẫu nhỏ hoặc tỉ lệ sát 100%."""
    if not total:
        return 0.0, 0.0
    z, rate = 1.96, successes / total
    center = rate + z * z / (2 * total)
    spread = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    return (center - spread) / (1 + z * z / total), (center + spread) / (1 + z * z / total)


def ask(pipeline, item, parent, done):
    """Hỏi trong một hội thoại mới; câu nối tiếp được nạp sẵn lượt hỏi đáp trước đó."""
    for attempt in range(RETRIES):
        conversation_id = pipeline.conv_repo.create_conversation(owner_id="evaluation")
        if parent:
            for role, text in (("user", parent["question"]), ("assistant", done[parent["id"]]["answer"])):
                pipeline.conv_repo.append_message(conversation_id, role, text, "evaluation")
        result = pipeline.handle_query(item["question"], conversation_id, "evaluation")
        if result.generation.status not in SERVICE_FAILURES:
            understanding = result.query_understanding
            return {
                "id": item["id"],
                "question": item["question"],
                "answer": result.answer,
                "status": result.generation.status,
                "branch": result.generation.branch,
                "intent": understanding.intent,
                "rewritten": understanding.rewritten_query,
                "pages": sorted({page for source in result.sources for page in source.pages}),
                "reranker_skipped": bool(result.retrieval and result.retrieval.fallback.fallback),
                "seconds": round(result.total_latency_ms / 1000, 1),
            }
        if attempt < RETRIES - 1:
            time.sleep(RETRY_SECONDS)
    return None


def run(items, output):
    from src.application.bootstrap import build_chat_pipeline, load_app_config
    from src.conversation import InMemoryConversationRepository

    by_id = {item["id"]: item for item in items}
    done = {record["id"]: record for record in load_jsonl(output)} if output.exists() else {}

    def root(item):
        return root(by_id[item["follows"]]) if item["follows"] else item

    # Thứ tự xáo cố định: dừng giữa chừng thì phần đã chạy vẫn đại diện cho cả tập. Câu nối tiếp luôn theo câu gốc.
    todo = sorted(items, key=lambda item: (hashlib.sha256(root(item)["id"].encode()).hexdigest(), item["id"]))
    todo = [item for item in todo if item["id"] not in done]
    pipeline = build_chat_pipeline(load_app_config(), InMemoryConversationRepository())
    with output.open("a", encoding="utf-8") as stream:
        for count, item in enumerate(todo, 1):
            started = time.monotonic()
            record = ask(pipeline, item, by_id.get(item["follows"]), done)
            if record is None:
                print(f"Dịch vụ LLM vẫn lỗi hoặc hết hạn mức sau {RETRIES} lần thử; chạy lại lệnh này sau để làm tiếp.")
                return
            done[item["id"]] = record
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            mark = "ĐÚNG" if grade(item, record)["correct"] else "SAI "
            print(f"{count}/{len(todo)} {mark} {item['id']} {record['seconds']}s {item['question']}", flush=True)
            if count < len(todo):
                time.sleep(max(0, SECONDS_PER_QUESTION - (time.monotonic() - started)))


def report(items, records):
    done = {record["id"]: record for record in records}
    graded = [(item, done[item["id"]], grade(item, done[item["id"]])) for item in items if item["id"] in done]
    groups = defaultdict(list)
    for item, _, result in graded:
        groups["TẤT CẢ"].append(result["correct"])
        groups["  sổ tay có đáp án" if item["expected"] == "answer" else "  còn lại"].append(result["correct"])
        groups["    " + item["category"]].append(result["correct"])
    print(f"\nĐã chạy {len(graded)}/{len(items)} câu")
    for name, values in sorted(groups.items(), key=lambda pair: (len(pair[0]) - len(pair[0].lstrip()), pair[0])):
        low, high = wilson(sum(values), len(values))
        print(f"{name:<24} {sum(values):>3}/{len(values):<3} {sum(values) / len(values):6.1%}  (95%: {low:.0%}-{high:.0%})")
    cited = [result["source_ok"] for _, _, result in graded if result["source_ok"] is not None]
    seconds = sorted(record["seconds"] for _, record, _ in graded)
    if cited and seconds:
        print(f"Nguồn dẫn đúng trang: {sum(cited)}/{len(cited)}; "
              f"bỏ qua rerank: {sum(record['reranker_skipped'] for _, record, _ in graded)} câu; "
              f"thời gian trung vị {seconds[len(seconds) // 2]} giây")
    for item, record, result in graded:
        if not result["correct"] or result["source_ok"] is False:
            kind = "SAI" if not result["correct"] else "NGUỒN"
            print(f"\n[{kind}] {item['id']} {item['category']}: {item['question']}\n  viết lại: {record['rewritten']} ({record['intent']})"
                  f"\n  thiếu: {result['missing']} cấm: {result['forbidden']} trang: {record['pages']} cần: {item['pages']}"
                  f"\n  đáp án: {item['reference']}\n  trả lời: {record['answer']}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=EVALUATION_DIR / "answer_eval.jsonl")
    parser.add_argument("--report", action="store_true", help="chỉ chấm lại kết quả đã có, không hỏi thêm")
    args = parser.parse_args()
    items = load_jsonl(GOLD)
    if not args.report:
        from dotenv import load_dotenv

        load_dotenv(BACKEND_ROOT / ".env")
        run(items, args.output)
    report(items, load_jsonl(args.output))


if __name__ == "__main__":
    main()
