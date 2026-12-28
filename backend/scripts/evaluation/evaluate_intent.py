"""Đo phân loại ý định trên intent_gold.jsonl bằng LLM thật. Mã thoát 1 nếu có câu sổ tay bị xếp vào GENERAL."""

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_ROOT))

from src.application.bootstrap import load_app_config
from src.llm.client import GroqClient
from src.llm.config import LLMConfig
from src.query_understanding.config import QueryUnderstandingConfig
from src.query_understanding.processor import QueryUnderstandingProcessor
from src.query_understanding.schemas import QueryUnderstandingInput

GOLD = BACKEND_ROOT.parent / "data" / "evaluation" / "intent_gold.jsonl"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="mặc định là llm.model trong config.yaml")
    parser.add_argument("--ids", nargs="*", help="chỉ chạy các query_id này")
    args = parser.parse_args()

    config = load_app_config()
    llm = config["llm"] | ({"model": args.model} if args.model else {})
    processor = QueryUnderstandingProcessor(
        QueryUnderstandingConfig(**config["query_understanding"]), GroqClient(LLMConfig.from_config(llm))
    )
    gold = [json.loads(line) for line in GOLD.read_text(encoding="utf-8").splitlines() if line]
    gold = [item for item in gold if not args.ids or item["query_id"] in args.ids]

    def classify(item):
        # Hết quota hay timeout là lỗi dịch vụ, không phải phân loại sai, nên chờ rồi hỏi lại.
        request = QueryUnderstandingInput(current_query=item["question"])
        while (result := processor.process(request)).status in ("rate_limit", "timeout", "server_error"):
            time.sleep(10)
        return result

    correct, leaked = 0, []
    with ThreadPoolExecutor(max_workers=4) as pool:
        # In ngay khi có kết quả, để câu đang chờ quota không che các câu đã xong.
        pending = {pool.submit(classify, item): item for item in gold}
        for future in as_completed(pending):
            item, result = pending[future], future.result()
            ok = result.intent == item["intent"]
            correct += ok
            if item["intent"] == "HANDBOOK_RELATED" and result.intent == "GENERAL":
                leaked.append(item["query_id"])
            print(
                "ĐÚNG" if ok else "SAI ", item["query_id"], result.intent, result.confidence, result.status,
                "|", item["question"], "->", result.rewritten_query, flush=True,
            )
    print(f"\n{llm['model']}: đúng {correct}/{len(gold)}; câu sổ tay bị xếp vào GENERAL: {sorted(leaked) or 'không có'}")
    return 1 if leaked else 0


if __name__ == "__main__":
    sys.exit(main())
