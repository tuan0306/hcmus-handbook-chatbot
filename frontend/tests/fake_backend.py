"""API thật của backend, chỉ giả lập LLM và retrieval. Chạy từ backend/ với tham số: <cổng>.

Tiến trình riêng vì backend và frontend đều có package tên src.
"""

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path.cwd()))


class _NoTorch:
    """Image production không có torch; bỏ qua nó ở đây còn giúp khởi động nhanh hơn nhiều."""

    def find_spec(self, name, path=None, target=None):
        if name in ("torch", "transformers", "sentence_transformers"):
            raise ModuleNotFoundError(name)


sys.meta_path.insert(0, _NoTorch())

import uvicorn

from src.api import create_app
from src.application.chat_pipeline import ChatPipeline
from src.context.hierarchy_index import ClauseHierarchyIndex, HierarchyEntry
from src.context.schemas import AssembledContext
from src.conversation import (
    ConversationConfig,
    InMemoryConversationRepository,
    InMemorySessionRepository,
    SessionService,
)
from src.generation.schemas import GenerationResult
from src.query_understanding.schemas import QueryUnderstandingResult


def understand(qu_input):
    return QueryUnderstandingResult(
        original_query=qu_input.current_query, rewritten_query=qu_input.current_query,
        intent="HANDBOOK_RELATED", confidence=0.9, reason="x", model="fake", status="success", latency_ms=1.0,
    )


def generate(query, context):
    if "gây lỗi" in query:
        raise RuntimeError("Qdrant down")
    if "trả lời chậm" in query:
        time.sleep(3)
    return GenerationResult(f"- Trả lời: **{query}**", "rag", "fake", "success", 1.0, {}, False)


def main():
    entry = HierarchyEntry(
        chunk_id="c1", source_file="s.pdf", doc_title="QUY CHẾ ĐÀO TẠO", chapter=None,
        article="Điều 5: Hình thức đào tạo", clause="1.", point=None, chunk_index=0, content="x",
        page_numbers=(65, 66),
    )
    understanding, assembler, generator = MagicMock(), MagicMock(), MagicMock()
    understanding.config.history_max_messages = 6
    understanding.config.history_max_chars = 3000
    understanding.config.max_query_chars = 4000
    understanding.process.side_effect = understand
    assembler.hierarchy_index = ClauseHierarchyIndex({"c1": entry}, {})
    assembler.assemble.return_value = AssembledContext("x", ["c1"], False, 1)
    generator.generate_rag.side_effect = generate
    pipeline = ChatPipeline(understanding, InMemoryConversationRepository(), MagicMock(), assembler, generator)
    sessions = SessionService(InMemorySessionRepository(), ConversationConfig.from_yaml())
    app = create_app(pipeline, sessions, chat_requests_per_minute=30)
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")


if __name__ == "__main__":
    main()
