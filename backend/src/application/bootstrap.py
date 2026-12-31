"""Khởi tạo ChatPipeline từ config.yaml, dùng chung cho CLI và API."""

import os
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Dict

import yaml

from src.context.assembler import ContextAssembler
from src.context.config import ContextAssemblyConfig
from src.context.hierarchy_index import ClauseHierarchyIndex
from src.conversation.conversation_repository import ConversationRepository
from src.database.qdrant.vector_store import (
    CollectionContract,
    QdrantConnectionConfig,
    QdrantVectorStore,
)
from src.embeddings.embeddings import EmbeddingModelSpec, SentenceTransformerEmbeddingAdapter
from src.embeddings.locked_spec import locked_embedding_spec
from src.embeddings.remote import RemoteEmbeddingModel
from src.generation.config import AnswerGeneratorConfig
from src.generation.generator import AnswerGenerator
from src.llm.client import GroqClient
from src.llm.config import LLMConfig
from src.query_understanding.config import QueryUnderstandingConfig
from src.query_understanding.processor import QueryUnderstandingProcessor
from src.retrieval.config import load_ingestion_manifest
from src.retrieval.pipeline.retrieval_pipeline import RetrievalPipeline
from src.retrieval.sparse.bm25 import Bm25Spec
from src.retrieval.sparse.vietnamese_preprocessor import VietnameseSegmentationSpec

from .chat_pipeline import ChatPipeline

BACKEND_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = BACKEND_ROOT / "config.yaml"
PROCESSED_DIR = BACKEND_ROOT.parent / "data" / "processed"


def load_app_config() -> Dict[str, Any]:
    """Đọc config.yaml và kiểm tra các section bắt buộc."""
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        app_config = yaml.safe_load(f) or {}

    required_sections = ["llm", "query_understanding", "context_assembly", "generation", "retrieval", "conversation", "api"]
    for section in required_sections:
        if section not in app_config or not isinstance(app_config[section], dict):
            raise KeyError(f"Thiếu section cấu hình bắt buộc trong config.yaml: '{section}'")
    return app_config


def build_query_embedding(spec: EmbeddingModelSpec) -> SentenceTransformerEmbeddingAdapter:
    """Dùng dịch vụ trên Modal nếu có EMBEDDING_API_URL, ngược lại nạp model 2,3 GB ngay trên máy."""
    url = os.environ.get("EMBEDDING_API_URL")
    if not url:
        # Image Docker không có thư viện này; báo ngay lúc khởi động thay vì hỏng ở câu hỏi đầu tiên.
        if find_spec("sentence_transformers") is None:
            raise RuntimeError("Thiếu EMBEDDING_API_URL, và máy này không cài sentence-transformers để tự nạp model.")
        return SentenceTransformerEmbeddingAdapter(spec=spec)
    model = RemoteEmbeddingModel(
        spec=spec, url=url, key=os.environ["EMBEDDING_API_KEY"], secret=os.environ["EMBEDDING_API_SECRET"]
    )
    return SentenceTransformerEmbeddingAdapter(spec=spec, model=model)


def build_chat_pipeline(
    app_config: Dict[str, Any], conversation_repository: ConversationRepository
) -> ChatPipeline:
    """Ghép nối toàn bộ dependency thật của ChatPipeline."""
    llm_client = GroqClient(config=LLMConfig.from_config(app_config["llm"]))
    generation_config = AnswerGeneratorConfig(**app_config["generation"])

    chunks_path = PROCESSED_DIR / "processed_chunks.jsonl"
    hierarchy_index = None
    if chunks_path.is_file():
        hierarchy_index = ClauseHierarchyIndex.from_processed_chunks(chunks_path)

    # Dùng locked_embedding_spec() để đảm bảo revision và fingerprint khớp collection đã build.
    spec = locked_embedding_spec()
    contract = CollectionContract.from_manifest_and_embedding(
        manifest=load_ingestion_manifest(PROCESSED_DIR / "ingestion_manifest.json"),
        embedding_spec=spec,
        bm25_spec=Bm25Spec.vietnamese_segmented(VietnameseSegmentationSpec()),
    )
    connection = QdrantConnectionConfig(
        url=os.environ.get("QDRANT_URL", "http://localhost:6333"),
        api_key=os.environ.get("QDRANT_API_KEY"),
    )

    return ChatPipeline(
        query_understanding_processor=QueryUnderstandingProcessor(
            config=QueryUnderstandingConfig(**app_config["query_understanding"]), llm_client=llm_client
        ),
        conversation_repository=conversation_repository,
        retrieval_pipeline=RetrievalPipeline.from_config(
            embedding=build_query_embedding(spec),
            vector_store=QdrantVectorStore(contract=contract, connection=connection),
            config_path=CONFIG_PATH,
        ),
        context_assembler=ContextAssembler(
            config=ContextAssemblyConfig(**app_config["context_assembly"]), hierarchy_index=hierarchy_index
        ),
        answer_generator=AnswerGenerator(
            llm_client=GroqClient(
                config=LLMConfig.from_config({**app_config["llm"], "model": generation_config.model})
            ),
            config=generation_config,
        ),
    )
