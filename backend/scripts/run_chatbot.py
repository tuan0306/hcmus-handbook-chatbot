import sys
from pathlib import Path
import yaml
from dotenv import load_dotenv

# Đảm bảo import được các module từ backend
repo_root = Path(__file__).resolve().parents[2]
if str(repo_root / "backend") not in sys.path:
    sys.path.insert(0, str(repo_root / "backend"))

from src.llm.client import GroqClient
from src.llm.config import LLMConfig
from src.query_understanding.config import QueryUnderstandingConfig
from src.query_understanding.processor import QueryUnderstandingProcessor
from src.conversation.config import ConversationConfig
from src.conversation.factory import create_repositories
from src.context.config import ContextAssemblyConfig
from src.context.assembler import ContextAssembler
from src.context.hierarchy_index import ClauseHierarchyIndex
from src.generation.config import AnswerGeneratorConfig
from src.generation.generator import AnswerGenerator
from src.application.chat_pipeline import ChatPipeline

from src.embeddings.embeddings import SentenceTransformerEmbeddingAdapter
from src.database.qdrant.vector_store import (
    QdrantVectorStore,
    QdrantConnectionConfig,
    CollectionContract,
)
from src.retrieval.config import load_ingestion_manifest
from src.retrieval.pipeline.retrieval_pipeline import RetrievalPipeline
from src.retrieval.sparse.bm25 import Bm25Spec
from src.retrieval.sparse.vietnamese_preprocessor import VietnameseSegmentationSpec
import os

from src.embeddings.locked_spec import locked_embedding_spec

load_dotenv()

def main():
    config_path = repo_root / "backend" / "config.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        app_config = yaml.safe_load(f) or {}

    # Kiểm tra sự hiện diện của các section cấu hình bắt buộc
    required_sections = ["llm", "query_understanding", "context_assembly", "generation", "retrieval", "conversation"]
    for section in required_sections:
        if section not in app_config or not isinstance(app_config[section], dict):
            raise KeyError(f"Thiếu section cấu hình bắt buộc trong config.yaml: '{section}'")

    print("Đang khởi tạo ChatPipeline...")
    
    # 1. LLM Client
    llm_config = LLMConfig.from_config(app_config["llm"])
    llm_client = GroqClient(config=llm_config)

    # 2. Query Understanding & Conversation Memory
    qu_config = QueryUnderstandingConfig(**app_config["query_understanding"])
    qu_processor = QueryUnderstandingProcessor(config=qu_config, llm_client=llm_client)
    conv_config = ConversationConfig(**app_config["conversation"])
    _, conv_repo = create_repositories(conv_config)

    # 3. Context Assembler & Clause Hierarchy Index
    context_config = ContextAssemblyConfig(**app_config["context_assembly"])
    chunks_path = repo_root / "data" / "processed" / "processed_chunks.jsonl"
    hierarchy_index = None
    if chunks_path.is_file():
        hierarchy_index = ClauseHierarchyIndex.from_processed_chunks(chunks_path)
    context_assembler = ContextAssembler(
        config=context_config, hierarchy_index=hierarchy_index
    )

    # 4. Answer Generator
    generator_config = AnswerGeneratorConfig(**app_config["generation"])
    answer_generator = AnswerGenerator(llm_client=llm_client, config=generator_config)

    # 5. Retrieval Pipeline (Real)
    # Dùng locked_embedding_spec() để đảm bảo revision và fingerprint khớp collection đã build.
    print("Đang khởi tạo Retrieval Pipeline...")
    manifest_path = repo_root / "data" / "processed" / "ingestion_manifest.json"
    manifest = load_ingestion_manifest(manifest_path)
    spec = locked_embedding_spec()
    bm25_spec = Bm25Spec.vietnamese_segmented(VietnameseSegmentationSpec())
    contract = CollectionContract.from_manifest_and_embedding(
        manifest=manifest,
        embedding_spec=spec,
        bm25_spec=bm25_spec,
    )
    
    qdrant_url = os.environ.get("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key = os.environ.get("QDRANT_API_KEY")
    
    connection = QdrantConnectionConfig(url=qdrant_url, api_key=qdrant_api_key)
    vector_store = QdrantVectorStore(contract=contract, connection=connection)
    
    embedding_adapter = SentenceTransformerEmbeddingAdapter(spec=spec)
    
    retrieval_pipeline = RetrievalPipeline.from_config(
        embedding=embedding_adapter,
        vector_store=vector_store,
        config_path=config_path,
    )

    # 6. Ghép nối ChatPipeline
    pipeline = ChatPipeline(
        query_understanding_processor=qu_processor,
        conversation_repository=conv_repo,
        retrieval_pipeline=retrieval_pipeline,
        context_assembler=context_assembler,
        answer_generator=answer_generator,
    )

    owner_id = "local_user"
    conversation_id = conv_repo.create_conversation(owner_id=owner_id)

    print("\nKhởi tạo thành công! Hãy chat với bot (Nhập 'quit' hoặc 'exit' để thoát).")
    print("-" * 60)

    while True:
        try:
            query = input("\nBạn: ")
            if query.strip().lower() in ['quit', 'exit']:
                break
            if not query.strip():
                continue

            print("Bot đang suy nghĩ...\n")
            
            result = pipeline.handle_query(
                query=query,
                conversation_id=conversation_id,
                owner_id=owner_id,
            )
            
            print(f"🤖 Bot ({result.query_understanding.intent} | {result.total_latency_ms:.0f}ms):")
            if result.query_understanding.rewritten_query != result.original_query:
                print(f"[Query viết lại]: {result.query_understanding.rewritten_query}")
            print(result.answer)
            
            if result.context and result.context.chunk_count > 0:
                expanded_info = (
                    f" (Bổ sung {len(result.context.expanded_chunk_ids)} chunk cùng khoản)"
                    if result.context.expanded_chunk_ids
                    else ""
                )
                print(f"\n[DEBUG] Đã dùng {result.context.chunk_count} đoạn trích xuất{expanded_info} (Chunks: {result.context.chunk_ids})")

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\n[Lỗi hệ thống]: {e}")

if __name__ == "__main__":
    main()
