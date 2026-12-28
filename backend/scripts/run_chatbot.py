import sys
from pathlib import Path
from dotenv import load_dotenv

# Đảm bảo import được các module từ backend
repo_root = Path(__file__).resolve().parents[2]
if str(repo_root / "backend") not in sys.path:
    sys.path.insert(0, str(repo_root / "backend"))

from src.application.bootstrap import build_chat_pipeline, load_app_config
from src.conversation import InMemoryConversationRepository

load_dotenv()

def main():
    print("Đang khởi tạo ChatPipeline...")
    # CLI không có session nên luôn dùng bộ nhớ tạm; lưu Firestore cần đi qua API.
    conv_repo = InMemoryConversationRepository()
    pipeline = build_chat_pipeline(load_app_config(), conv_repo)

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
                    f" (Bổ sung {len(result.context.expanded_chunk_ids)} chunk cùng danh sách)"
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
