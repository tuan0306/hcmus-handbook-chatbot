from pathlib import Path
from typing import Tuple

from .config import ConversationConfig
from .in_memory_conversation_repository import InMemoryConversationRepository
from .in_memory_session_repository import InMemorySessionRepository
from .conversation_repository import ConversationRepository
from .session_repository import SessionRepository

BACKEND_ROOT = Path(__file__).resolve().parents[2]


def create_repositories(config: ConversationConfig) -> Tuple[SessionRepository, ConversationRepository]:
    """Hàm Factory khởi tạo SessionRepository và ConversationRepository theo cấu hình hệ thống.
    """
    if config.storage_backend == "in_memory":
        return InMemorySessionRepository(), InMemoryConversationRepository()

    if config.storage_backend == "firestore":
        from src.database.firestore import (
            FirestoreClientConfig,
            get_firestore_client,
            FirestoreSessionRepository,
            FirestoreConversationRepository,
        )
        credentials = config.firestore_credentials_path
        client_cfg = FirestoreClientConfig(
            project_id=config.firestore_project_id,
            database_id=config.firestore_database_id,
            credentials_path=str(BACKEND_ROOT / credentials) if credentials else None,
            emulator_host=config.firestore_emulator_host,
        )
        db_client = get_firestore_client(client_cfg)
        return (
            FirestoreSessionRepository(db_client),
            FirestoreConversationRepository(db_client, batch_size=config.cleanup_batch_size),
        )

    raise ValueError(f"Giá trị storage_backend không được hỗ trợ: {config.storage_backend}")
