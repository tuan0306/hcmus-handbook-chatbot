"""Adapter cơ sở dữ liệu Firestore cho lưu trữ session ẩn danh và lịch sử hội thoại."""

from .client import FirestoreClientConfig, get_firestore_client
from .session_repository import FirestoreSessionRepository
from .conversation_repository import FirestoreConversationRepository
from .cleanup import FirestoreCleanupService, FirestoreCleanupReport

__all__ = [
    "FirestoreClientConfig",
    "get_firestore_client",
    "FirestoreSessionRepository",
    "FirestoreConversationRepository",
    "FirestoreCleanupService",
    "FirestoreCleanupReport",
]
