"""Integration test với Firestore thật, chỉ chạy khi đặt FIRESTORE_TEST_CREDENTIALS.

Mỗi test chỉ đụng vào session do chính nó tạo và xóa sạch khi kết thúc.
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from src.conversation.schemas import Source
from src.conversation.config import ConversationConfig
from src.conversation.session_service import SessionService
from src.database.firestore import (
    FirestoreCleanupService,
    FirestoreClientConfig,
    FirestoreConversationRepository,
    FirestoreSessionRepository,
    get_firestore_client,
)

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def db():
    path = os.getenv("FIRESTORE_TEST_CREDENTIALS", "").strip()
    if not path:
        pytest.skip("Chưa cấu hình FIRESTORE_TEST_CREDENTIALS; test không được tự chọn project Firestore.")
    with open(path, encoding="utf-8") as f:
        project_id = json.load(f)["project_id"]
    return get_firestore_client(FirestoreClientConfig(project_id=project_id, credentials_path=path))


@pytest.fixture
def sessions(db):
    return FirestoreSessionRepository(db)


@pytest.fixture
def conversations(db):
    return FirestoreConversationRepository(db)


@pytest.fixture
def config():
    return ConversationConfig.from_yaml().model_copy(update={"cookie_secure": True})


@pytest.fixture
def new_session(sessions, conversations, config):
    service = SessionService(sessions, config)
    tokens = []

    def create():
        token = service.create_session().session_id
        tokens.append(token)
        return token

    yield create
    for token in tokens:
        for conv in conversations.list_conversations(token, limit=100):
            conversations.delete_conversation(conv.conversation_id, token)
        sessions.delete_session(token)


def test_messages_survive_new_repository_in_order(db, conversations, new_session):
    owner = new_session()
    conv_id = conversations.create_conversation(owner)
    source = Source(title="Quy chế", article="Điều 3", clause=None, pages=[65, 66])
    conversations.append_message(conv_id, "user", "Học bổng là gì?", owner)
    conversations.append_message(conv_id, "assistant", "Là khoản hỗ trợ.", owner, sources=[source])
    conversations.append_message(conv_id, "user", "Điều kiện?", owner)

    reopened = FirestoreConversationRepository(db)

    assert [m.content for m in reopened.get_conversation(conv_id, owner).messages] == [
        "Học bổng là gì?", "Là khoản hỗ trợ.", "Điều kiện?",
    ]
    assert [m.sequence_number for m in reopened.get_recent_messages(conv_id, 2, owner)] == [2, 3]
    assert [m.sources for m in reopened.get_recent_messages(conv_id, 3, owner)] == [[], [source], []]


def test_other_session_cannot_access_conversation(conversations, new_session):
    owner, stranger = new_session(), new_session()
    conv_id = conversations.create_conversation(owner)

    assert conversations.get_conversation(conv_id, stranger) is None
    assert conversations.get_recent_messages(conv_id, 5, stranger) is None
    assert conversations.list_conversations(stranger) == []
    assert conversations.delete_conversation(conv_id, stranger) is False
    with pytest.raises(ValueError, match="không tồn tại"):
        conversations.append_message(conv_id, "user", "x", stranger)
    assert conversations.get_conversation(conv_id, owner) is not None


def test_concurrent_retries_with_same_request_id_store_one_message(conversations, new_session):
    owner = new_session()
    conv_id = conversations.create_conversation(owner)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(
            lambda _: conversations.append_message(conv_id, "user", "Chào", owner, request_id="r1"),
            range(3),
        ))

    assert len(conversations.get_conversation(conv_id, owner).messages) == 1


def test_authenticate_extends_active_and_rejects_revoked_session(sessions, config, new_session):
    service = SessionService(sessions, config)
    token = new_session()
    before = datetime.now(timezone.utc) + timedelta(days=1)
    sessions.touch_session(token, before)

    assert service.authenticate(token).expires_at > before
    sessions.revoke_session(token)
    assert service.authenticate(token) is None


def test_expired_session_is_rejected_then_cleaned_up(sessions, conversations, config, new_session, monkeypatch):
    token = new_session()
    conv_id = conversations.create_conversation(token)
    conversations.append_message(conv_id, "user", "Chào", token)
    sessions.touch_session(token, datetime.now(timezone.utc) + timedelta(seconds=3))
    time.sleep(4)

    assert SessionService(sessions, config).authenticate(token) is None
    with pytest.raises(ValueError, match="hết hạn"):
        conversations.append_message(conv_id, "user", "x", token)

    now = datetime.now(timezone.utc)
    assert token in sessions.find_expired_sessions(now, limit=1000)
    # Chỉ dọn session của test, không đụng vào session hết hạn khác trong project.
    monkeypatch.setattr(sessions, "find_expired_sessions", lambda before, limit: [token])
    report = FirestoreCleanupService(sessions, conversations, config).run_cleanup(as_of=now)

    assert (report.sessions_deleted, report.conversations_deleted, report.errors) == (1, 1, [])
    assert sessions.get_session(token) is None
    assert conversations.get_conversation(conv_id, token) is None
