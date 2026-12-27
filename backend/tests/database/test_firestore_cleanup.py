import logging
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock
import pytest

from src.conversation.config import ConversationConfig
from src.conversation.schemas import Conversation, Session
from src.conversation.session_repository import compute_session_expiry
from src.database.firestore.cleanup import FirestoreCleanupService


def _make_config(**kwargs) -> ConversationConfig:
    data = {
        "storage_backend": "firestore",
        "retention_days": 30,
        "cleanup_batch_size": 10,
        "history_max_messages": 6,
        "history_max_chars": 3000,
        "cookie_name": "hcmus_session",
        "cookie_secure": False,
        "cookie_httponly": True,
        "cookie_samesite": "lax",
        "cookie_path": "/",
        "firestore_project_id": "test-project",
        "firestore_database_id": "(default)",
        "firestore_credentials_path": None,
        "firestore_emulator_host": None,
    }
    data.update(kwargs)
    return ConversationConfig(**data)


def test_compute_session_expiry():
    """Kiểm tra hàm tiện ích tính toán thời điểm hết hạn session dựa trên retention_days."""
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    expiry = compute_session_expiry(retention_days=30, from_time=now)
    assert expiry == now + timedelta(days=30)
    assert expiry.tzinfo == timezone.utc

    # Từ chối retention_days không dương
    with pytest.raises(ValueError, match="phải lớn hơn 0"):
        compute_session_expiry(retention_days=0)
    with pytest.raises(ValueError, match="phải lớn hơn 0"):
        compute_session_expiry(retention_days=-5)


def test_firestore_cleanup_service_multi_page_success():
    """Kiểm tra việc dọn dẹp lặp qua nhiều trang (pagination) cho đến khi xóa hết hội thoại con."""
    mock_session_repo = MagicMock()
    mock_conv_repo = MagicMock()
    cfg = _make_config(cleanup_batch_size=2)

    now = datetime.now(timezone.utc)
    past_expiry = now - timedelta(days=1)
    sess_obj = Session(
        session_id="sess-1",
        created_at=now - timedelta(days=31),
        last_seen_at=now - timedelta(days=31),
        expires_at=past_expiry,
        status="active",
    )
    mock_session_repo.find_expired_sessions.return_value = ["sess-1"]
    mock_session_repo.get_session.return_value = sess_obj

    # Tổng cộng 3 hội thoại con (batch size 2 -> 2 trang: [c1, c2] rồi [c3] rồi [])
    c1 = Conversation(conversation_id="c1", owner_id="sess-1", created_at=now, updated_at=now)
    c2 = Conversation(conversation_id="c2", owner_id="sess-1", created_at=now, updated_at=now)
    c3 = Conversation(conversation_id="c3", owner_id="sess-1", created_at=now, updated_at=now)

    calls = {"count": 0}
    def mock_list(owner_id, limit):
        calls["count"] += 1
        if calls["count"] == 1:
            return [c1, c2]
        elif calls["count"] == 2:
            return [c3]
        return []

    mock_conv_repo.list_conversations.side_effect = mock_list
    mock_conv_repo.delete_conversation.return_value = True
    mock_session_repo.delete_session.return_value = True

    svc = FirestoreCleanupService(mock_session_repo, mock_conv_repo, cfg)
    report = svc.run_cleanup(as_of=now)

    assert report.expired_sessions_found == 1
    assert report.conversations_deleted == 3
    assert report.sessions_deleted == 1
    assert len(report.errors) == 0
    # Xác nhận batch_size từ config (2) được truyền vào list_conversations và delete_conversation
    mock_conv_repo.list_conversations.assert_any_call(owner_id="sess-1", limit=2)
    mock_conv_repo.delete_conversation.assert_any_call(conversation_id="c1", owner_id="sess-1", batch_size=2)


def test_firestore_cleanup_service_skips_renewed_session():
    """Kiểm tra chốt chặn an toàn: KHÔNG ĐƯỢC xóa hoặc thu hồi session vừa được gia hạn (expires_at > cutoff)."""
    mock_session_repo = MagicMock()
    mock_conv_repo = MagicMock()
    cfg = _make_config(cleanup_batch_size=10)

    now = datetime.now(timezone.utc)
    mock_session_repo.find_expired_sessions.return_value = ["sess-renewed"]

    # Session vừa được gia hạn tới tương lai (+30 ngày)
    renewed_session = Session(
        session_id="sess-renewed",
        created_at=now - timedelta(days=1),
        last_seen_at=now,
        expires_at=now + timedelta(days=30),
        status="active",
    )
    mock_session_repo.get_session.return_value = renewed_session

    svc = FirestoreCleanupService(mock_session_repo, mock_conv_repo, cfg)
    report = svc.run_cleanup(as_of=now)

    # Đã phát hiện trong danh sách cũ nhưng bị bỏ qua an toàn vì đã gia hạn
    assert report.expired_sessions_found == 1
    assert report.conversations_deleted == 0
    assert report.sessions_deleted == 0
    mock_session_repo.revoke_session.assert_not_called()
    mock_conv_repo.delete_conversation.assert_not_called()
    mock_session_repo.delete_session.assert_not_called()


def test_firestore_cleanup_service_child_failure_preserves_session():
    """Kiểm tra chốt chặn an toàn: nếu xóa hội thoại con thất bại, KHÔNG ĐƯỢC xóa document session cha."""
    mock_session_repo = MagicMock()
    mock_conv_repo = MagicMock()
    cfg = _make_config(cleanup_batch_size=10)

    now = datetime.now(timezone.utc)
    mock_session_repo.find_expired_sessions.return_value = ["sess-with-error"]
    mock_session_repo.get_session.return_value = Session(
        session_id="sess-with-error",
        created_at=now - timedelta(days=40),
        last_seen_at=now - timedelta(days=40),
        expires_at=now - timedelta(days=10),
        status="active",
    )

    c1 = Conversation(conversation_id="c1", owner_id="sess-with-error", created_at=now, updated_at=now)
    mock_conv_repo.list_conversations.return_value = [c1]
    # Giả lập xóa hội thoại con thất bại và cuộc hội thoại vẫn còn tồn tại
    mock_conv_repo.delete_conversation.return_value = False
    mock_conv_repo.get_conversation.return_value = c1
    mock_session_repo.delete_session.return_value = True

    svc = FirestoreCleanupService(mock_session_repo, mock_conv_repo, cfg)
    report = svc.run_cleanup(as_of=now)

    assert report.expired_sessions_found == 1
    assert report.conversations_deleted == 0
    # Session cha không được xóa để tránh để lại dữ liệu con mồ côi
    assert report.sessions_deleted == 0
    assert len(report.errors) > 0
    mock_session_repo.delete_session.assert_not_called()


def test_firestore_cleanup_service_handles_already_deleted_data():
    """Kiểm tra xử lý mượt mà khi dữ liệu session hoặc conversation đã bị xóa trước đó bởi process khác."""
    mock_session_repo = MagicMock()
    mock_conv_repo = MagicMock()
    cfg = _make_config(cleanup_batch_size=10)

    now = datetime.now(timezone.utc)
    # Session 1: đã bị xóa vật lý từ trước -> get_session trả về None
    # Session 2: hết hạn hợp lệ, có 1 conversation nhưng conversation đó cũng đã bị xóa trước đó
    mock_session_repo.find_expired_sessions.return_value = ["sess-already-gone", "sess-valid"]

    def mock_get_sess(sid):
        if sid == "sess-already-gone":
            return None
        return Session(
            session_id="sess-valid",
            created_at=now - timedelta(days=40),
            last_seen_at=now - timedelta(days=40),
            expires_at=now - timedelta(days=10),
            status="active",
        )

    mock_session_repo.get_session.side_effect = mock_get_sess

    c1 = Conversation(conversation_id="c1", owner_id="sess-valid", created_at=now, updated_at=now)
    list_calls = {"count": 0}
    def mock_list(owner_id, limit):
        list_calls["count"] += 1
        if list_calls["count"] == 1:
            return [c1]
        return []

    mock_conv_repo.list_conversations.side_effect = mock_list
    # delete_conversation trả về False nhưng get_conversation trả về None (đã bị xóa từ trước)
    mock_conv_repo.delete_conversation.return_value = False
    mock_conv_repo.get_conversation.return_value = None
    mock_session_repo.delete_session.return_value = True

    svc = FirestoreCleanupService(mock_session_repo, mock_conv_repo, cfg)
    report = svc.run_cleanup(as_of=now)

    assert report.expired_sessions_found == 2
    assert report.sessions_deleted == 1
    assert len(report.errors) == 0


def test_firestore_cleanup_service_session_delete_failure_reported():
    """Kiểm tra việc ghi nhận lỗi rõ ràng vào báo cáo nếu xóa session cha thất bại."""
    mock_session_repo = MagicMock()
    mock_conv_repo = MagicMock()
    cfg = _make_config(cleanup_batch_size=10)

    now = datetime.now(timezone.utc)
    mock_session_repo.find_expired_sessions.return_value = ["sess-del-fail"]
    mock_session_repo.get_session.return_value = Session(
        session_id="sess-del-fail",
        created_at=now - timedelta(days=40),
        last_seen_at=now - timedelta(days=40),
        expires_at=now - timedelta(days=10),
        status="active",
    )
    mock_conv_repo.list_conversations.return_value = []
    # delete_session trả về False và session vẫn tồn tại
    mock_session_repo.delete_session.return_value = False

    svc = FirestoreCleanupService(mock_session_repo, mock_conv_repo, cfg)
    report = svc.run_cleanup(as_of=now)

    assert report.expired_sessions_found == 1
    assert report.sessions_deleted == 0
    assert len(report.errors) == 1
    assert "Không thể xóa document session" in report.errors[0]


def test_firestore_cleanup_service_exception_preserves_session():
    """Kiểm tra xử lý ngoại lệ khi xóa từng phần: lỗi ở một session không làm gián đoạn các session khác."""
    mock_session_repo = MagicMock()
    mock_conv_repo = MagicMock()
    cfg = _make_config(cleanup_batch_size=10)

    now = datetime.now(timezone.utc)
    mock_session_repo.find_expired_sessions.return_value = ["sess-err-1", "sess-ok-2"]

    def mock_get_sess(sid):
        return Session(
            session_id=sid,
            created_at=now - timedelta(days=40),
            last_seen_at=now - timedelta(days=40),
            expires_at=now - timedelta(days=10),
            status="active",
        )

    mock_session_repo.get_session.side_effect = mock_get_sess

    def mock_list(owner_id, limit):
        if owner_id == "sess-err-1":
            raise RuntimeError("Lỗi kết nối cơ sở dữ liệu")
        return []

    mock_conv_repo.list_conversations.side_effect = mock_list
    mock_session_repo.delete_session.return_value = True

    svc = FirestoreCleanupService(mock_session_repo, mock_conv_repo, cfg)
    report = svc.run_cleanup(as_of=now)

    assert report.expired_sessions_found == 2
    assert report.sessions_deleted == 1  # Chỉ sess-ok-2 được xóa thành công
    assert len(report.errors) == 1
    assert "RuntimeError" in report.errors[0]


@pytest.mark.parametrize(
    "scenario, expected",
    [
        ("renewed", "vừa được gia hạn"),
        ("renewed_last_minute", "phút chót"),
        ("delete_returns_false", "Không thể xóa document session"),
        ("delete_raises", "Lỗi khi xóa document session"),
        ("conversation_left", "vẫn còn hội thoại con sót lại"),
        ("conversation_failed", "quá trình xóa hội thoại con gặp lỗi"),
    ],
)
def test_firestore_cleanup_never_exposes_session_id(caplog, scenario, expected):
    """session_id là token truy cập, nên mọi nhánh log và report.errors đều phải che nó."""
    caplog.set_level(logging.INFO)
    token = "secret-session-token"
    now = datetime.now(timezone.utc)
    expired = Session(
        session_id=token,
        created_at=now - timedelta(days=31),
        last_seen_at=now - timedelta(days=31),
        expires_at=now - timedelta(days=1),
    )
    renewed = expired.model_copy(update={"expires_at": now + timedelta(days=30)})
    conv = Conversation(conversation_id="c1", owner_id=token, created_at=now, updated_at=now)

    session_repo = MagicMock()
    conv_repo = MagicMock()
    session_repo.find_expired_sessions.return_value = [token]
    session_repo.get_session.return_value = expired
    conv_repo.list_conversations.return_value = []
    if scenario == "renewed":
        session_repo.get_session.return_value = renewed
    elif scenario == "renewed_last_minute":
        session_repo.get_session.side_effect = [expired, renewed]
    elif scenario == "delete_returns_false":
        session_repo.delete_session.return_value = False
    elif scenario == "delete_raises":
        session_repo.delete_session.side_effect = RuntimeError(token)
    elif scenario == "conversation_left":
        conv_repo.list_conversations.side_effect = [[], [conv]]
    elif scenario == "conversation_failed":
        conv_repo.list_conversations.return_value = [conv]
        conv_repo.delete_conversation.side_effect = RuntimeError(token)

    report = FirestoreCleanupService(session_repo, conv_repo, _make_config()).run_cleanup(as_of=now)

    assert expected in caplog.text
    assert token not in caplog.text
    assert token not in " ".join(report.errors)
