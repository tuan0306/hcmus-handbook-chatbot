import traceback
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock
import pytest
from google.api_core.exceptions import AlreadyExists
from src.database.firestore.session_repository import FirestoreSessionRepository

def _create_mock_transactional():
    """Tạo mock decorator transactional tương tự google.cloud.firestore.transactional."""
    def decorator(fn):
        def wrapper(txn, *args, **kwargs):
            return fn(txn, *args, **kwargs)
        return wrapper
    return decorator

def test_firestore_session_repo_create_and_get():
    mock_db = MagicMock()
    mock_coll = MagicMock()
    mock_doc_ref = MagicMock()
    
    mock_db.collection.return_value = mock_coll
    mock_coll.document.return_value = mock_doc_ref
    
    repo = FirestoreSessionRepository(mock_db)
    
    now = datetime.now(timezone.utc)
    expiry = now + timedelta(days=30)
    
    # 1. Tạo session dùng phương thức create()
    sess = repo.create_session("sess-1", expiry)
    assert sess.session_id == "sess-1"
    assert sess.status == "active"
    mock_doc_ref.create.assert_called_once()
    
    # 2. Đọc session đã tồn tại
    mock_snap = MagicMock()
    mock_snap.exists = True
    mock_snap.id = "sess-1"
    mock_snap.to_dict.return_value = {
        "session_id": "sess-1",
        "created_at": now,
        "last_seen_at": now,
        "expires_at": expiry,
        "status": "active"
    }
    mock_doc_ref.get.return_value = mock_snap
    
    found = repo.get_session("sess-1")
    assert found is not None
    assert found.session_id == "sess-1"
    assert found.status == "active"

def test_firestore_session_repo_create_collision_rejection():
    mock_db = MagicMock()
    mock_coll = MagicMock()
    mock_doc_ref = MagicMock()
    
    mock_db.collection.return_value = mock_coll
    mock_coll.document.return_value = mock_doc_ref
    
    # Giả lập lỗi khi session ID đã tồn tại trong Firestore
    mock_doc_ref.create.side_effect = Exception("409 Document already exists")
    
    repo = FirestoreSessionRepository(mock_db)
    now = datetime.now(timezone.utc)
    expiry = now + timedelta(days=30)
    
    with pytest.raises(ValueError, match="Session đã tồn tại"):
        repo.create_session("duplicate-session-id", expiry)

def test_firestore_session_repo_touch_active_and_reject_expired():
    mock_db = MagicMock()
    mock_coll = MagicMock()
    mock_doc_ref = MagicMock()
    mock_txn = MagicMock()
    
    mock_db.collection.return_value = mock_coll
    mock_coll.document.return_value = mock_doc_ref
    mock_db.transaction.return_value = mock_txn
    mock_db.transactional = _create_mock_transactional()
    
    repo = FirestoreSessionRepository(mock_db)
    now = datetime.now(timezone.utc)
    active_expiry = now + timedelta(days=30)
    new_expiry = now + timedelta(days=60)
    
    # 1. Gia hạn thành công session đang hoạt động
    active_snap = MagicMock()
    active_snap.exists = True
    active_snap.id = "sess-1"
    active_snap.to_dict.return_value = {
        "session_id": "sess-1",
        "created_at": now,
        "last_seen_at": now,
        "expires_at": active_expiry,
        "status": "active"
    }
    mock_txn.get.side_effect = lambda *_: iter([active_snap])
    
    touched = repo.touch_session("sess-1", new_expiry)
    assert touched is not None
    assert touched.expires_at == new_expiry
    mock_txn.update.assert_called_once()
    
    # 2. Session đã quá hạn bắt buộc phải bị từ chối (trả về None, không bao giờ hồi sinh)
    mock_txn.reset_mock()
    past_expiry = now - timedelta(days=1)
    expired_snap = MagicMock()
    expired_snap.exists = True
    expired_snap.id = "sess-expired"
    expired_snap.to_dict.return_value = {
        "session_id": "sess-expired",
        "created_at": now - timedelta(days=31),
        "last_seen_at": now - timedelta(days=1),
        "expires_at": past_expiry,
        "status": "active"
    }
    mock_txn.get.side_effect = lambda *_: iter([expired_snap])
    
    expired_result = repo.touch_session("sess-expired", new_expiry)
    assert expired_result is None
    # Không được gọi update trong transaction
    mock_txn.update.assert_not_called()

def test_firestore_session_repo_touch_rejects_missing_expires_at():
    """Kiểm tra từ chối gia hạn khi document session bị thiếu trường bắt buộc expires_at."""
    mock_db = MagicMock()
    mock_coll = MagicMock()
    mock_doc_ref = MagicMock()
    mock_txn = MagicMock()
    
    mock_db.collection.return_value = mock_coll
    mock_coll.document.return_value = mock_doc_ref
    mock_db.transaction.return_value = mock_txn
    mock_db.transactional = _create_mock_transactional()
    
    repo = FirestoreSessionRepository(mock_db)
    now = datetime.now(timezone.utc)
    new_expiry = now + timedelta(days=30)
    
    # Document thiếu expires_at (hoặc expires_at là None)
    incomplete_snap = MagicMock()
    incomplete_snap.exists = True
    incomplete_snap.id = "sess-incomplete"
    incomplete_snap.to_dict.return_value = {
        "session_id": "sess-incomplete",
        "created_at": now,
        "last_seen_at": now,
        "expires_at": None,
        "status": "active"
    }
    mock_txn.get.side_effect = lambda *_: iter([incomplete_snap])
    
    result = repo.touch_session("sess-incomplete", new_expiry)
    assert result is None
    mock_txn.update.assert_not_called()

def test_firestore_session_repo_revoke_and_delete():
    mock_db = MagicMock()
    mock_coll = MagicMock()
    mock_doc_ref = MagicMock()
    
    mock_db.collection.return_value = mock_coll
    mock_coll.document.return_value = mock_doc_ref
    
    repo = FirestoreSessionRepository(mock_db)
    
    mock_snap = MagicMock()
    mock_snap.exists = True
    mock_doc_ref.get.return_value = mock_snap
    
    # Thu hồi quyền
    revoked = repo.revoke_session("sess-1")
    assert revoked is True
    mock_doc_ref.update.assert_called_with({"status": "revoked"})
    
    # Xóa document
    deleted = repo.delete_session("sess-1")
    assert deleted is True
    mock_doc_ref.delete.assert_called_once()

def test_firestore_session_repo_create_rejects_naive_or_past_expires_at():
    """Kiểm tra create_session từ chối datetime không có timezone (naive) hoặc thời điểm trong quá khứ."""
    mock_db = MagicMock()
    repo = FirestoreSessionRepository(mock_db)
    now = datetime.now(timezone.utc)

    # 1. Từ chối naive datetime (thiếu tzinfo)
    naive_expiry = datetime(2026, 12, 31, 23, 59, 59)
    with pytest.raises(ValueError, match="thông tin timezone"):
        repo.create_session("sess-naive", naive_expiry)

    # 2. Từ chối thời điểm trong quá khứ
    past_expiry = now - timedelta(minutes=5)
    with pytest.raises(ValueError, match="thời điểm trong tương lai"):
        repo.create_session("sess-past", past_expiry)

def test_firestore_session_repo_touch_rejects_naive_or_past_new_expires_at():
    """Kiểm tra touch_session từ chối new_expires_at không có timezone (naive) hoặc thời điểm trong quá khứ."""
    mock_db = MagicMock()
    repo = FirestoreSessionRepository(mock_db)
    now = datetime.now(timezone.utc)

    # 1. Từ chối naive datetime (thiếu tzinfo)
    naive_new_expiry = datetime(2026, 12, 31, 23, 59, 59)
    with pytest.raises(ValueError, match="thông tin timezone"):
        repo.touch_session("sess-1", naive_new_expiry)

    # 2. Từ chối thời điểm trong quá khứ
    past_new_expiry = now - timedelta(seconds=1)
    with pytest.raises(ValueError, match="thời điểm trong tương lai"):
        repo.touch_session("sess-1", past_new_expiry)

def test_firestore_session_repo_touch_now_evaluated_inside_transaction():
    """Kiểm tra thời điểm hiện tại now được tính động bên trong hàm _step(txn) ở mỗi lần chạy retry."""
    mock_db = MagicMock()
    mock_coll = MagicMock()
    mock_doc_ref = MagicMock()
    mock_txn = MagicMock()

    mock_db.collection.return_value = mock_coll
    mock_coll.document.return_value = mock_doc_ref
    mock_db.transaction.return_value = mock_txn

    # Giả lập runner retry
    call_records = []
    def retry_runner(step_fn):
        def wrapper(txn):
            call_records.append("attempt_1")
            return step_fn(txn)
        return wrapper

    mock_db.transactional = retry_runner

    repo = FirestoreSessionRepository(mock_db)
    now = datetime.now(timezone.utc)
    curr_expiry = now + timedelta(days=10)
    new_expiry = now + timedelta(days=30)

    snap = MagicMock()
    snap.exists = True
    snap.id = "sess-retry"
    snap.to_dict.return_value = {
        "session_id": "sess-retry",
        "status": "active",
        "created_at": now - timedelta(days=5),
        "last_seen_at": now - timedelta(days=1),
        "expires_at": curr_expiry,
    }
    mock_txn.get.side_effect = lambda *_: iter([snap])

    touched = repo.touch_session("sess-retry", new_expiry)
    assert touched is not None
    assert "attempt_1" in call_records
    assert touched.last_seen_at.tzinfo is not None
    mock_txn.update.assert_called_once()


def test_firestore_session_repo_create_collision_does_not_leak_token():
    """Lỗi gốc của Firestore chứa đường dẫn sessions/<token>, nên traceback cũng không được để lộ."""
    token = "secret-session-token"
    mock_db = MagicMock()
    mock_db.collection.return_value.document.return_value.create.side_effect = AlreadyExists(
        f"Document already exists: projects/p/databases/d/documents/sessions/{token}"
    )
    repo = FirestoreSessionRepository(mock_db)

    with pytest.raises(ValueError, match="Session đã tồn tại") as exc_info:
        repo.create_session(token, datetime.now(timezone.utc) + timedelta(days=30))

    assert token not in "".join(traceback.format_exception(exc_info.value))
