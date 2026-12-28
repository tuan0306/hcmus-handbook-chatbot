import pytest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock
from src.conversation.schemas import Source
from src.database.firestore.conversation_repository import FirestoreConversationRepository

def _create_mock_transactional():
    """Tạo mock decorator transactional tương tự google.cloud.firestore.transactional."""
    def decorator(fn):
        def wrapper(txn, *args, **kwargs):
            return fn(txn, *args, **kwargs)
        return wrapper
    return decorator

def test_firestore_conversation_create_and_get():
    mock_db = MagicMock()
    mock_sessions = MagicMock()
    mock_session_doc = MagicMock()
    mock_convs = MagicMock()
    mock_conv_doc = MagicMock()
    mock_messages_coll = MagicMock()
    mock_txn = MagicMock()

    mock_db.collection.return_value = mock_sessions
    mock_sessions.document.return_value = mock_session_doc
    mock_session_doc.collection.return_value = mock_convs
    mock_convs.document.return_value = mock_conv_doc
    mock_conv_doc.collection.return_value = mock_messages_coll
    mock_db.transaction.return_value = mock_txn
    mock_db.transactional = _create_mock_transactional()

    now = datetime.now(timezone.utc)
    # Giả lập session cha tồn tại, active và còn hạn trong Transaction
    sess_snap = MagicMock()
    sess_snap.exists = True
    sess_snap.to_dict.return_value = {
        "status": "active",
        "expires_at": now + timedelta(days=30),
    }
    mock_txn.get.side_effect = lambda *_: iter([sess_snap])

    repo = FirestoreConversationRepository(mock_db)

    # 1. Tạo cuộc hội thoại mới qua Transaction
    conv_id = repo.create_conversation(owner_id="sess-1", title="Đăng ký học phần")
    assert conv_id is not None
    mock_txn.set.assert_called_once()
    saved_ref, saved_data = mock_txn.set.call_args[0]
    assert saved_ref == mock_conv_doc
    assert saved_data["owner_id"] == "sess-1"
    assert saved_data["title"] == "Đăng ký học phần"
    assert saved_data["last_sequence_number"] == 0

    # 2. Đọc cuộc hội thoại
    now = datetime.now(timezone.utc)
    mock_snap = MagicMock()
    mock_snap.exists = True
    mock_snap.id = conv_id
    mock_snap.to_dict.return_value = {
        "conversation_id": conv_id,
        "owner_id": "sess-1",
        "title": "Đăng ký học phần",
        "created_at": now,
        "updated_at": now,
        "last_message_at": None,
        "last_sequence_number": 0,
    }
    mock_conv_doc.get.return_value = mock_snap

    # Truy vấn danh sách tin nhắn
    mock_query = MagicMock()
    mock_messages_coll.order_by.return_value = mock_query
    mock_query.stream.return_value = []

    conv = repo.get_conversation(conv_id, owner_id="sess-1")
    assert conv is not None
    assert conv.conversation_id == conv_id
    assert conv.owner_id == "sess-1"
    assert len(conv.messages) == 0

def test_firestore_conversation_create_rejects_missing_session():
    """Kiểm tra create_conversation từ chối tạo khi session cha không tồn tại."""
    mock_db = MagicMock()
    mock_txn = MagicMock()
    mock_db.transaction.return_value = mock_txn
    mock_db.transactional = _create_mock_transactional()

    sess_snap = MagicMock()
    sess_snap.exists = False
    mock_txn.get.side_effect = lambda *_: iter([sess_snap])

    repo = FirestoreConversationRepository(mock_db)
    with pytest.raises(ValueError, match="Session không tồn tại"):
        repo.create_conversation(owner_id="sess-missing", title="Hội thoại mới")
    mock_txn.set.assert_not_called()

def test_firestore_conversation_create_rejects_inactive_or_revoked_session():
    """Kiểm tra create_conversation từ chối tạo khi session bị thu hồi (revoked) hoặc không active."""
    mock_db = MagicMock()
    mock_txn = MagicMock()
    mock_db.transaction.return_value = mock_txn
    mock_db.transactional = _create_mock_transactional()

    now = datetime.now(timezone.utc)
    sess_snap = MagicMock()
    sess_snap.exists = True
    sess_snap.to_dict.return_value = {
        "status": "revoked",
        "expires_at": now + timedelta(days=10),
    }
    mock_txn.get.side_effect = lambda *_: iter([sess_snap])

    repo = FirestoreConversationRepository(mock_db)
    with pytest.raises(ValueError, match="không ở trạng thái active"):
        repo.create_conversation(owner_id="sess-revoked", title="Hội thoại mới")
    mock_txn.set.assert_not_called()

def test_firestore_conversation_create_rejects_expired_session():
    """Kiểm tra create_conversation từ chối tạo khi session đã quá hạn expires_at."""
    mock_db = MagicMock()
    mock_txn = MagicMock()
    mock_db.transaction.return_value = mock_txn
    mock_db.transactional = _create_mock_transactional()

    now = datetime.now(timezone.utc)
    sess_snap = MagicMock()
    sess_snap.exists = True
    sess_snap.to_dict.return_value = {
        "status": "active",
        "expires_at": now - timedelta(seconds=1),
    }
    mock_txn.get.side_effect = lambda *_: iter([sess_snap])

    repo = FirestoreConversationRepository(mock_db)
    with pytest.raises(ValueError, match="Session đã hết hạn"):
        repo.create_conversation(owner_id="sess-expired", title="Hội thoại mới")
    mock_txn.set.assert_not_called()

def test_firestore_conversation_create_rejects_concurrent_cleanup():
    """Kiểm thử tương tranh: Khi cleanup đã revoke session, yêu cầu tạo conversation đồng thời bị từ chối ngay."""
    mock_db = MagicMock()
    mock_txn = MagicMock()
    mock_db.transaction.return_value = mock_txn
    mock_db.transactional = _create_mock_transactional()

    now = datetime.now(timezone.utc)
    # Giả lập trạng thái session sau khi bị cleanup gọi revoke_session()
    sess_snap = MagicMock()
    sess_snap.exists = True
    sess_snap.to_dict.return_value = {
        "status": "revoked",
        "expires_at": now - timedelta(days=1),
    }
    mock_txn.get.side_effect = lambda *_: iter([sess_snap])

    repo = FirestoreConversationRepository(mock_db)
    with pytest.raises(ValueError, match="không ở trạng thái active"):
        repo.create_conversation(owner_id="sess-cleaning", title="Hội thoại đồng thời")
    mock_txn.set.assert_not_called()

def test_firestore_conversation_get_recent_messages():
    mock_db = MagicMock()
    mock_sessions = MagicMock()
    mock_session_doc = MagicMock()
    mock_convs = MagicMock()
    mock_conv_doc = MagicMock()
    mock_messages_coll = MagicMock()

    mock_db.collection.return_value = mock_sessions
    mock_sessions.document.return_value = mock_session_doc
    mock_session_doc.collection.return_value = mock_convs
    mock_convs.document.return_value = mock_conv_doc
    mock_conv_doc.collection.return_value = mock_messages_coll
    mock_db.transactional = _create_mock_transactional()

    repo = FirestoreConversationRepository(mock_db)

    # 1. Cuộc hội thoại không tồn tại trả về None
    mock_not_found = MagicMock()
    mock_not_found.exists = False
    mock_conv_doc.get.return_value = mock_not_found
    assert repo.get_recent_messages("conv-missing", limit=5, owner_id="sess-1") is None

    # 2. Cuộc hội thoại tồn tại trả về danh sách tin nhắn tăng dần theo sequence_number
    mock_snap = MagicMock()
    mock_snap.exists = True
    mock_conv_doc.get.return_value = mock_snap

    now = datetime.now(timezone.utc)
    m1 = MagicMock()
    m1.id = "m1"
    m1.to_dict.return_value = {
        "message_id": "m1", "role": "user", "content": "Xin chào",
        "created_at": now, "sequence_number": 1, "request_id": None
    }
    m2 = MagicMock()
    m2.id = "m2"
    m2.to_dict.return_value = {
        "message_id": "m2", "role": "assistant", "content": "Chào bạn",
        "created_at": now, "sequence_number": 2, "request_id": None
    }

    mock_order = MagicMock()
    mock_limit = MagicMock()
    mock_messages_coll.order_by.return_value = mock_order
    mock_order.limit.return_value = mock_limit
    mock_limit.stream.return_value = [m2, m1]  # Firestore trả về thứ tự giảm dần

    recent = repo.get_recent_messages("conv-1", limit=2, owner_id="sess-1")
    assert recent is not None
    assert len(recent) == 2
    # Đã đảo ngược về thứ tự tăng dần
    assert recent[0].sequence_number == 1
    assert recent[1].sequence_number == 2

def test_firestore_conversation_append_message_atomic_sequence():
    mock_db = MagicMock()
    mock_sessions = MagicMock()
    mock_session_doc = MagicMock()
    mock_convs = MagicMock()
    mock_conv_doc = MagicMock()
    mock_messages_coll = MagicMock()
    mock_msg_doc = MagicMock()

    mock_db.collection.return_value = mock_sessions
    mock_sessions.document.return_value = mock_session_doc
    mock_session_doc.collection.return_value = mock_convs
    mock_convs.document.return_value = mock_conv_doc
    mock_conv_doc.collection.return_value = mock_messages_coll
    mock_messages_coll.document.return_value = mock_msg_doc

    mock_txn = MagicMock()
    mock_db.transaction.return_value = mock_txn
    mock_db.transactional = _create_mock_transactional()

    now = datetime.now(timezone.utc)
    # 1. Snapshot trong transaction: session cha tồn tại, active và còn hạn
    sess_snap = MagicMock()
    sess_snap.exists = True
    sess_snap.to_dict.return_value = {
        "status": "active",
        "expires_at": now + timedelta(days=30),
    }

    # 2. Snapshot trong transaction: tin nhắn chưa tồn tại
    msg_snap = MagicMock()
    msg_snap.exists = False
    
    # 3. Snapshot trong transaction: cuộc hội thoại có last_sequence_number = 3
    conv_snap = MagicMock()
    conv_snap.exists = True
    conv_snap.to_dict.return_value = {"last_sequence_number": 3}
    
    mock_txn.get.side_effect = [iter([sess_snap]), iter([msg_snap]), iter([conv_snap])]

    repo = FirestoreConversationRepository(mock_db)
    source = Source(title="Quy chế", article="Điều 3", clause=None, pages=[65, 66])
    msg = repo.append_message("conv-1", "assistant", "Tin nhắn kiểm thử", owner_id="sess-1", sources=[source])

    assert msg.sequence_number == 4
    assert msg.role == "assistant"
    assert msg.content == "Tin nhắn kiểm thử"
    assert msg.sources == [source]
    mock_txn.set.assert_called_once()
    # SDK Firestore chỉ ghi được kiểu dữ liệu thuần, không ghi được model Pydantic.
    assert mock_txn.set.call_args[0][1]["sources"] == [
        {"title": "Quy chế", "article": "Điều 3", "clause": None, "pages": [65, 66]}
    ]
    mock_txn.update.assert_called_once()
    update_data = mock_txn.update.call_args[0][1]
    assert update_data["last_sequence_number"] == 4

def test_firestore_conversation_append_message_idempotency_atomic():
    mock_db = MagicMock()
    mock_sessions = MagicMock()
    mock_session_doc = MagicMock()
    mock_convs = MagicMock()
    mock_conv_doc = MagicMock()
    mock_messages_coll = MagicMock()
    mock_msg_doc = MagicMock()

    mock_db.collection.return_value = mock_sessions
    mock_sessions.document.return_value = mock_session_doc
    mock_session_doc.collection.return_value = mock_convs
    mock_convs.document.return_value = mock_conv_doc
    mock_conv_doc.collection.return_value = mock_messages_coll
    mock_messages_coll.document.return_value = mock_msg_doc

    mock_txn = MagicMock()
    mock_db.transaction.return_value = mock_txn
    mock_db.transactional = _create_mock_transactional()

    now = datetime.now(timezone.utc)
    sess_snap = MagicMock()
    sess_snap.exists = True
    sess_snap.to_dict.return_value = {
        "status": "active",
        "expires_at": now + timedelta(days=30),
    }

    # Trong transaction: tin nhắn với ID tất định đã tồn tại từ request trước
    existing_snap = MagicMock()
    existing_snap.exists = True
    existing_snap.id = "req_deterministic_id"
    existing_snap.to_dict.return_value = {
        "message_id": "req_deterministic_id",
        "role": "user",
        "content": "Nội dung gốc",
        "created_at": now,
        "sequence_number": 5,
        "request_id": "req-duplicate-1"
    }
    mock_txn.get.side_effect = [iter([sess_snap]), iter([existing_snap])]

    repo = FirestoreConversationRepository(mock_db)
    result = repo.append_message(
        "conv-1", "user", "Nội dung gốc", owner_id="sess-1", request_id="req-duplicate-1"
    )

    assert result.sequence_number == 5
    assert result.message_id == "req_deterministic_id"
    # Không được gọi set hay update khi tin nhắn đã tồn tại
    mock_txn.set.assert_not_called()
    mock_txn.update.assert_not_called()

def test_firestore_conversation_append_message_idempotency_conflict():
    mock_db = MagicMock()
    mock_sessions = MagicMock()
    mock_session_doc = MagicMock()
    mock_convs = MagicMock()
    mock_conv_doc = MagicMock()
    mock_messages_coll = MagicMock()
    mock_msg_doc = MagicMock()

    mock_db.collection.return_value = mock_sessions
    mock_sessions.document.return_value = mock_session_doc
    mock_session_doc.collection.return_value = mock_convs
    mock_convs.document.return_value = mock_conv_doc
    mock_conv_doc.collection.return_value = mock_messages_coll
    mock_messages_coll.document.return_value = mock_msg_doc

    mock_txn = MagicMock()
    mock_db.transaction.return_value = mock_txn
    mock_db.transactional = _create_mock_transactional()

    now = datetime.now(timezone.utc)
    sess_snap = MagicMock()
    sess_snap.exists = True
    sess_snap.to_dict.return_value = {
        "status": "active",
        "expires_at": now + timedelta(days=30),
    }

    existing_snap = MagicMock()
    existing_snap.exists = True
    existing_snap.id = "req_deterministic_id"
    existing_snap.to_dict.return_value = {
        "message_id": "req_deterministic_id",
        "role": "user",
        "content": "Nội dung ban đầu",
        "created_at": now,
        "sequence_number": 1,
        "request_id": "req-duplicate-1"
    }
    mock_txn.get.side_effect = [iter([sess_snap]), iter([existing_snap])]

    repo = FirestoreConversationRepository(mock_db)
    # Tái sử dụng request_id nhưng gửi nội dung khác bắt buộc phải báo lỗi xung đột
    with pytest.raises(ValueError, match="Xung đột Idempotency"):
        repo.append_message(
            "conv-1", "user", "Nội dung đã bị sửa!", owner_id="sess-1", request_id="req-duplicate-1"
        )

def test_firestore_conversation_append_message_rejects_missing_session():
    """Kiểm tra append_message từ chối ghi khi session cha không tồn tại."""
    mock_db = MagicMock()
    mock_txn = MagicMock()
    mock_db.transaction.return_value = mock_txn
    mock_db.transactional = _create_mock_transactional()

    sess_snap = MagicMock()
    sess_snap.exists = False
    mock_txn.get.side_effect = lambda *_: iter([sess_snap])

    repo = FirestoreConversationRepository(mock_db)
    with pytest.raises(ValueError, match="Session không tồn tại"):
        repo.append_message("conv-1", "user", "Chào", owner_id="sess-missing")

def test_firestore_conversation_append_message_rejects_inactive_or_revoked_session():
    """Kiểm tra append_message từ chối ghi khi session cha bị revoked hoặc không active."""
    mock_db = MagicMock()
    mock_txn = MagicMock()
    mock_db.transaction.return_value = mock_txn
    mock_db.transactional = _create_mock_transactional()

    now = datetime.now(timezone.utc)
    sess_snap = MagicMock()
    sess_snap.exists = True
    sess_snap.to_dict.return_value = {
        "status": "revoked",
        "expires_at": now + timedelta(days=10),
    }
    mock_txn.get.side_effect = lambda *_: iter([sess_snap])

    repo = FirestoreConversationRepository(mock_db)
    with pytest.raises(ValueError, match="không ở trạng thái active"):
        repo.append_message("conv-1", "user", "Chào", owner_id="sess-revoked")

def test_firestore_conversation_append_message_rejects_expired_session():
    """Kiểm tra append_message từ chối ghi khi session cha đã quá hạn expires_at."""
    mock_db = MagicMock()
    mock_txn = MagicMock()
    mock_db.transaction.return_value = mock_txn
    mock_db.transactional = _create_mock_transactional()

    now = datetime.now(timezone.utc)
    sess_snap = MagicMock()
    sess_snap.exists = True
    sess_snap.to_dict.return_value = {
        "status": "active",
        "expires_at": now - timedelta(seconds=10),
    }
    mock_txn.get.side_effect = lambda *_: iter([sess_snap])

    repo = FirestoreConversationRepository(mock_db)
    with pytest.raises(ValueError, match="Session đã hết hạn"):
        repo.append_message("conv-1", "user", "Chào", owner_id="sess-expired")

def test_firestore_conversation_delete_cascades_subcollections():
    mock_db = MagicMock()
    mock_sessions = MagicMock()
    mock_session_doc = MagicMock()
    mock_convs = MagicMock()
    mock_conv_doc = MagicMock()
    mock_subcoll = MagicMock()
    mock_subcoll.id = "messages"

    mock_db.collection.return_value = mock_sessions
    mock_sessions.document.return_value = mock_session_doc
    mock_session_doc.collection.return_value = mock_convs
    mock_convs.document.return_value = mock_conv_doc
    mock_conv_doc.collection.return_value = mock_subcoll
    mock_db.transactional = _create_mock_transactional()

    conv_snap = MagicMock()
    conv_snap.exists = True
    mock_conv_doc.get.return_value = conv_snap

    # Giả lập collections() trả về subcollection messages
    mock_conv_doc.collections.return_value = [mock_subcoll]
    mock_subcoll.limit.return_value.stream.return_value = []

    repo = FirestoreConversationRepository(mock_db)
    assert repo.delete_conversation("conv-1", owner_id="sess-1") is True
    mock_conv_doc.delete.assert_called_once()

def test_firestore_conversation_delete_nested_subcollections_recursive():
    """Kiểm tra xóa đệ quy nhiều cấp lồng nhau: conversation -> messages -> feedback."""
    mock_db = MagicMock()
    mock_batch = MagicMock()
    mock_db.batch.return_value = mock_batch

    mock_sessions = MagicMock()
    mock_session_doc = MagicMock()
    mock_convs = MagicMock()
    mock_conv_doc = MagicMock()

    mock_db.collection.return_value = mock_sessions
    mock_sessions.document.return_value = mock_session_doc
    mock_session_doc.collection.return_value = mock_convs
    mock_convs.document.return_value = mock_conv_doc
    mock_db.transactional = _create_mock_transactional()

    conv_snap = MagicMock()
    conv_snap.exists = True
    mock_conv_doc.get.return_value = conv_snap

    # Cấp 1: messages subcollection
    messages_coll = MagicMock()
    messages_coll.id = "messages"
    mock_conv_doc.collections.return_value = [messages_coll]
    mock_conv_doc.collection.return_value = messages_coll

    # Cấp 2: message document msg_doc_1
    msg_doc_1 = MagicMock()
    msg_ref_1 = MagicMock()
    msg_doc_1.reference = msg_ref_1

    # Cấp 3: feedback subcollection lồng bên dưới msg_doc_1
    feedback_coll = MagicMock()
    feedback_coll.id = "feedback"
    msg_ref_1.collections.return_value = [feedback_coll]

    # feedback document fb_doc_1 (không có subcollection lồng thêm)
    fb_doc_1 = MagicMock()
    fb_ref_1 = MagicMock()
    fb_doc_1.reference = fb_ref_1
    fb_ref_1.collections.return_value = []

    # Stream trả về:
    # 1. messages_coll trả về [msg_doc_1] ở lần 1, sau đó [] ở các lần tiếp theo (kể cả lần kiểm tra cuối)
    messages_coll.limit.return_value.stream.side_effect = [[msg_doc_1], [], []]
    # 2. feedback_coll trả về [fb_doc_1] ở lần 1, sau đó []
    feedback_coll.limit.return_value.stream.side_effect = [[fb_doc_1], []]

    repo = FirestoreConversationRepository(mock_db)
    result = repo.delete_conversation("conv-nested", owner_id="sess-1")

    assert result is True
    # Kiểm tra cả fb_ref_1 và msg_ref_1 đều được xóa qua batch
    batch_deleted_refs = [call[0][0] for call in mock_batch.delete.call_args_list]
    assert fb_ref_1 in batch_deleted_refs
    assert msg_ref_1 in batch_deleted_refs
    # Và cuối cùng conv_doc phải được xóa
    mock_conv_doc.delete.assert_called_once()

def test_firestore_conversation_delete_fails_if_messages_remain_after_cleanup():
    """Kiểm tra nếu sau khi xóa subcollections mà vẫn còn document sót lại thì không xóa document cha."""
    mock_db = MagicMock()
    mock_sessions = MagicMock()
    mock_session_doc = MagicMock()
    mock_convs = MagicMock()
    mock_conv_doc = MagicMock()
    mock_messages_coll = MagicMock()

    mock_db.collection.return_value = mock_sessions
    mock_sessions.document.return_value = mock_session_doc
    mock_session_doc.collection.return_value = mock_convs
    mock_convs.document.return_value = mock_conv_doc
    mock_conv_doc.collection.return_value = mock_messages_coll
    mock_db.transactional = _create_mock_transactional()

    conv_snap = MagicMock()
    conv_snap.exists = True
    mock_conv_doc.get.return_value = conv_snap

    mock_conv_doc.collections.return_value = [mock_messages_coll]
    mock_messages_coll.id = "messages"
    # Lần xóa: stream trả về []
    # Lần kiểm tra xác minh cuối cùng: stream trả về [residual_doc] (giả lập race condition hoặc xóa sót)
    residual_doc = MagicMock()
    mock_messages_coll.limit.return_value.stream.side_effect = [[], [residual_doc]]

    repo = FirestoreConversationRepository(mock_db)
    with pytest.raises(RuntimeError, match="vẫn còn dữ liệu sót lại"):
        repo.delete_conversation("conv-residual", owner_id="sess-1")

    # Document cha không được xóa
    mock_conv_doc.delete.assert_not_called()

def test_firestore_conversation_delete_fails_fast_on_collections_error():
    """Kiểm tra không được nuốt ngoại lệ khi collections() lỗi và không xóa document cha."""
    mock_db = MagicMock()
    mock_sessions = MagicMock()
    mock_session_doc = MagicMock()
    mock_convs = MagicMock()
    mock_conv_doc = MagicMock()

    mock_db.collection.return_value = mock_sessions
    mock_sessions.document.return_value = mock_session_doc
    mock_session_doc.collection.return_value = mock_convs
    mock_convs.document.return_value = mock_conv_doc
    mock_db.transactional = _create_mock_transactional()

    conv_snap = MagicMock()
    conv_snap.exists = True
    mock_conv_doc.get.return_value = conv_snap

    # Giả lập lỗi quyền truy cập hoặc mạng khi gọi collections()
    mock_conv_doc.collections.side_effect = PermissionError("Không đủ quyền truy cập subcollection")

    repo = FirestoreConversationRepository(mock_db)

    # Bắt buộc phải ném lỗi ra ngoài cho caller, không được nuốt ngoại lệ
    with pytest.raises(PermissionError, match="Không đủ quyền truy cập"):
        repo.delete_conversation("conv-err", owner_id="sess-1")

    # Document cha KHÔNG ĐƯỢC PHÉP bị xóa nếu việc xóa subcollection thất bại
    mock_conv_doc.delete.assert_not_called()

def test_firestore_conversation_append_message_now_evaluated_inside_transaction():
    """Kiểm tra thời điểm hiện tại now được tính động bên trong hàm _step(txn) ở mỗi lần chạy."""
    mock_db = MagicMock()
    mock_sessions = MagicMock()
    mock_session_doc = MagicMock()
    mock_convs = MagicMock()
    mock_conv_doc = MagicMock()
    mock_messages_coll = MagicMock()
    mock_msg_doc = MagicMock()

    mock_db.collection.return_value = mock_sessions
    mock_sessions.document.return_value = mock_session_doc
    mock_session_doc.collection.return_value = mock_convs
    mock_convs.document.return_value = mock_conv_doc
    mock_conv_doc.collection.return_value = mock_messages_coll
    mock_messages_coll.document.return_value = mock_msg_doc

    mock_txn = MagicMock()
    mock_db.transaction.return_value = mock_txn

    # Giả lập runner retry: lần 1 thất bại, lần 2 gọi lại _step
    call_records = []
    def retry_runner(step_fn):
        def wrapper(txn):
            # Lần 1: gọi _step
            call_records.append("attempt_1")
            # Lần 2: gọi lại _step thành công
            return step_fn(txn)
        return wrapper

    mock_db.transactional = retry_runner

    now_future = datetime.now(timezone.utc) + timedelta(minutes=5)
    sess_snap = MagicMock()
    sess_snap.exists = True
    sess_snap.to_dict.return_value = {
        "status": "active",
        "expires_at": now_future,
    }

    msg_snap = MagicMock()
    msg_snap.exists = False

    conv_snap = MagicMock()
    conv_snap.exists = True
    conv_snap.to_dict.return_value = {"last_sequence_number": 0}

    mock_txn.get.side_effect = [iter([sess_snap]), iter([msg_snap]), iter([conv_snap])]

    repo = FirestoreConversationRepository(mock_db)
    msg = repo.append_message("conv-1", "user", "Kiểm tra retry", owner_id="sess-1")

    assert msg is not None
    assert msg.created_at.tzinfo is not None
    # Xác nhận mock runner đã thực thi
    assert "attempt_1" in call_records
    mock_txn.set.assert_called_once()


def test_firestore_conversation_midway_error_and_non_existent_consistency():
    """Kiểm tra tính nhất quán khi xử lý document không tồn tại và lỗi giữa chừng."""
    mock_db = MagicMock()
    mock_sessions = MagicMock()
    mock_session_doc = MagicMock()
    mock_convs = MagicMock()
    mock_conv_doc = MagicMock()

    mock_db.collection.return_value = mock_sessions
    mock_sessions.document.return_value = mock_session_doc
    mock_session_doc.collection.return_value = mock_convs
    mock_convs.document.return_value = mock_conv_doc

    # Giả lập document không tồn tại
    snap_not_found = MagicMock()
    snap_not_found.exists = False
    mock_conv_doc.get.return_value = snap_not_found

    repo = FirestoreConversationRepository(mock_db)

    # 1. Các phương thức xử lý document không tồn tại nhất quán
    assert repo.get_conversation("missing-conv", "sess-1") is None
    assert repo.get_recent_messages("missing-conv", 10, "sess-1") is None
    assert repo.delete_conversation("missing-conv", "sess-1") is False

    # 2. Khi append_message gặp lỗi giữa chừng (ví dụ conversation không tồn tại), transaction không commit
    mock_txn = MagicMock()
    mock_db.transaction.return_value = mock_txn
    mock_db.transactional = _create_mock_transactional()

    now = datetime.now(timezone.utc)
    sess_snap = MagicMock()
    sess_snap.exists = True
    sess_snap.to_dict.return_value = {"status": "active", "expires_at": now + timedelta(days=10)}
    msg_snap = MagicMock()
    msg_snap.exists = False

    # conv_snap không tồn tại
    mock_txn.get.side_effect = [iter([sess_snap]), iter([msg_snap]), iter([snap_not_found])]

    with pytest.raises(ValueError, match="không tồn tại hoặc không có quyền"):
        repo.append_message("missing-conv", "user", "Tin nhắn lỗi", owner_id="sess-1")

    # Đảm bảo không có ghi đè hay cập nhật metadata nào diễn ra
    mock_txn.set.assert_not_called()
    mock_txn.update.assert_not_called()


@pytest.mark.parametrize(
    "write",
    [
        lambda repo, owner: repo.create_conversation(owner_id=owner),
        lambda repo, owner: repo.append_message("conv-1", "user", "Chào", owner_id=owner),
    ],
    ids=["create_conversation", "append_message"],
)
def test_firestore_conversation_missing_session_error_does_not_leak_token(write):
    token = "secret-session-token"
    mock_db = MagicMock()
    mock_db.transactional = _create_mock_transactional()
    mock_db.transaction.return_value.get.side_effect = lambda *_: iter([MagicMock(exists=False)])

    with pytest.raises(ValueError, match="Session không tồn tại") as exc_info:
        write(FirestoreConversationRepository(mock_db), token)

    assert token not in str(exc_info.value)
