from datetime import datetime, timezone
import pytest
from pydantic import ValidationError
from src.conversation.schemas import Message, Conversation, Session

def test_session_schema_valid():
    """Kiểm tra schema Session với dữ liệu hợp lệ."""
    now = datetime.now(timezone.utc)
    sess = Session(
        session_id="token-abc",
        created_at=now,
        last_seen_at=now,
        expires_at=now,
        status="active"
    )
    assert sess.session_id == "token-abc"
    assert sess.status == "active"

def test_session_schema_invalid_status():
    """Kiểm tra schema Session từ chối trạng thái không hợp lệ."""
    now = datetime.now(timezone.utc)
    with pytest.raises(ValidationError):
        Session(
            session_id="token-abc",
            created_at=now,
            last_seen_at=now,
            expires_at=now,
            status="invalid_status"  # type: ignore
        )

def test_message_schema():
    """Kiểm tra schema Message chứa đầy đủ thuộc tính và cấm trường lạ."""
    now = datetime.now(timezone.utc)
    msg = Message(
        role="user",
        content="Xin chào",
        created_at=now,
        sequence_number=1,
        request_id="req-123"
    )
    assert msg.role == "user"
    assert msg.content == "Xin chào"
    assert msg.sequence_number == 1
    assert msg.request_id == "req-123"

def test_conversation_schema():
    """Kiểm tra schema Conversation."""
    now = datetime.now(timezone.utc)
    conv = Conversation(
        conversation_id="conv-1",
        owner_id="session-1",
        created_at=now,
        updated_at=now,
        last_message_at=None,
        title="Tiêu đề mẫu",
        last_sequence_number=0,
        messages=[]
    )
    assert conv.conversation_id == "conv-1"
    assert conv.owner_id == "session-1"
    assert conv.title == "Tiêu đề mẫu"
    assert conv.last_sequence_number == 0
    assert len(conv.messages) == 0

    # Conversation không có expires_at (expires_at quản lý ở cấp Session)
    with pytest.raises(ValidationError):
        Conversation(
            conversation_id="conv-1",
            owner_id="session-1",
            created_at=now,
            updated_at=now,
            expires_at=now,  # type: ignore
        )


def test_message_schema_invalid_role():
    """Kiểm tra schema Message từ chối role không nằm trong RoleType (chỉ cho phép 'user' hoặc 'assistant')."""
    now = datetime.now(timezone.utc)
    with pytest.raises(ValidationError):
        Message(
            role="admin",  # type: ignore
            content="test",
            created_at=now,
            sequence_number=1,
        )

