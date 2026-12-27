import pytest
from src.conversation.in_memory_conversation_repository import InMemoryConversationRepository

def test_conversation_crud_and_isolation():
    """Kiểm tra tạo, đọc và tính cô lập dữ liệu giữa các session khác nhau."""
    repo = InMemoryConversationRepository()
    
    conv_id = repo.create_conversation(owner_id="session-user-1", title="Đăng ký học phần")
    assert conv_id is not None
    
    # Truy cập hợp lệ bởi chính chủ
    conv = repo.get_conversation(conv_id, owner_id="session-user-1")
    assert conv is not None
    assert conv.owner_id == "session-user-1"
    assert conv.title == "Đăng ký học phần"
    
    # Truy cập trái phép từ session khác phải trả về None
    unauth = repo.get_conversation(conv_id, owner_id="session-user-2")
    assert unauth is None

def test_append_message_and_sequence_number():
    """Kiểm tra việc ghi tin nhắn và tăng số thứ tự tuần tự."""
    repo = InMemoryConversationRepository()
    conv_id = repo.create_conversation(owner_id="user-1")
    
    m1 = repo.append_message(conv_id, "user", "Xin chào", owner_id="user-1")
    assert m1.sequence_number == 1
    
    m2 = repo.append_message(conv_id, "assistant", "Chào bạn!", owner_id="user-1")
    assert m2.sequence_number == 2
    
    conv = repo.get_conversation(conv_id, owner_id="user-1")
    assert conv.last_sequence_number == 2
    assert len(conv.messages) == 2

def test_append_message_idempotency_with_request_id():
    """Kiểm tra tính idempotent khi thử lại cùng request_id."""
    repo = InMemoryConversationRepository()
    conv_id = repo.create_conversation(owner_id="user-1")
    
    m1 = repo.append_message(
        conv_id, "user", "Câu hỏi trùng", owner_id="user-1", request_id="req-unique-99"
    )
    assert m1.sequence_number == 1
    
    # Thử lại cùng request_id
    m2 = repo.append_message(
        conv_id, "user", "Câu hỏi trùng", owner_id="user-1", request_id="req-unique-99"
    )
    assert m2.sequence_number == 1
    assert m2.message_id == m1.message_id
    
    conv = repo.get_conversation(conv_id, owner_id="user-1")
    assert len(conv.messages) == 1
    assert conv.last_sequence_number == 1

def test_append_message_idempotency_conflict():
    """Kiểm tra việc từ chối khi tái sử dụng request_id cho nội dung khác."""
    repo = InMemoryConversationRepository()
    conv_id = repo.create_conversation(owner_id="user-1")
    
    repo.append_message(
        conv_id, "user", "Nội dung gốc", owner_id="user-1", request_id="req-unique-99"
    )
    # Nội dung khác với cùng request_id phải bắn lỗi xung đột
    with pytest.raises(ValueError, match="Xung đột Idempotency"):
        repo.append_message(
            conv_id, "user", "Nội dung bị sửa", owner_id="user-1", request_id="req-unique-99"
        )

def test_get_recent_messages():
    """Kiểm tra việc lấy tin nhắn gần đây và phân biệt hội thoại không tồn tại."""
    repo = InMemoryConversationRepository()
    conv_id = repo.create_conversation(owner_id="user-1")
    
    for i in range(5):
        repo.append_message(conv_id, "user", f"Msg {i}", owner_id="user-1")
        
    recent = repo.get_recent_messages(conv_id, limit=3, owner_id="user-1")
    assert recent is not None
    assert len(recent) == 3
    assert recent[0].content == "Msg 2"
    assert recent[1].content == "Msg 3"
    assert recent[2].content == "Msg 4"

    # Hội thoại không tồn tại trả về None
    assert repo.get_recent_messages("non_existent_id", limit=3, owner_id="user-1") is None

def test_list_and_delete_conversations():
    """Kiểm tra danh sách và xóa cuộc hội thoại theo quyền sở hữu."""
    repo = InMemoryConversationRepository()
    c1 = repo.create_conversation(owner_id="user-1", title="Conv 1")
    c2 = repo.create_conversation(owner_id="user-1", title="Conv 2")
    c_other = repo.create_conversation(owner_id="user-2", title="Other")
    
    user1_list = repo.list_conversations(owner_id="user-1")
    assert len(user1_list) == 2
    assert all(c.owner_id == "user-1" for c in user1_list)
    
    # Xóa trái phép không thành công
    assert not repo.delete_conversation(c1, owner_id="user-2")
    
    # Xóa chính chủ thành công
    assert repo.delete_conversation(c1, owner_id="user-1")
    assert repo.get_conversation(c1, owner_id="user-1") is None
