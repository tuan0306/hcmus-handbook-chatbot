from abc import ABC, abstractmethod
from typing import List, Optional, Sequence
from .schemas import Conversation, Message, RoleType, Source

class ConversationRepository(ABC):
    """Giao diện trừu tượng cho việc lưu trữ cuộc hội thoại và tin nhắn.
    
    - owner_id chính là session_id đã được xác thực từ cookie ẩn danh.
    - Mọi thao tác truy xuất/ghi/xóa đều phải kiểm tra quyền sở hữu của owner_id.
    - Giữ ranh giới nghiêm ngặt: Không chứa prompt, routing hay logic LLM trong repository.
    """

    @abstractmethod
    def create_conversation(self, owner_id: str, title: Optional[str] = None) -> str:
        """Tạo một cuộc hội thoại mới dưới quyền sở hữu của owner_id (session_id). Trả về conversation_id."""
        pass

    @abstractmethod
    def get_conversation(self, conversation_id: str, owner_id: str) -> Optional[Conversation]:
        """Lấy thông tin và toàn bộ tin nhắn của hội thoại nếu thuộc về owner_id, ngược lại trả về None."""
        pass

    @abstractmethod
    def get_recent_messages(self, conversation_id: str, limit: int, owner_id: str) -> Optional[List[Message]]:
        """Lấy tối đa 'limit' tin nhắn gần nhất theo thứ tự tăng dần của sequence_number.
        
        Giá trị trả về:
            - None nếu cuộc hội thoại không tồn tại hoặc không thuộc về owner_id.
            - [] nếu cuộc hội thoại tồn tại nhưng chưa có tin nhắn nào.
            - List[Message] danh sách tin nhắn gần nhất.
        """
        pass

    @abstractmethod
    def append_message(
        self,
        conversation_id: str,
        role: RoleType,
        content: str,
        owner_id: str,
        request_id: Optional[str] = None,
        sources: Sequence[Source] = (),
    ) -> Message:
        """Ghi thêm một tin nhắn vào hội thoại với số thứ tự tăng tuần tự nguyên tử.
        
        Nếu request_id được cung cấp và đã tồn tại trong cuộc hội thoại này,
        trả về tin nhắn cũ để đảm bảo tính idempotent.
        """
        pass

    @abstractmethod
    def list_conversations(self, owner_id: str, limit: int = 20) -> List[Conversation]:
        """Liệt kê danh sách các cuộc hội thoại của owner_id, sắp xếp theo updated_at/last_message_at giảm dần."""
        pass

    @abstractmethod
    def delete_conversation(self, conversation_id: str, owner_id: str) -> bool:
        """Xóa cuộc hội thoại và toàn bộ dữ liệu con nếu thuộc về owner_id. Trả về True nếu xóa thành công."""
        pass
