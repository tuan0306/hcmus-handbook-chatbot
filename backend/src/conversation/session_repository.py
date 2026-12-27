import hashlib
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import List, Optional
from .schemas import Session

def validate_session_expiry(expires_at: datetime, field_name: str = "expires_at") -> datetime:
    """Xác thực tính hợp lệ của mốc thời gian hết hạn session.
    
    Quy tắc:
    - Bắt buộc phải là đối tượng datetime.
    - Bắt buộc phải có thông tin timezone (aware datetime, không chấp nhận naive datetime).
    - Bắt buộc phải là thời điểm trong tương lai so với thời điểm UTC hiện tại (expires_at > now).
    """
    if not isinstance(expires_at, datetime):
        raise ValueError(f"{field_name} phải là đối tượng datetime")

    if expires_at.tzinfo is None:
        raise ValueError(
            f"{field_name} phải là datetime có thông tin timezone (aware datetime, khuyến nghị UTC)"
        )

    now = datetime.now(timezone.utc)
    utc_expiry = expires_at.astimezone(timezone.utc)
    if utc_expiry <= now:
        raise ValueError(
            f"{field_name} ({expires_at.isoformat()}) phải là thời điểm trong tương lai, "
            f"lớn hơn thời điểm hiện tại ({now.isoformat()})"
        )

    return expires_at


def compute_session_expiry(retention_days: int, from_time: Optional[datetime] = None) -> datetime:
    """Tính toán thời điểm hết hạn (expires_at) dựa trên số ngày lưu trữ (retention_days).

    Quy tắc:
    - retention_days phải là số nguyên dương (> 0).
    - from_time mặc định là thời điểm UTC hiện tại nếu không truyền.
    - Kết quả trả về luôn là timezone-aware UTC datetime ở tương lai.
    """
    if retention_days <= 0:
        raise ValueError(f"retention_days phải lớn hơn 0, nhận được: {retention_days}")

    from datetime import timedelta
    base = from_time or datetime.now(timezone.utc)
    if getattr(base, "tzinfo", None) is None:
        base = base.replace(tzinfo=timezone.utc)
    else:
        base = base.astimezone(timezone.utc)

    return base + timedelta(days=retention_days)


def mask_session_id(session_id: str) -> str:
    """Mã băm ngắn thay cho session_id trong log và thông báo lỗi, vì session_id là token truy cập."""
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:12]


class SessionRepository(ABC):
    """Giao diện trừu tượng cho việc lưu trữ session ẩn danh.
    
    Tuân thủ quy tắc Phase 8C:
    - session_id là token ngẫu nhiên bảo mật cao (ít nhất 256-bit entropy).
    - Lưu trữ created_at, last_seen_at, expires_at, status.
    - Việc kiểm tra hết hạn được thực thi dứt khoát tại tầng ứng dụng.
    """

    @abstractmethod
    def create_session(self, session_id: str, expires_at: datetime) -> Session:
        """Tạo và lưu trữ một bản ghi session mới ở trạng thái 'active'. Bắn lỗi nếu ID đã tồn tại."""
        pass

    @abstractmethod
    def get_session(self, session_id: str) -> Optional[Session]:
        """Lấy thông tin bản ghi session theo session_id, trả về None nếu không tìm thấy."""
        pass

    @abstractmethod
    def touch_session(self, session_id: str, new_expires_at: datetime) -> Optional[Session]:
        """Gia hạn thời gian hết hạn của session.
        
        Quy tắc hợp đồng:
        - Từ chối nếu status không phải 'active'.
        - Từ chối và trả về None nếu session đã quá hạn (expires_at <= now), không bao giờ hồi sinh.
        - Thực thi nguyên tử để tránh race condition.
        """
        pass

    @abstractmethod
    def revoke_session(self, session_id: str) -> bool:
        """Chuyển trạng thái session thành 'revoked' để vô hiệu hóa quyền truy cập."""
        pass

    @abstractmethod
    def delete_session(self, session_id: str) -> bool:
        """Xóa vật lý document cha sessions/{session_id}.
        
        CẢNH BÁO: Đây là thao tác xóa đơn lẻ document sessions/{session_id}.
        Nó KHÔNG tự động xóa các subcollection bên dưới.
        Tầng gọi (như CleanupService) BẮT BUỘC phải xóa hết conversations và messages con
        trước khi gọi phương thức này.
        """
        pass

    @abstractmethod
    def find_expired_sessions(self, before: datetime, limit: int = 100) -> List[str]:
        """Truy vấn danh sách session_id có expires_at nhỏ hơn mốc thời gian 'before'."""
        pass
