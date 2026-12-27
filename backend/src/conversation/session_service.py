import os
import re
import secrets
from datetime import timedelta
from typing import Any, Dict, Optional

from .config import ConversationConfig
from .schemas import Session
from .session_repository import SessionRepository, compute_session_expiry

_TOKEN_BYTES = 32
# Token thành document ID Firestore, nên ký tự như "/" phải bị chặn trước khi truy vấn.
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{43}")


class SessionService:
    """Cấp và xác thực session ẩn danh qua cookie, không phụ thuộc web framework.

    session_id là bí mật trao quyền truy cập: không ghi vào log, URL hoặc JSON response.
    """

    def __init__(self, repository: SessionRepository, config: ConversationConfig):
        if not config.cookie_httponly:
            raise ValueError("cookie_httponly phải là true để JavaScript không đọc được session token")
        # Thiếu APP_ENV được coi như production để không vô tình gửi token qua HTTP.
        if not config.cookie_secure and os.getenv("APP_ENV") != "development":
            raise ValueError("cookie_secure=false chỉ được phép khi APP_ENV=development")

        self.repository = repository
        self.config = config

    def create_session(self) -> Session:
        """Tạo session mới với token ngẫu nhiên 256-bit."""
        return self.repository.create_session(
            secrets.token_urlsafe(_TOKEN_BYTES),
            compute_session_expiry(self.config.retention_days),
        )

    def authenticate(self, token: Optional[str]) -> Optional[Session]:
        """Xác thực giá trị cookie và gia hạn session; trả về None nếu không hợp lệ.

        touch_session kiểm tra status và expires_at nguyên tử với việc gia hạn.
        """
        if not token or not _TOKEN_PATTERN.fullmatch(token):
            return None
        return self.repository.touch_session(
            token, compute_session_expiry(self.config.retention_days)
        )

    def cookie_params(self, session: Session) -> Dict[str, Any]:
        """Tham số cho response.set_cookie(**params); gọi lại sau authenticate để gia hạn cookie."""
        return {
            "key": self.config.cookie_name,
            "value": session.session_id,
            "max_age": int(timedelta(days=self.config.retention_days).total_seconds()),
            "path": self.config.cookie_path,
            "secure": self.config.cookie_secure,
            "httponly": self.config.cookie_httponly,
            "samesite": self.config.cookie_samesite,
        }
