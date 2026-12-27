from datetime import datetime, timezone
from typing import Dict, List, Optional
from .schemas import Session
from .session_repository import SessionRepository, mask_session_id, validate_session_expiry

class InMemorySessionRepository(SessionRepository):
    """Triển khai SessionRepository trên bộ nhớ RAM phục vụ unit test và chế độ chạy local."""

    def __init__(self):
        self._sessions: Dict[str, Session] = {}

    def create_session(self, session_id: str, expires_at: datetime) -> Session:
        """Tạo session mới; xác thực thời hạn và bắn lỗi nếu session_id đã tồn tại để chống ghi đè."""
        expires_at = validate_session_expiry(expires_at, "expires_at")
        if session_id in self._sessions:
            raise ValueError(f"Session đã tồn tại: {mask_session_id(session_id)}")
        
        now = datetime.now(timezone.utc)
        session = Session(
            session_id=session_id,
            created_at=now,
            last_seen_at=now,
            expires_at=expires_at,
            status="active",
        )
        self._sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> Optional[Session]:
        """Lấy thông tin session theo session_id."""
        return self._sessions.get(session_id)

    def touch_session(self, session_id: str, new_expires_at: datetime) -> Optional[Session]:
        """Gia hạn session; từ chối và trả về None nếu session đã quá hạn (expires_at <= now)."""
        new_expires_at = validate_session_expiry(new_expires_at, "new_expires_at")
        session = self._sessions.get(session_id)
        if not session or session.status != "active":
            return None
        now = datetime.now(timezone.utc)
        curr_expiry = session.expires_at
        if curr_expiry.tzinfo is None:
            curr_expiry = curr_expiry.replace(tzinfo=timezone.utc)
        if curr_expiry <= now:
            return None

        updated = Session(
            session_id=session.session_id,
            created_at=session.created_at,
            last_seen_at=now,
            expires_at=new_expires_at,
            status=session.status,
        )
        self._sessions[session_id] = updated
        return updated

    def revoke_session(self, session_id: str) -> bool:
        """Thu hồi session."""
        session = self._sessions.get(session_id)
        if not session:
            return False
        self._sessions[session_id] = Session(
            session_id=session.session_id,
            created_at=session.created_at,
            last_seen_at=session.last_seen_at,
            expires_at=session.expires_at,
            status="revoked",
        )
        return True

    def delete_session(self, session_id: str) -> bool:
        """Xóa session khỏi bộ nhớ RAM."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            return True
        return False

    def find_expired_sessions(self, before: datetime, limit: int = 100) -> List[str]:
        """Tìm danh sách session có expires_at nhỏ hơn 'before'."""
        if not isinstance(before, datetime):
            raise ValueError(f"before phải là đối tượng datetime, nhận được: {type(before).__name__}")
        if limit <= 0:
            return []

        if getattr(before, "tzinfo", None) is None:
            before = before.replace(tzinfo=timezone.utc)
        else:
            before = before.astimezone(timezone.utc)

        expired = []
        for sid, sess in self._sessions.items():
            curr_expiry = sess.expires_at
            if getattr(curr_expiry, "tzinfo", None) is None:
                curr_expiry = curr_expiry.replace(tzinfo=timezone.utc)
            else:
                curr_expiry = curr_expiry.astimezone(timezone.utc)

            if curr_expiry < before:
                expired.append(sid)
                if len(expired) >= limit:
                    break
        return expired
