from datetime import datetime, timezone
from typing import Any, List, Optional

try:
    from google.cloud.firestore import transactional
except ImportError:
    transactional = None

try:
    from google.api_core.exceptions import AlreadyExists
except ImportError:
    AlreadyExists = None

from src.conversation.schemas import Session
from src.conversation.session_repository import SessionRepository, mask_session_id, validate_session_expiry

class FirestoreSessionRepository(SessionRepository):
    """Triển khai lưu trữ session ẩn danh trên Google Cloud Firestore.
    
    Cấu trúc dữ liệu:
      sessions/{session_id}
        - session_id: str
        - created_at: timestamp (UTC)
        - last_seen_at: timestamp (UTC)
        - expires_at: timestamp (UTC)
        - status: "active" | "revoked" | "expired"
    """

    def __init__(self, db_client: Any):
        self.db = db_client
        self.collection = self.db.collection("sessions")

    @property
    def _transactional(self):
        return getattr(self.db, "transactional", None) or transactional

    def create_session(self, session_id: str, expires_at: datetime) -> Session:
        """Tạo mới một session ẩn danh chỉ khi nó chưa từng tồn tại.
        
        Quy tắc an toàn:
        - Xác thực expires_at: bắt buộc là aware datetime và phải ở tương lai.
        - Sử dụng doc_ref.create() để đảm bảo tính nguyên tử, ngăn chặn việc ghi đè
          lên session đã tồn tại hoặc vô tình hồi sinh session đã bị thu hồi.
        - Bắn lỗi ValueError nếu phát hiện trùng ID hoặc thời hạn không hợp lệ.
        """
        expires_at = validate_session_expiry(expires_at, "expires_at")
        doc_ref = self.collection.document(session_id)
        now = datetime.now(timezone.utc)
        data = {
            "session_id": session_id,
            "created_at": now,
            "last_seen_at": now,
            "expires_at": expires_at,
            "status": "active",
        }
        try:
            # create() đảm bảo chỉ ghi khi document chưa tồn tại
            if hasattr(doc_ref, "create"):
                doc_ref.create(data)
            else:
                # Xử lý cho đối tượng mock trong test nếu không có create()
                snap = doc_ref.get()
                if snap.exists:
                    raise ValueError(f"Session đã tồn tại: {mask_session_id(session_id)}")
                doc_ref.set(data)
        except Exception as ex:
            # from None: lỗi gốc chứa đường dẫn sessions/<token>, không được xuất hiện trong traceback.
            if AlreadyExists and isinstance(ex, AlreadyExists):
                raise ValueError(f"Session đã tồn tại: {mask_session_id(session_id)}") from None
            if "already exists" in str(ex).lower() or type(ex).__name__ in ("AlreadyExists", "Conflict"):
                raise ValueError(f"Session đã tồn tại: {mask_session_id(session_id)}") from None
            raise

        return Session(**data)

    def get_session(self, session_id: str) -> Optional[Session]:
        """Lấy thông tin session theo session_id; trả về None nếu không tìm thấy."""
        doc_ref = self.collection.document(session_id)
        snapshot = doc_ref.get()
        if not snapshot.exists:
            return None
        data = snapshot.to_dict() or {}
        data.setdefault("session_id", snapshot.id)
        return Session(**data)

    def touch_session(self, session_id: str, new_expires_at: datetime) -> Optional[Session]:
        """Gia hạn thời gian hết hạn của session một cách nguyên tử qua Transaction.
        
        Quy tắc hợp đồng:
        - Xác thực new_expires_at: bắt buộc là aware datetime và phải ở tương lai.
        - Kiểm tra nghiêm ngặt status == 'active'.
        - Bắt buộc phải có trường expires_at; nếu thiếu trường này, coi như dữ liệu không hợp lệ và trả về None.
        - Kiểm tra expires_at cũ > now. Nếu session đã hết hạn thì lập tức trả về None (không bao giờ hồi sinh).
        - Thực thi bên trong Transaction của Firestore; ném RuntimeError nếu transaction runner không khả dụng.
        """
        new_expires_at = validate_session_expiry(new_expires_at, "new_expires_at")
        doc_ref = self.collection.document(session_id)
        transaction = self.db.transaction()

        def _step(txn) -> Optional[Session]:
            now = datetime.now(timezone.utc)
            snapshot = next(txn.get(doc_ref))
            if not snapshot.exists:
                return None
            data = snapshot.to_dict() or {}
            if data.get("status") != "active":
                return None

            # Bắt buộc phải có expires_at theo schema; thiếu là không hợp lệ
            curr_expires = data.get("expires_at")
            if not curr_expires:
                return None

            if getattr(curr_expires, "tzinfo", None) is None:
                curr_expires = curr_expires.replace(tzinfo=timezone.utc)
            else:
                curr_expires = curr_expires.astimezone(timezone.utc)

            if curr_expires <= now:
                # Session đã quá hạn - kiên quyết không gia hạn hoặc hồi sinh
                return None

            updates = {
                "last_seen_at": now,
                "expires_at": new_expires_at,
            }
            txn.update(doc_ref, updates)
            data.update(updates)
            data.setdefault("session_id", snapshot.id)
            return Session(**data)

        if self._transactional is not None:
            wrapped = self._transactional(_step)
            return wrapped(transaction)

        raise RuntimeError(
            "Cơ chế transaction của Firestore không khả dụng. "
            "Vui lòng cài đặt google-cloud-firestore hoặc firebase-admin."
        )

    def revoke_session(self, session_id: str) -> bool:
        """Thu hồi quyền truy cập của session bằng cách chuyển status thành 'revoked'."""
        doc_ref = self.collection.document(session_id)
        snapshot = doc_ref.get()
        if not snapshot.exists:
            return False
        doc_ref.update({"status": "revoked"})
        return True

    def delete_session(self, session_id: str) -> bool:
        """Xóa vật lý document cha sessions/{session_id}.
        
        CẢNH BÁO: Đây là thao tác xóa cấp độ document đơn lẻ.
        Firestore KHÔNG tự động xóa các subcollection bên dưới.
        Tầng gọi (như CleanupService) BẮT BUỘC phải xóa toàn bộ conversations và messages con
        trước khi gọi phương thức này.
        """
        doc_ref = self.collection.document(session_id)
        snapshot = doc_ref.get()
        if not snapshot.exists:
            return False
        doc_ref.delete()
        return True

    def find_expired_sessions(self, before: datetime, limit: int = 100) -> List[str]:
        """Truy vấn danh sách session_id có expires_at nhỏ hơn mốc thời gian 'before'."""
        if not isinstance(before, datetime):
            raise ValueError(f"before phải là đối tượng datetime, nhận được: {type(before).__name__}")
        if limit <= 0:
            return []

        if getattr(before, "tzinfo", None) is None:
            before = before.replace(tzinfo=timezone.utc)
        else:
            before = before.astimezone(timezone.utc)

        query = (
            self.collection
            .where("expires_at", "<", before)
            .limit(limit)
        )
        return [doc.id for doc in query.stream()]
