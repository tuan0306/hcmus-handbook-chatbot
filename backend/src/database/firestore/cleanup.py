import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

from src.conversation.config import ConversationConfig
from src.conversation.session_repository import mask_session_id
from .session_repository import FirestoreSessionRepository
from .conversation_repository import FirestoreConversationRepository

logger = logging.getLogger(__name__)

@dataclass
class FirestoreCleanupReport:
    """Báo cáo kết quả quá trình dọn dẹp các session và hội thoại đã hết hạn."""
    expired_sessions_found: int = 0
    sessions_deleted: int = 0
    conversations_deleted: int = 0
    duration_ms: float = 0.0
    errors: List[str] = field(default_factory=list)

class FirestoreCleanupService:
    def __init__(
        self,
        session_repo: FirestoreSessionRepository,
        conversation_repo: FirestoreConversationRepository,
        config: ConversationConfig,
    ):
        self.session_repo = session_repo
        self.conv_repo = conversation_repo
        self.config = config

    def run_cleanup(self, as_of: Optional[datetime] = None) -> FirestoreCleanupReport:
        """Thực hiện một đợt dọn dẹp dữ liệu hết hạn tính tới thời điểm 'as_of' (mặc định là hiện tại)."""
        start_time = time.perf_counter()
        report = FirestoreCleanupReport()
        cutoff = as_of or datetime.now(timezone.utc)

        try:
            expired_ids = self.session_repo.find_expired_sessions(
                before=cutoff,
                limit=self.config.cleanup_batch_size,
            )
            report.expired_sessions_found = len(expired_ids)

            for session_id in expired_ids:
                masked_id = mask_session_id(session_id)
                try:
                    # 0. Kiểm tra trạng thái hiện tại của session:
                    #    - Bỏ qua nếu dữ liệu đã bị xóa trước đó bởi tiến trình khác.
                    #    - Đảm bảo KHÔNG XÓA session vừa được gia hạn (expires_at > cutoff).
                    current_session = self.session_repo.get_session(session_id)
                    if not current_session:
                        continue

                    sess_expiry = current_session.expires_at
                    if getattr(sess_expiry, "tzinfo", None) is None:
                        sess_expiry = sess_expiry.replace(tzinfo=timezone.utc)
                    else:
                        sess_expiry = sess_expiry.astimezone(timezone.utc)

                    if sess_expiry > cutoff:
                        logger.info(
                            "Bỏ qua session %s: session vừa được gia hạn (expires_at=%s > cutoff=%s)",
                            masked_id,
                            sess_expiry.isoformat(),
                            cutoff.isoformat(),
                        )
                        continue

                    # Thu hồi quyền (revoke) session để vô hiệu hóa trạng thái 'active'.
                    # Vì append_message() kiểm tra nguyên tử session.status == 'active' trong Transaction,
                    # việc này ngăn chặn triệt để mọi yêu cầu ghi tin nhắn mới phát sinh đồng thời trong lúc cleanup.
                    self.session_repo.revoke_session(session_id)

                    all_conversations_deleted = True

                    # 1. Lặp qua từng batch để xóa sạch toàn bộ hội thoại con thuộc session này
                    while True:
                        convs = self.conv_repo.list_conversations(
                            owner_id=session_id,
                            limit=self.config.cleanup_batch_size,
                        )
                        if not convs:
                            break

                        batch_ok = True
                        for conv in convs:
                            try:
                                deleted = self.conv_repo.delete_conversation(
                                    conversation_id=conv.conversation_id,
                                    owner_id=session_id,
                                    batch_size=self.config.cleanup_batch_size,
                                )
                                if deleted:
                                    report.conversations_deleted += 1
                                else:
                                    # Kiểm tra xem hội thoại đã bị xóa trước đó hay chưa
                                    existing = self.conv_repo.get_conversation(
                                        conversation_id=conv.conversation_id,
                                        owner_id=session_id,
                                    )
                                    if existing is not None:
                                        batch_ok = False
                                        err_msg = f"Không thể xóa cuộc hội thoại: {conv.conversation_id}"
                                        logger.error(err_msg)
                                        report.errors.append(err_msg)
                            except Exception as conv_err:
                                batch_ok = False
                                err_msg = f"Lỗi khi xóa cuộc hội thoại {conv.conversation_id}: {type(conv_err).__name__}"
                                logger.error(err_msg)
                                report.errors.append(err_msg)

                        if not batch_ok:
                            all_conversations_deleted = False
                            break

                    # 2. CHỈ XÓA session cha nếu toàn bộ hội thoại con đã được xóa sạch hoàn toàn
                    if all_conversations_deleted:
                        remaining = self.conv_repo.list_conversations(owner_id=session_id, limit=1)
                        if not remaining:
                            try:
                                # Kiểm tra lại lần cuối: session vẫn chưa bị gia hạn và chưa bị xóa trước đó
                                final_check = self.session_repo.get_session(session_id)
                                if not final_check:
                                    continue

                                final_expiry = final_check.expires_at
                                if getattr(final_expiry, "tzinfo", None) is None:
                                    final_expiry = final_expiry.replace(tzinfo=timezone.utc)
                                else:
                                    final_expiry = final_expiry.astimezone(timezone.utc)

                                if final_expiry > cutoff:
                                    logger.info(
                                        "Bỏ qua xóa document session %s vì vừa được gia hạn vào phút chót",
                                        masked_id,
                                    )
                                    continue

                                sess_deleted = self.session_repo.delete_session(session_id)
                                if sess_deleted:
                                    report.sessions_deleted += 1
                                else:
                                    if self.session_repo.get_session(session_id) is not None:
                                        err_msg = f"Không thể xóa document session: {masked_id}"
                                        logger.error(err_msg)
                                        report.errors.append(err_msg)
                            except Exception as sess_err:
                                err_msg = f"Lỗi khi xóa document session {masked_id}: {type(sess_err).__name__}"
                                logger.error(err_msg)
                                report.errors.append(err_msg)
                        else:
                            err_msg = f"Bỏ qua xóa session {masked_id}: vẫn còn hội thoại con sót lại"
                            logger.warning(err_msg)
                            report.errors.append(err_msg)
                    else:
                        err_msg = f"Bỏ qua xóa session {masked_id}: quá trình xóa hội thoại con gặp lỗi"
                        logger.warning(err_msg)
                        report.errors.append(err_msg)

                except Exception as ex:
                    err_msg = f"Lỗi trong quá trình dọn dẹp session: {type(ex).__name__}"
                    logger.error(err_msg)
                    report.errors.append(err_msg)

        except Exception as ex:
            err_msg = f"Lỗi nghiêm trọng khi truy vấn danh sách session hết hạn: {type(ex).__name__}"
            logger.error(err_msg)
            report.errors.append(err_msg)

        report.duration_ms = (time.perf_counter() - start_time) * 1000.0
        logger.info(
            "Hoàn tất dọn dẹp Firestore: phát hiện=%d, session_đã_xóa=%d, hội_thoại_đã_xóa=%d, thời_gian=%.1fms, số_lỗi=%d",
            report.expired_sessions_found,
            report.sessions_deleted,
            report.conversations_deleted,
            report.duration_ms,
            len(report.errors),
        )
        return report
