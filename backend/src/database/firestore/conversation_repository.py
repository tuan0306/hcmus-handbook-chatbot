import hashlib
import uuid
from datetime import datetime, timezone
from typing import Any, List, Optional, Sequence

try:
    from google.cloud.firestore import transactional
except ImportError:
    transactional = None

from src.conversation.schemas import Conversation, Message, RoleType, Source
from src.conversation.conversation_repository import ConversationRepository
from src.conversation.session_repository import mask_session_id

class FirestoreConversationRepository(ConversationRepository):
    """Triển khai lưu trữ hội thoại và tin nhắn trên Google Cloud Firestore.
    
    Cấu trúc dữ liệu phân cấp:
      sessions/{owner_id}/conversations/{conversation_id}
        - conversation_id: str
        - owner_id: str (session_id)
        - created_at: timestamp (UTC)
        - updated_at: timestamp (UTC)
        - last_message_at: timestamp (UTC) | null
        - title: str | null
        - last_sequence_number: int
      sessions/{owner_id}/conversations/{conversation_id}/messages/{message_id}
        - message_id: str
        - role: "user" | "assistant"
        - content: str
        - created_at: timestamp (UTC)
        - sequence_number: int
        - request_id: str | null
        - sources: list[{title, article, clause, pages}] (thiếu ở tin nhắn cũ)
    """

    def __init__(self, db_client: Any, batch_size: int = 200):
        self.db = db_client
        self.batch_size = max(1, batch_size)

    @property
    def _transactional(self):
        return getattr(self.db, "transactional", None) or transactional

    def _conv_ref(self, owner_id: str, conversation_id: str):
        """Lấy tham chiếu DocumentReference tới cuộc hội thoại của owner_id."""
        return (
            self.db.collection("sessions")
            .document(owner_id)
            .collection("conversations")
            .document(conversation_id)
        )

    def _messages_ref(self, owner_id: str, conversation_id: str):
        """Lấy tham chiếu CollectionReference tới subcollection messages của hội thoại."""
        return self._conv_ref(owner_id, conversation_id).collection("messages")

    def create_conversation(self, owner_id: str, title: Optional[str] = None) -> str:
        """Tạo một cuộc hội thoại mới dưới quyền sở hữu của owner_id (session_id) qua Transaction.
        
        Quy tắc an toàn:
        - Kiểm tra nguyên tử Session cha trong cùng Transaction: bắt buộc tồn tại, status == 'active',
          và expires_at > now.
        - Nếu session không tồn tại, đã bị thu hồi hoặc đã hết hạn, từ chối tạo và không ghi dữ liệu.
        - Khởi tạo document conversation với last_sequence_number = 0.
        """
        conv_id = str(uuid.uuid4())
        conv_ref = self._conv_ref(owner_id, conv_id)
        sess_ref = self.db.collection("sessions").document(owner_id)
        transaction = self.db.transaction()

        def _step(txn) -> str:
            now = datetime.now(timezone.utc)

            # 1. Kiểm tra nguyên tử tính hợp lệ của Session cha trước khi ghi dữ liệu
            sess_snap = next(txn.get(sess_ref))
            if not sess_snap.exists:
                raise ValueError(f"Session không tồn tại hoặc không có quyền truy cập: {mask_session_id(owner_id)}")

            sdata = sess_snap.to_dict() or {}
            if sdata.get("status") != "active":
                raise ValueError(
                    f"Session không ở trạng thái active (trạng thái hiện tại: {sdata.get('status')})"
                )

            sess_expires = sdata.get("expires_at")
            if not sess_expires:
                raise ValueError("Session không hợp lệ: thiếu thông tin expires_at")

            if getattr(sess_expires, "tzinfo", None) is None:
                sess_expires = sess_expires.replace(tzinfo=timezone.utc)
            else:
                sess_expires = sess_expires.astimezone(timezone.utc)

            if sess_expires <= now:
                raise ValueError("Session đã hết hạn, không thể tạo cuộc hội thoại mới")

            # 2. Khởi tạo document cuộc hội thoại mới
            data = {
                "conversation_id": conv_id,
                "owner_id": owner_id,
                "title": title,
                "created_at": now,
                "updated_at": now,
                "last_message_at": None,
                "last_sequence_number": 0,
            }
            txn.set(conv_ref, data)
            return conv_id

        if self._transactional is not None:
            wrapped = self._transactional(_step)
            return wrapped(transaction)

        raise RuntimeError(
            "Cơ chế transaction của Firestore không khả dụng. "
            "Vui lòng cài đặt google-cloud-firestore hoặc firebase-admin."
        )

    def get_conversation(self, conversation_id: str, owner_id: str) -> Optional[Conversation]:
        """Lấy metadata và toàn bộ danh sách tin nhắn của hội thoại nếu thuộc quyền sở hữu của owner_id."""
        conv_ref = self._conv_ref(owner_id, conversation_id)
        snapshot = conv_ref.get()
        if not snapshot.exists:
            return None
        
        data = snapshot.to_dict() or {}
        data.setdefault("conversation_id", snapshot.id)
        data.setdefault("owner_id", owner_id)

        # Lấy danh sách tin nhắn sắp xếp theo sequence_number tăng dần
        messages_docs = (
            self._messages_ref(owner_id, conversation_id)
            .order_by("sequence_number")
            .stream()
        )
        messages: List[Message] = []
        for mdoc in messages_docs:
            mdata = mdoc.to_dict() or {}
            mdata.setdefault("message_id", mdoc.id)
            messages.append(Message(**mdata))
        
        data["messages"] = messages
        return Conversation(**data)

    def get_recent_messages(self, conversation_id: str, limit: int, owner_id: str) -> Optional[List[Message]]:
        """Lấy danh sách tin nhắn gần đây nhất của hội thoại theo thứ tự tăng dần.
        
        Giá trị trả về:
            - None: nếu cuộc hội thoại không tồn tại hoặc không thuộc về owner_id.
            - []: nếu cuộc hội thoại tồn tại nhưng chưa có tin nhắn nào.
            - List[Message]: danh sách tin nhắn gần nhất (tối đa 'limit').
        """
        conv_ref = self._conv_ref(owner_id, conversation_id)
        if not conv_ref.get().exists:
            return None

        if limit <= 0:
            return []

        # Đọc tin nhắn theo thứ tự sequence_number giảm dần, sau đó đảo ngược lại
        query = (
            self._messages_ref(owner_id, conversation_id)
            .order_by("sequence_number", direction="DESCENDING")
            .limit(limit)
        )
        docs = list(query.stream())
        docs.reverse()

        messages: List[Message] = []
        for doc in docs:
            mdata = doc.to_dict() or {}
            mdata.setdefault("message_id", doc.id)
            messages.append(Message(**mdata))
        return messages

    def append_message(
        self,
        conversation_id: str,
        role: RoleType,
        content: str,
        owner_id: str,
        request_id: Optional[str] = None,
        sources: Sequence[Source] = (),
    ) -> Message:
        """Ghi tin nhắn mới vào hội thoại một cách nguyên tử qua Transaction.
        
        Cơ chế Idempotency & Concurrency:
        - Khi có request_id, document ID của tin nhắn được tạo tất định từ request_id: req_{hash}.
        - Việc kiểm tra trùng và ghi tin nhắn diễn ra BÊN TRONG CÙNG MỘT TRANSACTION.
        - Nếu hai yêu cầu cùng request_id gửi đồng thời, Firestore transaction retry sẽ phát hiện
          tin nhắn đã ghi và trả về tin nhắn cũ, không tăng số thứ tự và không ghi đè bản sao.
        - Bắn lỗi ValueError nếu cùng request_id nhưng gửi nội dung hoặc role khác nhau.
        - Bắt buộc phải có transaction runner chuẩn; không bỏ qua transaction.
        """
        conv_ref = self._conv_ref(owner_id, conversation_id)
        messages_ref = self._messages_ref(owner_id, conversation_id)

        # Định danh document ID tất định cho request idempotency
        if request_id:
            key_hash = hashlib.sha256(request_id.encode("utf-8")).hexdigest()[:32]
            msg_id = f"req_{key_hash}"
        else:
            msg_id = str(uuid.uuid4())

        msg_ref = messages_ref.document(msg_id)
        sess_ref = self.db.collection("sessions").document(owner_id)
        transaction = self.db.transaction()

        def _step(txn) -> Message:
            now = datetime.now(timezone.utc)

            # 1. Kiểm tra nguyên tử tính hợp lệ của Session cha trước khi cho phép ghi bất kỳ dữ liệu nào
            sess_snap = next(txn.get(sess_ref))
            if not sess_snap.exists:
                raise ValueError(f"Session không tồn tại hoặc không có quyền truy cập: {mask_session_id(owner_id)}")

            sdata = sess_snap.to_dict() or {}
            if sdata.get("status") != "active":
                raise ValueError(
                    f"Session không ở trạng thái active (trạng thái hiện tại: {sdata.get('status')})"
                )

            sess_expires = sdata.get("expires_at")
            if not sess_expires:
                raise ValueError("Session không hợp lệ: thiếu thông tin expires_at")

            if getattr(sess_expires, "tzinfo", None) is None:
                sess_expires = sess_expires.replace(tzinfo=timezone.utc)
            else:
                sess_expires = sess_expires.astimezone(timezone.utc)

            if sess_expires <= now:
                raise ValueError("Session đã hết hạn, không thể ghi thêm tin nhắn")

            # 2. Kiểm tra nguyên tử sự tồn tại của tin nhắn theo ID trong transaction (Idempotency)
            msg_snap = next(txn.get(msg_ref))
            if msg_snap.exists:
                edata = msg_snap.to_dict() or {}
                edata.setdefault("message_id", msg_snap.id)
                # Kiểm tra nội dung khớp để chống xung đột request_id
                if edata.get("role") != role or edata.get("content") != content:
                    raise ValueError(
                        "Xung đột Idempotency: request_id đã được sử dụng cho nội dung hoặc role khác"
                    )
                return Message(**edata)

            # 3. Xác thực hội thoại và tăng biến đếm số thứ tự một cách nguyên tử
            conv_snap = next(txn.get(conv_ref))
            if not conv_snap.exists:
                raise ValueError("Cuộc hội thoại không tồn tại hoặc không có quyền truy cập")
            
            cdata = conv_snap.to_dict() or {}
            last_seq = cdata.get("last_sequence_number", 0)
            new_seq = last_seq + 1

            msg_data = {
                "message_id": msg_id,
                "role": role,
                "content": content,
                "created_at": now,
                "sequence_number": new_seq,
                "request_id": request_id,
                "sources": [source.model_dump() for source in sources],
            }
            txn.set(msg_ref, msg_data)
            txn.update(conv_ref, {
                "last_sequence_number": new_seq,
                "updated_at": now,
                "last_message_at": now,
            })
            return Message(**msg_data)

        if self._transactional is not None:
            wrapped = self._transactional(_step)
            return wrapped(transaction)

        raise RuntimeError(
            "Cơ chế transaction của Firestore không khả dụng. "
            "Vui lòng cài đặt google-cloud-firestore hoặc firebase-admin."
        )

    def list_conversations(self, owner_id: str, limit: int = 20) -> List[Conversation]:
        """Liệt kê danh sách các cuộc hội thoại thuộc về owner_id, sắp xếp theo updated_at giảm dần."""
        convs_ref = (
            self.db.collection("sessions")
            .document(owner_id)
            .collection("conversations")
            .order_by("updated_at", direction="DESCENDING")
            .limit(limit)
        )
        results: List[Conversation] = []
        for doc in convs_ref.stream():
            data = doc.to_dict() or {}
            data.setdefault("conversation_id", doc.id)
            data.setdefault("owner_id", owner_id)
            data.setdefault("messages", [])
            results.append(Conversation(**data))
        return results

    def delete_conversation(self, conversation_id: str, owner_id: str, batch_size: Optional[int] = None) -> bool:
        """Xóa vĩnh viễn document hội thoại và toàn bộ subcollection đệ quy bên dưới.
        
        Quy tắc an toàn:
        - Không nuốt ngoại lệ khi liệt kê subcollection. Nếu có lỗi quyền/kết nối,
          dừng thao tác và ném lỗi ra ngoài ngay lập tức để không bỏ sót dữ liệu con mồ côi.
        - Xóa đệ quy mọi cấp subcollection (messages và subcollection con lồng nhau).
        - Xác minh lại lần cuối xem subcollection messages đã thực sự sạch chưa trước khi xóa document cha.
        - Chỉ xóa document hội thoại cha khi toàn bộ subcollection đã được xóa thành công.
        """
        conv_ref = self._conv_ref(owner_id, conversation_id)
        if not conv_ref.get().exists:
            return False

        # Liệt kê subcollections trực tiếp của conversation (không nuốt ngoại lệ)
        if hasattr(conv_ref, "collections"):
            subcollections = list(conv_ref.collections())
        else:
            subcollections = [self._messages_ref(owner_id, conversation_id)]

        # Đảm bảo subcollection messages theo schema luôn được bao phủ nếu chưa có trong danh sách
        messages_ref = self._messages_ref(owner_id, conversation_id)
        if not any(getattr(sc, "id", None) == messages_ref.id for sc in subcollections):
            subcollections.append(messages_ref)

        eff_batch_size = batch_size or self.batch_size

        # Xóa đệ quy từng subcollection
        for subcoll in subcollections:
            self._delete_collection_recursive(subcoll, batch_size=eff_batch_size)

        # Xác minh lần cuối rằng subcollection messages đã không còn document nào sót lại trước khi xóa cha
        remaining = list(messages_ref.limit(1).stream())
        if remaining:
            raise RuntimeError(
                f"Không thể xóa cuộc hội thoại {conversation_id}: subcollection messages vẫn còn dữ liệu sót lại"
            )

        # Chỉ xóa document cha sau khi tất cả subcollection con đã được dọn sạch hoàn toàn
        conv_ref.delete()
        return True

    def _delete_collection_recursive(self, coll_ref: Any, batch_size: int = 200) -> None:
        """Xóa đệ quy toàn bộ document và các subcollection lồng nhau nhiều cấp bên dưới.
        
        Duyệt qua từng batch document:
        - Nếu document có subcollection con, gọi đệ quy xóa sạch các subcollection con trước.
        - Sau khi các dữ liệu con đã được xóa, tiến hành xóa document cấp hiện tại bằng batch commit.
        - Lặp lại cho đến khi collection hoàn toàn trống rỗng.
        """
        while True:
            docs = list(coll_ref.limit(batch_size).stream())
            if not docs:
                break

            for doc in docs:
                doc_ref = doc.reference
                # Duyệt và xóa đệ quy mọi subcollection con lồng bên dưới document này
                if hasattr(doc_ref, "collections"):
                    child_colls = list(doc_ref.collections())
                    for child_coll in child_colls:
                        self._delete_collection_recursive(child_coll, batch_size=batch_size)

            # Xóa các document ở cấp hiện tại sau khi dữ liệu con đã sạch
            batch = self.db.batch()
            for doc in docs:
                batch.delete(doc.reference)
            batch.commit()
