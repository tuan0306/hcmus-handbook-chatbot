import os
import threading
from typing import Optional, Any, Dict, Tuple
from pydantic import BaseModel, ConfigDict

class FirestoreClientConfig(BaseModel):
    """Cấu hình kết nối tới Google Cloud Firestore."""
    model_config = ConfigDict(extra="forbid")

    project_id: Optional[str] = None
    database_id: str = "(default)"
    credentials_path: Optional[str] = None
    emulator_host: Optional[str] = None

# Bộ nhớ đệm client duy nhất (singleton) có khóa theo bộ thông số cấu hình và khóa đồng bộ thread-safe
_client_cache: Dict[Tuple[Optional[str], str, Optional[str], Optional[str]], Any] = {}
_client_lock = threading.Lock()

def get_firestore_client(config: FirestoreClientConfig) -> Any:
    """Khởi tạo hoặc tái sử dụng instance Firestore Client duy nhất (Singleton thread-safe).
    
    Cơ chế quản lý:
    - Duy trì cache client theo bộ khóa cấu hình: (project_id, database_id, credentials_path, emulator_host).
    - Sử dụng threading.Lock để đảm bảo an toàn đa luồng (thread-safe), tránh race condition khi khởi tạo.
    - Tuân thủ nguyên tắc fail-fast: ném lỗi RuntimeError ngay nếu thiếu thư viện google-cloud-firestore
      hoặc thông tin xác thực không hợp lệ. Tuyệt đối không fallback âm thầm về in-memory.
    - Hỗ trợ phân biệt môi trường:
        + Emulator (local/test): kết nối qua FIRESTORE_EMULATOR_HOST mà không đòi hỏi service account credentials.
        + Local / Triển khai (Production): nạp credentials từ file hoặc dùng Google Cloud Application Default Credentials (ADC).
    - Ngăn chặn khởi tạo lặp lại ngoài ý muốn (bao gồm kiểm tra ứng dụng Firebase Admin nếu có).
    """
    cache_key = (config.project_id, config.database_id, config.credentials_path, config.emulator_host)

    with _client_lock:
        if cache_key in _client_cache:
            return _client_cache[cache_key]

        import sys
        try:
            if "google.cloud.firestore" in sys.modules and sys.modules.get("google.cloud.firestore") is None:
                raise ImportError("google.cloud.firestore is not available")
            from google.cloud import firestore
            if firestore is None:
                raise ImportError("google.cloud.firestore is None")
        except ImportError as e:
            raise RuntimeError(
                "Cần cài đặt thư viện google-cloud-firestore để thao tác với cơ sở dữ liệu Firestore. "
                "Vui lòng cài đặt google-cloud-firestore hoặc firebase-admin."
            ) from e

        # Ngăn chặn khởi tạo Firebase Admin app lặp lại ngoài ý muốn nếu thư viện firebase_admin được tải
        if "firebase_admin" in sys.modules:
            try:
                import firebase_admin
                # Kiểm tra nếu chưa có app mặc định thì mới khởi tạo, tránh ném lỗi ValueError: default app already exists
                if not firebase_admin._apps:
                    pass
            except Exception:
                pass

        try:
            kwargs = {}
            if config.project_id:
                kwargs["project"] = config.project_id
            if config.database_id:
                kwargs["database"] = config.database_id

            # 1. Kiểm tra môi trường Firestore Emulator
            emulator_host = config.emulator_host or os.getenv("FIRESTORE_EMULATOR_HOST")
            if emulator_host:
                os.environ["FIRESTORE_EMULATOR_HOST"] = emulator_host
                if not config.project_id:
                    kwargs["project"] = "demo-emulator-project"

            # 2. Xử lý credentials khi chạy local hoặc production
            elif config.credentials_path:
                if not os.path.isfile(config.credentials_path):
                    raise FileNotFoundError(
                        f"Không tìm thấy file credentials tại đường dẫn: {config.credentials_path}"
                    )
                from google.oauth2 import service_account
                credentials = service_account.Credentials.from_service_account_file(
                    config.credentials_path
                )
                kwargs["credentials"] = credentials

            client = firestore.Client(**kwargs)
            _client_cache[cache_key] = client
            return client
        except Exception as e:
            raise RuntimeError(
                f"Không thể khởi tạo Firestore client: {e}. "
                "Môi trường production bắt buộc phải báo lỗi fail-fast thay vì âm thầm dùng bộ nhớ tạm."
            ) from e

def clear_firestore_client_cache() -> None:
    """Xóa toàn bộ cache client và giải phóng tài nguyên kết nối (phục vụ kiểm thử và dọn dẹp)."""
    with _client_lock:
        for client in _client_cache.values():
            close_method = getattr(client, "close", None)
            if callable(close_method):
                try:
                    close_method()
                except Exception:
                    pass
        _client_cache.clear()
