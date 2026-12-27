from pathlib import Path
from typing import Literal, Optional, Union
import yaml
from pydantic import BaseModel, ConfigDict, Field


class ConversationConfig(BaseModel):
    """Cấu hình lưu trữ và chính sách retention cho hội thoại và session.

    Tuân thủ nguyên tắc Single Source of Truth (SSOT):
    - Toàn bộ giá trị cấu hình chuẩn được lưu trữ tại file config.yaml.
    - ConversationConfig chỉ xác thực và biểu diễn dữ liệu đã đọc từ file cấu hình.
    - Không cung cấp giá trị mặc định để tránh việc âm thầm thay thế khi thiếu tham số
      hoặc sai kiểu dữ liệu (fail-fast).
    """

    model_config = ConfigDict(extra="forbid")

    storage_backend: Literal["in_memory", "firestore"]
    retention_days: int = Field(gt=0)
    cleanup_batch_size: int = Field(gt=0)
    history_max_messages: int = Field(gt=0)
    history_max_chars: int = Field(gt=0)

    # Session cookie cấu hình
    cookie_name: str = Field(min_length=1)
    cookie_secure: bool
    cookie_httponly: bool
    cookie_samesite: Literal["lax", "strict", "none"]
    cookie_path: str = Field(min_length=1)

    # Cấu hình Firestore database
    firestore_project_id: Optional[str]
    firestore_database_id: str = Field(min_length=1)
    firestore_credentials_path: Optional[str]
    firestore_emulator_host: Optional[str]

    @classmethod
    def from_yaml(cls, config_path: Optional[Union[Path, str]] = None) -> "ConversationConfig":
        """Đọc và xác thực section 'conversation' từ config.yaml chuẩn.

        Tuân thủ nguyên tắc fail-fast: ném lỗi rõ ràng nếu file không tồn tại,
        thiếu section 'conversation', hoặc giá trị không hợp lệ. Tuyệt đối không
        âm thầm sử dụng giá trị mặc định.
        """
        if config_path is None:
            backend_yaml = Path(__file__).resolve().parents[2] / "config.yaml"
            if backend_yaml.is_file():
                config_path = backend_yaml
            else:
                config_path = Path(__file__).resolve().parents[3] / "config.yaml"
        else:
            config_path = Path(config_path)

        if not config_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file cấu hình tại: {config_path}")

        with config_path.open("r", encoding="utf-8") as f:
            raw_yaml = yaml.safe_load(f) or {}

        if not isinstance(raw_yaml, dict):
            raise TypeError(f"Nội dung file cấu hình {config_path} phải là một dictionary/mapping.")

        if "conversation" not in raw_yaml:
            raise KeyError(f"Thiếu section 'conversation' trong file cấu hình: {config_path}")

        conv_section = raw_yaml["conversation"]
        if not isinstance(conv_section, dict):
            raise TypeError(
                f"Section 'conversation' trong {config_path} phải là dictionary, nhận được: {type(conv_section).__name__}"
            )

        return cls(**conv_section)

