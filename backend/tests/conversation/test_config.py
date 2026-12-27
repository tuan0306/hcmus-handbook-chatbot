import tempfile
from pathlib import Path
import pytest
import yaml
from pydantic import ValidationError
from src.conversation.config import ConversationConfig


def _valid_config_data() -> dict:
    return {
        "storage_backend": "in_memory",
        "retention_days": 30,
        "cleanup_batch_size": 200,
        "history_max_messages": 6,
        "history_max_chars": 3000,
        "cookie_name": "hcmus_session",
        "cookie_secure": False,
        "cookie_httponly": True,
        "cookie_samesite": "lax",
        "cookie_path": "/",
        "firestore_project_id": None,
        "firestore_database_id": "(default)",
        "firestore_credentials_path": None,
        "firestore_emulator_host": None,
    }


def test_conversation_config_from_canonical_yaml():
    """Kiểm tra config.yaml là nguồn cấu hình chuẩn và ConversationConfig ánh xạ chính xác."""
    cfg = ConversationConfig.from_yaml()
    assert cfg.storage_backend == "in_memory"
    assert cfg.retention_days == 30
    assert cfg.cleanup_batch_size == 200
    assert cfg.history_max_messages == 6
    assert cfg.history_max_chars == 3000
    assert cfg.cookie_name == "hcmus_session"
    assert cfg.cookie_secure is False
    assert cfg.cookie_httponly is True
    assert cfg.cookie_samesite == "lax"
    assert cfg.cookie_path == "/"
    assert cfg.firestore_project_id == "hcmus-handbook-chatbot"
    assert cfg.firestore_database_id == "(default)"
    assert cfg.firestore_credentials_path == "secrets/hcmus-handbook-chatbot.json"
    assert cfg.firestore_emulator_host is None


def test_conversation_config_no_silent_defaults_on_missing_fields():
    """Bảo đảm ConversationConfig không âm thầm dùng giá trị mặc định khi thiếu trường."""
    # 1. Gọi không tham số phải báo lỗi thiếu các trường bắt buộc
    with pytest.raises(ValidationError) as exc_info:
        ConversationConfig()  # type: ignore
    errors = {e["loc"][0] for e in exc_info.value.errors()}
    assert "retention_days" in errors
    assert "cleanup_batch_size" in errors
    assert "storage_backend" in errors
    assert "firestore_database_id" in errors

    # 2. Thiếu từng trường cụ thể cũng phải báo lỗi rõ ràng
    for missing_field in [
        "retention_days",
        "cleanup_batch_size",
        "firestore_database_id",
        "storage_backend",
        "history_max_messages",
        "history_max_chars",
    ]:
        data = _valid_config_data()
        del data[missing_field]
        with pytest.raises(ValidationError) as exc_sub:
            ConversationConfig(**data)
        assert any(e["loc"][0] == missing_field for e in exc_sub.value.errors())


def test_conversation_config_rejects_invalid_types_and_constraints():
    """Kiểm tra việc từ chối các giá trị sai kiểu hoặc vi phạm ràng buộc."""
    # Số nguyên không dương
    data_bad_retention = _valid_config_data()
    data_bad_retention["retention_days"] = 0
    with pytest.raises(ValidationError):
        ConversationConfig(**data_bad_retention)

    data_bad_batch = _valid_config_data()
    data_bad_batch["cleanup_batch_size"] = -5
    with pytest.raises(ValidationError):
        ConversationConfig(**data_bad_batch)

    data_bad_msg = _valid_config_data()
    data_bad_msg["history_max_messages"] = 0
    with pytest.raises(ValidationError):
        ConversationConfig(**data_bad_msg)

    # Sai kiểu dữ liệu (chuỗi thay vì số)
    data_wrong_type = _valid_config_data()
    data_wrong_type["cleanup_batch_size"] = "invalid_number"
    with pytest.raises(ValidationError):
        ConversationConfig(**data_wrong_type)

    # storage_backend không hợp lệ
    data_bad_backend = _valid_config_data()
    data_bad_backend["storage_backend"] = "redis"
    with pytest.raises(ValidationError):
        ConversationConfig(**data_bad_backend)

    # cookie_samesite không hợp lệ
    data_bad_samesite = _valid_config_data()
    data_bad_samesite["cookie_samesite"] = "invalid_samesite"
    with pytest.raises(ValidationError):
        ConversationConfig(**data_bad_samesite)

    # firestore_database_id rỗng
    data_empty_db = _valid_config_data()
    data_empty_db["firestore_database_id"] = ""
    with pytest.raises(ValidationError):
        ConversationConfig(**data_empty_db)


def test_conversation_config_forbids_extra_fields():
    """Kiểm tra không cho phép các trường thừa (extra='forbid') để tránh cấu hình sai tên."""
    data = _valid_config_data()
    data["unknown_key"] = 123
    with pytest.raises(ValidationError):
        ConversationConfig(**data)


def test_conversation_config_from_yaml_errors():
    """Kiểm tra các kịch bản lỗi khi đọc YAML: file không tồn tại, thiếu section, sai định dạng."""
    with pytest.raises(FileNotFoundError):
        ConversationConfig.from_yaml("non_existent_file_path_12345.yaml")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "config.yaml"

        # File không có section conversation
        tmp_path.write_text("llm: {}\n", encoding="utf-8")
        with pytest.raises(KeyError, match="conversation"):
            ConversationConfig.from_yaml(tmp_path)

        # Section conversation không phải dictionary
        tmp_path.write_text("conversation: 'not-a-dict'\n", encoding="utf-8")
        with pytest.raises(TypeError, match="dictionary"):
            ConversationConfig.from_yaml(tmp_path)
