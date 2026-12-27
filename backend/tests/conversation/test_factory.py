import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from src.conversation.config import ConversationConfig
from src.conversation.factory import create_repositories
from src.conversation.in_memory_session_repository import InMemorySessionRepository
from src.conversation.in_memory_conversation_repository import InMemoryConversationRepository


def _make_config(**kwargs) -> ConversationConfig:
    data = {
        "storage_backend": "in_memory",
        "retention_days": 30,
        "cleanup_batch_size": 200,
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
    data.update(kwargs)
    return ConversationConfig(**data)


def test_create_repositories_in_memory():
    """Kiểm tra khởi tạo repository bộ nhớ RAM khi storage_backend là in_memory."""
    cfg = _make_config(storage_backend="in_memory")
    sess_repo, conv_repo = create_repositories(cfg)
    assert isinstance(sess_repo, InMemorySessionRepository)
    assert isinstance(conv_repo, InMemoryConversationRepository)


def test_create_repositories_firestore_passes_all_client_configs():
    """Kiểm tra firestore_project_id, firestore_database_id và firestore_credentials_path được truyền đúng vào client."""
    cfg = _make_config(
        storage_backend="firestore",
        firestore_project_id="my-gcp-project",
        firestore_database_id="custom-database",
        firestore_credentials_path="/path/to/credentials.json",
        firestore_emulator_host="localhost:8080",
        cleanup_batch_size=150,
    )

    mock_client = MagicMock()
    mock_get_client = MagicMock(return_value=mock_client)
    mock_sess_repo_cls = MagicMock()
    mock_conv_repo_cls = MagicMock()

    with patch("src.database.firestore.get_firestore_client", mock_get_client), \
         patch("src.database.firestore.FirestoreSessionRepository", mock_sess_repo_cls), \
         patch("src.database.firestore.FirestoreConversationRepository", mock_conv_repo_cls):

        sess_repo, conv_repo = create_repositories(cfg)

        # 1. Kiểm tra get_firestore_client được gọi với client config chứa đủ tham số
        assert mock_get_client.call_count == 1
        client_cfg = mock_get_client.call_args[0][0]
        assert client_cfg.project_id == "my-gcp-project"
        assert client_cfg.database_id == "custom-database"
        assert Path(client_cfg.credentials_path).as_posix().endswith("/path/to/credentials.json")
        assert client_cfg.emulator_host == "localhost:8080"

        # 2. Kiểm tra các repository được khởi tạo bằng db_client và batch_size tương ứng
        mock_sess_repo_cls.assert_called_once_with(mock_client)
        mock_conv_repo_cls.assert_called_once_with(mock_client, batch_size=150)


def test_create_repositories_unsupported_backend():
    """Kiểm tra việc từ chối backend không được hỗ trợ."""
    # ConversationConfig tự validate literal, nhưng nếu lách kiểu dữ liệu thì factory vẫn ném ValueError
    mock_cfg = MagicMock()
    mock_cfg.storage_backend = "unsupported_storage"
    with pytest.raises(ValueError, match="không được hỗ trợ"):
        create_repositories(mock_cfg)


def test_relative_credentials_path_is_resolved_from_backend_not_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _make_config(storage_backend="firestore", firestore_credentials_path="secrets/key.json")

    with patch("src.database.firestore.get_firestore_client") as get_client:
        create_repositories(cfg)

    expected = Path(__file__).resolve().parents[2] / "secrets" / "key.json"
    assert Path(get_client.call_args.args[0].credentials_path) == expected
