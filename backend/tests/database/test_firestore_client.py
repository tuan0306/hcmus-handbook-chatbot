import os
import sys
from unittest.mock import MagicMock, patch
import pytest
from src.database.firestore.client import (
    FirestoreClientConfig,
    get_firestore_client,
    clear_firestore_client_cache,
)

@pytest.fixture(autouse=True)
def clean_client_cache():
    """Tự động dọn cache client và khôi phục biến môi trường (client có ghi FIRESTORE_EMULATOR_HOST)."""
    clear_firestore_client_cache()
    with patch.dict(os.environ):
        yield
    clear_firestore_client_cache()

def test_firestore_client_config():
    """Kiểm tra mô hình cấu hình FirestoreClientConfig."""
    cfg = FirestoreClientConfig(
        project_id="test-proj",
        database_id="(default)",
        credentials_path=None
    )
    assert cfg.project_id == "test-proj"
    assert cfg.database_id == "(default)"

def test_get_firestore_client_missing_package():
    """Kiểm tra cơ chế fail-fast khi thiếu thư viện google-cloud-firestore."""
    cfg = FirestoreClientConfig(project_id="test-proj")
    with patch.dict(sys.modules, {"google.cloud.firestore": None}):
        with pytest.raises(RuntimeError, match="google-cloud-firestore"):
            get_firestore_client(cfg)

def test_get_firestore_client_fail_fast_on_invalid_credentials():
    """Kiểm tra cơ chế fail-fast khi đường dẫn credentials không hợp lệ."""
    mock_firestore = MagicMock()
    mock_firestore.Client.side_effect = Exception("File thông tin xác thực không hợp lệ")
    with patch.dict(sys.modules, {"google.cloud.firestore": mock_firestore, "google.cloud": MagicMock()}):
        cfg = FirestoreClientConfig(
            project_id="test-proj",
            credentials_path="non_existent_credentials_path_12345.json"
        )
        with pytest.raises(RuntimeError, match="Không thể khởi tạo Firestore client"):
            get_firestore_client(cfg)

def test_get_firestore_client_singleton_cache():
    """Kiểm tra cơ chế singleton cache có khóa theo cấu hình."""
    mock_firestore = MagicMock()
    mock_instance = MagicMock()
    mock_firestore.Client.return_value = mock_instance

    mock_cloud = MagicMock()
    mock_cloud.firestore = mock_firestore
    with patch.dict(sys.modules, {"google.cloud": mock_cloud, "google.cloud.firestore": mock_firestore}):
        cfg = FirestoreClientConfig(project_id="proj-cached", database_id="(default)")
        
        # Lần gọi đầu tiên: tạo client mới
        c1 = get_firestore_client(cfg)
        assert c1 == mock_instance
        assert mock_firestore.Client.call_count == 1

        # Lần gọi thứ hai với cùng cấu hình: trả về client từ cache, không tạo mới
        c2 = get_firestore_client(cfg)
        assert c2 == mock_instance
        assert mock_firestore.Client.call_count == 1

        # Xóa cache và gọi lại: tạo client mới
        clear_firestore_client_cache()
        c3 = get_firestore_client(cfg)
        assert c3 == mock_instance
        assert mock_firestore.Client.call_count == 2


def test_get_firestore_client_passes_parameters():
    """Kiểm tra project_id, database_id và credentials được truyền chính xác vào firestore.Client."""
    mock_firestore = MagicMock()
    mock_creds_cls = MagicMock()
    mock_creds_instance = MagicMock()
    mock_creds_cls.from_service_account_file.return_value = mock_creds_instance

    mock_cloud = MagicMock()
    mock_cloud.firestore = mock_firestore
    mock_oauth2 = MagicMock()
    mock_oauth2.service_account.Credentials = mock_creds_cls

    with patch("os.path.isfile", return_value=True), patch.dict(
        sys.modules,
        {
            "google.cloud": mock_cloud,
            "google.cloud.firestore": mock_firestore,
            "google.oauth2": mock_oauth2,
            "google.oauth2.service_account": mock_oauth2.service_account,
        },
    ):
        cfg = FirestoreClientConfig(
            project_id="my-proj",
            database_id="my-custom-db",
            credentials_path="dummy_credentials.json",
        )
        get_firestore_client(cfg)

        mock_creds_cls.from_service_account_file.assert_called_once_with("dummy_credentials.json")
        mock_firestore.Client.assert_called_once_with(
            project="my-proj",
            database="my-custom-db",
            credentials=mock_creds_instance,
        )


def test_get_firestore_client_emulator_mode():
    """Kiểm tra cấu hình môi trường Firestore Emulator không đòi hỏi credentials file."""
    mock_firestore = MagicMock()
    mock_instance = MagicMock()
    mock_firestore.Client.return_value = mock_instance

    mock_cloud = MagicMock()
    mock_cloud.firestore = mock_firestore

    with patch.dict(
        sys.modules,
        {
            "google.cloud": mock_cloud,
            "google.cloud.firestore": mock_firestore,
        },
    ):
        cfg = FirestoreClientConfig(
            project_id="emu-proj",
            database_id="(default)",
            emulator_host="127.0.0.1:8080",
        )
        client = get_firestore_client(cfg)
        assert client == mock_instance
        assert os.environ.get("FIRESTORE_EMULATOR_HOST") == "127.0.0.1:8080"
        mock_firestore.Client.assert_called_once_with(
            project="emu-proj",
            database="(default)",
        )


