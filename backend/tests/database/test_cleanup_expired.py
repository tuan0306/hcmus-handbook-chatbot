from unittest.mock import MagicMock

import pytest

from scripts import cleanup_expired
from src.conversation.config import ConversationConfig
from src.database.firestore.cleanup import FirestoreCleanupReport


@pytest.fixture
def run(monkeypatch):
    """Chạy lệnh dọn dẹp với các báo cáo cho trước, không chạm Firestore."""

    def _run(*reports, backend="firestore"):
        config = ConversationConfig.from_yaml().model_copy(
            update={"cleanup_batch_size": 2, "storage_backend": backend}
        )
        service = MagicMock()
        service.run_cleanup.side_effect = reports
        monkeypatch.setattr(cleanup_expired.ConversationConfig, "from_yaml", lambda: config)
        monkeypatch.setattr(cleanup_expired, "create_repositories", lambda _: (MagicMock(), MagicMock()))
        monkeypatch.setattr(cleanup_expired, "FirestoreCleanupService", lambda *_: service)
        return cleanup_expired.main(), service.run_cleanup.call_count

    return _run


def test_repeats_until_no_full_batch_remains(run):
    full = FirestoreCleanupReport(expired_sessions_found=2, sessions_deleted=2)

    assert run(full, FirestoreCleanupReport(expired_sessions_found=1, sessions_deleted=1)) == (0, 2)


def test_stops_with_error_code_instead_of_retrying_failed_batch_forever(run):
    failed = FirestoreCleanupReport(expired_sessions_found=2, sessions_deleted=1, errors=["x"])

    assert run(failed) == (1, 1)


def test_refuses_to_run_without_firestore(run):
    with pytest.raises(SystemExit, match="firestore"):
        run(backend="in_memory")
