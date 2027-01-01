from datetime import datetime, timedelta, timezone

import pytest

from src.conversation.config import ConversationConfig
from src.conversation.in_memory_session_repository import InMemorySessionRepository
from src.conversation.session_repository import mask_session_id
from src.conversation.session_service import SessionService


def _make_config(**overrides) -> ConversationConfig:
    return ConversationConfig.from_yaml().model_copy(update=overrides)


@pytest.fixture
def repo() -> InMemorySessionRepository:
    return InMemorySessionRepository()


@pytest.fixture
def service(repo) -> SessionService:
    return SessionService(repo, _make_config(cookie_secure=True))


def test_create_session_stores_active_session_for_retention_period(service, repo):
    session = service.create_session()

    assert repo.get_session(session.session_id) == session
    assert session.status == "active"
    remaining = session.expires_at - datetime.now(timezone.utc)
    assert timedelta(days=29, hours=23) < remaining <= timedelta(days=30)


def test_create_session_generates_unique_256_bit_tokens(service):
    tokens = {service.create_session().session_id for _ in range(50)}

    assert len(tokens) == 50
    # 32 byte ngẫu nhiên mã hóa base64url không padding luôn dài 43 ký tự.
    assert all(len(token) == 43 for token in tokens)


def test_authenticate_accepts_valid_token_and_extends_expiry(service, repo):
    token = service.create_session().session_id
    near_expiry = datetime.now(timezone.utc) + timedelta(hours=1)
    repo.touch_session(token, near_expiry)

    session = service.authenticate(token)

    assert session.session_id == token
    assert session.expires_at > near_expiry + timedelta(days=29)


def test_authenticate_does_not_rewrite_recently_extended_session(service, repo, monkeypatch):
    """Giao diện gọi nhiều API cùng lúc; ghi mỗi lần sẽ tranh chấp cùng một document Firestore."""
    session = service.create_session()
    monkeypatch.setattr(repo, "touch_session", lambda *_: pytest.fail("không được ghi lại session"))

    assert service.authenticate(session.session_id) == session


@pytest.mark.parametrize("token", [None, "", "A" * 43])
def test_authenticate_rejects_missing_or_unknown_token(service, token):
    assert service.authenticate(token) is None


def test_authenticate_rejects_expired_session(service, repo):
    session = service.create_session()
    past = datetime.now(timezone.utc) - timedelta(seconds=1)
    repo._sessions[session.session_id] = session.model_copy(update={"expires_at": past})

    assert service.authenticate(session.session_id) is None


def test_authenticate_rejects_revoked_session(service, repo):
    token = service.create_session().session_id
    repo.revoke_session(token)

    assert service.authenticate(token) is None


@pytest.mark.parametrize("token", ["victim/conversations/c1", "local_user", "A" * 43 + "\n"])
def test_authenticate_rejects_malformed_token_even_if_id_exists(service, repo, token):
    """Token là input từ client và thành document ID Firestore, nên phải lọc trước khi truy vấn."""
    repo.create_session(token, datetime.now(timezone.utc) + timedelta(days=1))

    assert service.authenticate(token) is None


def test_cookie_params_follow_config(service):
    session = service.create_session()

    assert service.cookie_params(session) == {
        "key": "__Host-hcmus_session",
        "value": session.session_id,
        "max_age": 30 * 24 * 60 * 60,
        "path": "/",
        "secure": True,
        "httponly": True,
        "samesite": "lax",
    }


@pytest.mark.parametrize("app_env", [None, "production"])
def test_rejects_insecure_cookie_outside_development(repo, monkeypatch, app_env):
    monkeypatch.delenv("APP_ENV", raising=False)
    if app_env:
        monkeypatch.setenv("APP_ENV", app_env)

    with pytest.raises(ValueError, match="cookie_secure"):
        SessionService(repo, _make_config(cookie_secure=False))


def test_shipped_config_starts_in_production(repo, monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")

    SessionService(repo, ConversationConfig.from_yaml())


def test_allows_insecure_cookie_in_development(repo, monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")

    service = SessionService(repo, _make_config(cookie_secure=False))

    assert service.cookie_params(service.create_session())["secure"] is False


def test_rejects_cookie_readable_by_javascript(repo):
    with pytest.raises(ValueError, match="cookie_httponly"):
        SessionService(repo, _make_config(cookie_secure=True, cookie_httponly=False))


def test_mask_session_id_is_stable_and_hides_token(service):
    token, other = service.create_session().session_id, service.create_session().session_id

    masked = mask_session_id(token)

    assert masked == mask_session_id(token)
    assert masked != mask_session_id(other)
    assert not any(token[i:i + 6] in masked for i in range(len(token) - 5))


def test_in_memory_duplicate_session_error_does_not_leak_token(service, repo):
    session = service.create_session()

    with pytest.raises(ValueError, match="Session đã tồn tại") as exc_info:
        repo.create_session(session.session_id, session.expires_at)

    assert session.session_id not in str(exc_info.value)
