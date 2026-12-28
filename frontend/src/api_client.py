"""Gọi HTTP API của backend thay cho trình duyệt của một người dùng."""

import re
from http.cookiejar import CookieJar, DefaultCookiePolicy
from http.cookies import SimpleCookie
from typing import Any, Optional
from uuid import UUID

import httpx

from .config import BACKEND_URL, COOKIE_NAME

# Backend có thể chờ dịch vụ embedding khởi động nguội tới 120 giây, cộng hai lượt gọi LLM có thử lại.
CHAT_TIMEOUT_SECONDS = 240
_TIMEOUT_SECONDS = 15
_CONNECT_TIMEOUT_SECONDS = 5

# Mọi người dùng chung connection pool, nên client không được tự giữ cookie phiên của bất kỳ ai.
_http = httpx.Client(
    cookies=CookieJar(DefaultCookiePolicy(allowed_domains=[])),
    limits=httpx.Limits(max_connections=None, max_keepalive_connections=20),
)


class BackendError(Exception):
    """Lỗi có thông báo hiển thị được cho người dùng. status là None khi không nhận được phản hồi."""

    def __init__(self, status: Optional[int], message: str) -> None:
        super().__init__(message)
        self.status = status


class BackendClient:
    """Giữ session token của một người dùng. Token là bí mật: không ghi log, không đưa vào HTML hay URL."""

    def __init__(self, token: Optional[str], ip: Optional[str]) -> None:
        self.token = token if token and re.fullmatch(r"[A-Za-z0-9_-]+", token) else None
        # Header Set-Cookie gần nhất của backend, để chuyển nguyên vẹn cho trình duyệt.
        self.set_cookie: Optional[str] = None
        self._ip = ip

    def ask(self, message: str, conversation_id: Optional[str]) -> dict[str, Any]:
        """Không tự gửi lại khi lỗi: backend chưa chống trùng nên câu hỏi sẽ bị hỏi hai lần."""
        body = {"message": message, "conversation_id": conversation_id}
        return self._request("POST", "/api/chat", timeout=CHAT_TIMEOUT_SECONDS, json=body).json()

    def list_conversations(self) -> list[dict[str, Any]]:
        return self._request("GET", "/api/conversations", params={"limit": 100}).json()

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        path = f"{_conversation_path(conversation_id)}/messages"
        return self._request("GET", path, params={"limit": 200}).json()

    def delete_conversation(self, conversation_id: str) -> None:
        self._request("DELETE", _conversation_path(conversation_id))

    def _request(self, method: str, path: str, timeout: float = _TIMEOUT_SECONDS, **kwargs: Any) -> httpx.Response:
        headers = {}
        if self.token:
            headers["Cookie"] = f"{COOKIE_NAME}={self.token}"
        if self._ip:
            # Backend giới hạn câu hỏi theo IP; thiếu header này mọi người dùng chung một hạn mức.
            headers["X-Forwarded-For"] = self._ip
        try:
            response = _http.request(
                method,
                BACKEND_URL + path,
                headers=headers,
                timeout=httpx.Timeout(timeout, connect=_CONNECT_TIMEOUT_SECONDS),
                **kwargs,
            )
        except httpx.ReadTimeout:
            raise BackendError(None, "Hệ thống phản hồi quá lâu. Vui lòng tải lại sau ít phút.") from None
        except httpx.TransportError:
            raise BackendError(None, "Không kết nối được tới hệ thống. Vui lòng thử lại sau.") from None

        # Kể cả phản hồi lỗi 500 cũng có thể mang session mới.
        self._remember_session(response)
        if response.is_error:
            raise BackendError(response.status_code, _error_message(response))
        return response

    def _remember_session(self, response: httpx.Response) -> None:
        header = response.headers.get("set-cookie")
        if header and COOKIE_NAME in (cookie := SimpleCookie(header)):
            self.token, self.set_cookie = cookie[COOKIE_NAME].value, header
        elif response.status_code == 401:
            self.token = self.set_cookie = None


def _conversation_path(conversation_id: str) -> str:
    """ID có thể đến từ URL người dùng gõ, nên phải là UUID trước khi ghép vào đường dẫn."""
    try:
        return f"/api/conversations/{UUID(conversation_id)}"
    except ValueError:
        raise BackendError(404, "Không tìm thấy cuộc hội thoại.") from None


def _error_message(response: httpx.Response) -> str:
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        detail = None
    if not isinstance(detail, str):
        detail = "Hệ thống gặp lỗi, vui lòng thử lại sau."
    if retry_after := response.headers.get("retry-after"):
        detail += f" (chờ khoảng {retry_after} giây)"
    return detail
