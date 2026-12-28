"""Trao cookie phiên của backend cho trình duyệt.

Backend trả Set-Cookie cho server Streamlit, còn trình duyệt chỉ nói chuyện với Streamlit qua WebSocket nên
không nhận được cookie. Trang gửi một mã dùng một lần tới route bên dưới để đổi lấy đúng header đó: cookie
giữ nguyên HttpOnly và token không bao giờ xuất hiện trong HTML hay JavaScript.
"""

import secrets
import time
from threading import Lock

from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

PATH = "/session/cookie"
# Header tự đặt buộc trình duyệt hỏi preflight, nên trang web khác không thể gài cookie của họ cho người dùng.
CODE_HEADER = "X-Session-Code"
CODE_TTL_SECONDS = 600

# shortcut: mã nằm trong bộ nhớ tiến trình, chuyển sang kho dùng chung khi chạy nhiều worker.
_pending: dict[str, tuple[float, str]] = {}
_lock = Lock()


def issue_code(set_cookie: str) -> str:
    code = secrets.token_urlsafe(32)
    now = time.monotonic()
    with _lock:
        for old in [c for c, (expires_at, _) in _pending.items() if expires_at < now]:
            del _pending[old]
        _pending[code] = (now + CODE_TTL_SECONDS, set_cookie)
    return code


def is_pending(code: str) -> bool:
    return code in _pending


async def _hand_over(request: Request) -> Response:
    with _lock:
        expires_at, set_cookie = _pending.pop(request.headers.get(CODE_HEADER, ""), (0.0, ""))
    if expires_at < time.monotonic():
        return Response(status_code=404)
    return Response(status_code=204, headers={"Set-Cookie": set_cookie, "Cache-Control": "no-store"})


route = Route(PATH, _hand_over, methods=["POST"])
