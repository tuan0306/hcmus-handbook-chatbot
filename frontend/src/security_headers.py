"""Header bảo mật cho mọi phản hồi HTTP."""

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_HEADERS = {
    # Không cho web khác nhúng trang này để lừa người dùng bấm nhầm.
    "Content-Security-Policy": "frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    # URL chứa mã cuộc trò chuyện, không gửi nó sang trang khác khi người dùng bấm link.
    "Referrer-Policy": "same-origin",
    # Trình duyệt bỏ qua header này khi chạy http trên localhost.
    "Strict-Transport-Security": "max-age=31536000",
}


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).update(_HEADERS)
            await send(message)

        await self.app(scope, receive, send_with_headers)
