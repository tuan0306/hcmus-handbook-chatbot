import logging
import traceback

from fastapi import Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


async def hide_unexpected_errors(request: Request, call_next):
    """Middleware trả lỗi 500 chung chung cho mọi exception chưa được xử lý.

    Lỗi Firestore chứa đường dẫn sessions/<token>, nên chỉ log loại lỗi và vị trí code.
    """
    try:
        return await call_next(request)
    except Exception as exc:
        logger.error(
            "%s %s: %s\n%s",
            request.method,
            request.url.path,
            type(exc).__name__,
            "".join(traceback.format_tb(exc.__traceback__)),
        )
        return JSONResponse({"detail": "Hệ thống gặp lỗi, vui lòng thử lại sau."}, status_code=500)
