from fastapi import FastAPI

from src.application.chat_pipeline import ChatPipeline
from src.conversation.session_service import SessionService

from .concurrency import ConversationGuard, RateLimiter
from .errors import hide_unexpected_errors
from .routers import chat, conversations, health


def create_app(
    pipeline: ChatPipeline, session_service: SessionService, chat_requests_per_minute: int
) -> FastAPI:
    """Ghép API từ các dependency đã khởi tạo sẵn (xem main.py)."""
    app = FastAPI(title="HCMUS Handbook Chatbot")
    app.state.pipeline = pipeline
    app.state.session_service = session_service
    app.state.conversation_guard = ConversationGuard()
    app.state.chat_rate_limiter = RateLimiter(chat_requests_per_minute)

    app.middleware("http")(hide_unexpected_errors)
    app.include_router(health.router)
    app.include_router(chat.router, prefix="/api")
    app.include_router(conversations.router, prefix="/api")
    return app
