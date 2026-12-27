"""Dependency dùng chung cho các router: truy cập service và xác thực session qua cookie."""

from typing import Annotated, Optional

from fastapi import Depends, HTTPException, Request, Response

from src.application.chat_pipeline import ChatPipeline
from src.conversation.conversation_repository import ConversationRepository
from src.conversation.schemas import Session
from src.conversation.session_service import SessionService

from .concurrency import ConversationGuard


def get_pipeline(request: Request) -> ChatPipeline:
    return request.app.state.pipeline


def get_session_service(request: Request) -> SessionService:
    return request.app.state.session_service


def get_conversation_guard(request: Request) -> ConversationGuard:
    return request.app.state.conversation_guard


def limit_chat_rate(request: Request) -> None:
    """Chặn theo IP trước khi đụng tới session hay LLM. IP chỉ dùng chống lạm dụng, không phải danh tính."""
    request.app.state.chat_rate_limiter.check(request.client.host if request.client else "")


PipelineDep = Annotated[ChatPipeline, Depends(get_pipeline)]
SessionServiceDep = Annotated[SessionService, Depends(get_session_service)]
ConversationGuardDep = Annotated[ConversationGuard, Depends(get_conversation_guard)]


def get_conversation_repository(pipeline: PipelineDep) -> ConversationRepository:
    return pipeline.conv_repo


ConversationRepositoryDep = Annotated[ConversationRepository, Depends(get_conversation_repository)]


def optional_session(request: Request, response: Response, service: SessionServiceDep) -> Optional[Session]:
    """Session từ cookie, hoặc None nếu thiếu/không hợp lệ. Gia hạn cả session lẫn cookie."""
    session = service.authenticate(request.cookies.get(service.config.cookie_name))
    if session:
        response.set_cookie(**service.cookie_params(session))
    return session


OptionalSessionDep = Annotated[Optional[Session], Depends(optional_session)]


def require_session(session: OptionalSessionDep) -> Session:
    if session is None:
        raise HTTPException(401, "Phiên làm việc không tồn tại hoặc đã hết hạn.")
    return session


RequiredSessionDep = Annotated[Session, Depends(require_session)]
