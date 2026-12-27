from typing import List

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from src.application.chat_pipeline import ChatPipeline
from src.application.schemas import ApplicationResult

from ..dependencies import (
    ConversationGuardDep,
    ConversationRepositoryDep,
    OptionalSessionDep,
    PipelineDep,
    SessionServiceDep,
    limit_chat_rate,
    require_session,
)
from ..schemas import ChatRequest, ChatResponse, Source

router = APIRouter(tags=["chat"])

TITLE_MAX_CHARS = 80


@router.post("/chat", dependencies=[Depends(limit_chat_rate)])
def chat(
    body: ChatRequest,
    request: Request,
    response: Response,
    session: OptionalSessionDep,
    service: SessionServiceDep,
    pipeline: PipelineDep,
    conversations: ConversationRepositoryDep,
    guard: ConversationGuardDep,
) -> ChatResponse:
    """Gửi câu hỏi. Không có conversation_id thì tạo hội thoại mới, và tạo session nếu chưa có."""
    max_chars = pipeline.qu_processor.config.max_query_chars
    if len(body.message) > max_chars:
        raise HTTPException(422, f"Tin nhắn vượt quá {max_chars} ký tự.")

    if body.conversation_id is None:
        if session is None:
            session = service.create_session()
            request.state.new_session_cookie = service.cookie_params(session)
            response.set_cookie(**request.state.new_session_cookie)
        conversation_id = conversations.create_conversation(
            session.session_id, title=body.message[:TITLE_MAX_CHARS]
        )
    else:
        session = require_session(session)
        conversation_id = str(body.conversation_id)
        if conversations.get_recent_messages(conversation_id, 0, session.session_id) is None:
            raise HTTPException(404, "Không tìm thấy cuộc hội thoại.")

    with guard.hold(conversation_id):
        result = pipeline.handle_query(body.message, conversation_id, session.session_id)

    return ChatResponse(
        conversation_id=conversation_id,
        answer=result.answer,
        status=result.generation.status,
        sources=_sources_of(result, pipeline),
    )


def _sources_of(result: ApplicationResult, pipeline: ChatPipeline) -> List[Source]:
    """Các điều khoản đã đưa vào ngữ cảnh của câu trả lời, bỏ trùng và giữ thứ tự."""
    index = pipeline.context_assembler.hierarchy_index
    if result.context is None or result.generation.status != "success" or index is None:
        return []
    # Prompt đặt câu này trong ngoặc kép nên LLM đôi khi chép luôn cả dấu ngoặc.
    if result.answer.strip(' \n"') == pipeline.answer_generator.config.no_info_answer:
        return []
    sources: List[Source] = []
    for entry in filter(None, map(index.get_entry, result.context.chunk_ids)):
        source = Source(
            title=entry.doc_title, article=entry.article, clause=entry.clause, pages=list(entry.page_numbers)
        )
        if source not in sources:
            sources.append(source)
    return sources
