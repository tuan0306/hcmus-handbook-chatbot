from typing import Annotated, List
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query

from ..dependencies import ConversationGuardDep, ConversationRepositoryDep, RequiredSessionDep
from ..schemas import ConversationSummary, MessageItem

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.get("")
def list_conversations(
    session: RequiredSessionDep,
    conversations: ConversationRepositoryDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> List[ConversationSummary]:
    return [
        ConversationSummary(conversation_id=c.conversation_id, title=c.title, last_message_at=c.last_message_at)
        for c in conversations.list_conversations(session.session_id, limit)
    ]


@router.get("/{conversation_id}/messages")
def get_messages(
    conversation_id: UUID,
    session: RequiredSessionDep,
    conversations: ConversationRepositoryDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> List[MessageItem]:
    """Trả về 'limit' tin nhắn gần nhất, cũ trước mới sau."""
    messages = conversations.get_recent_messages(str(conversation_id), limit, session.session_id)
    if messages is None:
        raise HTTPException(404, "Không tìm thấy cuộc hội thoại.")
    return [
        MessageItem(role=m.role, content=m.content, created_at=m.created_at, sources=m.sources) for m in messages
    ]


@router.delete("/{conversation_id}", status_code=204)
def delete_conversation(
    conversation_id: UUID,
    session: RequiredSessionDep,
    conversations: ConversationRepositoryDep,
    guard: ConversationGuardDep,
) -> None:
    """Trả 409 khi hội thoại đang chờ câu trả lời, vì câu trả lời đó sẽ không còn chỗ để lưu."""
    with guard.hold(str(conversation_id)):
        conversations.delete_conversation(str(conversation_id), session.session_id)
