from typing import List

from .schemas import Message


def trim_history(messages: List[Message], max_chars: int) -> List[Message]:
    """Giữ các tin gần nhất trong giới hạn ký tự; tin chạm giới hạn được cắt ngắn chứ không bỏ hẳn."""
    kept: List[Message] = []
    remaining = max_chars
    for message in reversed(messages):
        if remaining <= 0:
            break
        content = message.content[:remaining]
        kept.insert(0, message.model_copy(update={"content": content}))
        remaining -= len(content)
    return kept
