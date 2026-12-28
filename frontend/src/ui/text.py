import re
from typing import Any

_MARKDOWN_SYMBOLS = re.compile(r"([\\`*_{}\[\]()<>#+\-.!|~$:])")


def escape_markdown(text: str) -> str:
    """Hiển thị nguyên văn, kể cả cú pháp riêng của Streamlit như :red[...] và $...$."""
    return _MARKDOWN_SYMBOLS.sub(r"\\\1", " ".join(text.split()))


def describe_source(source: dict[str, Any]) -> str:
    """Ví dụ: QUY CHẾ ĐÀO TẠO › Điều 5: Hình thức đào tạo › Khoản 1 › trang 66."""
    clause = (source["clause"] or "").rstrip(".")
    parts = [
        source["title"],
        source["article"],
        f"Khoản {clause}" if clause[:1].isdigit() else clause,
        f"trang {', '.join(map(str, source['pages']))}" if source["pages"] else None,
    ]
    return " › ".join(filter(None, parts))
