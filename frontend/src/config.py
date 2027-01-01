import os

BACKEND_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

# Phải khớp backend/config.yaml (conversation.cookie_name, query_understanding.max_query_chars); có test kiểm tra.
COOKIE_NAME = "__Host-hcmus_session"
MAX_MESSAGE_CHARS = 4000
