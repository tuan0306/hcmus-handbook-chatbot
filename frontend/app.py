"""Ứng dụng ASGI của giao diện. Chạy từ frontend/: ..\\venv\\Scripts\\python.exe -m uvicorn app:app --port 8501

Chỉ chạy một worker: phiên Streamlit và mã trao cookie nằm trong bộ nhớ tiến trình.
"""

import streamlit as st
from starlette.middleware import Middleware

from src import idle, session_cookie
from src.security_headers import SecurityHeadersMiddleware
from src.ui.main import main, show_unexpected_error

app = st.App(
    main,
    routes=[session_cookie.route, idle.route],
    middleware=[Middleware(SecurityHeadersMiddleware)],
    on_script_error=show_unexpected_error,
)
