"""Khởi động API server. Chạy từ backend/: ..\\venv\\Scripts\\python.exe main.py"""

import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

from src.api import create_app
from src.application.bootstrap import build_chat_pipeline, load_app_config
from src.conversation import ConversationConfig, SessionService, create_repositories

load_dotenv(Path(__file__).resolve().parent / ".env")


def main():
    app_config = load_app_config()
    conversation_config = ConversationConfig(**app_config["conversation"])
    session_repo, conversation_repo = create_repositories(conversation_config)
    app = create_app(
        build_chat_pipeline(app_config, conversation_repo),
        SessionService(session_repo, conversation_config),
        chat_requests_per_minute=app_config["api"]["chat_requests_per_minute"],
    )
    uvicorn.run(app, host=os.environ.get("API_HOST", "127.0.0.1"), port=8000)


if __name__ == "__main__":
    main()
