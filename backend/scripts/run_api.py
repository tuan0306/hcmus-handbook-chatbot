import sys
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from src.api import create_app
from src.application.bootstrap import build_chat_pipeline, load_app_config
from src.conversation import ConversationConfig, SessionService, create_repositories

load_dotenv(BACKEND_ROOT / ".env")


def main():
    app_config = load_app_config()
    conversation_config = ConversationConfig(**app_config["conversation"])
    session_repo, conversation_repo = create_repositories(conversation_config)
    app = create_app(
        build_chat_pipeline(app_config, conversation_repo),
        SessionService(session_repo, conversation_config),
    )
    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
