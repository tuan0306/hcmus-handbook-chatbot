"""Xóa session hết hạn cùng hội thoại của chúng trong Firestore.

Chạy định kỳ (ví dụ mỗi ngày bằng cron hoặc Task Scheduler) từ backend/:
..\\venv\\Scripts\\python.exe scripts\\cleanup_expired.py
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.conversation import ConversationConfig, create_repositories
from src.database.firestore import FirestoreCleanupService


def main() -> int:
    config = ConversationConfig.from_yaml()
    if config.storage_backend != "firestore":
        raise SystemExit("Chỉ cần dọn dẹp khi storage_backend là firestore.")
    service = FirestoreCleanupService(*create_repositories(config), config)
    while True:
        report = service.run_cleanup()
        print(
            f"Xóa {report.sessions_deleted}/{report.expired_sessions_found} session, "
            f"{report.conversations_deleted} hội thoại, {len(report.errors)} lỗi."
        )
        if report.errors:
            return 1
        if report.expired_sessions_found < config.cleanup_batch_size:
            return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
