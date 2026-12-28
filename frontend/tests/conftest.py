import itertools
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[2] / "backend"

with socket.socket() as probe:
    probe.bind(("127.0.0.1", 0))
    PORT = probe.getsockname()[1]
# Đặt trước khi import src.config, vì cấu hình được đọc một lần lúc import.
os.environ["BACKEND_URL"] = f"http://127.0.0.1:{PORT}"

_ips = itertools.count(1)


@pytest.fixture(scope="session", autouse=True)
def backend():
    process = subprocess.Popen(
        [sys.executable, str(Path(__file__).with_name("fake_backend.py")), str(PORT)], cwd=BACKEND_ROOT
    )
    try:
        for _ in range(300):
            if process.poll() is not None:
                pytest.fail("Backend giả lập không khởi động được")
            try:
                httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=1)
                break
            except httpx.TransportError:
                time.sleep(0.2)
        else:
            pytest.fail("Backend giả lập không phản hồi")
        yield
    finally:
        process.terminate()
        process.wait(10)


@pytest.fixture
def new_ip():
    """IP khác nhau cho mỗi người dùng, để các test không dùng chung hạn mức câu hỏi."""
    return lambda: f"203.0.113.{next(_ips)}"


@pytest.fixture
def new_client(new_ip):
    from src.api_client import BackendClient

    return lambda token=None, ip=None: BackendClient(token, ip or new_ip())
