"""Dịch vụ embedding câu hỏi trên Modal.

Chạy từ backend/:
    ..\\venv\\Scripts\\modal.exe deploy scripts\\modal_embedding.py
"""

import sys
from pathlib import Path
from typing import Annotated

import modal
from pydantic import BaseModel, Field, StringConstraints

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if modal.is_local():
    sys.path.insert(0, str(BACKEND_ROOT))

from src.embeddings.embeddings import SentenceTransformerEmbeddingAdapter
from src.embeddings.locked_spec import LOCKED_MODEL, LOCKED_REVISION, locked_embedding_spec

CPU_CORES = 2

image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_pip_install("torch==2.14.0", index_url="https://download.pytorch.org/whl/cpu")
    .uv_pip_install(
        "sentence-transformers==6.0.1", "transformers==5.16.1", "numpy==2.5.1", "pydantic==2.13.4", "fastapi==0.168.5"
    )
    # Tải model ngay khi build, để container không phải tải lại 2,3 GB mỗi lần khởi động.
    .run_commands(
        "python -c \"from huggingface_hub import snapshot_download; "
        f"snapshot_download('{LOCKED_MODEL}', revision='{LOCKED_REVISION}', ignore_patterns=['onnx/*'])\""
    )
    .env({"HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": str(CPU_CORES)})
    .add_local_python_source("src")
)
app = modal.App("hcmus-handbook-embedding", image=image)


class EmbedRequest(BaseModel):
    texts: Annotated[list[Annotated[str, StringConstraints(min_length=1, max_length=8000)]], Field(min_length=1, max_length=16)]


# max_containers=1 để chặn trần chi phí; scaledown_window giữ container ấm giữa các câu hỏi liên tiếp.
@app.cls(cpu=CPU_CORES, memory=4096, max_containers=1, scaledown_window=300, enable_memory_snapshot=True)
class QueryEmbedding:
    @modal.enter(snap=True)
    def load(self) -> None:
        self.adapter = SentenceTransformerEmbeddingAdapter(spec=locked_embedding_spec(), device="cpu")
        self.adapter.encode_queries(["khởi động"])

    @modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
    def embed(self, body: EmbedRequest) -> dict:
        batch = self.adapter.encode_queries(body.texts)
        return {
            "fingerprint": self.adapter.spec.fingerprint,
            "vectors": batch.vectors.tolist(),
            "truncated_text_count": batch.stats.truncated_text_count,
        }
