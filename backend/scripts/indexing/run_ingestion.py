from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Iterable, Optional


BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


from src.ingestion.chunker import IngestionPipeline
from src.ingestion.schema import Chunk
from src.ingestion.validator import ChunkValidator
from src.retrieval.config import (
    ChunkingConfig,
    build_ingestion_manifest,
    validate_corpus_against_manifest,
    write_ingestion_manifest,
)


PDF_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "STSV2025_ONLINE.pdf"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CHUNKS_PATH = (
    PROCESSED_DIR
    / "processed_chunks.jsonl"
)

REPORT_PATH = (
    PROCESSED_DIR
    / "chunk_stats.json"
)

MANIFEST_PATH = (
    PROCESSED_DIR
    / "ingestion_manifest.json"
)

UV_LOCK_PATH = PROJECT_ROOT / "uv.lock"

SCHEMA_VERSION = "1.0.0"
INGESTION_VERSION = "1.0.0"

MIN_CHUNK_CHARS = 700
MAX_CHUNK_CHARS = 1000
OVERLAP_CHARS = 120

EXCLUDED_PAGES: dict[int, str] = {}

# Trang là ảnh, sơ đồ hoặc hỏng phông chữ, được chép tay thành <số trang PDF>.md.
# File kết thúc bằng dòng "# <đơn vị>" khi mục của nó không được lan sang trang sau.
PAGE_TEXTS_DIR = PROJECT_ROOT / "data" / "raw" / "page_texts"


def load_page_texts() -> dict[int, str]:
    return {
        int(path.stem): path.read_text(encoding="utf-8")
        for path in sorted(PAGE_TEXTS_DIR.glob("*.md"))
    }


def write_chunks_jsonl(
    chunks: Iterable[Chunk],
    output_path: Path,
) -> None:
    """
    Ghi JSONL bằng temporary file rồi atomic replace.

    Hàm không chấp nhận chunk rỗng vì corpus rỗng không được phép trở thành artifact hợp lệ.
    """

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True,exist_ok=True,)

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    chunk_count = 0

    try:
        with temporary_path.open("w",encoding="utf-8",newline="\n",) as stream:
            for chunk in chunks:
                serialized = json.dumps(
                    chunk.to_dict(),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                stream.write(serialized)
                stream.write("\n")
                chunk_count += 1

        if chunk_count == 0:
            raise RuntimeError(
                "Không được export corpus JSONL rỗng"
            )

        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def resolve_git_revision(project_root: Path,):
    """
    Trả commit SHA hiện tại nếu project nằm trong Git repository.

    Working tree có thay đổi vẫn có thể tạo manifest, nhưng commit SHA
    không đủ để tái lập các thay đổi chưa commit. Khi production hóa,
    CI nên yêu cầu clean working tree.
    """

    try:
        completed = subprocess.run(
            [
                "git",
                "rev-parse",
                "HEAD",
            ],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (
        FileNotFoundError,
        subprocess.SubprocessError,
    ):
        return None

    revision = completed.stdout.strip()
    return revision or None


def main():
    if not PDF_PATH.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy PDF đầu vào: {PDF_PATH}"
        )

    chunking_config = ChunkingConfig(
        min_chars=MIN_CHUNK_CHARS,
        max_chars=MAX_CHUNK_CHARS,
        overlap_chars=OVERLAP_CHARS,
    )

    with IngestionPipeline(
        PDF_PATH,
        min_chunk_chars=chunking_config.min_chars,
        max_chunk_chars=chunking_config.max_chars,
        overlap_chars=chunking_config.overlap_chars,
        excluded_pages=EXCLUDED_PAGES,
        page_texts=load_page_texts(),
    ) as pipeline:
        chunks = pipeline.run()

    validator = ChunkValidator()
    report = validator.validate(
        chunks,
        excluded_pages=EXCLUDED_PAGES,
    )

    # Report được ghi ngay cả khi có ERROR để phục vụ chẩn đoán.
    validator.write_report(
        report,
        REPORT_PATH,
    )

    # Không được export JSONL/manifest mới nếu validator có ERROR.
    report.raise_for_errors()

    write_chunks_jsonl(
        chunks,
        CHUNKS_PATH,
    )

    dependency_lock_path = (
        UV_LOCK_PATH
        if UV_LOCK_PATH.is_file()
        else None
    )

    manifest = build_ingestion_manifest(
        source_path=PDF_PATH,
        chunks_path=CHUNKS_PATH,
        validation_report_path=REPORT_PATH,
        excluded_pages=EXCLUDED_PAGES,
        chunking_config=chunking_config,
        schema_version=SCHEMA_VERSION,
        ingestion_version=INGESTION_VERSION,
        dependency_lock_path=dependency_lock_path,
        code_revision=resolve_git_revision(PROJECT_ROOT),
    )

    write_ingestion_manifest(manifest,MANIFEST_PATH,)

    # Đọc lại artifact thật trên đĩa và kiểm tra lần cuối.
    inspection = validate_corpus_against_manifest(
        manifest=manifest,
        source_path=PDF_PATH,
        chunks_path=CHUNKS_PATH,
        validation_report_path=REPORT_PATH,
        dependency_lock_path=dependency_lock_path,
    )

    print(f"Tổng chunk: {report.stats.total_chunks}")
    
    print(
        "Body / Contact / Table: "
        f"{report.stats.body_chunks} / "
        f"{report.stats.contact_chunks} / "
        f"{report.stats.table_chunks}"
    )
    print(f"Logical table groups: {report.stats.logical_table_groups}")

    print(
        "Errors / Warnings / Info: "
        f"{report.error_count} / "
        f"{report.warning_count} / "
        f"{report.info_count}"
    )
    print(
        "Excluded pages: "
        f"{', '.join(map(str, sorted(EXCLUDED_PAGES)))}"
    )
    print(f"Corpus verification: PASS ({inspection.chunk_count} chunks)")
    
    print(f"PDF SHA-256: {manifest.source_sha256}")
    
    print(f"Chunks SHA-256: {manifest.chunks_sha256}")
    
    print(f"Chunks: {CHUNKS_PATH}")
    
    print(f"Report: {REPORT_PATH}")
    
    print(f"Manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()