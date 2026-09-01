from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4

import pytest


BACKEND_DIR = Path(__file__).resolve().parent.parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


from src.retrieval.config import (
    ChunkingConfig,
    IngestionManifest,
    ManifestValidationError,
    build_ingestion_manifest,
    inspect_chunks_jsonl,
    load_ingestion_manifest,
    sha256_file,
    validate_corpus_against_manifest,
    write_ingestion_manifest,
)


def make_chunk_row(
    *,
    index: int,
    page_numbers: list[int],
    source_file: str = "source.pdf",
    chunk_id: str | None = None,
    is_table: bool = False,
    is_contact_card: bool = False,
) -> dict:
    page_start = page_numbers[0]
    page_end = page_numbers[-1]

    if len(page_numbers) == 1:
        page_label = str(page_start)
    elif page_numbers == list(
        range(page_start, page_end + 1)
    ):
        page_label = f"{page_start}-{page_end}"
    else:
        page_label = ", ".join(
            map(str, page_numbers)
        )

    raw_content = (
        f"Nội dung kiểm thử cho chunk {index}."
    )
    header_prefix = "[TÀI LIỆU KIỂM THỬ]"

    return {
        "chunk_id": chunk_id or str(uuid4()),
        "content": (
            f"{header_prefix}\n{raw_content}"
        ),
        "raw_content": raw_content,
        "header_prefix": header_prefix,
        "zone": "POLICY_ZONE",
        "page_numbers": page_numbers,
        "doc_title": "TÀI LIỆU KIỂM THỬ",
        "chapter": None,
        "article": None,
        "clause": None,
        "point": None,
        "source_file": source_file,
        "chunk_index": index,
        "is_table": is_table,
        "is_contact_card": is_contact_card,
        "table_group_id": None,
        "table_part_index": None,
        "table_part_count": None,
        "is_table_continuation": False,
        "table_title": None,
        "table_columns": [],
        "char_count": len(
            f"{header_prefix}\n{raw_content}"
        ),
        "token_estimate": 10,
        "page_num": page_start,
        "page_start": page_start,
        "page_end": page_end,
        "page_label": page_label,
    }


def write_jsonl(
    path: Path,
    rows: list[dict],
) -> None:
    with path.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as stream:
        for row in rows:
            stream.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            stream.write("\n")


def write_validation_report(
    path: Path,
    *,
    chunk_count: int,
    is_valid: bool = True,
    error_count: int = 0,
) -> None:
    report = {
        "is_valid": is_valid,
        "error_count": error_count,
        "warning_count": 2,
        "info_count": 1,
        "stats": {
            "total_chunks": chunk_count,
        },
        "issues": [],
    }

    path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


@pytest.fixture
def valid_artifacts(tmp_path: Path) -> dict:
    source_path = tmp_path / "source.pdf"
    chunks_path = tmp_path / "processed_chunks.jsonl"
    report_path = tmp_path / "chunk_stats.json"
    manifest_path = tmp_path / "ingestion_manifest.json"

    # Không cần PDF thật trong unit test manifest;
    # đây chỉ là artifact bytes dùng để kiểm tra hashing.
    source_path.write_bytes(
        b"%PDF-1.7\nmanifest-test\n%%EOF\n"
    )

    rows = [
        make_chunk_row(
            index=0,
            page_numbers=[3],
        ),
        make_chunk_row(
            index=1,
            page_numbers=[4, 5],
        ),
    ]
    write_jsonl(chunks_path, rows)

    write_validation_report(
        report_path,
        chunk_count=len(rows),
    )

    manifest = build_ingestion_manifest(
        source_path=source_path,
        chunks_path=chunks_path,
        validation_report_path=report_path,
        excluded_pages={
            44: "LOW_TEXT_QUALITY_REQUIRES_OCR",
        },
        chunking_config=ChunkingConfig(
            min_chars=700,
            max_chars=1000,
            overlap_chars=120,
        ),
        schema_version="1.0.0",
        ingestion_version="1.0.0",
        created_at=datetime(
            2026,
            9,
            1,
            0,
            0,
            tzinfo=timezone.utc,
        ),
    )

    write_ingestion_manifest(
        manifest,
        manifest_path,
    )

    return {
        "source_path": source_path,
        "chunks_path": chunks_path,
        "report_path": report_path,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "rows": rows,
    }


def test_sha256_file_is_deterministic(
    tmp_path: Path,
) -> None:
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"same bytes")

    first = sha256_file(path)
    second = sha256_file(path)

    assert first == second
    assert len(first) == 64


def test_chunking_config_rejects_invalid_ranges() -> None:
    with pytest.raises(ValueError):
        ChunkingConfig(
            min_chars=1000,
            max_chars=700,
            overlap_chars=120,
        )

    with pytest.raises(ValueError):
        ChunkingConfig(
            min_chars=700,
            max_chars=1000,
            overlap_chars=1000,
        )


def test_manifest_round_trip(
    valid_artifacts: dict,
) -> None:
    loaded = load_ingestion_manifest(
        valid_artifacts["manifest_path"]
    )

    assert loaded == valid_artifacts["manifest"]
    assert loaded.chunk_count == 2
    assert loaded.excluded_pages == {
        44: "LOW_TEXT_QUALITY_REQUIRES_OCR",
    }
    assert loaded.created_at.tzinfo is not None


def test_valid_corpus_passes_manifest_gate(
    valid_artifacts: dict,
) -> None:
    inspection = validate_corpus_against_manifest(
        manifest=valid_artifacts["manifest"],
        source_path=valid_artifacts["source_path"],
        chunks_path=valid_artifacts["chunks_path"],
        validation_report_path=valid_artifacts[
            "report_path"
        ],
    )

    assert inspection.chunk_count == 2
    assert inspection.chunk_indexes == (0, 1)
    assert inspection.source_files == (
        "source.pdf",
    )
    assert inspection.referenced_pages == (
        3,
        4,
        5,
    )


def test_modified_chunks_file_fails_hash_gate(
    valid_artifacts: dict,
) -> None:
    with valid_artifacts["chunks_path"].open(
        "a",
        encoding="utf-8",
        newline="\n",
    ) as stream:
        stream.write(" \n")

    with pytest.raises(
        ManifestValidationError,
        match="SHA-256 chunks JSONL không khớp",
    ):
        validate_corpus_against_manifest(
            manifest=valid_artifacts["manifest"],
            source_path=valid_artifacts["source_path"],
            chunks_path=valid_artifacts[
                "chunks_path"
            ],
            validation_report_path=valid_artifacts[
                "report_path"
            ],
        )


def test_modified_pdf_fails_hash_gate(
    valid_artifacts: dict,
) -> None:
    valid_artifacts["source_path"].write_bytes(
        b"%PDF-1.7\nmodified\n%%EOF\n"
    )

    with pytest.raises(
        ManifestValidationError,
        match="SHA-256 PDF nguồn không khớp",
    ):
        validate_corpus_against_manifest(
            manifest=valid_artifacts["manifest"],
            source_path=valid_artifacts["source_path"],
            chunks_path=valid_artifacts[
                "chunks_path"
            ],
            validation_report_path=valid_artifacts[
                "report_path"
            ],
        )


def test_duplicate_chunk_id_is_rejected(
    tmp_path: Path,
) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    duplicate_id = str(uuid4())

    rows = [
        make_chunk_row(
            index=0,
            page_numbers=[1],
            chunk_id=duplicate_id,
        ),
        make_chunk_row(
            index=1,
            page_numbers=[2],
            chunk_id=duplicate_id,
        ),
    ]
    write_jsonl(chunks_path, rows)

    with pytest.raises(
        ManifestValidationError,
        match="chunk_id trùng",
    ):
        inspect_chunks_jsonl(chunks_path)


def test_non_contiguous_chunk_indexes_are_rejected(
    tmp_path: Path,
) -> None:
    chunks_path = tmp_path / "chunks.jsonl"

    rows = [
        make_chunk_row(
            index=0,
            page_numbers=[1],
        ),
        make_chunk_row(
            index=2,
            page_numbers=[2],
        ),
    ]
    write_jsonl(chunks_path, rows)

    with pytest.raises(
        ManifestValidationError,
        match="chunk_index phải liên tục",
    ):
        inspect_chunks_jsonl(chunks_path)


def test_excluded_page_reference_is_rejected(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "source.pdf"
    chunks_path = tmp_path / "chunks.jsonl"
    report_path = tmp_path / "report.json"

    source_path.write_bytes(
        b"%PDF-1.7\nexcluded-page-test\n%%EOF\n"
    )

    rows = [
        make_chunk_row(
            index=0,
            page_numbers=[44],
        ),
    ]
    write_jsonl(chunks_path, rows)
    write_validation_report(
        report_path,
        chunk_count=1,
    )

    with pytest.raises(
        ManifestValidationError,
        match="trang đã bị loại",
    ):
        build_ingestion_manifest(
            source_path=source_path,
            chunks_path=chunks_path,
            validation_report_path=report_path,
            excluded_pages={
                44: "LOW_TEXT_QUALITY_REQUIRES_OCR",
            },
            chunking_config=ChunkingConfig(
                min_chars=700,
                max_chars=1000,
                overlap_chars=120,
            ),
        )


def test_source_file_mismatch_is_rejected(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "actual.pdf"
    chunks_path = tmp_path / "chunks.jsonl"
    report_path = tmp_path / "report.json"

    source_path.write_bytes(
        b"%PDF-1.7\nsource-name-test\n%%EOF\n"
    )

    rows = [
        make_chunk_row(
            index=0,
            page_numbers=[1],
            source_file="different.pdf",
        ),
    ]
    write_jsonl(chunks_path, rows)
    write_validation_report(
        report_path,
        chunk_count=1,
    )

    with pytest.raises(
        ManifestValidationError,
        match="source_file trong JSONL",
    ):
        build_ingestion_manifest(
            source_path=source_path,
            chunks_path=chunks_path,
            validation_report_path=report_path,
            excluded_pages={},
            chunking_config=ChunkingConfig(
                min_chars=700,
                max_chars=1000,
                overlap_chars=120,
            ),
        )


def test_invalid_validation_report_is_rejected(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "source.pdf"
    chunks_path = tmp_path / "chunks.jsonl"
    report_path = tmp_path / "report.json"

    source_path.write_bytes(
        b"%PDF-1.7\ninvalid-report-test\n%%EOF\n"
    )

    rows = [
        make_chunk_row(
            index=0,
            page_numbers=[1],
        ),
    ]
    write_jsonl(chunks_path, rows)

    write_validation_report(
        report_path,
        chunk_count=1,
        is_valid=False,
        error_count=1,
    )

    with pytest.raises(
        ValueError,
        match="Không được tạo manifest production",
    ):
        build_ingestion_manifest(
            source_path=source_path,
            chunks_path=chunks_path,
            validation_report_path=report_path,
            excluded_pages={},
            chunking_config=ChunkingConfig(
                min_chars=700,
                max_chars=1000,
                overlap_chars=120,
            ),
        )


def test_manifest_rejects_unknown_fields(
    valid_artifacts: dict,
) -> None:
    data = valid_artifacts[
        "manifest"
    ].model_dump(mode="json")
    data["unexpected_field"] = True

    with pytest.raises(ValueError):
        IngestionManifest.model_validate(data)


PROJECT_ROOT = BACKEND_DIR.parent

REAL_PDF_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "STSV2025_ONLINE.pdf"
)

REAL_CHUNKS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "processed_chunks.jsonl"
)

REAL_REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chunk_stats.json"
)

REAL_MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ingestion_manifest.json"
)

REAL_UV_LOCK_PATH = PROJECT_ROOT / "uv.lock"

@pytest.mark.integration
def test_real_corpus_matches_manifest() -> None:
    required_paths = (
        REAL_PDF_PATH,
        REAL_CHUNKS_PATH,
        REAL_REPORT_PATH,
        REAL_MANIFEST_PATH,
    )

    missing_paths = [
        path
        for path in required_paths
        if not path.is_file()
    ]

    if missing_paths:
        pytest.skip(
            "Chưa có đủ artifact corpus thật: "
            + ", ".join(map(str, missing_paths))
        )

    manifest = load_ingestion_manifest(
        REAL_MANIFEST_PATH
    )

    dependency_lock_path = (
        REAL_UV_LOCK_PATH
        if manifest.dependency_lock_file is not None
        else None
    )

    inspection = validate_corpus_against_manifest(
        manifest=manifest,
        source_path=REAL_PDF_PATH,
        chunks_path=REAL_CHUNKS_PATH,
        validation_report_path=REAL_REPORT_PATH,
        dependency_lock_path=dependency_lock_path,
    )

    assert inspection.chunk_count == 823
    assert manifest.validation.is_valid is True
    assert manifest.validation.error_count == 0

    excluded_pages = set(manifest.excluded_pages)
    referenced_pages = set(inspection.referenced_pages)

    assert excluded_pages.isdisjoint(referenced_pages)
