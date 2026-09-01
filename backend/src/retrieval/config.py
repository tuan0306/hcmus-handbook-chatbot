from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

DEFAULT_SCHEMA_VERSION = "1.0.0"
DEFAULT_INGESTION_VERSION = "1.0.0"


class ManifestValidationError(RuntimeError):
    """
    Lỗi tổng hợp khi corpus không khớp ingestion manifest.
    """

    def __init__(self, errors: Iterable[str]) -> None:
        normalized_errors = tuple(
            str(error).strip()
            for error in errors
            if str(error).strip()
        )

        if not normalized_errors:
            normalized_errors = (
                "Corpus không khớp ingestion manifest.",
            )

        self.errors = normalized_errors

        message = "\n".join(
            f"{index}. {error}"
            for index, error in enumerate(normalized_errors, start=1)
        )
        super().__init__(
            "Ingestion manifest validation thất bại:\n"
            f"{message}"
        )


class ChunkingConfig(BaseModel):
    """
    Cấu hình chunking đã dùng để sinh corpus.

    Đây là metadata tái lập, không phải cấu hình điều khiển chunker trực tiếp.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_chars: int = Field(ge=1)
    max_chars: int = Field(ge=1)
    overlap_chars: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_ranges(self) -> "ChunkingConfig":
        if self.max_chars < self.min_chars:
            raise ValueError("max_chars phải lớn hơn hoặc bằng min_chars")

        if self.overlap_chars >= self.max_chars:
            raise ValueError("overlap_chars phải nhỏ hơn max_chars")

        return self


class ValidationSummary(BaseModel):
    """
    Tóm tắt kết quả ChunkValidator tại thời điểm export.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    is_valid: bool
    error_count: int = Field(ge=0)
    warning_count: int = Field(ge=0)
    info_count: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_consistency(self) -> "ValidationSummary":
        if self.is_valid and self.error_count != 0:
            raise ValueError(
                "ValidationSummary không nhất quán: "
                "is_valid=True nhưng error_count khác 0"
            )

        if not self.is_valid and self.error_count == 0:
            raise ValueError(
                "ValidationSummary không nhất quán: "
                "is_valid=False nhưng error_count bằng 0"
            )

        return self


class IngestionManifest(BaseModel):
    """
    Hợp đồng bất biến giữa ingestion corpus và retrieval pipeline.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(min_length=1)
    ingestion_version: str = Field(min_length=1)

    source_file: str = Field(min_length=1)
    source_sha256: str
    source_size_bytes: int = Field(ge=1)

    chunks_file: str = Field(min_length=1)
    chunks_sha256: str
    chunks_size_bytes: int = Field(ge=1)
    chunk_count: int = Field(ge=1)

    validation_report_file: str = Field(min_length=1)
    validation_report_sha256: str
    validation_report_size_bytes: int = Field(ge=1)
    validation: ValidationSummary

    excluded_pages: dict[int, str]
    chunking_config: ChunkingConfig

    created_at: datetime

    dependency_lock_file: Optional[str] = None
    dependency_lock_sha256: Optional[str] = None
    code_revision: Optional[str] = None

    @field_validator(
        "schema_version",
        "ingestion_version",
        "source_file",
        "chunks_file",
        "validation_report_file",
    )
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Giá trị không được rỗng")
        return normalized

    @field_validator(
        "source_sha256",
        "chunks_sha256",
        "validation_report_sha256",
    )
    @classmethod
    def validate_required_sha256(cls, value: str) -> str:
        return validate_sha256_hex(value)

    @field_validator("dependency_lock_sha256")
    @classmethod
    def validate_optional_sha256(
        cls,
        value: Optional[str],
    ) -> Optional[str]:
        if value is None:
            return None
        return validate_sha256_hex(value)

    @field_validator("excluded_pages")
    @classmethod
    def validate_excluded_pages(
        cls,
        value: Mapping[int, str],
    ) -> dict[int, str]:
        normalized: dict[int, str] = {}

        for page, reason in value.items():
            page_number = int(page)
            normalized_reason = str(reason).strip()

            if page_number < 1:
                raise ValueError(
                    "Số trang bị loại phải lớn hơn hoặc bằng 1"
                )

            if not normalized_reason:
                raise ValueError(
                    f"Lý do loại trang {page_number} không được rỗng"
                )

            normalized[page_number] = normalized_reason

        return dict(sorted(normalized.items()))

    @field_validator("created_at")
    @classmethod
    def validate_created_at(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(
                "created_at phải có timezone"
            )

        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def validate_optional_lock_pair(self) -> "IngestionManifest":
        has_lock_file = self.dependency_lock_file is not None
        has_lock_hash = self.dependency_lock_sha256 is not None

        if has_lock_file != has_lock_hash:
            raise ValueError(
                "dependency_lock_file và dependency_lock_sha256 "
                "phải cùng tồn tại hoặc cùng bằng None"
            )

        if not self.validation.is_valid:
            raise ValueError(
                "Không được tạo manifest production từ validation report lỗi"
            )

        return self


class CorpusInspection(BaseModel):
    """
    Kết quả đọc và kiểm tra cấu trúc processed_chunks.jsonl.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_count: int = Field(ge=0)
    chunk_ids: tuple[str, ...]
    chunk_indexes: tuple[int, ...]
    source_files: tuple[str, ...]
    referenced_pages: tuple[int, ...]


def validate_sha256_hex(value: str) -> str:
    normalized = str(value).strip().lower()

    if len(normalized) != 64:
        raise ValueError(
            "SHA-256 phải có đúng 64 ký tự hexadecimal"
        )

    try:
        int(normalized, 16)
    except ValueError as exc:
        raise ValueError(
            "SHA-256 chứa ký tự không hợp lệ"
        ) from exc

    return normalized


def sha256_file(path: Path,*,block_size: int = 1024 * 1024,):
    """
    Tính SHA-256 theo streaming để không đưa toàn bộ file vào RAM.
    """

    resolved_path = Path(path)

    if block_size < 1:
        raise ValueError("block_size phải lớn hơn hoặc bằng 1")

    if not resolved_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy file để tính SHA-256: {resolved_path}"
        )

    digest = sha256()

    with resolved_path.open("rb") as stream:
        while True:
            block = stream.read(block_size)
            if not block:
                break
            digest.update(block)

    return digest.hexdigest()


def inspect_chunks_jsonl(path: Path) -> CorpusInspection:
    """
    Parse toàn bộ JSONL và kiểm tra các invariant tối thiểu cần cho retrieval.
    """

    resolved_path = Path(path)

    if not resolved_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy chunks JSONL: {resolved_path}"
        )

    errors: list[str] = []
    chunk_ids: list[str] = []
    chunk_indexes: list[int] = []
    source_files: set[str] = set()
    referenced_pages: set[int] = set()

    with resolved_path.open("r",encoding="utf-8",newline="",) as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                errors.append(
                    f"Dòng {line_number}: JSONL không được có dòng rỗng"
                )
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(
                    f"Dòng {line_number}: JSON không hợp lệ "
                    f"({exc.msg}, cột {exc.colno})"
                )
                continue

            if not isinstance(row, dict):
                errors.append(
                    f"Dòng {line_number}: mỗi record phải là JSON object"
                )
                continue

            _inspect_chunk_row(
                row=row,
                line_number=line_number,
                chunk_ids=chunk_ids,
                chunk_indexes=chunk_indexes,
                source_files=source_files,
                referenced_pages=referenced_pages,
                errors=errors,
            )

    if not chunk_ids and not errors:
        errors.append("Chunks JSONL không chứa record nào")

    duplicate_ids = sorted(
        chunk_id
        for chunk_id in set(chunk_ids)
        if chunk_ids.count(chunk_id) > 1
    )
    if duplicate_ids:
        preview = ", ".join(duplicate_ids[:5])
        errors.append(
            "Phát hiện chunk_id trùng: "
            f"{preview}"
        )

    if chunk_indexes:
        expected_indexes = list(range(len(chunk_indexes)))

        if chunk_indexes != expected_indexes:
            errors.append(
                "chunk_index phải liên tục, đúng thứ tự và bắt đầu từ 0; "
                f"expected={expected_indexes[:10]}..., "
                f"actual={chunk_indexes[:10]}..."
            )

    if errors:
        raise ManifestValidationError(errors)

    return CorpusInspection(
        chunk_count=len(chunk_ids),
        chunk_ids=tuple(chunk_ids),
        chunk_indexes=tuple(chunk_indexes),
        source_files=tuple(sorted(source_files)),
        referenced_pages=tuple(sorted(referenced_pages)),
    )


def _inspect_chunk_row(
    *,
    row: Mapping[str, Any],
    line_number: int,
    chunk_ids: list[str],
    chunk_indexes: list[int],
    source_files: set[str],
    referenced_pages: set[int],
    errors: list[str],
) -> None:
    required_fields = {
        "chunk_id",
        "content",
        "raw_content",
        "zone",
        "page_numbers",
        "source_file",
        "chunk_index",
        "is_table",
        "is_contact_card",
    }

    missing_fields = sorted(required_fields.difference(row))
    if missing_fields:
        errors.append(
            f"Dòng {line_number}: thiếu field "
            f"{', '.join(missing_fields)}"
        )
        return

    chunk_id = str(row["chunk_id"]).strip()
    try:
        normalized_uuid = str(UUID(chunk_id))
    except (TypeError, ValueError, AttributeError):
        errors.append(
            f"Dòng {line_number}: chunk_id không phải UUID hợp lệ"
        )
    else:
        chunk_ids.append(normalized_uuid)

    content = row["content"]
    raw_content = row["raw_content"]

    if not isinstance(content, str) or not content.strip():
        errors.append(
            f"Dòng {line_number}: content phải là chuỗi không rỗng"
        )

    if not isinstance(raw_content, str) or not raw_content.strip():
        errors.append(
            f"Dòng {line_number}: raw_content phải là chuỗi không rỗng"
        )

    chunk_index = row["chunk_index"]
    if isinstance(chunk_index, bool) or not isinstance(chunk_index, int):
        errors.append(
            f"Dòng {line_number}: chunk_index phải là integer"
        )
    elif chunk_index < 0:
        errors.append(
            f"Dòng {line_number}: chunk_index không được âm"
        )
    else:
        chunk_indexes.append(chunk_index)

    source_file = row["source_file"]
    if not isinstance(source_file, str) or not source_file.strip():
        errors.append(
            f"Dòng {line_number}: source_file phải là chuỗi không rỗng"
        )
    else:
        source_files.add(source_file.strip())

    pages = row["page_numbers"]
    if not isinstance(pages, list) or not pages:
        errors.append(
            f"Dòng {line_number}: page_numbers phải là list không rỗng"
        )
        return

    normalized_pages: list[int] = []
    for page in pages:
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            errors.append(
                f"Dòng {line_number}: page_numbers chứa giá trị không hợp lệ"
            )
            return
        normalized_pages.append(page)

    if normalized_pages != sorted(set(normalized_pages)):
        errors.append(
            f"Dòng {line_number}: page_numbers phải tăng dần và duy nhất"
        )

    referenced_pages.update(normalized_pages)

    expected_page_start = normalized_pages[0]
    expected_page_end = normalized_pages[-1]

    if row.get("page_num") != expected_page_start:
        errors.append(
            f"Dòng {line_number}: page_num không khớp page_numbers"
        )

    if row.get("page_start") != expected_page_start:
        errors.append(
            f"Dòng {line_number}: page_start không khớp page_numbers"
        )

    if row.get("page_end") != expected_page_end:
        errors.append(
            f"Dòng {line_number}: page_end không khớp page_numbers"
        )

    is_table = row["is_table"]
    is_contact = row["is_contact_card"]

    if not isinstance(is_table, bool):
        errors.append(
            f"Dòng {line_number}: is_table phải là boolean"
        )

    if not isinstance(is_contact, bool):
        errors.append(
            f"Dòng {line_number}: is_contact_card phải là boolean"
        )

    if is_table and is_contact:
        errors.append(
            f"Dòng {line_number}: chunk không thể vừa table vừa contact"
        )

    if (is_table or is_contact) and len(normalized_pages) != 1:
        errors.append(
            f"Dòng {line_number}: table/contact phải nằm trên một trang"
        )


def load_validation_report(path: Path) -> dict[str, Any]:
    resolved_path = Path(path)

    if not resolved_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy validation report: {resolved_path}"
        )

    try:
        data = json.loads(resolved_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Validation report không phải JSON hợp lệ: {resolved_path}"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(
            "Validation report phải là JSON object"
        )

    required_fields = {
        "is_valid",
        "error_count",
        "warning_count",
        "info_count",
        "stats",
    }
    missing_fields = sorted(required_fields.difference(data))

    if missing_fields:
        raise ValueError(
            "Validation report thiếu field: "
            f"{', '.join(missing_fields)}"
        )

    return data


def build_ingestion_manifest(
    *,
    source_path: Path,
    chunks_path: Path,
    validation_report_path: Path,
    excluded_pages: Mapping[int, str],
    chunking_config: ChunkingConfig,
    schema_version: str = DEFAULT_SCHEMA_VERSION,
    ingestion_version: str = DEFAULT_INGESTION_VERSION,
    dependency_lock_path: Optional[Path] = None,
    code_revision: Optional[str] = None,
    created_at: Optional[datetime] = None,
) -> IngestionManifest:
    """
    Tạo manifest từ artifact đã được ghi hoàn chỉnh ra đĩa.
    """

    source_path = Path(source_path)
    chunks_path = Path(chunks_path)
    validation_report_path = Path(validation_report_path)

    inspection = inspect_chunks_jsonl(chunks_path)
    validation_report = load_validation_report(validation_report_path)

    report_stats = validation_report.get("stats")
    if not isinstance(report_stats, dict):
        raise ValueError(
            "validation report.stats phải là JSON object"
        )

    report_chunk_count = report_stats.get("total_chunks")
    if report_chunk_count != inspection.chunk_count:
        raise ManifestValidationError(
            [
                "Số chunks trong validation report không khớp JSONL: "
                f"report={report_chunk_count}, "
                f"jsonl={inspection.chunk_count}"
            ]
        )

    normalized_source_file = source_path.name

    if inspection.source_files != (normalized_source_file,):
        raise ManifestValidationError(
            [
                "source_file trong JSONL không khớp PDF nguồn: "
                f"expected={normalized_source_file!r}, "
                f"actual={inspection.source_files!r}"
            ]
        )

    normalized_excluded_pages = {
        int(page): str(reason).strip()
        for page, reason in excluded_pages.items()
    }

    referenced_excluded_pages = sorted(
        set(inspection.referenced_pages)
        .intersection(normalized_excluded_pages)
    )

    if referenced_excluded_pages:
        raise ManifestValidationError(
            [
                "JSONL vẫn tham chiếu trang đã bị loại: "
                f"{referenced_excluded_pages}"
            ]
        )

    validation_summary = ValidationSummary(
        is_valid=validation_report["is_valid"],
        error_count=validation_report["error_count"],
        warning_count=validation_report["warning_count"],
        info_count=validation_report["info_count"],
    )

    lock_file: Optional[str] = None
    lock_hash: Optional[str] = None

    if dependency_lock_path is not None:
        dependency_lock_path = Path(dependency_lock_path)
        if not dependency_lock_path.is_file():
            raise FileNotFoundError(
                "Không tìm thấy dependency lock file: "
                f"{dependency_lock_path}"
            )

        lock_file = dependency_lock_path.name
        lock_hash = sha256_file(dependency_lock_path)

    normalized_revision = (
        code_revision.strip()
        if code_revision is not None and code_revision.strip()
        else None
    )

    timestamp = created_at or datetime.now(timezone.utc)

    return IngestionManifest(
        schema_version=schema_version,
        ingestion_version=ingestion_version,
        source_file=normalized_source_file,
        source_sha256=sha256_file(source_path),
        source_size_bytes=source_path.stat().st_size,
        chunks_file=chunks_path.name,
        chunks_sha256=sha256_file(chunks_path),
        chunks_size_bytes=chunks_path.stat().st_size,
        chunk_count=inspection.chunk_count,
        validation_report_file=validation_report_path.name,
        validation_report_sha256=sha256_file(
            validation_report_path
        ),
        validation_report_size_bytes=(
            validation_report_path.stat().st_size
        ),
        validation=validation_summary,
        excluded_pages=normalized_excluded_pages,
        chunking_config=chunking_config,
        created_at=timestamp,
        dependency_lock_file=lock_file,
        dependency_lock_sha256=lock_hash,
        code_revision=normalized_revision,
    )


def write_ingestion_manifest(
    manifest: IngestionManifest,
    output_path: Path,
) -> None:
    """
    Ghi manifest bằng temporary file rồi atomic replace.
    """

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    serialized = manifest.model_dump_json(
        indent=2,
        exclude_none=True,
    )

    try:
        temporary_path.write_text(
            serialized + "\n",
            encoding="utf-8",
            newline="\n",
        )
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def load_ingestion_manifest(path: Path) -> IngestionManifest:
    resolved_path = Path(path)

    if not resolved_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy ingestion manifest: {resolved_path}"
        )

    try:
        return IngestionManifest.model_validate_json(
            resolved_path.read_text(encoding="utf-8")
        )
    except ValidationError as exc:
        raise ManifestValidationError(
            [
                f"Manifest schema không hợp lệ: {error}"
                for error in exc.errors(
                    include_url=False,
                    include_input=False,
                )
            ]
        ) from exc


def validate_corpus_against_manifest(
    *,
    manifest: IngestionManifest,
    source_path: Path,
    chunks_path: Path,
    validation_report_path: Path,
    dependency_lock_path: Optional[Path] = None,
) -> CorpusInspection:
    """
    Quality gate phải chạy ngay trước embedding.

    Hàm trả CorpusInspection khi hợp lệ; nếu có bất kỳ khác biệt nào,
    hàm raise ManifestValidationError và embedding phải dừng.
    """

    source_path = Path(source_path)
    chunks_path = Path(chunks_path)
    validation_report_path = Path(validation_report_path)

    errors: list[str] = []

    for path, label in (
        (source_path, "PDF nguồn"),
        (chunks_path, "chunks JSONL"),
        (validation_report_path, "validation report"),
    ):
        if not path.is_file():
            errors.append(f"Không tìm thấy {label}: {path}")

    if errors:
        raise ManifestValidationError(errors)

    if source_path.name != manifest.source_file:
        errors.append(
            "Tên PDF không khớp manifest: "
            f"expected={manifest.source_file!r}, "
            f"actual={source_path.name!r}"
        )

    if chunks_path.name != manifest.chunks_file:
        errors.append(
            "Tên chunks file không khớp manifest: "
            f"expected={manifest.chunks_file!r}, "
            f"actual={chunks_path.name!r}"
        )

    if (
        validation_report_path.name
        != manifest.validation_report_file
    ):
        errors.append(
            "Tên validation report không khớp manifest: "
            f"expected={manifest.validation_report_file!r}, "
            f"actual={validation_report_path.name!r}"
        )

    _compare_file_integrity(
        path=source_path,
        expected_hash=manifest.source_sha256,
        expected_size=manifest.source_size_bytes,
        label="PDF nguồn",
        errors=errors,
    )
    _compare_file_integrity(
        path=chunks_path,
        expected_hash=manifest.chunks_sha256,
        expected_size=manifest.chunks_size_bytes,
        label="chunks JSONL",
        errors=errors,
    )
    _compare_file_integrity(
        path=validation_report_path,
        expected_hash=manifest.validation_report_sha256,
        expected_size=manifest.validation_report_size_bytes,
        label="validation report",
        errors=errors,
    )

    try:
        inspection = inspect_chunks_jsonl(chunks_path)
    except ManifestValidationError as exc:
        errors.extend(exc.errors)
        inspection = None

    try:
        report = load_validation_report(
            validation_report_path
        )
    except (OSError, ValueError) as exc:
        errors.append(str(exc))
        report = None

    if inspection is not None:
        if inspection.chunk_count != manifest.chunk_count:
            errors.append(
                "Số chunk không khớp manifest: "
                f"expected={manifest.chunk_count}, "
                f"actual={inspection.chunk_count}"
            )

        if inspection.source_files != (manifest.source_file,):
            errors.append(
                "source_file trong corpus không khớp manifest: "
                f"{inspection.source_files!r}"
            )

        referenced_excluded = sorted(
            set(inspection.referenced_pages)
            .intersection(manifest.excluded_pages)
        )
        if referenced_excluded:
            errors.append(
                "Corpus tham chiếu excluded pages: "
                f"{referenced_excluded}"
            )

    if report is not None:
        current_summary = ValidationSummary(
            is_valid=report["is_valid"],
            error_count=report["error_count"],
            warning_count=report["warning_count"],
            info_count=report["info_count"],
        )

        if current_summary != manifest.validation:
            errors.append(
                "Validation summary không khớp manifest"
            )

        stats = report.get("stats")
        report_count = (
            stats.get("total_chunks")
            if isinstance(stats, dict)
            else None
        )

        if report_count != manifest.chunk_count:
            errors.append(
                "validation report total_chunks không khớp manifest: "
                f"expected={manifest.chunk_count}, "
                f"actual={report_count}"
            )

    if manifest.dependency_lock_file is not None:
        if dependency_lock_path is None:
            errors.append(
                "Manifest có dependency lock nhưng validator "
                "không nhận dependency_lock_path"
            )
        elif not Path(dependency_lock_path).is_file():
            errors.append(
                "Không tìm thấy dependency lock file: "
                f"{dependency_lock_path}"
            )
        else:
            lock_path = Path(dependency_lock_path)

            if lock_path.name != manifest.dependency_lock_file:
                errors.append(
                    "Tên dependency lock file không khớp manifest"
                )

            actual_lock_hash = sha256_file(lock_path)
            if actual_lock_hash != manifest.dependency_lock_sha256:
                errors.append(
                    "SHA-256 dependency lock không khớp manifest"
                )

    if errors:
        raise ManifestValidationError(errors)

    assert inspection is not None
    return inspection


def _compare_file_integrity(
    *,
    path: Path,
    expected_hash: str,
    expected_size: int,
    label: str,
    errors: list[str],
):
    actual_size = path.stat().st_size

    if actual_size != expected_size:
        errors.append(
            f"Kích thước {label} không khớp: "
            f"expected={expected_size}, actual={actual_size}"
        )

    actual_hash = sha256_file(path)

    if actual_hash != expected_hash:
        errors.append(
            f"SHA-256 {label} không khớp: "
            f"expected={expected_hash}, actual={actual_hash}"
        )