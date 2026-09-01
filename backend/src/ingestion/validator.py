from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
import re
from statistics import mean, median
import unicodedata
from typing import Any, Iterable, Optional, Sequence
from uuid import UUID

from src.ingestion.contact_filter import ContactFilter
from src.ingestion.schema import Chunk
from src.ingestion.zone_detector import ZoneType


class ValidationSeverity(str, Enum):
    ERROR = "ERROR"
    WARNING = "WARNING"
    INFO = "INFO"


@dataclass(frozen=True)
class ValidationIssue:
    severity: ValidationSeverity
    code: str
    message: str

    chunk_index: Optional[int] = None
    chunk_id: Optional[str] = None
    page_numbers: tuple[int, ...] = ()
    table_group_id: Optional[str] = None

    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["severity"] = self.severity.value
        data["page_numbers"] = list(self.page_numbers)
        return data


@dataclass(frozen=True)
class ValidationConfig:
    """
    Cấu hình kiểm định.

    Các ngưỡng WARNING không đồng nghĩa dữ liệu chắc chắn sai.
    Chúng dùng để đưa chunk đáng ngờ vào danh sách kiểm tra thủ công.
    """

    body_max_chars: int = 1000
    body_extreme_warning_chars: int = 20
    body_short_warning_chars: int = 50
    body_below_target_info_chars: int = 100

    contact_max_chars: int = 1500

    table_min_columns: int = 1
    table_short_warning_chars: int = 20

    require_contiguous_chunk_indexes: bool = True
    require_unique_chunk_ids: bool = True

    require_table_group_metadata: bool = True
    require_table_consecutive_pages: bool = True
    require_table_canonical_header: bool = True

    require_contact_signal: bool = True
    require_exact_content_composition: bool = True

    def __post_init__(self) -> None:
        if self.body_max_chars < 1:
            raise ValueError("body_max_chars phải >= 1")

        if not (
            0<=self.body_extreme_warning_chars
            <=self.body_short_warning_chars
            <=self.body_below_target_info_chars
            <=self.body_max_chars
        ):
            raise ValueError(
                "Các ngưỡng body phải tăng dần và nằm trong body_max_chars"
            )

        if self.contact_max_chars < 1:
            raise ValueError("contact_max_chars phải >= 1")

        if self.table_min_columns < 1:
            raise ValueError("table_min_columns phải >= 1")

        if self.table_short_warning_chars < 0:
            raise ValueError("table_short_warning_chars không được âm")


@dataclass
class ValidationStats:
    total_chunks: int = 0

    body_chunks: int = 0
    contact_chunks: int = 0
    table_chunks: int = 0

    intro_chunks: int = 0
    policy_chunks: int = 0

    multi_page_body_chunks: int = 0
    logical_table_groups: int = 0
    multi_page_table_groups: int = 0

    min_raw_chars: int = 0
    max_raw_chars: int = 0
    mean_raw_chars: float = 0.0
    median_raw_chars: float = 0.0
    p90_raw_chars: float = 0.0
    p95_raw_chars: float = 0.0
    p99_raw_chars: float = 0.0

    min_body_chars: int = 0
    max_body_chars: int = 0
    mean_body_chars: float = 0.0
    median_body_chars: float = 0.0
    p90_body_chars: float = 0.0
    p95_body_chars: float = 0.0
    p99_body_chars: float = 0.0

    min_contact_chars: int = 0
    max_contact_chars: int = 0
    median_contact_chars: float = 0.0
    p95_contact_chars: float = 0.0

    min_table_chars: int = 0
    max_table_chars: int = 0
    median_table_chars: float = 0.0
    p95_table_chars: float = 0.0

    source_files: list[str] = field(default_factory=list)
    referenced_pages: list[int] = field(default_factory=list)
    excluded_pages: dict[str, str] = field(default_factory=dict)

    zone_distribution: dict[str, int] = field(default_factory=dict)
    page_span_distribution: dict[str, int] = field(default_factory=dict)
    table_group_size_distribution: dict[str, int] = field(
        default_factory=dict
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    is_valid: bool
    stats: ValidationStats

    issues: list[ValidationIssue] = field(default_factory=list)

    error_count: int = 0
    warning_count: int = 0
    info_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "info_count": self.info_count,
            "stats": self.stats.to_dict(),
            "issues": [issue.to_dict() for issue in self.issues],
        }

    def to_json(
        self,
        *,
        ensure_ascii: bool = False,
        indent: int = 2,
    ) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=ensure_ascii,
            indent=indent,
        )

    def raise_for_errors(self) -> None:
        """
        Raise RuntimeError nếu report có ít nhất một ERROR.
        """

        if self.is_valid:
            return

        preview = [
            f"{issue.code}: {issue.message}"
            for issue in self.issues
            if issue.severity == ValidationSeverity.ERROR
        ][:10]

        suffix = ""
        if self.error_count > len(preview):
            suffix = (
                f"\n... và {self.error_count - len(preview)} lỗi khác"
            )

        raise RuntimeError(
            "Chunk validation thất bại:\n"
            + "\n".join(preview)
            + suffix
        )


class ChunkValidator:
    """
    Validator read-only cho output của IngestionPipeline.
    """

    MARKDOWN_SEPARATOR_CELL = re.compile(r"^:?-{3,}:?$")

    def __init__(
        self,
        config: Optional[ValidationConfig] = None,
        contact_filter: Optional[ContactFilter] = None,
    ) -> None:
        self.config = config or ValidationConfig()
        self.contact_filter = contact_filter or ContactFilter()

        self._issues: list[ValidationIssue] = []
        self._excluded_pages: dict[int, str] = {}


    # PUBLIC API

    def validate(
        self,
        chunks: Iterable[Chunk],
        *,
        excluded_pages: Optional[dict[int, str]] = None,
    ) -> ValidationReport:
        """
        Kiểm định toàn bộ danh sách chunk.

        Iterable được materialize đúng một lần để validator có thể thực hiện
        các kiểm tra toàn cục và kiểm tra logical table group.
        """

        chunk_list = list(chunks)
        self._issues = []
        self._excluded_pages = {
            int(page_num): str(reason).strip()
            for page_num, reason in (excluded_pages or {}).items()
        }

        if any(page_num < 1 for page_num in self._excluded_pages):
            raise ValueError("excluded_pages chỉ được chứa page number >= 1")
        if any(not reason for reason in self._excluded_pages.values()):
            raise ValueError("Mỗi excluded page phải có lý do không rỗng")

        for page_num, reason in sorted(self._excluded_pages.items()):
            self._add_issue(
                severity=ValidationSeverity.INFO,
                code="PAGE_EXCLUDED_FROM_CORPUS",
                message=f"Trang {page_num} được chủ động loại khỏi corpus.",
                details={"page_num": page_num, "reason": reason},
            )

        if not chunk_list:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="EMPTY_CHUNK_COLLECTION",
                message="Danh sách chunk đầu vào đang rỗng.",
            )

            return self._build_report(chunk_list)

        self._validate_global_invariants(chunk_list)

        for position, chunk in enumerate(chunk_list):
            self._validate_single_chunk(
                chunk=chunk,
                position=position,
            )

        self._validate_table_groups(chunk_list)

        return self._build_report(chunk_list)

    @staticmethod
    def write_report(
        report: ValidationReport,
        output_path: str | Path,
    ) -> Path:
        """
        Ghi ValidationReport ra JSON.

        Hàm này chỉ ghi report, không ghi hoặc sửa processed chunks.
        """

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        path.write_text(
            report.to_json(ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return path


    # ISSUE HELPERS

    def _add_issue(
        self,
        *,
        severity: ValidationSeverity,
        code: str,
        message: str,
        chunk: Optional[Chunk] = None,
        table_group_id: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        self._issues.append(
            ValidationIssue(
                severity=severity,
                code=code,
                message=message,
                chunk_index=(
                    chunk.chunk_index
                    if chunk is not None
                    else None
                ),
                chunk_id=(
                    chunk.chunk_id
                    if chunk is not None
                    else None
                ),
                page_numbers=(
                    chunk.page_numbers
                    if chunk is not None
                    else ()
                ),
                table_group_id=(
                    table_group_id
                    if table_group_id is not None
                    else (
                        chunk.table_group_id
                        if chunk is not None
                        else None
                    )
                ),
                details=details or {},
            )
        )


    # GLOBAL VALIDATION

    def _validate_global_invariants(
        self,
        chunks: Sequence[Chunk],
    ) -> None:
        self._validate_chunk_indexes(chunks)
        self._validate_chunk_ids(chunks)

        for chunk in chunks:
            forbidden_pages = sorted(
                set(chunk.page_numbers).intersection(self._excluded_pages)
            )
            if forbidden_pages:
                self._add_issue(
                    severity=ValidationSeverity.ERROR,
                    code="CHUNK_REFERENCES_EXCLUDED_PAGE",
                    message="Chunk vẫn tham chiếu trang đã bị loại khỏi corpus.",
                    chunk=chunk,
                    details={
                        "excluded_pages": forbidden_pages,
                        "reasons": {
                            str(page): self._excluded_pages[page]
                            for page in forbidden_pages
                        },
                    },
                )

        source_files = {
            chunk.source_file
            for chunk in chunks
            if chunk.source_file
        }

        if len(source_files) > 1:
            self._add_issue(
                severity=ValidationSeverity.WARNING,
                code="MULTIPLE_SOURCE_FILES",
                message=(
                    "Danh sách chunk chứa nhiều source_file. "
                    "Điều này hợp lệ nếu đang validate batch nhiều tài liệu, "
                    "nhưng không đúng với một lần chạy pipeline đơn PDF."
                ),
                details={
                    "source_files": sorted(source_files),
                },
            )

    def _validate_chunk_indexes(
        self,
        chunks: Sequence[Chunk],
    ) -> None:
        indexes = [chunk.chunk_index for chunk in chunks]

        missing_positions = [
            position
            for position, index in enumerate(indexes)
            if index is None
        ]

        if missing_positions:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="MISSING_CHUNK_INDEX",
                message="Có chunk không chứa chunk_index.",
                details={
                    "positions": missing_positions[:50],
                    "total": len(missing_positions),
                },
            )
            return

        integer_indexes = [
            int(index)
            for index in indexes
            if index is not None
        ]

        duplicate_indexes = sorted(
            index
            for index, count in Counter(integer_indexes).items()
            if count > 1
        )

        if duplicate_indexes:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="DUPLICATE_CHUNK_INDEX",
                message="Phát hiện chunk_index bị trùng.",
                details={
                    "duplicate_indexes": duplicate_indexes,
                },
            )

        if self.config.require_contiguous_chunk_indexes:
            expected = list(range(len(chunks)))

            if integer_indexes != expected:
                mismatch_positions = [
                    {
                        "position": position,
                        "actual": actual,
                        "expected": position,
                    }
                    for position, actual in enumerate(integer_indexes)
                    if actual != position
                ]

                self._add_issue(
                    severity=ValidationSeverity.ERROR,
                    code="NON_CONTIGUOUS_CHUNK_INDEX",
                    message=(
                        "chunk_index phải liên tục từ 0 và khớp "
                        "với thứ tự trong danh sách."
                    ),
                    details={
                        "mismatches": mismatch_positions[:50],
                        "total_mismatches": len(mismatch_positions),
                    },
                )

    def _validate_chunk_ids(
        self,
        chunks: Sequence[Chunk],
    ) -> None:
        chunk_ids = [chunk.chunk_id for chunk in chunks]

        if self.config.require_unique_chunk_ids:
            duplicate_ids = sorted(
                chunk_id
                for chunk_id, count in Counter(chunk_ids).items()
                if count > 1
            )

            if duplicate_ids:
                self._add_issue(
                    severity=ValidationSeverity.ERROR,
                    code="DUPLICATE_CHUNK_ID",
                    message="Phát hiện chunk_id bị trùng.",
                    details={
                        "duplicate_chunk_ids": duplicate_ids[:50],
                        "total": len(duplicate_ids),
                    },
                )


    # SINGLE CHUNK VALIDATION

    def _validate_single_chunk(
        self,
        *,
        chunk: Chunk,
        position: int,
    ) -> None:
        self._validate_chunk_identity(chunk)
        self._validate_chunk_content(chunk)
        self._validate_chunk_pages(chunk)
        self._validate_chunk_zone(chunk)
        self._validate_header_prefix(chunk)
        self._validate_derived_statistics(chunk)
        self._validate_chunk_type(chunk)

        if chunk.is_table:
            self._validate_table_chunk(chunk)
        elif chunk.is_contact_card:
            self._validate_contact_chunk(chunk)
        else:
            self._validate_body_chunk(chunk)

        if chunk.chunk_index != position:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="CHUNK_POSITION_INDEX_MISMATCH",
                message=(
                    f"Chunk tại position {position} có "
                    f"chunk_index={chunk.chunk_index!r}."
                ),
                chunk=chunk,
                details={
                    "position": position,
                    "chunk_index": chunk.chunk_index,
                },
            )

    def _validate_chunk_identity(
        self,
        chunk: Chunk,
    ) -> None:
        try:
            normalized = str(UUID(chunk.chunk_id))
        except (ValueError, TypeError, AttributeError):
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="INVALID_CHUNK_UUID",
                message="chunk_id không phải UUID hợp lệ.",
                chunk=chunk,
            )
            return

        if normalized != chunk.chunk_id:
            self._add_issue(
                severity=ValidationSeverity.WARNING,
                code="NON_CANONICAL_CHUNK_UUID",
                message="chunk_id hợp lệ nhưng không ở dạng UUID canonical.",
                chunk=chunk,
                details={
                    "canonical": normalized,
                },
            )

    def _validate_chunk_content(
        self,
        chunk: Chunk,
    ) -> None:
        for field_name in ("content", "raw_content", "header_prefix"):
            value = getattr(chunk, field_name)
            null_count = value.count("\x00")
            if null_count:
                self._add_issue(
                    severity=ValidationSeverity.ERROR,
                    code="TEXT_CONTAINS_NULL_CHARACTER",
                    message=f"{field_name} chứa ký tự NUL, dấu hiệu text extraction bị hỏng.",
                    chunk=chunk,
                    details={"field": field_name, "count": null_count},
                )

            control_codepoints = sorted({
                ord(char)
                for char in value
                if ord(char) < 32 and char not in "\t\n\r\x00"
            })
            if control_codepoints:
                self._add_issue(
                    severity=ValidationSeverity.ERROR,
                    code="TEXT_CONTAINS_CONTROL_CHARACTER",
                    message=f"{field_name} chứa ký tự điều khiển C0 không hợp lệ.",
                    chunk=chunk,
                    details={
                        "field": field_name,
                        "codepoints": [f"U+{codepoint:04X}" for codepoint in control_codepoints],
                    },
                )

            replacement_count = value.count("\ufffd")
            if replacement_count:
                self._add_issue(
                    severity=ValidationSeverity.ERROR,
                    code="TEXT_CONTAINS_REPLACEMENT_CHARACTER",
                    message=f"{field_name} chứa Unicode replacement character.",
                    chunk=chunk,
                    details={"field": field_name, "count": replacement_count},
                )

            private_use_codepoints = sorted({
                ord(char)
                for char in value
                if unicodedata.category(char) == "Co"
            })
            if private_use_codepoints:
                self._add_issue(
                    severity=ValidationSeverity.ERROR,
                    code="TEXT_CONTAINS_PRIVATE_USE_CHARACTER",
                    message=f"{field_name} chứa glyph Private Use chưa được chuẩn hóa.",
                    chunk=chunk,
                    details={
                        "field": field_name,
                        "codepoints": [
                            f"U+{codepoint:04X}"
                            for codepoint in private_use_codepoints
                        ],
                    },
                )

        if not chunk.raw_content.strip():
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="EMPTY_RAW_CONTENT",
                message="raw_content đang rỗng.",
                chunk=chunk,
            )

        if not chunk.content.strip():
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="EMPTY_CONTENT",
                message="content đang rỗng.",
                chunk=chunk,
            )

        if not self.config.require_exact_content_composition:
            return

        expected_parts = []

        if chunk.header_prefix.strip():
            expected_parts.append(chunk.header_prefix.strip())

        if chunk.raw_content.strip():
            expected_parts.append(chunk.raw_content.strip())

        expected_content = "\n".join(expected_parts)

        if chunk.content != expected_content:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="CONTENT_COMPOSITION_MISMATCH",
                message=(
                    "content không bằng header_prefix + raw_content "
                    "theo định dạng chuẩn."
                ),
                chunk=chunk,
                details={
                    "expected_length": len(expected_content),
                    "actual_length": len(chunk.content),
                },
            )

    def _validate_chunk_pages(
        self,
        chunk: Chunk,
    ) -> None:
        pages = chunk.page_numbers

        if not pages:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="EMPTY_PAGE_NUMBERS",
                message="page_numbers đang rỗng.",
                chunk=chunk,
            )
            return

        if any(
            not isinstance(page, int) or isinstance(page, bool)
            for page in pages
        ):
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="NON_INTEGER_PAGE_NUMBER",
                message="page_numbers phải chỉ chứa số nguyên.",
                chunk=chunk,
            )

        if any(page < 1 for page in pages):
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="INVALID_PAGE_NUMBER",
                message="Mọi page number phải >= 1.",
                chunk=chunk,
            )

        expected_pages = tuple(sorted(set(pages)))

        if pages != expected_pages:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="UNNORMALIZED_PAGE_NUMBERS",
                message=(
                    "page_numbers chưa được sort hoặc còn phần tử trùng."
                ),
                chunk=chunk,
                details={
                    "expected": list(expected_pages),
                    "actual": list(pages),
                },
            )

        if chunk.page_num != pages[0]:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="PAGE_NUM_PROPERTY_MISMATCH",
                message="page_num không khớp trang đầu.",
                chunk=chunk,
            )

        if chunk.page_start != pages[0]:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="PAGE_START_PROPERTY_MISMATCH",
                message="page_start không khớp trang đầu.",
                chunk=chunk,
            )

        if chunk.page_end != pages[-1]:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="PAGE_END_PROPERTY_MISMATCH",
                message="page_end không khớp trang cuối.",
                chunk=chunk,
            )

        if len(pages) == 1:
            expected_label = str(pages[0])
        elif pages == tuple(range(pages[0], pages[-1] + 1)):
            expected_label = f"{pages[0]}-{pages[-1]}"
        else:
            expected_label = ", ".join(map(str, pages))

        if chunk.page_label != expected_label:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="PAGE_LABEL_PROPERTY_MISMATCH",
                message="page_label không khớp page_numbers.",
                chunk=chunk,
                details={
                    "expected": expected_label,
                    "actual": chunk.page_label,
                },
            )

    def _validate_chunk_zone(
        self,
        chunk: Chunk,
    ) -> None:
        if not isinstance(chunk.zone, ZoneType):
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="INVALID_ZONE",
                message="zone không phải ZoneType hợp lệ.",
                chunk=chunk,
                details={
                    "actual_type": type(chunk.zone).__name__,
                    "actual_value": str(chunk.zone),
                },
            )

    def _validate_header_prefix(
        self,
        chunk: Chunk,
    ) -> None:
        prefix = chunk.header_prefix

        if not prefix:
            self._add_issue(
                severity=ValidationSeverity.WARNING,
                code="EMPTY_HEADER_PREFIX",
                message=(
                    "Chunk không có header_prefix; cần kiểm tra "
                    "state machine tại vị trí này."
                ),
                chunk=chunk,
            )
            return

        if not (
            prefix.startswith("[")
            and prefix.endswith("]")
        ):
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="INVALID_HEADER_PREFIX_FORMAT",
                message="header_prefix phải có dạng '[...]'.",
                chunk=chunk,
            )

        hierarchy = [
            chunk.doc_title,
            chunk.chapter,
            chunk.article,
            chunk.clause,
            chunk.point,
        ]

        expected_values = [
            value.strip()
            for value in hierarchy
            if value and value.strip()
        ]

        expected_prefix = (
            f"[{' - '.join(expected_values)}]"
            if expected_values
            else ""
        )

        if prefix != expected_prefix:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="HEADER_PREFIX_HIERARCHY_MISMATCH",
                message=(
                    "header_prefix không khớp hierarchy metadata."
                ),
                chunk=chunk,
                details={
                    "expected": expected_prefix,
                    "actual": prefix,
                },
            )

    def _validate_derived_statistics(
        self,
        chunk: Chunk,
    ) -> None:
        expected_char_count = len(chunk.content)

        if chunk.char_count != expected_char_count:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="CHAR_COUNT_MISMATCH",
                message="char_count không bằng len(content).",
                chunk=chunk,
                details={
                    "expected": expected_char_count,
                    "actual": chunk.char_count,
                },
            )

        expected_tokens = max(
            1,
            round(len(chunk.content.split()) * 1.3),
        )

        if chunk.token_estimate != expected_tokens:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="TOKEN_ESTIMATE_MISMATCH",
                message=(
                    "token_estimate không khớp công thức hiện tại."
                ),
                chunk=chunk,
                details={
                    "expected": expected_tokens,
                    "actual": chunk.token_estimate,
                },
            )

    def _validate_chunk_type(
        self,
        chunk: Chunk,
    ) -> None:
        if chunk.is_table and chunk.is_contact_card:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="CONFLICTING_CHUNK_TYPE",
                message=(
                    "Chunk không thể đồng thời là table và contact."
                ),
                chunk=chunk,
            )

        if (
            chunk.is_table or chunk.is_contact_card
        ) and len(chunk.page_numbers) != 1:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="ATOMIC_CHUNK_HAS_MULTIPLE_PAGES",
                message=(
                    "Table và Contact Chunk phải thuộc đúng một trang."
                ),
                chunk=chunk,
            )


    # BODY VALIDATION

    def _validate_body_chunk(
        self,
        chunk: Chunk,
    ) -> None:
        raw_length = len(chunk.raw_content)
        review_details={
            "raw_length":raw_length,
            "content_length":len(chunk.content),
            "raw_preview":chunk.raw_content[:200],
            "header_prefix":chunk.header_prefix,
            "zone":chunk.zone.value,
            "doc_title":chunk.doc_title,
            "chapter":chunk.chapter,
            "article":chunk.article,
            "clause":chunk.clause,
            "point":chunk.point,
        }

        if re.fullmatch(r"\d{1,4}",chunk.raw_content.strip()):
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="SUSPECTED_PAGE_NUMBER_ARTIFACT",
                message="Body Chunk chỉ chứa số, có khả năng là số trang bị lọt.",
                chunk=chunk,
                details=review_details,
            )

        if raw_length > self.config.body_max_chars:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="BODY_EXCEEDS_MAX_CHARS",
                message=(
                    f"Body Chunk dài {raw_length} ký tự, vượt "
                    f"body_max_chars={self.config.body_max_chars}."
                ),
                chunk=chunk,
                details=review_details,
            )

        if raw_length < self.config.body_extreme_warning_chars:
            self._add_issue(
                severity=ValidationSeverity.WARNING,
                code="BODY_EXTREMELY_SHORT",
                message=(
                    f"Body Chunk chỉ có {raw_length} ký tự; "
                    "cần kiểm tra parser hoặc state boundary."
                ),
                chunk=chunk,
                details=review_details,
            )
        elif raw_length < self.config.body_short_warning_chars:
            self._add_issue(
                severity=ValidationSeverity.WARNING,
                code="BODY_SHORT",
                message=f"Body Chunk ngắn: {raw_length} ký tự.",
                chunk=chunk,
                details=review_details,
            )
        elif raw_length < self.config.body_below_target_info_chars:
            self._add_issue(
                severity=ValidationSeverity.INFO,
                code="BODY_BELOW_TARGET",
                message=f"Body Chunk dưới target quan sát: {raw_length} ký tự.",
                chunk=chunk,
                details=review_details,
            )

        self._validate_absent_table_metadata(chunk)

    # ------------------------------------------------------------------
    # CONTACT VALIDATION
    # ------------------------------------------------------------------

    def _validate_contact_chunk(
        self,
        chunk: Chunk,
    ) -> None:
        raw_length = len(chunk.raw_content)

        if raw_length > self.config.contact_max_chars:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="CONTACT_EXCEEDS_MAX_CHARS",
                message=(
                    f"Contact Chunk dài {raw_length} ký tự, vượt "
                    f"contact_max_chars={self.config.contact_max_chars}."
                ),
                chunk=chunk,
            )

        if len(chunk.page_numbers) != 1:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="CONTACT_NOT_ATOMIC",
                message="Contact Chunk phải nằm trong đúng một trang.",
                chunk=chunk,
            )

        if self.config.require_contact_signal:
            signals = self.contact_filter.extract_signals(
                chunk.raw_content
            )

            if not any(signals.values()):
                self._add_issue(
                    severity=ValidationSeverity.ERROR,
                    code="CONTACT_WITHOUT_SIGNAL",
                    message=(
                        "Contact Chunk không chứa bất kỳ "
                        "contact signal nào."
                    ),
                    chunk=chunk,
                    details={
                        "signals": signals,
                    },
                )

        self._validate_absent_table_metadata(chunk)


    # TABLE VALIDATION

    def _validate_table_chunk(
        self,
        chunk: Chunk,
    ) -> None:
        if len(chunk.raw_content) < self.config.table_short_warning_chars:
            self._add_issue(
                severity=ValidationSeverity.WARNING,
                code="TABLE_TOO_SHORT",
                message=(
                    "Table Chunk quá ngắn; có thể là false positive."
                ),
                chunk=chunk,
            )

        if len(chunk.page_numbers) != 1:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="TABLE_NOT_ATOMIC",
                message="Table Chunk phải nằm trong đúng một trang.",
                chunk=chunk,
            )

        if self.config.require_table_group_metadata:
            if not chunk.table_group_id:
                self._add_issue(
                    severity=ValidationSeverity.ERROR,
                    code="MISSING_TABLE_GROUP_ID",
                    message="Table Chunk thiếu table_group_id.",
                    chunk=chunk,
                )
            else:
                try:
                    UUID(chunk.table_group_id)
                except (ValueError, TypeError, AttributeError):
                    self._add_issue(
                        severity=ValidationSeverity.ERROR,
                        code="INVALID_TABLE_GROUP_UUID",
                        message=(
                            "table_group_id không phải UUID hợp lệ."
                        ),
                        chunk=chunk,
                    )

            if chunk.table_part_index is None:
                self._add_issue(
                    severity=ValidationSeverity.ERROR,
                    code="MISSING_TABLE_PART_INDEX",
                    message="Table Chunk thiếu table_part_index.",
                    chunk=chunk,
                )

            if chunk.table_part_count is None:
                self._add_issue(
                    severity=ValidationSeverity.ERROR,
                    code="MISSING_TABLE_PART_COUNT",
                    message="Table Chunk thiếu table_part_count.",
                    chunk=chunk,
                )

            if not chunk.table_title:
                self._add_issue(
                    severity=ValidationSeverity.ERROR,
                    code="MISSING_TABLE_TITLE",
                    message="Table Chunk thiếu table_title.",
                    chunk=chunk,
                )

            if len(chunk.table_columns) < self.config.table_min_columns:
                self._add_issue(
                    severity=ValidationSeverity.ERROR,
                    code="MISSING_TABLE_COLUMNS",
                    message=(
                        "Table Chunk không có đủ canonical columns."
                    ),
                    chunk=chunk,
                )

        if chunk.is_table_continuation:
            if (
                chunk.table_part_index is None
                or chunk.table_part_index < 2
            ):
                self._add_issue(
                    severity=ValidationSeverity.ERROR,
                    code="INVALID_CONTINUATION_PART_INDEX",
                    message=(
                        "Continuation phải có table_part_index >= 2."
                    ),
                    chunk=chunk,
                )
        elif (
            chunk.table_part_index is not None
            and chunk.table_part_index != 1
        ):
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="NON_CONTINUATION_PART_INDEX_MISMATCH",
                message=(
                    "Table part không phải continuation phải có "
                    "table_part_index=1."
                ),
                chunk=chunk,
            )

        if self.config.require_table_canonical_header:
            self._validate_table_markdown_header(chunk)

    def _validate_absent_table_metadata(
        self,
        chunk: Chunk,
    ) -> None:
        unexpected = {}

        if chunk.table_group_id is not None:
            unexpected["table_group_id"] = chunk.table_group_id

        if chunk.table_part_index is not None:
            unexpected["table_part_index"] = chunk.table_part_index

        if chunk.table_part_count is not None:
            unexpected["table_part_count"] = chunk.table_part_count

        if chunk.is_table_continuation:
            unexpected["is_table_continuation"] = True

        if chunk.table_title is not None:
            unexpected["table_title"] = chunk.table_title

        if chunk.table_columns:
            unexpected["table_columns"] = list(chunk.table_columns)

        if unexpected:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="TABLE_METADATA_ON_NON_TABLE_CHUNK",
                message=(
                    "Body/Contact Chunk không được chứa table metadata."
                ),
                chunk=chunk,
                details=unexpected,
            )

    def _validate_table_markdown_header(
        self,
        chunk: Chunk,
    ) -> None:
        markdown_lines = [
            line.strip()
            for line in chunk.raw_content.splitlines()
            if line.strip().startswith("|")
        ]

        if len(markdown_lines) < 2:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="INVALID_TABLE_MARKDOWN",
                message=(
                    "Table Chunk không chứa đủ header và "
                    "separator Markdown."
                ),
                chunk=chunk,
            )
            return

        actual_columns = self._split_markdown_row(
            markdown_lines[0]
        )

        if actual_columns != chunk.table_columns:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="TABLE_HEADER_COLUMNS_MISMATCH",
                message=(
                    "Header Markdown không khớp table_columns."
                ),
                chunk=chunk,
                details={
                    "markdown_columns": list(actual_columns),
                    "table_columns": list(chunk.table_columns),
                },
            )

        if not self._is_markdown_separator(
            markdown_lines[1]
        ):
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="INVALID_TABLE_SEPARATOR",
                message=(
                    "Dòng thứ hai của bảng không phải "
                    "Markdown separator hợp lệ."
                ),
                chunk=chunk,
                details={
                    "separator": markdown_lines[1],
                },
            )

    def _validate_table_groups(
        self,
        chunks: Sequence[Chunk],
    ) -> None:
        tables = [
            chunk
            for chunk in chunks
            if chunk.is_table
        ]

        groups: dict[str, list[Chunk]] = defaultdict(list)

        for chunk in tables:
            if chunk.table_group_id:
                groups[chunk.table_group_id].append(chunk)

        for group_id, parts in groups.items():
            self._validate_single_table_group(
                group_id=group_id,
                parts=parts,
            )

    def _validate_single_table_group(
        self,
        *,
        group_id: str,
        parts: Sequence[Chunk],
    ) -> None:
        if not parts:
            return

        if any(part.table_part_index is None for part in parts):
            return

        ordered = sorted(
            parts,
            key=lambda part: int(part.table_part_index or 0),
        )

        indexes = [
            int(part.table_part_index or 0)
            for part in ordered
        ]

        expected_indexes = list(range(1, len(ordered) + 1))

        if indexes != expected_indexes:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="TABLE_PART_INDEX_GAP",
                message=(
                    "table_part_index trong logical table group "
                    "không liên tục từ 1."
                ),
                table_group_id=group_id,
                details={
                    "actual": indexes,
                    "expected": expected_indexes,
                },
            )

        declared_counts = {
            part.table_part_count
            for part in ordered
        }

        if declared_counts != {len(ordered)}:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="TABLE_PART_COUNT_MISMATCH",
                message=(
                    "table_part_count không bằng số part thực tế "
                    "trong group."
                ),
                table_group_id=group_id,
                details={
                    "actual_values": sorted(
                        value
                        for value in declared_counts
                        if value is not None
                    ),
                    "actual_group_size": len(ordered),
                },
            )

        first = ordered[0]

        if first.is_table_continuation:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="FIRST_TABLE_PART_MARKED_CONTINUATION",
                message=(
                    "Part đầu tiên không được đánh dấu continuation."
                ),
                chunk=first,
            )

        for part in ordered[1:]:
            if not part.is_table_continuation:
                self._add_issue(
                    severity=ValidationSeverity.ERROR,
                    code="LATER_TABLE_PART_NOT_CONTINUATION",
                    message=(
                        "Các part từ thứ hai phải được đánh dấu "
                        "is_table_continuation=True."
                    ),
                    chunk=part,
                )

        titles = {
            part.table_title
            for part in ordered
        }

        if len(titles) != 1:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="TABLE_GROUP_TITLE_MISMATCH",
                message=(
                    "Các part trong cùng group không có cùng title."
                ),
                table_group_id=group_id,
                details={
                    "titles": sorted(
                        title or ""
                        for title in titles
                    ),
                },
            )

        columns = {
            part.table_columns
            for part in ordered
        }

        if len(columns) != 1:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="TABLE_GROUP_COLUMNS_MISMATCH",
                message=(
                    "Các part trong cùng group không có cùng "
                    "canonical columns."
                ),
                table_group_id=group_id,
                details={
                    "columns": [
                        list(value)
                        for value in columns
                    ],
                },
            )

        zones = {
            part.zone
            for part in ordered
        }

        if len(zones) != 1:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="TABLE_GROUP_ZONE_MISMATCH",
                message=(
                    "Các part trong cùng table group khác zone."
                ),
                table_group_id=group_id,
                details={
                    "zones": sorted(
                        zone.value
                        for zone in zones
                    ),
                },
            )

        hierarchy_identities = {
            self._hierarchy_identity(part)
            for part in ordered
        }

        if len(hierarchy_identities) != 1:
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="TABLE_GROUP_HIERARCHY_MISMATCH",
                message=(
                    "Các part trong cùng table group khác hierarchy."
                ),
                table_group_id=group_id,
                details={
                    "hierarchies": [
                        list(identity)
                        for identity in hierarchy_identities
                    ],
                },
            )

        pages = [
            part.page_num
            for part in ordered
        ]

        if len(set(pages)) != len(pages):
            self._add_issue(
                severity=ValidationSeverity.ERROR,
                code="DUPLICATE_TABLE_PART_PAGE",
                message=(
                    "Một logical table group có nhiều part "
                    "trên cùng một trang."
                ),
                table_group_id=group_id,
                details={
                    "pages": pages,
                },
            )

        if (
            self.config.require_table_consecutive_pages
            and len(pages) > 1
        ):
            expected_pages = list(
                range(pages[0], pages[-1] + 1)
            )

            if pages != expected_pages:
                self._add_issue(
                    severity=ValidationSeverity.ERROR,
                    code="NON_CONSECUTIVE_TABLE_GROUP_PAGES",
                    message=(
                        "Các part của logical table group "
                        "không nằm trên các trang liên tiếp."
                    ),
                    table_group_id=group_id,
                    details={
                        "actual": pages,
                        "expected": expected_pages,
                    },
                )

    # STATISTICS

    def _build_report(
        self,
        chunks: Sequence[Chunk],
    ) -> ValidationReport:
        stats = self._build_stats(chunks)

        error_count = sum(
            issue.severity == ValidationSeverity.ERROR
            for issue in self._issues
        )
        warning_count = sum(
            issue.severity == ValidationSeverity.WARNING
            for issue in self._issues
        )
        info_count = sum(
            issue.severity == ValidationSeverity.INFO
            for issue in self._issues
        )

        return ValidationReport(
            is_valid=(error_count == 0),
            stats=stats,
            issues=list(self._issues),
            error_count=error_count,
            warning_count=warning_count,
            info_count=info_count,
        )

    def _build_stats(
        self,
        chunks: Sequence[Chunk],
    ) -> ValidationStats:
        if not chunks:
            return ValidationStats()

        body_chunks = [
            chunk
            for chunk in chunks
            if not chunk.is_table
            and not chunk.is_contact_card
        ]

        contact_chunks = [
            chunk
            for chunk in chunks
            if chunk.is_contact_card
        ]

        table_chunks = [
            chunk
            for chunk in chunks
            if chunk.is_table
        ]

        raw_lengths = [
            len(chunk.raw_content)
            for chunk in chunks
        ]

        body_lengths = [
            len(chunk.raw_content)
            for chunk in body_chunks
        ]

        contact_lengths = [
            len(chunk.raw_content)
            for chunk in contact_chunks
        ]

        table_lengths = [
            len(chunk.raw_content)
            for chunk in table_chunks
        ]

        table_groups: dict[str, list[Chunk]] = defaultdict(list)

        for chunk in table_chunks:
            if chunk.table_group_id:
                table_groups[chunk.table_group_id].append(chunk)

        group_size_distribution = Counter(
            len(parts)
            for parts in table_groups.values()
        )

        page_span_distribution = Counter(
            len(chunk.page_numbers)
            for chunk in chunks
        )

        zones = Counter(
            chunk.zone.value
            if isinstance(chunk.zone, ZoneType)
            else str(chunk.zone)
            for chunk in chunks
        )

        source_files = sorted({
            chunk.source_file
            for chunk in chunks
            if chunk.source_file
        })

        referenced_pages = sorted({
            page
            for chunk in chunks
            for page in chunk.page_numbers
        })

        return ValidationStats(
            total_chunks=len(chunks),
            body_chunks=len(body_chunks),
            contact_chunks=len(contact_chunks),
            table_chunks=len(table_chunks),
            intro_chunks=sum(
                chunk.zone == ZoneType.INTRO_ZONE
                for chunk in chunks
            ),
            policy_chunks=sum(
                chunk.zone == ZoneType.POLICY_ZONE
                for chunk in chunks
            ),
            multi_page_body_chunks=sum(
                len(chunk.page_numbers) > 1
                for chunk in body_chunks
            ),
            logical_table_groups=len(table_groups),
            multi_page_table_groups=sum(
                len(parts) > 1
                for parts in table_groups.values()
            ),
            min_raw_chars=min(raw_lengths),
            max_raw_chars=max(raw_lengths),
            mean_raw_chars=round(mean(raw_lengths), 2),
            median_raw_chars=round(median(raw_lengths), 2),
            p90_raw_chars=self._percentile(raw_lengths, 90),
            p95_raw_chars=self._percentile(raw_lengths, 95),
            p99_raw_chars=self._percentile(raw_lengths, 99),
            min_body_chars=self._safe_min(body_lengths),
            max_body_chars=self._safe_max(body_lengths),
            mean_body_chars=self._safe_mean(body_lengths),
            median_body_chars=self._safe_median(body_lengths),
            p90_body_chars=self._percentile(body_lengths,90),
            p95_body_chars=self._percentile(body_lengths,95),
            p99_body_chars=self._percentile(body_lengths,99),
            min_contact_chars=self._safe_min(contact_lengths),
            max_contact_chars=self._safe_max(contact_lengths),
            median_contact_chars=self._safe_median(contact_lengths),
            p95_contact_chars=self._percentile(contact_lengths,95),
            min_table_chars=self._safe_min(table_lengths),
            max_table_chars=self._safe_max(table_lengths),
            median_table_chars=self._safe_median(table_lengths),
            p95_table_chars=self._percentile(table_lengths,95),
            source_files=source_files,
            referenced_pages=referenced_pages,
            excluded_pages={
                str(page): reason
                for page, reason in sorted(self._excluded_pages.items())
            },
            zone_distribution=dict(sorted(zones.items())),
            page_span_distribution={
                str(size): count
                for size, count in sorted(
                    page_span_distribution.items()
                )
            },
            table_group_size_distribution={
                str(size): count
                for size, count in sorted(
                    group_size_distribution.items()
                )
            },
        )

    # LOW-LEVEL HELPERS

    @staticmethod
    def _hierarchy_identity(
        chunk: Chunk,
    ) -> tuple[Optional[str], ...]:
        return (
            chunk.doc_title,
            chunk.chapter,
            chunk.article,
            chunk.clause,
            chunk.point,
        )

    @staticmethod
    def _split_markdown_row(
        row: str,
    ) -> tuple[str, ...]:
        """
        Split Markdown row nhưng không cắt escaped pipe: \\|.
        """

        return tuple(
            cell.strip()
            for cell in re.split(
                r"(?<!\\)\|",
                row.strip().strip("|"),
            )
        )

    @classmethod
    def _is_markdown_separator(
        cls,
        row: str,
    ) -> bool:
        cells = cls._split_markdown_row(row)

        return bool(cells) and all(
            cls.MARKDOWN_SEPARATOR_CELL.fullmatch(cell)
            is not None
            for cell in cells
        )

    @staticmethod
    def _percentile(values: Sequence[int],percentile: float,):
        """
        Linear interpolation percentile, không cần NumPy.
        """

        if not values:
            return 0.0

        if not 0 <= percentile <= 100:
            raise ValueError("percentile phải nằm trong [0, 100]")

        ordered = sorted(values)

        if len(ordered) == 1:
            return float(ordered[0])

        position = (len(ordered) - 1) * percentile / 100
        lower_index = int(position)
        upper_index = min(lower_index + 1, len(ordered) - 1)
        fraction = position - lower_index

        result = (
            ordered[lower_index]
            + (
                ordered[upper_index]
                - ordered[lower_index]
            )
            * fraction
        )

        return round(float(result), 2)

    @staticmethod
    def _safe_min(
        values: Sequence[int],
    ) -> int:
        return min(values) if values else 0

    @staticmethod
    def _safe_max(
        values: Sequence[int],
    ) -> int:
        return max(values) if values else 0

    @staticmethod
    def _safe_mean(
        values: Sequence[int],
    ) -> float:
        return round(mean(values), 2) if values else 0.0

    @staticmethod
    def _safe_median(
        values: Sequence[int],
    ) -> float:
        return round(median(values), 2) if values else 0.0
