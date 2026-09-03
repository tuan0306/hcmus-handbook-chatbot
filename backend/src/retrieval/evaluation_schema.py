from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Iterable, Literal, Mapping, Optional
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from src.retrieval.config import (
    IngestionManifest,
    load_ingestion_manifest,
    sha256_file,
    validate_sha256_hex,
)

GOLD_SCHEMA_VERSION = "1.0.0"
GOLD_SET_ID = "hcmus-handbook-retrieval"

GoldReviewStatus=Literal["draft","reviewed","approved"]

GoldCategory=Literal["body","contact","table_one_page","table_multi_page","body_cross_page","ambiguous","negative"]

GoldDifficulty=Literal["easy","medium","hard"]

GoldIntent=Literal["policy","contact","table_lookup","out_of_scope"]

GoldQueryFeature=Literal[
    "numeric",              # Câu hỏi có chứa hoặc yêu cầu con sốc cụ thể
    "paraphrase",           # Câu hỏi diễn đạt lại bằng ngôn ngữ tự nhiên
    "exact_keyword",        # Câu hỏi đòi hỏi phải khớp chính xác các từ khóa chuyên ngành
    "abbreviation",         # Câu hỏi sử dụng các từ viết tắt hay dùng
    "multi_evidence",       # Câu hỏi phức tạp, đòi hỏi hệ thống phải gom thông tin từ nhiều chunk khác nhau mới trả lời đủ ý
    "short_chunk_warning",  # : Đánh dấu câu hỏi mà đoạn văn bản chứa đáp án là một chunk quá ngắn, rất dễ bị trôi mất trong quá trình embedding vector
    "cross_page",           # Câu hỏi có thông tin nằm trải dài qua nhiều trang
    "table_header_required" # Đối với câu hỏi tra cứu bảng, buộc hệ thống phải giữ lại được dòng tiêu đề (header) của bảng thì mới hiểu được ý nghĩa của các con số bên dưới
]

NegativeReason=Literal["out_of_scope","not_in_corpus","underspecified"]

QUERY_ID_PATTERN = re.compile(
    r"^(body|contact|table-sp|table-mp|"
    r"cross-page|ambiguous|negative)-\d{3}$"
)

CATEGORY_PREFIX = {
    "body": "body",
    "contact": "contact",
    "table_one_page": "table-sp",
    "table_multi_page": "table-mp",
    "body_cross_page": "cross-page",
    "ambiguous": "ambiguous",
    "negative": "negative",
}

CATEGORY_ALLOWED_INTENTS={
    "body": {"policy"},
    "contact": {"contact"},
    "table_one_page": {"table_lookup"},
    "table_multi_page": {"table_lookup"},
    "body_cross_page": {"policy"},
    "ambiguous": {"policy","contact","table_lookup"},
    "negative": {"policy","contact","table_lookup","out_of_scope"}
}

APPROVED_CATEGORY_QUOTAS = {
    "body": 20,
    "contact": 10,
    "table_one_page": 8,
    "table_multi_page": 8,
    "body_cross_page": 6,
    "ambiguous": 4,
    "negative": 4,
}

REQUIRED_MULTI_PAGE_TABLE_GROUP_COUNT = 4
REQUIRED_QUERIES_PER_MULTI_PAGE_TABLE_GROUP = 2

class GoldValidationError(RuntimeError):
    """
    Lỗi xác thực tổng hợp đối với các thành phần thuộc tập dữ liệu gold-set.
    """

    def __init__(self,errors: Iterable[str],) -> None:
        normalized_errors = tuple(
            str(error).strip()
            for error in errors
            if str(error).strip()
        )

        if not normalized_errors:
            normalized_errors = (
                "Retrieval gold set không hợp lệ.",
            )

        self.errors = normalized_errors

        formatted = "\n".join(
            f"{index}. {error}"
            for index, error in enumerate(
                normalized_errors,
                start=1,
            )
        )

        super().__init__(
            "Retrieval gold-set validation thất bại:\n"
            f"{formatted}"
        )

def _normalize_required_text(value: str,*,field_name: str,):
    normalized = str(value).strip()

    if not normalized:
        raise ValueError(f"{field_name} không được rỗng")

    return normalized

def _normalize_optional_text(value: Optional[str],) -> Optional[str]:
    if value is None:
        return None

    normalized = str(value).strip()
    return normalized or None

def _normalize_text_tuple(values: Iterable[str],*,field_name: str) -> tuple[str, ...]:
    normalized = tuple(str(value).strip() for value in values)

    if any(not value for value in normalized):
        raise ValueError(f"{field_name} không được chứa chuỗi rỗng")

    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{field_name} chứa giá trị trùng")

    return normalized

def _validate_unique_tuple(values: tuple[Any, ...],*,field_name: str,) -> tuple[Any, ...]:
    if len(values) != len(set(values)):
        raise ValueError(
            f"{field_name} chứa giá trị trùng"
        )

    return values

def _normalize_datetime_utc(value: Optional[datetime],*,field_name: str,) -> Optional[datetime]:
    if value is None:
        return None

    if (
        value.tzinfo is None
        or value.utcoffset() is None
    ):
        raise ValueError(
            f"{field_name} phải có timezone"
        )

    return value.astimezone(timezone.utc)

class GoldProvenance(BaseModel):
    """
    Metadata đi kèm retrieval_gold.jsonl.

    Object này phải được lưu trong:

        data/evaluation/retrieval_gold.meta.json

    Nó được tách biệt khỏi tệp JSONL để mỗi dòng JSONL chỉ tuân theo đúng một lược đồ: GoldQuery.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    gold_set_id: str = Field(
        default=GOLD_SET_ID,
        min_length=1,
    )
    gold_set_version: str = Field(
        min_length=1,
    )
    gold_schema_version: str = Field(
        default=GOLD_SCHEMA_VERSION,
        min_length=1,
    )

    corpus_schema_version: str = Field(
        min_length=1,
    )
    corpus_ingestion_version: str = Field(
        min_length=1,
    )
    corpus_chunks_sha256: str
    source_sha256: str

    query_count: int = Field(
        ge=0,
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )

    review_status: GoldReviewStatus = "draft"

    reviewer: Optional[str] = None
    review_timestamp: Optional[datetime] = None
    notes: Optional[str] = None

    @field_validator(
        "gold_set_id",
        "gold_set_version",
        "gold_schema_version",
        "corpus_schema_version",
        "corpus_ingestion_version",
    )
    @classmethod
    def validate_required_text(
        cls,
        value: str,
        info,
    ) -> str:
        return _normalize_required_text(
            value,
            field_name=info.field_name,
        )

    @field_validator(
        "corpus_chunks_sha256",
        "source_sha256",
    )
    @classmethod
    def validate_sha256(
        cls,
        value: str,
    ) -> str:
        return validate_sha256_hex(value)

    @field_validator(
        "created_at",
        "updated_at",
        "review_timestamp",
    )
    @classmethod
    def validate_datetime(
        cls,
        value: Optional[datetime],
        info,
    ) -> Optional[datetime]:
        return _normalize_datetime_utc(
            value,
            field_name=info.field_name,
        )

    @field_validator(
        "reviewer",
        "notes",
    )
    @classmethod
    def normalize_optional_text(cls,value: Optional[str],) -> Optional[str]:
        return _normalize_optional_text(value)

    @model_validator(mode="after")
    def validate_review_state(self,) -> "GoldProvenance":
        if self.updated_at < self.created_at:
            raise ValueError(
                "updated_at không được trước created_at"
            )

        if self.review_status == "draft":
            if self.review_timestamp is not None:
                raise ValueError("Gold set draft không được có review_timestamp")

        if self.review_status in {
            "reviewed",
            "approved",
        }:
            if not self.reviewer:
                raise ValueError("Gold set reviewed/approved phải có reviewer")

            if self.review_timestamp is None:
                raise ValueError("Gold set reviewed/approved phải có review_timestamp")

        return self

class GoldQuery(BaseModel):
    """
    Một truy vấn truy xuất-đánh giá
    """

    model_config=ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True
    )

    query_id:str=Field(
        min_length=1,
        pattern=QUERY_ID_PATTERN.pattern
    )

    question:str=Field(min_length=1)

    category: GoldCategory
    difficulty:GoldDifficulty="easy"
    intent: GoldIntent

    query_features:tuple[GoldQueryFeature,...]=()
    relevant_chunk_ids:tuple[UUID,...]=()                       # ID của các đoạn chunk chứa trực tiếp đáp án
    supporting_chunk_ids:tuple[UUID,...]=()                     # ID của các đoạn văn bản phụ trợ. Thường là các chunk chứa tiêu đề hoặc ngữ cảnh nền
    acceptable_alternative_chunk_ids: tuple[UUID,...] = ()      # Phương án dự phòng. Đôi khi tài liệu có 2 đoạn văn nói về cùng 1 thứ

    relevant_pages:tuple[int,...]=()                            # Trang tài liệu chứa đáp án
    relevant_table_group_ids:tuple[UUID,...]=()                 # ID của các nhóm bảng

    expected_answer_facts: tuple[str,...]=()                    # Danh sách các "ý chính" mà câu trả lời của AI bắt buộc phải đề cập
    must_match_tokens: tuple[str,...] = ()

    is_answerable: bool = True                                  # Xác định xem câu hỏi này có đáp án trong tài liệu hay không
    negative_reason: Optional[NegativeReason] = None            # Nếu is_answerable = False, phải ghi rõ lý do tại sao

    source_reviewed: bool = False
    reviewer: Optional[str] = None
    review_timestamp: Optional[datetime] = None
    notes: Optional[str] = None

    @field_validator("query_id","question")
    @classmethod
    def validate_required_text(cls,value:str,info,):
        return _normalize_required_text(value=value,field_name=info.field_name)
    
    @field_validator("reviewer","notes")
    @classmethod
    def validate_optional_text(cls,value: Optional[str],) -> Optional[str]:
        return _normalize_optional_text(value)

    @field_validator("expected_answer_facts","must_match_tokens")
    @classmethod
    def validate_text_tuple(cls,values: tuple[str, ...],info,) -> tuple[str, ...]:
        return _normalize_text_tuple(
            values,
            field_name=info.field_name,
        )

    @field_validator(
        "query_features",
        "relevant_chunk_ids",
        "supporting_chunk_ids",
        "acceptable_alternative_chunk_ids",
        "relevant_table_group_ids",
    )
    @classmethod
    def validate_unique_values(cls,values: tuple[Any, ...],info,) -> tuple[Any, ...]:
        return _validate_unique_tuple(
            values,
            field_name=info.field_name,
        )

    @field_validator("relevant_pages", mode="before")
    @classmethod
    def validate_relevant_pages(cls, values: Any) -> tuple[int, ...]:
        if not isinstance(values, (list, tuple)):
            raise ValueError("relevant_pages phải là list hoặc tuple")

        if any(
            isinstance(page, bool)
            or not isinstance(page, int)
            or page < 1
            for page in values
        ):
            raise ValueError("relevant_pages phải chứa số nguyên >= 1")

        values_tuple = tuple(values)
        normalized=tuple(sorted(set(values)))

        if values_tuple != normalized:
            raise ValueError("relevant_pages phải tăng dần và không trùng")

        return normalized
    
    @field_validator("review_timestamp")
    @classmethod
    def validate_review_timestamp(cls,value: Optional[datetime],) -> Optional[datetime]:
        return _normalize_datetime_utc(
            value,
            field_name="review_timestamp",
        )

    @model_validator(mode="after")
    def validate_query_identity(self)->"GoldQuery":
        match=QUERY_ID_PATTERN.fullmatch(self.query_id)

        if match is None:
            raise ValueError("query_id không đúng pattern")
        
        expected_prefix=CATEGORY_PREFIX[self.category]
        actual_prefix=self.query_id.rsplit("-",maxsplit=1)[0]

        if expected_prefix!=actual_prefix:
            raise ValueError(
                "Prefix query_id không khớp category: "
                f"expected={expected_prefix!r}, "
                f"actual={actual_prefix!r}"
            )
        
        allowed_intent=CATEGORY_ALLOWED_INTENTS[self.category]

        if self.intent not in allowed_intent:
            raise ValueError(
                f"intent={self.intent!r} không hợp lệ "
                f"cho category={self.category!r}"
            )
        
        return self
    
    @model_validator(mode="after")
    def validate_evidence_sets(self)->"GoldQuery":
        relevant=set(self.relevant_chunk_ids)
        supporting=set(self.supporting_chunk_ids)
        alternatives=set(self.acceptable_alternative_chunk_ids)

        overlaps={
            "relevant/supporting":(relevant & supporting),
            "relevant/alternatives": (relevant & alternatives),
            "supporting/alternatives":(supporting & alternatives)
        }

        messages=[
            f"{name}: {sorted(map(str, values))}"
            for name,values in overlaps.items() if values
        ]

        if messages:
            raise ValueError(
                "Evidence sets không được overlap: "
                + "; ".join(messages)
            )

        return self
    
    @model_validator(mode="after")
    def validate_answerability(self)->"GoldQuery":
        has_any_evidence=any(
            (
                self.relevant_chunk_ids,
                self.supporting_chunk_ids,
                self.acceptable_alternative_chunk_ids,
                self.relevant_pages,
                self.relevant_table_group_ids,
            )
        )

        if self.is_answerable:
            if self.category=="negative":
                raise ValueError("Query answerable không được có category negative")
            
            if self.negative_reason is not None:
                raise ValueError("Positive query không được có negative_reason")
            
            if not self.relevant_chunk_ids:
                raise ValueError("Positive query phải có relevant_chunk_ids")
            
            if not self.relevant_pages:
                raise ValueError("Positive query phải có relevant_pages")

            if not self.expected_answer_facts:
                raise ValueError("Positive query phải có expected_answer_facts")
            
        else:
            if self.category != "negative":
                raise ValueError(
                    "Query không answerable phải có "
                    "category negative"
                )

            if self.negative_reason is None:
                raise ValueError(
                    "Negative query phải có "
                    "negative_reason"
                )

            if has_any_evidence:
                raise ValueError(
                    "Negative query không được chứa evidence"
                )

            if self.expected_answer_facts:
                raise ValueError(
                    "Negative query không được có "
                    "expected_answer_facts"
                )

            if self.must_match_tokens:
                raise ValueError(
                    "Negative query không được có "
                    "must_match_tokens"
                )

        return self
    
    @model_validator(mode="after")
    def validate_review_state(self)->"GoldQuery":
        if self.source_reviewed:
            if not self.reviewer:
                raise ValueError(
                    "Record đã review phải có reviewer"
                )
            if self.review_timestamp is None:
                raise ValueError(
                    "Record đã review phải có "
                    "review_timestamp"
                )
        else:
            if self.reviewer is not None or self.review_timestamp is not None:
                raise ValueError("Record chưa review không được có reviewer/review_timestamp")
            
        if self.category in {"ambiguous","negative"} and not self.notes:
            raise ValueError(
                "Ambiguous/negative query phải có notes"
            )
        
        if self.acceptable_alternative_chunk_ids and not self.notes:
            raise ValueError(
                "Query có alternative evidence phải giải thích trong notes")
        
        return self
    
class GoldCoverage(BaseModel):
    model_config=ConfigDict(
        extra="forbid",
        frozen=True
    )

    total_queries:int=Field(ge=0)
    category_counts: dict[str, int]
    difficulty_counts: dict[str, int]
    intent_counts: dict[str, int]
    feature_counts: dict[str, int]

    reviewed_count: int = Field(ge=0)
    answerable_count: int = Field(ge=0)
    negative_count: int = Field(ge=0)

    table_group_query_counts: dict[str, int]

class GoldDataset(BaseModel):
    """
    Dataset lưu trong bộ nhớ

    Dữ liệu này không được tạo thành từ một đối tượng JSON lớn duy nhất.
    Nó được tập hợp từ `retrieval_gold.meta.json` và `retrieval_gold.jsonl`
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    provenance: GoldProvenance
    queries: tuple[GoldQuery, ...]

    @model_validator(mode="after")
    def validate_dataset(self)->"GoldDataset":
        errors: list[str] = []

        if self.provenance.query_count!= len(self.queries):
            errors.append(
                "query_count không khớp JSONL: "
                f"metadata={self.provenance.query_count}, "
                f"actual={len(self.queries)}"
            )
        
        query_ids=[query.query_id for query in self.queries]

        duplicate_ids = sorted(
            query_id
            for query_id, count in Counter(query_ids).items()
            if count > 1
        )

        if duplicate_ids:
            errors.append("query_id trùng: " f"{duplicate_ids}")

        if self.provenance.review_status in {"reviewed","approved"}:
            unreviewed = [
                query.query_id
                for query in self.queries
                if not query.source_reviewed
            ]
            if unreviewed:
                errors.append(
                    "Gold set reviewed/approved nhưng còn record chưa review: "f"{unreviewed}"
                )
            
        if self.provenance.review_status=="approved":
            category_counts=Counter(query.category for query in self.queries)

            for category,expected_count in APPROVED_CATEGORY_QUOTAS.items():
                actual_count=category_counts.get(category,0)
                if actual_count!=expected_count:
                    errors.append(
                        "Approved quota không khớp cho "
                        f"{category}: "
                        f"expected={expected_count}, "
                        f"actual={actual_count}"
                    )
            
            expected_total=sum(APPROVED_CATEGORY_QUOTAS.values())

            if len(self.queries)!=expected_total:
                errors.append(
                    "Approved gold set phải có đúng "
                    f"{expected_total} query"
                )
        if errors:
            raise ValueError("; ".join(errors))

        return self
    
    def coverage(self)->GoldCoverage:

        category_counts = Counter(
            query.category
            for query in self.queries
        )
        difficulty_counts = Counter(
            query.difficulty
            for query in self.queries
        )
        intent_counts = Counter(
            query.intent
            for query in self.queries
        )
        feature_counts = Counter(
            feature
            for query in self.queries
            for feature in query.query_features
        )
        table_group_counts = Counter(
            str(group_id)
            for query in self.queries
            for group_id in (
                query.relevant_table_group_ids
            )
        )

        return GoldCoverage(
            total_queries=len(self.queries),
            category_counts=dict(
                sorted(category_counts.items())
            ),
            difficulty_counts=dict(
                sorted(difficulty_counts.items())
            ),
            intent_counts=dict(
                sorted(intent_counts.items())
            ),
            feature_counts=dict(
                sorted(feature_counts.items())
            ),
            reviewed_count=sum(
                query.source_reviewed
                for query in self.queries
            ),
            answerable_count=sum(
                query.is_answerable
                for query in self.queries
            ),
            negative_count=sum(
                not query.is_answerable
                for query in self.queries
            ),
            table_group_query_counts=dict(
                sorted(table_group_counts.items())
            ),
        )

def _normalize_question(question:str):
    return " ".join(question.casefold().split()).strip(" ?.!")

def load_gold_provenance(path: Path) -> GoldProvenance:
    resolved_path = Path(path)

    if not resolved_path.is_file():
        raise FileNotFoundError(
            "Không tìm thấy gold metadata: "
            f"{resolved_path}"
        )

    try:
        return GoldProvenance.model_validate_json(
            resolved_path.read_text(
                encoding="utf-8"
            )
        )
    except ValidationError as exc:
        raise GoldValidationError(
            [
                "Gold metadata không hợp lệ: "
                f"{error}"
                for error in exc.errors(
                    include_url=False,
                    include_input=False,
                )
            ]
        ) from exc

def load_gold_queries_jsonl(path: Path,) -> tuple[GoldQuery, ...]:
    resolved_path = Path(path)

    if not resolved_path.is_file():
        raise FileNotFoundError(
            "Không tìm thấy gold JSONL: "
            f"{resolved_path}"
        )

    queries: list[GoldQuery] = []
    errors: list[str] = []

    with resolved_path.open("r",encoding="utf-8",newline="",) as stream:
        for line_number, line in enumerate(stream,start=1,):
            if not line.strip():
                errors.append(
                    f"Dòng {line_number}: "
                    "JSONL không được có dòng rỗng"
                )
                continue

            try:
                query = GoldQuery.model_validate_json(
                    line
                )
            except ValidationError as exc:
                for error in exc.errors(include_url=False,include_input=False,):
                    errors.append(f"Dòng {line_number}: {error}")
                continue

            queries.append(query)

    if not queries and not errors:
        errors.append(
            "Gold JSONL không chứa query nào"
        )

    if errors:
        raise GoldValidationError(errors)

    return tuple(queries)

def load_gold_dataset(*,metadata_path: Path,queries_path: Path,) -> GoldDataset:
    provenance = load_gold_provenance(
        metadata_path
    )
    queries = load_gold_queries_jsonl(
        queries_path
    )

    try:
        return GoldDataset(
            provenance=provenance,
            queries=queries,
        )
    except ValidationError as exc:
        raise GoldValidationError(
            [
                f"Dataset invariant lỗi: {error}"
                for error in exc.errors(
                    include_url=False,
                    include_input=False,
                )
            ]
        ) from exc

def load_corpus_records(chunks_path: Path,) -> dict[str, dict[str, Any]]:
    """
    Load serialized corpus records indexed by chunk_id.
    """

    resolved_path = Path(chunks_path)

    if not resolved_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy corpus JSONL: "
            f"{resolved_path}"
        )

    records: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    with resolved_path.open("r",encoding="utf-8",newline="",) as stream:
        for line_number, line in enumerate(stream,start=1,):
            if not line.strip():
                errors.append(
                    f"Corpus dòng {line_number} rỗng"
                )
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(
                    f"Corpus dòng {line_number}: "
                    f"{exc.msg}"
                )
                continue

            if not isinstance(record, dict):
                errors.append(
                    f"Corpus dòng {line_number} "
                    "không phải object"
                )
                continue

            raw_chunk_id = record.get("chunk_id")

            try:
                chunk_id = str(
                    UUID(str(raw_chunk_id))
                )
            except (
                TypeError,
                ValueError,
                AttributeError,
            ):
                errors.append(
                    f"Corpus dòng {line_number}: "
                    "chunk_id không hợp lệ"
                )
                continue

            if chunk_id in records:
                errors.append(
                    f"Corpus có chunk_id trùng: "
                    f"{chunk_id}"
                )
                continue

            records[chunk_id] = record

    if errors:
        raise GoldValidationError(errors)

    return records

def validate_gold_dataset_against_corpus(
    *,
    dataset: GoldDataset,
    manifest_path: Path,
    chunks_path: Path,
) -> GoldCoverage:
    """
    Kiểm tra tính hợp lệ của các nhãn gold so với tập dữ liệu chunks.

    Function này phải được thực thi trước khi bất kỳ phép đo hiệu năng embedded nào được thực hiện.
    """

    manifest = load_ingestion_manifest(manifest_path)

    errors: list[str] = []

    _validate_provenance_against_manifest(
        provenance=dataset.provenance,
        manifest=manifest,
        chunks_path=Path(chunks_path),
        errors=errors,
    )

    corpus = load_corpus_records(
        chunks_path
    )

    table_group_sizes = Counter(
        record["table_group_id"]
        for record in corpus.values()
        if record.get("table_group_id")
    )

    for query in dataset.queries:
        _validate_query_against_corpus(
            query=query,
            corpus=corpus,
            table_group_sizes=table_group_sizes,
            errors=errors,
        )

    if (
        dataset.provenance.review_status
        == "approved"
    ):
        _validate_approved_coverage(
            dataset=dataset,
            table_group_sizes=table_group_sizes,
            errors=errors,
        )

    if errors:
        raise GoldValidationError(errors)

    return dataset.coverage()

def _validate_provenance_against_manifest(
    *,
    provenance: GoldProvenance,
    manifest: IngestionManifest,
    chunks_path: Path,
    errors: list[str],
) -> None:
    if (
        provenance.corpus_schema_version
        != manifest.schema_version
    ):
        errors.append(
            "corpus_schema_version không khớp manifest"
        )

    if (
        provenance.corpus_ingestion_version
        != manifest.ingestion_version
    ):
        errors.append(
            "corpus_ingestion_version không khớp manifest"
        )

    if (
        provenance.corpus_chunks_sha256
        != manifest.chunks_sha256
    ):
        errors.append(
            "corpus_chunks_sha256 không khớp manifest"
        )

    if (
        provenance.source_sha256
        != manifest.source_sha256
    ):
        errors.append(
            "source_sha256 không khớp manifest"
        )

    actual_chunks_hash = sha256_file(
        chunks_path
    )

    if actual_chunks_hash != manifest.chunks_sha256:
        errors.append(
            "processed_chunks.jsonl đã thay đổi "
            "so với ingestion manifest"
        )


def _validate_query_against_corpus(
    *,
    query: GoldQuery,
    corpus: Mapping[str, dict[str, Any]],
    table_group_sizes: Mapping[str, int],
    errors: list[str],
) -> None:
    query_prefix = f"[{query.query_id}]"

    evidence_groups = {
        "relevant": query.relevant_chunk_ids,
        "supporting": query.supporting_chunk_ids,
        "alternative": (
            query.acceptable_alternative_chunk_ids
        ),
    }

    resolved: dict[
        str,
        list[dict[str, Any]],
    ] = {
        name: []
        for name in evidence_groups
    }

    for group_name, chunk_ids in (
        evidence_groups.items()
    ):
        for chunk_uuid in chunk_ids:
            chunk_id = str(chunk_uuid)
            record = corpus.get(chunk_id)

            if record is None:
                errors.append(
                    f"{query_prefix} "
                    f"{group_name} chunk không tồn tại: "
                    f"{chunk_id}"
                )
                continue

            resolved[group_name].append(
                record
            )

    all_records = [
        record
        for records in resolved.values()
        for record in records
    ]

    actual_pages = tuple(
        sorted(
            {
                int(page)
                for record in all_records
                for page in record.get("page_numbers",[],)
            }
        )
    )

    if (query.is_answerable and actual_pages != query.relevant_pages):
        errors.append(
            f"{query_prefix} relevant_pages "
            "không khớp evidence: "
            f"declared={query.relevant_pages}, "
            f"actual={actual_pages}"
        )

    relevant_records = resolved["relevant"]

    if query.category == "contact":
        invalid = [
            record["chunk_id"]
            for record in relevant_records
            if not record.get("is_contact_card")
        ]

        if invalid:
            errors.append(
                f"{query_prefix} contact query "
                "trỏ tới non-contact chunks: "
                f"{invalid}"
            )

    if query.category in {
        "table_one_page",
        "table_multi_page",
    }:
        invalid = [
            record["chunk_id"]
            for record in relevant_records
            if not record.get("is_table")
        ]

        if invalid:
            errors.append(
                f"{query_prefix} table query "
                "trỏ tới non-table chunks: "
                f"{invalid}"
            )

    if query.category == "body_cross_page":
        invalid = [
            record["chunk_id"]
            for record in relevant_records
            if (
                record.get("is_table")
                or record.get("is_contact_card")
                or len(record.get("page_numbers",[],)) < 2
            )
        ]

        if invalid:
            errors.append(
                f"{query_prefix} cross-page query "
                "trỏ tới chunk không phải body "
                "xuyên trang: "
                f"{invalid}"
            )

    actual_groups = {
        str(record["table_group_id"])
        for record in all_records
        if record.get("table_group_id")
    }
    declared_groups = {
        str(group_id)
        for group_id in (query.relevant_table_group_ids)
    }

    if actual_groups != declared_groups:
        errors.append(
            f"{query_prefix} table groups không khớp: "
            f"declared={sorted(declared_groups)}, "
            f"actual={sorted(actual_groups)}"
        )

    if query.category == "table_one_page":
        invalid_groups = [
            group_id
            for group_id in actual_groups
            if table_group_sizes.get(group_id,0,) != 1
        ]

        if invalid_groups:
            errors.append(
                f"{query_prefix} table_one_page "
                "trỏ tới multi-page group: "
                f"{invalid_groups}"
            )

    if query.category == "table_multi_page":
        invalid_groups = [
            group_id
            for group_id in actual_groups
            if table_group_sizes.get(group_id,0,) <= 1
        ]

        if invalid_groups:
            errors.append(
                f"{query_prefix} table_multi_page "
                "không thuộc multi-page group: "
                f"{invalid_groups}"
            )

    if query.must_match_tokens:
        evidence_text = "\n".join(
            str(record.get("content", ""))
            for record in all_records
        ).casefold()

        missing_tokens = [
            token
            for token in query.must_match_tokens
            if token.casefold() not in evidence_text
        ]

        if missing_tokens:
            errors.append(
                f"{query_prefix} must_match_tokens "
                "không xuất hiện trong evidence: "
                f"{missing_tokens}"
            )


def _validate_approved_coverage(
    *,
    dataset: GoldDataset,
    table_group_sizes: Mapping[str, int],
    errors: list[str],
):
    coverage = dataset.coverage()

    multi_page_groups = {
        group_id
        for group_id, size in (table_group_sizes.items())
        if size > 1
    }

    if (len(multi_page_groups)!= REQUIRED_MULTI_PAGE_TABLE_GROUP_COUNT):
        errors.append(
            "Corpus không còn đúng 4 multi-page "
            "table groups như baseline"
        )

    for group_id in sorted(multi_page_groups):
        query_count = (
            coverage.table_group_query_counts.get(group_id,0,)
        )

        if (query_count< REQUIRED_QUERIES_PER_MULTI_PAGE_TABLE_GROUP):
            errors.append(
                "Multi-page table group chưa đủ "
                "coverage: "
                f"group={group_id}, "
                f"queries={query_count}"
            )


def gold_query_to_json(query: GoldQuery) -> str:
    return query.model_dump_json(exclude_none=True,)


def gold_provenance_to_json(provenance: GoldProvenance,) -> str:
    return provenance.model_dump_json(indent=2,exclude_none=True,)
