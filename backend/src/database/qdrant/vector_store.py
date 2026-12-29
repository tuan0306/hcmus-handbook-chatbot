from __future__ import annotations

from dataclasses import dataclass
import math
import re
from threading import Lock
from typing import (
    Any,
    Iterator,
    Mapping,
    Optional,
    Sequence,
)
from uuid import UUID

import numpy as np
from numpy.typing import NDArray
from qdrant_client import QdrantClient, models

from src.ingestion.schema import Chunk
from src.retrieval.sparse.bm25 import Bm25Spec
from src.retrieval.config import IngestionManifest
from src.embeddings.embeddings import EmbeddingModelSpec
from src.retrieval.sparse.vietnamese_preprocessor import VietnameseSparsePreprocessor

FloatVector=NDArray[np.float32]

DEFAULT_DENSE_VECTOR_NAME="dense"
DEFAULT_ALIAS_NAME = "hcmus_handbook_current"
DEFAULT_COLLECTION_PREFIX="hcmus_handbook"

DEFAULT_UPSERT_BATCH_SIZE = 64
DEFAULT_SEARCH_LIMIT = 10
DEFAULT_SCROLL_LIMIT = 256

NORMALIZED_VECTOR_TOLERANCE = 1e-3

_SAFE_NAME_PATTERN = re.compile(r"[^a-z0-9_]+")
_MULTIPLE_UNDERSCORES_PATTERN = re.compile(r"_+")

class VectorStoreError(RuntimeError):
    """Base exception của vector-store layer"""

class VectorStoreConfigurationError(VectorStoreError):
    """Cấu hình vector store không hợp lệ."""

class CollectionContractError(VectorStoreError):
    """Collection hiện có không khớp contract dự kiến."""

class PointValidationError(VectorStoreError):
    """Point, vector hoặc payload không hợp lệ."""

class VectorStoreOperationError(VectorStoreError):
    """Một Qdrant operation thất bại."""

class CollectionVerificationError(VectorStoreError):
    """Collection staging không vượt qua verification gate."""

class AliasPromotionError(VectorStoreError):
    """Không thể promote alias một cách an toàn."""

@dataclass(frozen=True,slots=True)
class QdrantConnectionConfig:
    """
    Cấu hình kết nối Qdrant.
    """

    url: str="http://localhost:6333"
    api_key: Optional[str]=None
    timeout_seconds: float=30.0
    prefer_grpc: bool=False
    cloud_inference: bool=False

    def __post_init__(self):
        """Chuẩn hóa và kiểm tra các tham số kết nối Qdrant."""
        if not isinstance(self.url,str):
            raise VectorStoreConfigurationError(
                "Qdrant URL phải là string."
            )

        normalized_url=self.url.strip()

        if not normalized_url:
            raise VectorStoreConfigurationError("Qdrant URL không được rỗng.")

        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(float(self.timeout_seconds))
            or self.timeout_seconds <= 0
        ):
            raise VectorStoreConfigurationError("timeout_seconds phải là số hữu hạn lớn hơn 0.")

        if not isinstance(self.prefer_grpc, bool):
            raise VectorStoreConfigurationError("prefer_grpc phải là boolean.")

        if not isinstance(self.cloud_inference, bool):
            raise VectorStoreConfigurationError("cloud_inference phải là boolean.")

        normalized_api_key:Optional[str]=None
        if self.api_key is not None:
            if not isinstance(self.api_key,str):
                raise VectorStoreConfigurationError(
                    "api_key phải là string hoặc None."
                )
            normalized_api_key = self.api_key.strip() or None

        object.__setattr__(self,"url",normalized_url)
        object.__setattr__(self,"api_key",normalized_api_key)
        object.__setattr__(self,"timeout_seconds",float(self.timeout_seconds))

    def build_client(self)->QdrantClient:
        """Khởi tạo QdrantClient từ cấu hình kết nối đã kiểm tra."""
        kwargs:dict[str,Any]={
            "url":self.url,
            "timeout":self.timeout_seconds,
            "prefer_grpc":self.prefer_grpc
        }

        if self.api_key is not None:
            kwargs["api_key"]=self.api_key

        if self.cloud_inference:
            kwargs["cloud_inference"]=True

        return QdrantClient(**kwargs)

@dataclass(frozen=True, slots=True)
class PayloadIndexSpec:
    """Một payload index phải được tạo cho collection."""

    field_name:str
    field_schema: models.PayloadSchemaType

    def __post_init__(self):
        """Chuẩn hóa tên field và kiểm tra kiểu payload index."""
        if not isinstance(self.field_name,str):
            raise VectorStoreConfigurationError(
                "Payload index field_name phải là string."
            )

        normalized_field_name=self.field_name.strip()

        if not normalized_field_name:
            raise VectorStoreConfigurationError(
                "Payload index field_name không được rỗng."
            )

        if not isinstance(self.field_schema,models.PayloadSchemaType):
            raise VectorStoreConfigurationError("field_schema phải là PayloadSchemaType.")

        object.__setattr__(self,"field_name",normalized_field_name)

DEFAULT_PAYLOAD_INDEXES:tuple[PayloadIndexSpec,...]=(
    PayloadIndexSpec("source_file",models.PayloadSchemaType.KEYWORD),
    PayloadIndexSpec("zone",models.PayloadSchemaType.KEYWORD),
    PayloadIndexSpec("page_numbers",models.PayloadSchemaType.INTEGER),
    PayloadIndexSpec("chunk_index",models.PayloadSchemaType.INTEGER),
    PayloadIndexSpec("is_table",models.PayloadSchemaType.BOOL),
    PayloadIndexSpec("is_contact_card",models.PayloadSchemaType.BOOL),
    PayloadIndexSpec("table_group_id",models.PayloadSchemaType.KEYWORD),
    PayloadIndexSpec("doc_title",models.PayloadSchemaType.KEYWORD)
)

def _normalize_name(value: str,*,field_name: str,):
    """Chuẩn hóa một tên bắt buộc và từ chối chuỗi rỗng."""
    if not isinstance(value, str):
        raise VectorStoreConfigurationError(
            f"{field_name} phải là string."
        )

    normalized = value.strip()

    if not normalized:
        raise VectorStoreConfigurationError(
            f"{field_name} không được rỗng."
        )

    return normalized

def _validate_sha256(value:str,*,field_name:str):
    """Kiểm tra và chuẩn hóa chuỗi SHA-256 hexadecimal."""
    if not isinstance(value,str):
        raise VectorStoreConfigurationError(f"{field_name} phải là string.")

    normalized=value.strip().lower()

    if len(normalized)!=64:
        raise VectorStoreConfigurationError(f"{field_name} phải có đúng 64 ký tự.")

    try:
        int(normalized,16)
    except ValueError as exc:
        raise VectorStoreConfigurationError(f"{field_name} không phải SHA-256 hexadecimal.") from exc

    return normalized

def _safe_collection_component(value:str):
    """Chuyển một thành phần tên collection về định dạng Qdrant an toàn."""
    normalized=value.strip().lower()
    normalized=normalized.replace(".","_")
    normalized=_SAFE_NAME_PATTERN.sub("_",normalized)
    normalized=_MULTIPLE_UNDERSCORES_PATTERN.sub("_",normalized)
    normalized=normalized.strip("_")
    if not normalized:
        raise VectorStoreConfigurationError("Collection name component trở thành chuỗi rỗng sau normalize.")

    return normalized

def _safe_model_component(model_name: str) -> str:
    """Lấy tên model cuối đường dẫn làm thành phần collection an toàn."""
    model_leaf = model_name.rsplit("/", maxsplit=1)[-1]
    return _safe_collection_component(model_leaf)

def _validate_positive_int(value:int,*,field_name:str)->None:
    """Yêu cầu giá trị là số nguyên dương và không phải boolean."""
    if (
        isinstance(value,bool)
        or not isinstance(value,int)
        or value<1
    ):
        raise VectorStoreConfigurationError(
            f"{field_name} phải là số nguyên dương."
        )

def _validate_positive_finite_float(value: object, *, field_name: str) -> float:
    """Yêu cầu giá trị là số thực hữu hạn lớn hơn 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VectorStoreConfigurationError(f"{field_name} phải là số hữu hạn lớn hơn 0.")
        
    normalized = float(value)
    
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise VectorStoreConfigurationError(f"{field_name} phải là số hữu hạn lớn hơn 0.")
        
    return normalized

def _validate_non_negative_int(value:int,*,field_name:str)->None:
    """Yêu cầu giá trị là số nguyên không âm và không phải boolean."""
    if (
        isinstance(value,bool)
        or not isinstance(value,int)
        or value<0
    ):
        raise VectorStoreConfigurationError(
            f"{field_name} phải là số nguyên không âm."
        )

def _validate_vector_matrix(
    *,
    vectors: Any,
    expected_rows: int,
    expected_dimension: int,
    require_normalized: bool,
) -> NDArray[np.float32]:
    """Kiểm tra shape, giá trị hữu hạn và norm của một vector matrix."""
    try:
        matrix = np.asarray(vectors,
            dtype=np.float32,)
    except (TypeError, ValueError) as exc:
        raise PointValidationError(
            "vectors không thể chuyển thành float32 matrix."
        ) from exc

    if matrix.ndim != 2:
        raise PointValidationError(
            "vectors phải là matrix hai chiều, "
            f"actual_shape={matrix.shape!r}."
        )

    expected_shape = (expected_rows,expected_dimension,)

    if matrix.shape != expected_shape:
        raise PointValidationError(
            "Vector matrix shape không khớp: "
            f"expected={expected_shape}, "
            f"actual={matrix.shape}."
        )

    if not np.isfinite(matrix).all():
        invalid_count = int(matrix.size - np.count_nonzero(np.isfinite(matrix)))

        raise PointValidationError(
            "Vector matrix chứa NaN hoặc Inf: "
            f"invalid_values={invalid_count}."
        )

    if expected_rows > 0:
        norms = np.linalg.norm(matrix.astype(np.float64, copy=False),axis=1,)

        zero_indexes = np.flatnonzero(norms <= 1e-12)

        if zero_indexes.size:
            raise PointValidationError(
                "Vector matrix chứa zero vectors tại indexes="
                f"{zero_indexes[:10].tolist()}."
            )

        if require_normalized:
            maximum_error = float(np.max(np.abs(norms - 1.0)))

            if maximum_error > NORMALIZED_VECTOR_TOLERANCE:
                raise PointValidationError(
                    "Vector matrix không được normalize đúng: "
                    f"min_norm={float(norms.min()):.8f}, "
                    f"max_norm={float(norms.max()):.8f}, "
                    f"maximum_error={maximum_error:.8f}, "
                    "tolerance="
                    f"{NORMALIZED_VECTOR_TOLERANCE:.8f}."
                )

    return np.ascontiguousarray(matrix,dtype=np.float32,)

def _normalize_uuid(value: str,*,field_name: str,):
    """Chuẩn hóa UUID về canonical string hoặc báo lỗi payload."""
    try:
        return str(UUID(str(value).strip()))
    except (TypeError, ValueError, AttributeError) as exc:
        raise PointValidationError(
            f"{field_name} không phải UUID hợp lệ: {value!r}."
        ) from exc

def _validate_dense_vector(
    vector: Sequence[float],
    *,
    expected_dimension: int,
    require_normalized: bool,
    context: str,
) -> tuple[float, ...]:
    """Kiểm tra một dense vector trước khi gửi tới Qdrant."""
    if isinstance(vector, (str, bytes)):
        raise PointValidationError(f"{context}: vector không được là string/bytes.")

    try:
        array = np.asarray(vector,dtype=np.float32,)
    except (TypeError, ValueError) as exc:
        raise PointValidationError(
            f"{context}: vector không thể chuyển thành float32."
        ) from exc

    if array.ndim != 1:
        raise PointValidationError(
            f"{context}: vector phải có một chiều, "
            f"actual_shape={array.shape!r}."
        )

    if array.shape[0] != expected_dimension:
        raise PointValidationError(
            f"{context}: dimension không khớp, "
            f"expected={expected_dimension}, "
            f"actual={array.shape[0]}."
        )

    if not np.isfinite(array).all():
        raise PointValidationError(f"{context}: vector chứa NaN hoặc Inf.")

    norm = float(
        np.linalg.norm(array.astype(np.float64, copy=False))
    )

    if norm <= 1e-12:
        raise PointValidationError(f"{context}: zero vector không hợp lệ.")

    if (require_normalized and abs(norm - 1.0) > NORMALIZED_VECTOR_TOLERANCE):
        raise PointValidationError(
            f"{context}: vector norm không gần 1.0, "
            f"norm={norm:.8f}, "
            "tolerance="
            f"{NORMALIZED_VECTOR_TOLERANCE:.8f}."
        )

    return tuple(float(value) for value in array)

def _validate_json_payload(value: Any,*,context: str,path: str = "payload") -> None:
    """
    Xác nhận payload chỉ chứa kiểu dữ liệu JSON/Qdrant an toàn
    """

    if value is None:
        return

    if isinstance(value, bool):
        return

    if isinstance(value, str):
        return

    if isinstance(value, int):
        return

    if isinstance(value, float):
        if not math.isfinite(value):
            raise PointValidationError(f"{context}: {path} chứa float NaN/Inf.")
        return

    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise PointValidationError(f"{context}: key tại {path} phải là string.")

            _validate_json_payload(
                child,
                context=context,
                path=f"{path}.{key}",
            )
        return

    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _validate_json_payload(
                child,
                context=context,
                path=f"{path}[{index}]",
            )
        return

    raise PointValidationError(
        f"{context}: {path} chứa kiểu không hỗ trợ "
        f"{type(value).__name__}."
    )

def _batched(items:Sequence[VectorPoint],batch_size:int)->Iterator[tuple[VectorPoint,...]]:
    """Chia tuần tự VectorPoint thành các batch có kích thước giới hạn."""
    for start in range(0,len(items),batch_size):
        yield tuple(items[start:start+batch_size])

def _extract_named_vector(raw_vectors:Any,*,vector_name:str):
    """Đọc một named vector từ response Qdrant và chuẩn hóa thành tuple."""
    if raw_vectors is None:
        return None

    if isinstance(raw_vectors,Mapping):
        raw_vector=raw_vectors.get(vector_name)
    else:
        raw_vector=raw_vectors

    if raw_vector is None:
        return None

    try:
        return tuple(float(value) for value in raw_vector)
    except (TypeError, ValueError) as exc:
        raise PointValidationError(
            "Qdrant trả vector không hợp lệ cho "
            f"{vector_name!r}."
        ) from exc

def _record_to_search_hit(record:Any,*,vector_name:str)->SearchHit:
    """Chuyển Qdrant record không có search score thành SearchHit."""
    payload=(
        dict(record.payload)
        if record.payload is not None
        else {}
    )

    return SearchHit(
        point_id=str(record.id),
        score=0.0,
        payload=payload,
        vector=_extract_named_vector(
            getattr(record,"vector",None),
            vector_name=vector_name
        )
    )

def _scored_point_to_search_hit(point: Any,*,vector_name: str) -> SearchHit:
    """Chuyển Qdrant scored point thành SearchHit có score và payload."""
    payload = (
        dict(point.payload)
        if point.payload is not None
        else {}
    )

    return SearchHit(
        point_id=str(point.id),
        score=float(point.score),
        payload=payload,
        vector=_extract_named_vector(
            getattr(point, "vector", None),
            vector_name=vector_name,
        ),
    )

def _safe_optional_int(value: Any) -> int:
    """Tạo sort key integer an toàn; giá trị sai kiểu được xếp cuối."""
    if isinstance(value, bool):
        return 2**63 - 1

    if isinstance(value, int):
        return value

    return 2**63 - 1

@dataclass(frozen=True,slots=True)
class CollectionContract:
    """
    Contract bất biến của một physical Qdrant collection.

    Tên collection chứa corpus hash và embedding fingerprint để tránh ghi nhầm vector từ model khác vào cùng collection.
    """

    collection_prefix:str
    corpus_schema_version:str
    ingestion_version:str
    corpus_sha256:str
    source_sha256:str

    embedding_model:str
    embedding_revision:str
    embedding_fingerprint:str

    vector_size:int
    vector_name:str=DEFAULT_DENSE_VECTOR_NAME
    distance:models.Distance=models.Distance.COSINE
    normalized_embeddings:bool=True

    bm25_spec:Optional[Bm25Spec]=None

    on_disk_vectors:bool=False
    payload_indexes:tuple[PayloadIndexSpec,...]=(DEFAULT_PAYLOAD_INDEXES)

    def __post_init__(self):
        """Kiểm tra toàn bộ collection, embedding và payload-index contract."""
        required_text_fields=(
            "collection_prefix",
            "corpus_schema_version",
            "ingestion_version",
            "embedding_model",
            "embedding_revision",
            "vector_name"
        )

        for field_name in required_text_fields:
            value=getattr(self,field_name)

            if not isinstance(value,str) or not value.strip():
                raise VectorStoreConfigurationError(f"{field_name} không được rỗng.")

            object.__setattr__(self,field_name,value.strip())

        object.__setattr__(self,"source_sha256",_validate_sha256(self.source_sha256,field_name="source_sha256"))
        object.__setattr__(self,"corpus_sha256",_validate_sha256(self.corpus_sha256,field_name="corpus_sha256"))
        object.__setattr__(self,"embedding_fingerprint",_validate_sha256(self.embedding_fingerprint,field_name="embedding_fingerprint"))

        if (
            isinstance(self.vector_size,bool)
            or not isinstance(self.vector_size,int)
            or self.vector_size<1
        ):
            raise VectorStoreConfigurationError("vector_size phải là số nguyên dương.")

        if not isinstance(self.distance,models.Distance):
            raise VectorStoreConfigurationError(
                "distance phải là qdrant_client.models.Distance."
            )

        if not isinstance(self.normalized_embeddings, bool):
            raise VectorStoreConfigurationError(
                "normalized_embeddings phải là boolean."
            )

        if self.bm25_spec is not None and not isinstance(self.bm25_spec,Bm25Spec,):
            raise VectorStoreConfigurationError(
                "bm25_spec phải là Bm25Spec hoặc None."
            )

        if not isinstance(self.on_disk_vectors, bool):
            raise VectorStoreConfigurationError(
                "on_disk_vectors phải là boolean."
            )

        try:
            normalized_indexes=tuple(self.payload_indexes)
        except TypeError as exc:
            raise VectorStoreConfigurationError(
                "payload_indexes phải là một sequence."
            ) from exc

        for index,index_spec in enumerate(normalized_indexes):
            if not isinstance(index_spec,PayloadIndexSpec):
                raise VectorStoreConfigurationError(
                    f"payload_indexes[{index}] phải là PayloadIndexSpec."
                )

        names=[index.field_name for index in normalized_indexes]

        duplicate_names=sorted(
            name
            for name in set(names)
            if names.count(name)>1
        )

        if duplicate_names:
            raise VectorStoreConfigurationError(
                "Payload index bị trùng field: "
                f"{duplicate_names}."
            )

        object.__setattr__(self,"payload_indexes",normalized_indexes)

    @property
    def collection_name(self):
        """Sinh tên physical collection deterministic từ corpus và model."""
        prefix=_safe_collection_component(self.collection_prefix)
        schema=_safe_collection_component(self.corpus_schema_version)
        model=_safe_model_component(self.embedding_model)

        components=(
            prefix,
            f"v{schema}",
            model,
            self.corpus_sha256[:12],
            self.embedding_fingerprint[:12],
        )

        if self.bm25_spec is not None:
            components+=("bm25",self.bm25_spec.fingerprint[:12])

        return "_".join(components)

    @property
    def metadata_payload(self)->dict[str,Any]:
        """
        Metadata được gắn vào mọi point.
        """

        metadata={
            "schema_version": self.corpus_schema_version,
            "ingestion_version": self.ingestion_version,
            "corpus_sha256": self.corpus_sha256,
            "source_sha256": self.source_sha256,
            "embedding_model": self.embedding_model,
            "embedding_revision": self.embedding_revision,
            "embedding_fingerprint": self.embedding_fingerprint,
            "embedding_vector_name": self.vector_name,
            "embedding_dimension": self.vector_size,
            "embedding_normalized": self.normalized_embeddings
        }

        if self.bm25_spec is not None:
            metadata.update(
                {
                    "bm25_vector_name": self.bm25_spec.vector_name,
                    "bm25_model_name": self.bm25_spec.model_name,
                    "bm25_fingerprint": self.bm25_spec.fingerprint,
                    "bm25_config": self.bm25_spec.config_payload(),
                }
            )

        return metadata

    @classmethod
    def from_manifest_and_embedding(
        cls,
        *,
        manifest: IngestionManifest,
        embedding_spec: EmbeddingModelSpec,
        collection_prefix: str = DEFAULT_COLLECTION_PREFIX,
        vector_name: str = DEFAULT_DENSE_VECTOR_NAME,
        bm25_spec: Optional[Bm25Spec] = None,
        distance: models.Distance = models.Distance.COSINE,
        on_disk_vectors: bool = False,
        payload_indexes: Sequence[PayloadIndexSpec] = (DEFAULT_PAYLOAD_INDEXES),
    )->"CollectionContract":
        """Tạo collection contract từ ingestion manifest và embedding spec."""

        if embedding_spec.revision is None:
            raise VectorStoreConfigurationError(
                "Embedding revision phải được khóa trước khi tạo Qdrant collection."
            )

        if embedding_spec.expected_dimension is None:
            raise VectorStoreConfigurationError(
                "Embedding expected_dimension phải được khóa trước khi tạo Qdrant collection."
            )

        return cls(
            collection_prefix=collection_prefix,
            corpus_schema_version=manifest.schema_version,
            ingestion_version=manifest.ingestion_version,
            corpus_sha256=manifest.chunks_sha256,
            source_sha256=manifest.source_sha256,
            embedding_model=embedding_spec.model_name,
            embedding_revision=embedding_spec.revision,
            embedding_fingerprint=embedding_spec.fingerprint,
            vector_size=embedding_spec.expected_dimension,
            vector_name=vector_name,
            bm25_spec=bm25_spec,
            distance=distance,
            normalized_embeddings=(
                embedding_spec.normalize_embeddings
            ),
            on_disk_vectors=on_disk_vectors,
            payload_indexes=tuple(payload_indexes),
        )

@dataclass(frozen=True, slots=True)
class VectorPoint:
    """
    Point đã được validate, sẵn sàng chuyển thành PointStruct.
    """

    point_id:str
    vector: tuple[float,...]
    payload: Mapping[str,Any]
    sparse_document:Optional[models.Document]=None

    def to_qdrant(
        self,
        *,
        vector_name:str,
        sparse_vector_name:Optional[str]=None,
    )->models.PointStruct:
        """Chuyển point nội bộ thành Qdrant PointStruct dùng named vector."""
        vectors:dict[str,Any]={vector_name:list(self.vector)}

        if self.sparse_document is not None:
            if sparse_vector_name is None:
                raise PointValidationError(
                    "sparse_vector_name là bắt buộc khi có sparse document."
                )
            vectors[sparse_vector_name]=self.sparse_document

        return models.PointStruct(
            id=self.point_id,
            vector=vectors,
            payload=dict(self.payload)
        )

@dataclass(frozen=True,slots=True)
class SearchHit:
    """Kết quả trả về cho một point khi tìm kiếm."""
    point_id:str
    score:float
    payload:Mapping[str,Any]
    vector:Optional[tuple[float,...]]=None

@dataclass(frozen=True,slots=True)
class CollectionVerification:
    """Kết quả kiểm tra tính toàn vẹn của collection."""
    collection_name:str
    expected_count:int
    actual_count:int
    contract_sample_count:int
    contract_mismatch_count:int
    passed:bool

@dataclass(frozen=True, slots=True)
class AliasPromotionResult:
    """Kết quả của thao tác chuyển đổi alias (promote/rollback)."""
    alias_name:str
    previous_collection:Optional[str]
    target_collection:Optional[str]
    changed:bool

class QdrantVectorStore:
    """
    Native qdrant-client implementation.

    Có thể truyền `client=` trong unit test để tránh network.
    """

    def __init__(
        self,
        *,
        contract:CollectionContract,
        connection:Optional[QdrantConnectionConfig]=None,
        client:Optional[QdrantClient]=None
    ):
        """Khởi tạo store từ contract và connection hoặc client được inject."""
        if not isinstance(contract,CollectionContract):
            raise VectorStoreConfigurationError(
                "contract phải là CollectionContract."
            )

        if connection is not None and not isinstance(
            connection,QdrantConnectionConfig
        ):
            raise VectorStoreConfigurationError(
                "connection phải là QdrantConnectionConfig hoặc None."
            )

        if connection is None and client is None:
            connection=QdrantConnectionConfig()

        self._contract=contract
        self._client=client if client is not None else connection.build_client()
        # QdrantClient đổi câu hỏi thành vector BM25 qua một bộ đệm dùng chung, không an toàn khi nhiều luồng cùng tìm.
        # shortcut: các lượt tìm chạy lần lượt, tách client theo luồng khi việc chờ nhau thành đáng kể.
        self._bm25_lock=Lock()

    @property
    def contract(self):
        """Trả collection contract bất biến của store."""
        return self._contract

    @property
    def client(self):
        """Trả Qdrant client đang được store sử dụng."""
        return self._client

    @property
    def collection_name(self):
        """Trả tên physical collection deterministic trong contract."""
        return self._contract.collection_name

    def _require_bm25_spec(self)->Bm25Spec:
        """Trả BM25 contract hoặc fail fast trên dense-only collection."""
        spec=self._contract.bm25_spec
        if spec is None:
            raise VectorStoreConfigurationError(
                "Sparse/hybrid search yêu cầu CollectionContract.bm25_spec."
            )
        return spec

    def collection_exists(self,collection_name:Optional[str]=None):
        """Kiểm tra physical collection hoặc alias có tồn tại trên Qdrant."""
        name=_normalize_name(collection_name or self.collection_name, field_name="collection_name")

        try:
            return bool(self._client.collection_exists(name))
        except Exception as exc:
            raise VectorStoreOperationError(f"Không thể kiểm tra collection {name!r}: {exc}") from exc

    def assert_collection_contract(self):
        """
        Kiểm tra cấu hình schema của collection trên Qdrant có khớp với contract hiện tại hay không.

        Sẽ fail fast (raise CollectionContractError hoặc VectorStoreOperationError) nếu cấu hình
        vector dimension, distance, BM25 modifier, hoặc metadata không khớp.
        """

        try:
            info=self._client.get_collection(collection_name=self.collection_name)
        except Exception as exc:
            raise VectorStoreOperationError(
                "Không thể đọc collection info của "
                f"{self.collection_name!r}: {exc}"
            ) from exc

        vectors_config=info.config.params.vectors

        if not isinstance(vectors_config,Mapping):
            raise CollectionContractError(
                "Collection phải dùng named vectors; "
                f"actual={type(vectors_config).__name__}."
            )
        actual_vector=vectors_config.get(self._contract.vector_name)
        if actual_vector is None:
            raise CollectionContractError(
                "Collection thiếu named vector "
                f"{self._contract.vector_name!r}."
            )

        actual_size=getattr(actual_vector,"size",None)
        actual_distance=getattr(actual_vector,"distance",None)

        if actual_size!=self._contract.vector_size:
            raise CollectionContractError(
                "Vector dimension không khớp: "
                f"expected={self._contract.vector_size}, "
                f"actual={actual_size!r}."
            )

        if actual_distance != self._contract.distance:
            raise CollectionContractError(
                "Vector distance không khớp: "
                f"expected={self._contract.distance}, "
                f"actual={actual_distance!r}."
            )

        bm25_spec=self._contract.bm25_spec
        if bm25_spec is not None:
            sparse_vectors=getattr(info.config.params,"sparse_vectors",None)
            if not isinstance(sparse_vectors,Mapping):
                raise CollectionContractError(
                    "Collection thiếu sparse vectors cho BM25."
                )

            actual_sparse_vector=sparse_vectors.get(bm25_spec.vector_name)
            if actual_sparse_vector is None:
                raise CollectionContractError(
                    "Collection thiếu named sparse vector "
                    f"{bm25_spec.vector_name!r}."
                )

            actual_modifier=getattr(actual_sparse_vector,"modifier",None)
            if actual_modifier is not models.Modifier.IDF:
                raise CollectionContractError(
                    "BM25 sparse vector modifier không khớp: "
                    f"expected={models.Modifier.IDF!r}, "
                    f"actual={actual_modifier!r}."
                )

        actual_metadata=getattr(info.config,"metadata",None)
        expected_metadata=self._contract.metadata_payload

        if not isinstance(actual_metadata,Mapping):
            raise CollectionContractError(
                "Collection thiếu contract metadata."
            )

        metadata_mismatches={
            field_name:{
                "expected":expected_value,
                "actual":actual_metadata.get(field_name),
            }
            for field_name,expected_value in expected_metadata.items()
            if actual_metadata.get(field_name)!=expected_value
        }

        if metadata_mismatches:
            raise CollectionContractError(
                "Collection metadata không khớp contract: "
                f"{metadata_mismatches}."
            )

    def _assert_payload_contract(self,payload:Mapping[str,Any],*,context:str):
        """Kiểm tra payload JSON-safe và khớp metadata contract của collection."""
        if not isinstance(payload, Mapping):
            raise PointValidationError(f"{context}: payload phải là mapping.")

        _validate_json_payload(payload,context=context)

        expected=self._contract.metadata_payload

        mismatches={
            field_name:{
                "expected": expected_value,
                "actual": payload.get(field_name)
            }
            for field_name,expected_value in expected.items()
            if payload.get(field_name) != expected_value
        }

        if mismatches:
            raise PointValidationError(
                f"{context}: payload contract không khớp: "
                f"{mismatches}."
            )

    def ensure_payload_indexes(self,*,wait:bool=True):
        """
        Tạo các payload index còn thiếu.

        Gọi trước khi upsert corpus để filtered HNSW được xây đúng.
        """

        try:
            info=self._client.get_collection(collection_name=self.collection_name)
        except Exception as exc:
            raise VectorStoreOperationError(
                "Không thể đọc payload schema của "
                f"{self.collection_name!r}: {exc}"
            ) from exc

        existing_schema=(
            info.payload_schema
            if isinstance(info.payload_schema,Mapping)
            else {}
        )

        created:list[str]=[]

        for index_spec in self._contract.payload_indexes:
            existing=existing_schema.get(index_spec.field_name)

            if existing is not None:
                actual_type=getattr(existing,"data_type",None)

                if actual_type is not None and actual_type!=index_spec.field_schema:
                    raise CollectionContractError(
                        "Payload index schema không khớp cho "
                        f"{index_spec.field_name!r}: "
                        f"expected={index_spec.field_schema}, "
                        f"actual={actual_type!r}."
                    )
                continue

            try:
                self._client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=index_spec.field_name,
                    field_schema=index_spec.field_schema,
                    wait=wait
                )
            except Exception as exc:
                raise VectorStoreOperationError(
                    "Không thể tạo payload index "
                    f"{index_spec.field_name!r}: {exc}"
                ) from exc

            created.append(index_spec.field_name)

        return tuple(created)


    def create_collection(self,*,wait:bool=True):
        """
        Tạo physical collection và payload indexes.

        Returns:
            True nếu collection vừa được tạo.
            False nếu collection đã tồn tại và contract hợp lệ.
        """

        if self.collection_exists():
            self.assert_collection_contract()
            self.ensure_payload_indexes(wait=wait)
            return False

        create_kwargs:dict[str,Any]={
            "collection_name":self.collection_name,
            "vectors_config":{
                self._contract.vector_name:models.VectorParams(
                    size=self._contract.vector_size,
                    distance=self._contract.distance,
                    on_disk=self._contract.on_disk_vectors,
                )
            },
            "metadata":self._contract.metadata_payload,
        }

        if self._contract.bm25_spec is not None:
            create_kwargs["sparse_vectors_config"]={
                self._contract.bm25_spec.vector_name:(
                    models.SparseVectorParams(modifier=models.Modifier.IDF,)
                )
            }

        try:
            self._client.create_collection(**create_kwargs)
        except Exception as exc:
            raise VectorStoreOperationError(
                "Không thể tạo Qdrant collection "
                f"{self.collection_name!r}: {exc}"
            ) from exc

        self.assert_collection_contract()
        self.ensure_payload_indexes(wait=wait)

        return True

    def build_payload(self,chunk:Chunk)->dict[str,Any]:
        """
        Tạo payload từ Chunk và thêm corpus/embedding identity.
        """

        if not isinstance(chunk, Chunk):
            raise PointValidationError("chunk phải là một Chunk.")

        payload=chunk.to_qdrant_payload()
        if not isinstance(payload, dict):
            raise PointValidationError(
                "Chunk.to_qdrant_payload() phải trả dict."
            )

        if "chunk_id" in payload:
            raise PointValidationError(
                "chunk_id không được lặp trong payload."
            )

        reserved_fields=set(self._contract.metadata_payload)
        collisions=sorted(reserved_fields.intersection(payload))
        if collisions:
            raise PointValidationError(
                "Chunk payload ghi đè vector-store metadata: "
                f"{collisions}."
            )

        payload.update(self._contract.metadata_payload)
        _validate_json_payload(payload,context=f"chunk {chunk.chunk_id}",)

        return payload

    def build_points(self,*,chunks:Sequence[Chunk],vectors:Any)->tuple[VectorPoint,...]:
        """
        Validate và ghép `chunks[i]` với `vectors[i]`.

        Thứ tự không bị thay đổi.
        """

        normalized_chunks=tuple(chunks)
        matrix= _validate_vector_matrix(
            vectors=vectors,
            expected_rows=len(normalized_chunks),
            expected_dimension=self._contract.vector_size,
            require_normalized=self._contract.normalized_embeddings
        )

        seen_ids:set[str]=set()
        points:list[VectorPoint]=[]
        
        preprocessor = None
        if self._contract.bm25_spec is not None and self._contract.bm25_spec.segmentation is not None:
            preprocessor = VietnameseSparsePreprocessor(self._contract.bm25_spec.segmentation)

        for index,chunk in enumerate(normalized_chunks):
            if not isinstance(chunk,Chunk):
                raise PointValidationError(
                    f"chunks[{index}] phải là Chunk, "
                    f"nhận được {type(chunk).__name__}."
                )

            point_id=_normalize_uuid(chunk.chunk_id, field_name=f"chunks[{index}].chunk_id")

            if point_id in seen_ids:
                raise PointValidationError(
                    f"Phát hiện chunk_id trùng: {point_id}."
                )

            seen_ids.add(point_id)

            payload=self.build_payload(chunk)

            vector=tuple(float(value) for value in matrix[index])
            
            sparse_document = None
            if self._contract.bm25_spec is not None:
                sparse_text = chunk.content
                if preprocessor is not None:
                    from src.retrieval.sparse.vietnamese_preprocessor import VietnameseSparsePreprocessorError
                    try:
                        sparse_text = preprocessor.segment(sparse_text)
                    except VietnameseSparsePreprocessorError as exc:
                        raise PointValidationError(
                            f"Lỗi tách từ tiếng Việt trên chunk {chunk.chunk_id}: {exc}"
                        ) from exc
                
                sparse_document = self._contract.bm25_spec.document(sparse_text)

            points.append(
                VectorPoint(
                    point_id=point_id,
                    vector=vector,
                    payload=payload,
                    sparse_document=sparse_document,
                )
            )

        return tuple(points)

    def upsert_points(
        self,
        points:Sequence[VectorPoint],
        *,
        batch_size:int=DEFAULT_UPSERT_BATCH_SIZE,
        wait:bool=True
    )->int:
        """
        Upsert idempotent theo point ID.

        Method fail ngay khi một batch lỗi.
        """

        _validate_positive_int(batch_size,field_name="batch_size")

        normalized_points=tuple(points)
        seen_ids:set[str]=set()

        for index,point in enumerate(normalized_points):
            if not isinstance(point,VectorPoint):
                raise PointValidationError(f"points[{index}] phải là VectorPoint.")

            if point.point_id in seen_ids:
                raise PointValidationError(
                    "Point ID bị trùng trong upsert input: "
                    f"{point.point_id}."
                )

            seen_ids.add(point.point_id)

            _validate_dense_vector(
                point.vector,
                expected_dimension=self._contract.vector_size,
                require_normalized=self._contract.normalized_embeddings,
                context=f"point {point.point_id}"
            )

            expected_bm25=self._contract.bm25_spec
            if expected_bm25 is None and point.sparse_document is not None:
                raise PointValidationError(
                    f"point {point.point_id}: không cho phép sparse document "
                    "đối với dense-only contract."
                )

            if expected_bm25 is not None:
                if point.sparse_document is None:
                    raise PointValidationError(
                        f"point {point.point_id}: BM25 document là bắt buộc."
                    )
                if point.sparse_document.model != expected_bm25.model_name:
                    raise PointValidationError(
                        f"point {point.point_id}: BM25 model không khớp "
                        "với collection contract."
                    )
                if point.sparse_document.options != expected_bm25.config:
                    raise PointValidationError(
                        f"point {point.point_id}: BM25 config không khớp "
                        "với collection contract."
                    )

            self._assert_payload_contract(point.payload,context=f"point {point.point_id}")

        uploaded=0

        for batch in _batched(normalized_points,batch_size):
            qdrant_points=[
                point.to_qdrant(
                    vector_name=self._contract.vector_name,
                    sparse_vector_name=(
                        self._contract.bm25_spec.vector_name
                        if self._contract.bm25_spec is not None
                        else None
                    ),
                )
                for point in batch
            ]

            try:
                self._client.upsert(
                    collection_name=self.collection_name,
                    points=qdrant_points,
                    wait=wait
                )
            except Exception as exc:
                failed_ids = [
                    point.point_id
                    for point in batch
                ]

                raise VectorStoreOperationError(
                    "Qdrant upsert thất bại: "
                    f"collection={self.collection_name!r}, "
                    f"uploaded_before_failure={uploaded}, "
                    f"batch_ids={failed_ids[:5]}, "
                    f"error={exc}"
                ) from exc
            uploaded+=len(batch)

        return uploaded

    def upsert_chunks(
        self,
        *,
        chunks:Sequence[Chunk],
        vectors:Any,
        batch_size:int=DEFAULT_UPSERT_BATCH_SIZE,
        wait:bool=True
    ):
        """Build VectorPoint từ Chunk/vector rồi upsert theo batch."""
        points=self.build_points(chunks=chunks,vectors=vectors)
        return self.upsert_points(
            points,
            batch_size=batch_size,
            wait=wait
        )

    def count(
        self,
        *,
        query_filter:Optional[models.Filter]=None,
        exact:bool=True,
        collection_name:Optional[str]=None
    ):
        """Đếm points trong collection hoặc alias với filter tùy chọn."""
        name=_normalize_name(collection_name or self.collection_name,field_name="collection_name")
        try:
            result=self._client.count(
                collection_name=name,
                count_filter=query_filter,
                exact=exact
            )
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Không thể count collection {name!r}: {exc}"
            ) from exc
        return int(result.count)

    def retrieve(
        self,
        point_ids:Sequence[str],
        *,
        with_vectors:bool=False,
        collection_name: Optional[str] = None
    )->tuple[SearchHit,...]:
        """Lấy points theo UUID và phục hồi đúng thứ tự ID đầu vào."""
        normalized_ids = tuple(
            _normalize_uuid(point_id,field_name="point_id")
            for point_id in point_ids
        )

        if not normalized_ids:
            return ()

        name=_normalize_name(collection_name or self.collection_name,field_name="collection_name")

        try:
            records=self._client.retrieve(
                collection_name=name,
                ids=list(normalized_ids),
                with_payload=True,
                with_vectors=with_vectors
            )
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Không thể retrieve points từ {name!r}: {exc}"
            ) from exc

        hits_by_id={
            str(record.id): _record_to_search_hit(record,vector_name=self._contract.vector_name)
            for record in records
        }

        return tuple(
            hits_by_id[point_id]
            for point_id in normalized_ids
            if point_id in hits_by_id
        )

    def search_dense(
        self,
        query_vector: Sequence[float],
        *,
        limit: int=DEFAULT_SEARCH_LIMIT,
        query_filter:Optional[models.Filter]=None,
        score_threshold: Optional[float]=None,
        with_vectors:bool=False,
        collection_name:Optional[str]=None
    )->tuple[SearchHit,...]:
        """
        Dense search bằng named vector `dense`.
        """

        _validate_positive_int(limit,field_name="limit")

        vector=_validate_dense_vector(
            query_vector,
            expected_dimension=self._contract.vector_size,
            require_normalized=self._contract.normalized_embeddings,
            context="query_vector"
        )

        if score_threshold is not None:
            if (
                isinstance(score_threshold, bool)
                or not isinstance(score_threshold,(int, float),)
                or not math.isfinite(float(score_threshold))
            ):
                raise PointValidationError(
                    "score_threshold phải là số hữu hạn "
                    "hoặc None."
                )

        name=_normalize_name(collection_name or self.collection_name,field_name="collection_name")

        try:
            response=self._client.query_points(
                collection_name=name,
                query=list(vector),
                using=self._contract.vector_name,
                query_filter=query_filter,
                limit=limit,
                score_threshold=score_threshold,
                with_payload=True,
                with_vectors=with_vectors
            )
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Dense search trên {name!r} thất bại: {exc}"
            ) from exc

        return tuple(
            _scored_point_to_search_hit(point,vector_name=self._contract.vector_name)
            for point in response.points
        )

    def search_sparse(
        self,
        query_text:str,
        *,
        limit:int=DEFAULT_SEARCH_LIMIT,
        query_filter:Optional[models.Filter]=None,
        with_vectors:bool=False,
        collection_name:Optional[str]=None,
    )->tuple[SearchHit,...]:
        """Tìm kiếm vector thưa (sparse vector) gốc BM25 sử dụng text contract đã được khóa."""
        _validate_positive_int(limit,field_name="limit")
        bm25_spec=self._require_bm25_spec()
        name=_normalize_name(
            collection_name or self.collection_name,
            field_name="collection_name",
        )
        
        search_text = query_text
        if bm25_spec.segmentation is not None:
            preprocessor = VietnameseSparsePreprocessor(bm25_spec.segmentation)
            from src.retrieval.sparse.vietnamese_preprocessor import VietnameseSparsePreprocessorError
            try:
                search_text = preprocessor.segment(search_text)
            except VietnameseSparsePreprocessorError as exc:
                raise VectorStoreOperationError(f"Lỗi tách từ trên query_text: {exc}") from exc

        try:
            with self._bm25_lock:
                response=self._client.query_points(
                    collection_name=name,
                    query=bm25_spec.document(search_text),
                    using=bm25_spec.vector_name,
                    query_filter=query_filter,
                    limit=limit,
                    with_payload=True,
                    with_vectors=with_vectors,
                )
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Sparse search on {name!r} failed: {exc}"
            ) from exc

        return tuple(
            _scored_point_to_search_hit(point,vector_name=self._contract.vector_name,)
            for point in response.points
        )

    def search_hybrid(
        self,
        *,
        dense_query_vector:Sequence[float],
        sparse_query_text:str,
        dense_limit:int=30,
        sparse_limit:int=30,
        limit:int=DEFAULT_SEARCH_LIMIT,
        rrf_k:int=60,
        rrf_weights:Optional[tuple[float, float]]=None,
        query_filter:Optional[models.Filter]=None,
        collection_name:Optional[str]=None,
    )->tuple[SearchHit,...]:
        """Thực hiện prefetch (tải trước) cho cả dense và BM25 bằng một truy vấn RRF ở phía server."""
        _validate_positive_int(dense_limit,field_name="dense_limit")
        _validate_positive_int(sparse_limit,field_name="sparse_limit")
        _validate_positive_int(limit,field_name="limit")
        _validate_positive_int(rrf_k,field_name="rrf_k")
        
        if rrf_weights is not None:
            if not isinstance(rrf_weights, tuple) or len(rrf_weights) != 2:
                raise VectorStoreConfigurationError("rrf_weights phải là tuple có 2 phần tử.")
            _validate_positive_finite_float(rrf_weights[0], field_name="rrf_weights[0]")
            _validate_positive_finite_float(rrf_weights[1], field_name="rrf_weights[1]")

        dense_vector=_validate_dense_vector(
            dense_query_vector,
            expected_dimension=self._contract.vector_size,
            require_normalized=self._contract.normalized_embeddings,
            context="dense_query_vector",
        )
        bm25_spec=self._require_bm25_spec()
        
        search_sparse_text = sparse_query_text
        if bm25_spec.segmentation is not None:
            preprocessor = VietnameseSparsePreprocessor(bm25_spec.segmentation)
            from src.retrieval.sparse.vietnamese_preprocessor import VietnameseSparsePreprocessorError
            try:
                search_sparse_text = preprocessor.segment(search_sparse_text)
            except VietnameseSparsePreprocessorError as exc:
                raise VectorStoreOperationError(f"Lỗi tách từ trên sparse_query_text: {exc}") from exc
                
        name=_normalize_name(
            collection_name or self.collection_name,
            field_name="collection_name",
        )
        prefetch=(
            models.Prefetch(
                query=list(dense_vector),
                using=self._contract.vector_name,
                filter=query_filter,
                limit=dense_limit,
            ),
            models.Prefetch(
                query=bm25_spec.document(search_sparse_text),
                using=bm25_spec.vector_name,
                filter=query_filter,
                limit=sparse_limit,
            ),
        )

        try:
            with self._bm25_lock:
                response=self._client.query_points(
                    collection_name=name,
                    prefetch=list(prefetch),
                    query=models.RrfQuery(rrf=models.Rrf(k=rrf_k, weights=list(rrf_weights) if rrf_weights is not None else None)),
                    limit=limit,
                    with_payload=True,
                    with_vectors=False,
                )
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Hybrid search on {name!r} failed: {exc}"
            ) from exc

        return tuple(
            _scored_point_to_search_hit(
                point,
                vector_name=self._contract.vector_name,
            )
            for point in response.points
        )

    def scroll(
        self,
        *,
        query_filter:Optional[models.Filter]=None,
        limit:int=DEFAULT_SCROLL_LIMIT,
        offset:Any=None,
        with_vectors:bool=False,
        collection_name:Optional[str]=None
    )->tuple[tuple[SearchHit,...],Any]:
        """Đọc một trang points bằng Qdrant scroll API."""

        _validate_positive_int(limit,field_name="limit")

        name=_normalize_name(collection_name or self.collection_name,field_name="collection_name")

        try:
            records,next_offset=self._client.scroll(
                collection_name=name,
                scroll_filter=query_filter,
                limit=limit,
                offset=offset,
                with_payload=True,
                with_vectors=with_vectors
            )
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Không thể scroll collection {name!r}: {exc}"
            ) from exc

        hits=tuple(
            _record_to_search_hit(record,vector_name=self._contract.vector_name)
            for record in records
        )

        return hits,next_offset

    def iter_scroll(
        self,
        *,
        query_filter:Optional[models.Filter]=None,
        page_size:int=DEFAULT_SCROLL_LIMIT,
        with_vectors:bool=False,
        collection_name:Optional[str]=None
    )->Iterator[SearchHit]:
        """Duyệt toàn bộ scroll pages và chặn vòng lặp offset bất thường."""

        _validate_positive_int(page_size,field_name="page_size")

        offset:Any=None
        seen_offsets:set[str]=set()

        while True:
            hits,next_offset=self.scroll(
                query_filter=query_filter,
                limit=page_size,
                offset=offset,
                with_vectors=with_vectors,
                collection_name=collection_name
            )

            yield from hits

            if next_offset is None or not hits:
                break

            offset_identity=repr(next_offset)
            if offset_identity in seen_offsets:
                raise VectorStoreOperationError(
                    "Qdrant scroll trả next_offset lặp lại; "
                    "dừng để tránh vòng lặp vô hạn."
                )

            seen_offsets.add(offset_identity)

            offset=next_offset

    def get_table_siblings(self,table_group_id: str,*,collection_name: Optional[str] = None)->tuple[SearchHit,...]:
        """Lấy và sắp thứ tự mọi table part thuộc cùng logical group."""
        normalized_group_id=_normalize_uuid(table_group_id,field_name="table_group_id")

        query_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="is_table",
                    match=models.MatchValue(value=True)
                ),
                models.FieldCondition(
                    key="table_group_id",
                    match=models.MatchValue(value=normalized_group_id)
                )
            ]
        )

        hits=tuple(
            self.iter_scroll(
                query_filter=query_filter,
                page_size=64,
                with_vectors=False,
                collection_name=collection_name
            )
        )

        return tuple(
            sorted(
                hits,
                key=lambda hit:(
                    _safe_optional_int(hit.payload.get("table_part_index")),
                    _safe_optional_int(hit.payload.get("page_start")),
                    _safe_optional_int(hit.payload.get("chunk_index")),
                    hit.point_id
                )
            )
        )

    def verify_collection(
    self,
    *,
    expected_count: int,
    sample_point_ids: Sequence[str] = (),
    require_all_samples: bool = True,
    ) -> CollectionVerification:
        """
        Verify schema, count và metadata contract trên sample points.
        """

        _validate_non_negative_int(
            expected_count,
            field_name="expected_count",
        )

        self.assert_collection_contract()

        actual_count = self.count(exact=True)

        normalized_sample_ids = tuple(
            _normalize_uuid(point_id,field_name="sample_point_id",)
            for point_id in sample_point_ids
        )

        if len(set(normalized_sample_ids))!=len(normalized_sample_ids):
            raise CollectionVerificationError(
                "sample_point_ids không được chứa UUID trùng."
            )

        records = self.retrieve(normalized_sample_ids,with_vectors=False)

        if require_all_samples and len(records) != len(normalized_sample_ids):
            found_ids = {hit.point_id for hit in records}
            missing_ids = [
                point_id
                for point_id in normalized_sample_ids
                if point_id not in found_ids
            ]

            raise CollectionVerificationError(
                "Không retrieve được toàn bộ sample points: "
                f"missing={missing_ids}."
            )

        mismatch_count = 0

        for hit in records:
            try:
                self._assert_payload_contract(
                    hit.payload,
                    context=f"point {hit.point_id}",
                )
            except PointValidationError:
                mismatch_count += 1

        passed = (
            actual_count == expected_count
            and mismatch_count == 0
            and (
                not require_all_samples
                or len(records) == len(normalized_sample_ids)
            )
        )

        result = CollectionVerification(
            collection_name=self.collection_name,
            expected_count=expected_count,
            actual_count=actual_count,
            contract_sample_count=len(records),
            contract_mismatch_count=mismatch_count,
            passed=passed,
        )

        if not result.passed:
            raise CollectionVerificationError(
                "Collection verification thất bại: "
                f"expected_count={expected_count}, "
                f"actual_count={actual_count}, "
                f"sample_count={len(records)}, "
                f"contract_mismatches={mismatch_count}."
            )

        return result

    def resolve_alias(self,alias_name:str=DEFAULT_ALIAS_NAME)->Optional[str]:
        """Phân giải alias sang physical collection hoặc trả None nếu thiếu."""
        normalized_alias=_normalize_name(alias_name,field_name="alias_name")

        try:
            response=self._client.get_aliases()
        except Exception as exc:
            raise VectorStoreOperationError(
                f"Không thể đọc Qdrant aliases: {exc}"
            ) from exc

        matches=[
            alias
            for alias in response.aliases
            if alias.alias_name==normalized_alias
        ]

        if not matches:
            return None

        if len(matches)>1:
            raise CollectionContractError(
                "Một alias trỏ tới nhiều collection: "
                f"{normalized_alias!r}."
            )

        return str(matches[0].collection_name)

    def promote_alias(
        self,
        *,
        alias_name:str=DEFAULT_ALIAS_NAME,
        target_collection:Optional[str]=None,
        expected_point_count:Optional[int]=None,
        sample_point_ids:Sequence[str]=()
    )->AliasPromotionResult:
        """
        Atomically chuyển alias sang collection đã verify.
        """

        normalized_alias=_normalize_name(alias_name,field_name="alias_name")
        normalized_target=_normalize_name(target_collection or self.collection_name,field_name="target_collection")

        if expected_point_count is not None:
            _validate_non_negative_int(
                expected_point_count,
                field_name="expected_point_count",
            )

        if not self.collection_exists(normalized_target):
            raise AliasPromotionError(
                "Target collection không tồn tại: "
                f"{normalized_target!r}."
            )

        if normalized_target==self.collection_name:
            if expected_point_count is None:
                raise AliasPromotionError(
                    "expected_point_count là bắt buộc khi promote "
                    "collection của contract hiện tại."
                )
            self.verify_collection(
                expected_count=expected_point_count,
                sample_point_ids=sample_point_ids
            )

        previous_collection=self.resolve_alias(normalized_alias)

        if previous_collection==normalized_target:
            return AliasPromotionResult(
                alias_name=normalized_alias,
                previous_collection=previous_collection,
                target_collection=normalized_target,
                changed=False,
            )

        operations: list[
            models.CreateAliasOperation
            | models.DeleteAliasOperation
        ]=[]

        if previous_collection is not None:
            operations.append(
                models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=normalized_alias))
            )
        operations.append(
            models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name=normalized_target,alias_name=normalized_alias))
        )

        try:
            self._client.update_collection_aliases(change_aliases_operations=operations)
        except Exception as exc:
            raise AliasPromotionError(
                "Không thể atomically promote alias "
                f"{normalized_alias!r} từ "
                f"{previous_collection!r} sang "
                f"{normalized_target!r}: {exc}"
            ) from exc

        resolved_target=self.resolve_alias(normalized_alias)

        if resolved_target!=normalized_target:
            raise AliasPromotionError(
                "Alias verification sau promotion thất bại: "
                f"expected={normalized_target!r}, "
                f"actual={resolved_target!r}."
            )

        return AliasPromotionResult(
            alias_name=normalized_alias,
            previous_collection=previous_collection,
            target_collection=normalized_target,
            changed=True
        )

    def rollback_alias(
        self,
        *,
        previous_collection:Optional[str],
        alias_name:str=DEFAULT_ALIAS_NAME
    )->AliasPromotionResult:
        """
        Rollback alias về collection trước đó hoặc trạng thái chưa tồn tại.
        """

        if previous_collection is None:
            normalized_alias = _normalize_name(
                alias_name,
                field_name="alias_name",
            )
            current_collection = self.resolve_alias(normalized_alias)

            if current_collection is None:
                return AliasPromotionResult(
                    alias_name=normalized_alias,
                    previous_collection=None,
                    target_collection=None,
                    changed=False,
                )

            try:
                self._client.update_collection_aliases(
                    change_aliases_operations=[
                        models.DeleteAliasOperation(
                            delete_alias=models.DeleteAlias(
                                alias_name=normalized_alias
                            )
                        )
                    ]
                )
            except Exception as exc:
                raise AliasPromotionError(
                    "Không thể rollback alias về trạng thái "
                    f"chưa tồn tại: alias={normalized_alias!r}, "
                    f"current={current_collection!r}: {exc}"
                ) from exc

            resolved_target = self.resolve_alias(normalized_alias)

            if resolved_target is not None:
                raise AliasPromotionError(
                    "Alias vẫn tồn tại sau rollback: "
                    f"alias={normalized_alias!r}, "
                    f"actual={resolved_target!r}."
                )

            return AliasPromotionResult(
                alias_name=normalized_alias,
                previous_collection=current_collection,
                target_collection=None,
                changed=True,
            )

        return self.promote_alias(
            alias_name=alias_name,
            target_collection=previous_collection
        )
