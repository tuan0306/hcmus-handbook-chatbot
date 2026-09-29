from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from threading import RLock
from time import perf_counter
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    runtime_checkable,
)

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

EmbeddingKind=Literal["query","document"]
FloatMatrix=NDArray[np.float32]

class EmbeddingError(RuntimeError):
    """Base exception của embedding layer."""

class EmbeddingConfigurationError(EmbeddingError):
    """Cấu hình embedding không hợp lệ."""

class EmbeddingModelLoadError(EmbeddingError):
    """Không thể tải hoặc khởi tạo embedding model."""

class EmbeddingEncodingError(EmbeddingError):
    """Model không thể encode batch đầu vào."""

class EmbeddingValidationError(EmbeddingError):
    """Output embedding vi phạm contract."""

@dataclass(frozen=True,slots=True)
class EmbeddingModelSpec:
    model_name:str
    revision: Optional[str]=None

    query_prefix: str=""
    document_prefix:str =""

    normalize_embeddings:bool=True
    expected_dimension: Optional[int]=None

    trust_remote_code:bool=False  #  Nếu hệ thống phát hiện mô hình này đòi chạy code lạ, nó sẽ báo lỗi và từ chối chạy ngay lập tức
    local_files_only:bool=False   # Khi đổi thành True, hệ thống sẽ bật bị cấm tuyệt đối việc kết nối internet

    def __post_init__(self):
        model_name=self.model_name.strip()

        if not model_name:
            raise EmbeddingConfigurationError("model_name không được rỗng.")
        
        object.__setattr__(self,"model_name",model_name)

        if self.revision is not None:
            revision=self.revision.strip()

            if not revision:
                raise EmbeddingConfigurationError("revision không được là chuỗi rỗng.")
            
            object.__setattr__(self,"revision",revision)

        if self.expected_dimension is not None:
            if (
                isinstance(self.expected_dimension, bool)
                or not isinstance(self.expected_dimension, int)
                or self.expected_dimension < 1
            ):
                raise EmbeddingConfigurationError("expected_dimension phải là số nguyên dương.")
        
        if not isinstance(self.query_prefix, str):
            raise EmbeddingConfigurationError("query_prefix phải là string.")

        if not isinstance(self.document_prefix, str):
            raise EmbeddingConfigurationError("document_prefix phải là string.")

        for field_name in (
            "normalize_embeddings",
            "trust_remote_code",
            "local_files_only",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise EmbeddingConfigurationError(
                    f"{field_name} phải là boolean."
                )
        
    @property
    def fingerprint(self):
        """
        Fingerprint của embedding contract.
        """

        payload={
            "model_name": self.model_name,
            "revision": self.revision,
            "query_prefix": self.query_prefix,
            "document_prefix": self.document_prefix,
            "normalize_embeddings": self.normalize_embeddings,
            "expected_dimension": self.expected_dimension,
            "trust_remote_code": self.trust_remote_code
        }

        serialized=json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",",":")
        )

        return sha256(serialized.encode("utf-8")).hexdigest()

@dataclass(frozen=True,slots=True)
class EmbeddingBatchStats:
    """Thống kê của một lần encode."""

    kind:EmbeddingKind
    text_count:int
    dimension:int

    elapsed_seconds:float
    texts_per_second:float

    max_sequence_length: Optional[int]
    maximum_input_tokens: Optional[int]
    truncated_text_count: int

    normalized: bool

    @property
    def truncation_rate(self):
        if self.text_count==0:
            return 0.0
        
        return self.truncated_text_count/self.text_count

@dataclass(frozen=True,slots=True)
class EmbeddingBatch:
    """
    Kết quả encode.

    `vectors[i]` luôn tương ứng với `texts[i]` ở input.
    """

    vectors:FloatMatrix
    stats: EmbeddingBatchStats

@runtime_checkable
class EmbeddingAdapter(Protocol):
    """
    Contract chung cho local và remote embedding provider
    """

    @property
    def spec(self)->EmbeddingModelSpec:
        ...
    
    @property
    def dimension(self)->int:
        ...

    def encode_documents(self,texts:Sequence[str])->EmbeddingBatch:
        ...
    
    def encode_queries(self,texts:Sequence[str])->EmbeddingBatch:
        ...
    
class SentenceTransformerEmbeddingAdapter:
    """
    Local embedding adapter dựa trên Sentence Transformers.
    """

    def __init__(self,*,spec:EmbeddingModelSpec,device: Optional[str]=None, batch_size:int=16,
    show_progress_bar:bool=False, model: Optional[Any]=None):
        if isinstance(batch_size,bool) or batch_size<1:
            raise EmbeddingConfigurationError("batch_size phải là số nguyên dương.")
        
        if device is not None:
            if not isinstance(device, str):
                raise EmbeddingConfigurationError("device phải là string hoặc None.")

            device = device.strip()

            if not device:
                raise EmbeddingConfigurationError("device không được là chuỗi rỗng.")
            
        self._spec=spec
        self._device=device
        self._batch_size=batch_size
        self._show_progress_bar=show_progress_bar

        self._model:Optional[Any]=model
        self._dimension:Optional[int]=None
        self._lock=RLock()

        if model is not None:
            self._configure_loaded_model(model)
        
    @property
    def spec(self)->EmbeddingModelSpec:
        return self._spec
    
    @property
    def device(self):
        return self._device
    
    @property
    def batch_size(self):
        return self._batch_size
    
    @property
    def dimension(self):
        with self._lock:
            model=self._ensure_model()
            return self._resolve_dimension(model)
    
    @property
    def max_sequence_length(self)->Optional[int]:
        with self._lock:
            model=self._ensure_model()
            return self._resolve_max_sequence_length(model)
    
    def _encode(self,*,texts:Sequence[str],kind:EmbeddingKind)->EmbeddingBatch:
        validate_texts=self._validate_texts(texts)

        with self._lock:
            model=self._ensure_model()
            dimension=self._resolve_dimension(model)
            max_sequence_length=self._resolve_max_sequence_length(model)

            if not validate_texts:
                vectors=np.empty((0,dimension),dtype=np.float32)

                return EmbeddingBatch(
                    vectors=vectors,
                    stats=EmbeddingBatchStats(
                        kind=kind,
                        text_count=0,
                        dimension=dimension,
                        elapsed_seconds=0.0,
                        texts_per_second=0.0,
                        max_sequence_length=max_sequence_length,
                        maximum_input_tokens=None,
                        truncated_text_count=0,
                        normalized=self._spec.normalize_embeddings
                    )
                )
            
            prefix=(self._spec.query_prefix if kind=="query" else self._spec.document_prefix)

            prepared_texts=[f"{prefix}{text}" for text in validate_texts]

            token_lengths=self._measure_token_lengths(model=model,texts=prepared_texts)

            start_time=perf_counter()

            try:
                raw_vectors=model.encode(
                    prepared_texts,
                    batch_size=self._batch_size,
                    show_progress_bar=self._show_progress_bar,
                    convert_to_numpy=True,
                    normalize_embeddings=self._spec.normalize_embeddings
                )
            except Exception as exc:
                raise EmbeddingEncodingError(
                    "Không thể encode "
                    f"{len(prepared_texts)} {kind} texts bằng "
                    f"model {self._spec.model_name!r}: {exc}"
                ) from exc
            
            elapsed_seconds=perf_counter()-start_time

            vectors=self._validate_vectors(
                raw_vectors=raw_vectors,
                expected_rows=len(prepared_texts),
                expected_dimension=dimension
            )

            maximum_input_tokens:Optional[int]=None
            truncated_text_count=0

            if token_lengths:
                maximum_input_tokens=max(token_lengths)

                if max_sequence_length is not None:
                    truncated_text_count=sum(token_count>max_sequence_length for token_count in token_lengths)
            
            texts_per_second=(len(prepared_texts)/elapsed_seconds if elapsed_seconds>0.0 else 0.0)
            return EmbeddingBatch(
                vectors=vectors,
                stats=EmbeddingBatchStats(
                    kind=kind,
                    text_count=len(prepared_texts),
                    dimension=dimension,
                    elapsed_seconds=elapsed_seconds,
                    texts_per_second=texts_per_second,
                    max_sequence_length=max_sequence_length,
                    maximum_input_tokens=maximum_input_tokens,
                    truncated_text_count=truncated_text_count,
                    normalized=self._spec.normalize_embeddings,
                )
            )
    
    def encode_documents(self,texts:Sequence[str])->EmbeddingBatch:
        return self._encode(texts=texts,kind="document")
    
    def encode_queries(self,texts:Sequence[str])->EmbeddingBatch:
        return self._encode(texts=texts,kind="query")

    def _ensure_model(self)->Any:
        if self._model is not None:
            return self._model
        
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingModelLoadError(
                "Thiếu dependency 'sentence-transformers'. "
                "Hãy cài dependency group embedding trước khi chạy "
                "benchmark model thật."
            ) from exc

        
        model_kwargs: dict[str,Any]={
            "trust_remote_code":self._spec.trust_remote_code,
            "local_files_only":self._spec.local_files_only
        }

        if self._spec.revision is not None:
            model_kwargs["revision"]=self._spec.revision
        
        if self._device is not None:
            model_kwargs["device"]=self._device

        try:
            model=SentenceTransformer(self._spec.model_name,**model_kwargs)
        except Exception as exc:
            raise EmbeddingModelLoadError(
                "Không thể tải embedding model "
                f"{self._spec.model_name!r}, "
                f"revision={self._spec.revision!r}: {exc}"
            ) from exc
        
        self._configure_loaded_model(model)
        self._model=model

        return model


    def _configure_loaded_model(self,model:Any):
        """
        Đưa model về inference mode và xác nhận dimension sớm.
        """
        try:
            model.eval()
        except AttributeError:
            pass

        except Exception as exc:
            raise EmbeddingModelLoadError(
                "Không thể đưa embedding model về eval mode."
            ) from exc
        
        self._dimension=self._resolve_dimension(model)
    
    def _resolve_dimension(self,model:Any):
        if self._dimension is not None:
            return self._dimension
        
        try:
            dimension=model.get_sentence_embedding_dimension()
        except Exception as exc:
            raise EmbeddingModelLoadError(
                "Không đọc được embedding dimension từ model."
            ) from exc

        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension < 1
        ):
            raise EmbeddingModelLoadError(
                "Model trả embedding dimension không hợp lệ: "
                f"{dimension!r}."
            )

        expected_dimension=self._spec.expected_dimension

        if expected_dimension is not None and dimension!=expected_dimension:
            raise EmbeddingConfigurationError(
                "Embedding dimension không khớp cấu hình: "
                f"expected={expected_dimension}, actual={dimension}."
            )

        self._dimension=dimension
        return dimension

    @staticmethod
    def _resolve_max_sequence_length(model:Any)->Optional[int]:
        raw_value=getattr(model,"max_seq_length",None)

        if (
            isinstance(raw_value,bool)
            or not isinstance(raw_value,int)
            or raw_value<1
        ):
            return None
        
        return raw_value
    
    def _validate_texts(self,texts:Sequence[str])->tuple[str,...]:
        if isinstance(texts,(str,bytes)):
            raise EmbeddingValidationError(
                "texts phải là sequence các string không phải một string đơn."
            )
        
        try:
            normalized=tuple(texts)
        except TypeError as exc:
            raise EmbeddingValidationError(
                "texts phải là một sequence."
            ) from exc
        
        for index,text in enumerate(normalized):
            if not isinstance(text,str):
                raise EmbeddingValidationError(
                    f"texts[{index}] phải là string, "
                    f"nhận được {type(text).__name__}."
                )
            
            if not text.strip():
                raise EmbeddingValidationError(f"texts[{index}] không được rỗng.")
        
        return normalized
    
    @staticmethod
    def _measure_token_lengths(*,model:Any,texts:Sequence[str])->tuple[int,...]:
        """
        Đo token count trước truncation.
        """

        tokenizer=getattr(model,"tokenizer",None)

        if tokenizer is None:
            return ()
        
        try:
            encoded=tokenizer(
                list(texts),
                add_special_tokens=True,
                padding=False,
                truncation=False,
                return_length=True,
            )

        except Exception:
            return ()
        
        # Hugging Face tokenizer thường trả BatchEncoding, một Mapping
        # tương thích dict nhưng không nhất thiết là instance của dict.
        if not isinstance(encoded, Mapping):
            return ()

        lengths=encoded.get("length")

        if lengths is not None:
            try:
                normalized_lengths=tuple(int(length) for length in lengths)
            except (TypeError, ValueError):
                return ()
        
            if (
                len(normalized_lengths)==len(texts)
                and all(length>=0 for length in normalized_lengths)
            ):
                return normalized_lengths

        input_ids=encoded.get("input_ids")

        if not isinstance(input_ids,Sequence):
            return ()
        
        try:
            normalized_lengths=tuple(
                len(token_ids)
                for token_ids in input_ids
            )
        except TypeError:
            return ()
        
        if len(normalized_lengths)!=len(texts):
            return ()
        
        return normalized_lengths
    
    def _validate_vectors(self,*,raw_vectors:Any,expected_rows:int,expected_dimension:int)->FloatMatrix:
        try:
            vectors=np.asarray(raw_vectors,dtype=np.float32)
        except (TypeError,ValueError) as exc:
            raise EmbeddingValidationError(
                "Model output không thể chuyển thành float32 matrix."
            ) from exc
        
        if vectors.ndim!=2:
            raise EmbeddingValidationError(
                "Embedding output phải là matrix hai chiều, "
                f"nhận shape={vectors.shape!r}."
            )
        
        expected_shape=(expected_rows,expected_dimension)

        if vectors.shape!=expected_shape:
            raise EmbeddingValidationError(
                "Embedding output có shape không hợp lệ: "
                f"expected={expected_shape}, "
                f"actual={vectors.shape}."
            )
        
        if not np.isfinite(vectors).all():
            invalid_count=int(np.size(vectors)-np.count_nonzero(np.isfinite(vectors)))
            raise EmbeddingValidationError(
                "Embedding output chứa NaN hoặc Inf: "
                f"invalid_values={invalid_count}."
            )
        norms=np.linalg.norm(vectors,axis=1)

        zero_norm_indexes=np.flatnonzero(norms<=1e-12)

        if zero_norm_indexes.size:
            preview=zero_norm_indexes[:10].tolist()
            raise EmbeddingValidationError(
                "Embedding output chứa zero vector tại "
                f"indexes={preview}."
            )

        if self._spec.normalize_embeddings:
            # Tính norm bằng float64 để giảm sai số tích lũy khi vector được
            # tạo từ FP16/BF16 trên GPU.
            validation_norms = np.linalg.norm(
                vectors.astype(np.float64,copy=False,),
                axis=1,
            )

            maximum_norm_error = float(
                np.max(np.abs(validation_norms - 1.0))
            )

            normalization_tolerance = 1e-3

            if maximum_norm_error > normalization_tolerance:
                raise EmbeddingValidationError(
                    "Model được yêu cầu normalize nhưng vector norm "
                    "không gần 1.0: "
                    f"min_norm={float(validation_norms.min()):.8f}, "
                    f"max_norm={float(validation_norms.max()):.8f}, "
                    f"maximum_error={maximum_norm_error:.8f}, "
                    f"tolerance={normalization_tolerance:.8f}."
                )
            
        return np.ascontiguousarray(vectors,dtype=np.float32)


def build_bge_m3_spec(*,revision:Optional[str]=None)->EmbeddingModelSpec:
    """
    BGE-M3 candidate.

    Không thêm prefix khi model card/cấu hình benchmark không yêu cầu.
    """

    return EmbeddingModelSpec(
        model_name="BAAI/bge-m3",
        revision=revision,
        query_prefix="",
        document_prefix="",
        normalize_embeddings=True,
        expected_dimension=1024
    )

def build_multilingual_e5_spec(*,revision:Optional[str]=None,query_instruction:str)->EmbeddingModelSpec:
    """
    multilingual-E5-large-instruct candidate.

    `query_instruction` phải được lấy đúng từ model card và được ghi nguyên
    văn vào benchmark artifact. Không hard-code một instruction nghiệp vụ
    chưa được phê duyệt trong module dùng chung.

    Document side không thêm instruction nếu model contract không yêu cầu.
    """

    normalized_instruction=query_instruction.strip()

    if not normalized_instruction:
        raise EmbeddingConfigurationError(
            "multilingual-E5 query_instruction không được rỗng."
        )
    
    query_prefix = (
        f"Instruct: {normalized_instruction}\n"
        "Query: "
    )

    return EmbeddingModelSpec(
        model_name="intfloat/multilingual-e5-large-instruct",
        revision=revision,
        query_prefix=query_prefix,
        document_prefix="",
        normalize_embeddings=True,
        expected_dimension=1024,
    )


def build_vietnamese_embedding_v2_spec(
    *,
    revision: Optional[str] = None,
) -> EmbeddingModelSpec:
    """
    Vietnamese-specialized dense retrieval candidate.

    Model được fine-tune từ BGE-M3 cho retrieval tiếng Việt. Theo model
    card, passage context tối đa là 2048 token và output có 1024 chiều.

    Revision phải được khóa bằng commit SHA trước khi tạo benchmark
    artifact hoặc Qdrant collection production.
    """

    return EmbeddingModelSpec(
        model_name="AITeamVN/Vietnamese_Embedding_v2",
        revision=revision,
        query_prefix="",
        document_prefix="",
        normalize_embeddings=True,
        expected_dimension=1024,
        trust_remote_code=False,
    )
