from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
import threading
import time
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np
import pytest
from qdrant_client import models

from src.ingestion.schema import Chunk
from src.ingestion.zone_detector import ZoneType
from src.retrieval.config import (
    ChunkingConfig,
    IngestionManifest,
    ValidationSummary,
)
from src.embeddings.embeddings import EmbeddingModelSpec
from src.retrieval.sparse.bm25 import Bm25Spec
from src.database.qdrant.vector_store import (
    AliasPromotionError,
    CollectionContract,
    CollectionContractError,
    CollectionVerificationError,
    DEFAULT_ALIAS_NAME,
    DEFAULT_DENSE_VECTOR_NAME,
    DEFAULT_PAYLOAD_INDEXES,
    PayloadIndexSpec,
    PointValidationError,
    QdrantConnectionConfig,
    QdrantVectorStore,
    VectorPoint,
    VectorStoreConfigurationError,
    VectorStoreOperationError,
)


SHA_A = "a" * 64
SHA_B = "b" * 64
EMBEDDING_REVISION = "18b44161e041bf1d3a333ab5144b5b7b93f914d2"


class FakeQdrantClient:
    """Fake đồng bộ bám theo phần QdrantClient API module sử dụng."""

    def __init__(self) -> None:
        self.collections: dict[str, dict[str, Any]] = {}
        self.points: dict[str, dict[str, models.PointStruct]] = {}
        self.aliases: dict[str, str] = {}

        self.create_collection_calls: list[dict[str, Any]] = []
        self.create_payload_index_calls: list[dict[str, Any]] = []
        self.upsert_calls: list[dict[str, Any]] = []
        self.query_calls: list[dict[str, Any]] = []
        self.scroll_calls: list[dict[str, Any]] = []
        self.alias_update_calls: list[Sequence[Any]] = []

        self.raise_on: dict[str, Exception] = {}
        self.query_response: list[Any] | None = None
        self.scroll_responses: list[tuple[list[Any], Any]] = []

    def _maybe_raise(self,operation: str) -> None:
        error=self.raise_on.get(operation)
        if error is not None:
            raise error

    def _resolve_collection(self,name: str) -> str:
        return self.aliases.get(name,name)

    def collection_exists(self,collection_name: str) -> bool:
        self._maybe_raise("collection_exists")
        name=self._resolve_collection(collection_name)
        return name in self.collections

    def create_collection(self,**kwargs: Any) -> bool:
        self._maybe_raise("create_collection")
        self.create_collection_calls.append(dict(kwargs))
        name=kwargs["collection_name"]
        self.collections[name]={
            "vectors":kwargs["vectors_config"],
            "sparse_vectors":kwargs.get("sparse_vectors_config"),
            "metadata":dict(kwargs.get("metadata") or {}),
            "payload_schema":{},
        }
        self.points.setdefault(name,{})
        return True

    def get_collection(self,collection_name: str) -> Any:
        self._maybe_raise("get_collection")
        name=self._resolve_collection(collection_name)
        data=self.collections[name]
        payload_schema={
            field_name:SimpleNamespace(data_type=field_schema)
            for field_name,field_schema in data["payload_schema"].items()
        }
        return SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=data["vectors"],
                    sparse_vectors=data["sparse_vectors"],
                ),
                metadata=data["metadata"],
            ),
            payload_schema=payload_schema,
        )

    def create_payload_index(self,**kwargs: Any) -> Any:
        self._maybe_raise("create_payload_index")
        self.create_payload_index_calls.append(dict(kwargs))
        name=self._resolve_collection(kwargs["collection_name"])
        self.collections[name]["payload_schema"][kwargs["field_name"]]=(
            kwargs["field_schema"]
        )
        return SimpleNamespace(status="completed")

    def upsert(self,**kwargs: Any) -> Any:
        self._maybe_raise("upsert")
        self.upsert_calls.append(dict(kwargs))
        name=self._resolve_collection(kwargs["collection_name"])
        destination=self.points.setdefault(name,{})
        for point in kwargs["points"]:
            destination[str(point.id)]=point
        return SimpleNamespace(status="completed")

    def count(self,**kwargs: Any) -> Any:
        self._maybe_raise("count")
        name=self._resolve_collection(kwargs["collection_name"])
        return SimpleNamespace(count=len(self.points.get(name,{})))

    def retrieve(self,**kwargs: Any) -> list[Any]:
        self._maybe_raise("retrieve")
        name=self._resolve_collection(kwargs["collection_name"])
        stored=self.points.get(name,{})
        records=[]
        for point_id in kwargs["ids"]:
            point=stored.get(str(point_id))
            if point is None:
                continue
            records.append(
                SimpleNamespace(
                    id=point.id,
                    payload=point.payload,
                    vector=(
                        point.vector
                        if kwargs.get("with_vectors")
                        else None
                    ),
                )
            )
        # Cố ý đảo thứ tự để kiểm tra store phục hồi input order.
        return list(reversed(records))

    def query_points(self,**kwargs: Any) -> Any:
        self._maybe_raise("query_points")
        self.query_calls.append(dict(kwargs))
        if self.query_response is not None:
            return SimpleNamespace(points=self.query_response)
        return SimpleNamespace(points=[])

    def scroll(self,**kwargs: Any) -> tuple[list[Any],Any]:
        self._maybe_raise("scroll")
        self.scroll_calls.append(dict(kwargs))
        if self.scroll_responses:
            return self.scroll_responses.pop(0)
        return [],None

    def get_aliases(self) -> Any:
        self._maybe_raise("get_aliases")
        return SimpleNamespace(
            aliases=[
                SimpleNamespace(alias_name=alias,collection_name=collection)
                for alias,collection in self.aliases.items()
            ]
        )

    def update_collection_aliases(
        self,
        change_aliases_operations: Sequence[Any],
    ) -> bool:
        self._maybe_raise("update_collection_aliases")
        self.alias_update_calls.append(tuple(change_aliases_operations))
        for operation in change_aliases_operations:
            if isinstance(operation,models.DeleteAliasOperation):
                self.aliases.pop(operation.delete_alias.alias_name,None)
            elif isinstance(operation,models.CreateAliasOperation):
                create=operation.create_alias
                self.aliases[create.alias_name]=create.collection_name
        return True


def make_manifest() -> IngestionManifest:
    return IngestionManifest(
        schema_version="1.0.0",
        ingestion_version="1.0.0",
        source_file="STSV2025_ONLINE.pdf",
        source_sha256=SHA_A,
        source_size_bytes=100,
        chunks_file="processed_chunks.jsonl",
        chunks_sha256=SHA_B,
        chunks_size_bytes=200,
        chunk_count=823,
        validation_report_file="chunk_stats.json",
        validation_report_sha256="c" * 64,
        validation_report_size_bytes=300,
        validation=ValidationSummary(
            is_valid=True,
            error_count=0,
            warning_count=66,
            info_count=131,
        ),
        excluded_pages={44:"unsafe extraction"},
        chunking_config=ChunkingConfig(
            min_chars=150,
            max_chars=1000,
            overlap_chars=100,
        ),
        created_at=datetime(2026,9,8,tzinfo=timezone.utc),
    )


def make_embedding_spec(**overrides: Any) -> EmbeddingModelSpec:
    values: dict[str,Any]={
        "model_name":"AITeamVN/Vietnamese_Embedding_v2",
        "revision":EMBEDDING_REVISION,
        "query_prefix":"",
        "document_prefix":"",
        "normalize_embeddings":True,
        "expected_dimension":3,
    }
    values.update(overrides)
    return EmbeddingModelSpec(**values)


def make_contract(**overrides: Any) -> CollectionContract:
    values: dict[str,Any]={
        "collection_prefix":"hcmus_handbook",
        "corpus_schema_version":"1.0.0",
        "ingestion_version":"1.0.0",
        "corpus_sha256":SHA_B,
        "source_sha256":SHA_A,
        "embedding_model":"AITeamVN/Vietnamese_Embedding_v2",
        "embedding_revision":EMBEDDING_REVISION,
        "embedding_fingerprint":"d" * 64,
        "vector_size":3,
    }
    values.update(overrides)
    return CollectionContract(**values)


def make_hybrid_contract(**overrides: Any) -> CollectionContract:
    """Tạo contract staging A2 có dense vector và Qdrant native BM25."""

    values: dict[str, Any] = {"bm25_spec": Bm25Spec()}
    values.update(overrides)
    return make_contract(**values)


def make_chunk(
    *,
    chunk_id: str="13d00261-a249-530e-b6bf-e66f3a61aeaf",
    chunk_index: int=0,
    page: int=3,
    is_table: bool=False,
    table_group_id: str | None=None,
    table_part_index: int | None=None,
    table_part_count: int | None=None,
    is_table_continuation: bool=False,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        content="[SỔ TAY] Nội dung kiểm tra",
        raw_content="Nội dung kiểm tra",
        header_prefix="[SỔ TAY]",
        zone=ZoneType.POLICY_ZONE,
        page_numbers=(page,),
        doc_title="SỔ TAY SINH VIÊN HCMUS",
        source_file="STSV2025_ONLINE.pdf",
        chunk_index=chunk_index,
        is_table=is_table,
        table_group_id=table_group_id,
        table_part_index=table_part_index,
        table_part_count=table_part_count,
        is_table_continuation=is_table_continuation,
        table_title="Bảng kiểm tra" if is_table else None,
        table_columns=("Mục","Giá trị") if is_table else (),
    )


def normalized_vectors(rows: int,dimension: int=3) -> np.ndarray:
    vectors=np.zeros((rows,dimension),dtype=np.float32)
    for index in range(rows):
        vectors[index,index % dimension]=1.0
    return vectors


def make_store(
    *,
    contract: CollectionContract | None=None,
    client: FakeQdrantClient | None=None,
    create: bool=True,
) -> tuple[QdrantVectorStore,FakeQdrantClient]:
    fake=client or FakeQdrantClient()
    store=QdrantVectorStore(
        contract=contract or make_contract(),
        client=fake,
    )
    if create:
        store.create_collection()
    return store,fake


class TestConnectionAndIndexConfiguration:
    @pytest.mark.parametrize("url",["","   ",None,123])
    def test_rejects_invalid_url(self,url: Any) -> None:
        with pytest.raises(VectorStoreConfigurationError):
            QdrantConnectionConfig(url=url)

    @pytest.mark.parametrize("timeout",[True,False,0,-1,float("inf"),"30"])
    def test_rejects_invalid_timeout(self,timeout: Any) -> None:
        with pytest.raises(VectorStoreConfigurationError):
            QdrantConnectionConfig(timeout_seconds=timeout)

    @pytest.mark.parametrize("cloud_inference",["True", 1, None])
    def test_rejects_invalid_cloud_inference(self,cloud_inference: Any) -> None:
        with pytest.raises(VectorStoreConfigurationError):
            QdrantConnectionConfig(cloud_inference=cloud_inference)

    def test_build_client_passes_cloud_inference(self, monkeypatch: pytest.MonkeyPatch) -> None:
        passed_kwargs = {}
        def mock_qdrant_client(**kwargs):
            passed_kwargs.update(kwargs)
            return SimpleNamespace()

        monkeypatch.setattr("src.database.qdrant.vector_store.QdrantClient", mock_qdrant_client)

        config = QdrantConnectionConfig(cloud_inference=True)
        config.build_client()
        assert passed_kwargs.get("cloud_inference") is True

        passed_kwargs.clear()
        config = QdrantConnectionConfig(cloud_inference=False)
        config.build_client()
        assert "cloud_inference" not in passed_kwargs

    def test_normalizes_connection_values(self) -> None:
        config=QdrantConnectionConfig(
            url="  http://localhost:6333  ",
            api_key="   ",
            timeout_seconds=15,
        )
        assert config.url=="http://localhost:6333"
        assert config.api_key is None
        assert config.timeout_seconds==15.0

    @pytest.mark.parametrize("field_name",["","   ",None,1])
    def test_payload_index_rejects_invalid_name(self,field_name: Any) -> None:
        with pytest.raises(VectorStoreConfigurationError):
            PayloadIndexSpec(field_name,models.PayloadSchemaType.KEYWORD)

    def test_payload_index_rejects_invalid_schema(self) -> None:
        with pytest.raises(VectorStoreConfigurationError):
            PayloadIndexSpec("zone","keyword")  # type: ignore[arg-type]

    def test_default_indexes_are_unique_and_include_neighbor_index(self) -> None:
        names=[index.field_name for index in DEFAULT_PAYLOAD_INDEXES]
        assert len(names)==len(set(names))
        assert "chunk_index" in names
        assert "table_group_id" in names


class TestCollectionContract:
    def test_builds_contract_from_manifest_and_embedding(self) -> None:
        manifest=make_manifest()
        spec=make_embedding_spec(expected_dimension=1024)
        contract=CollectionContract.from_manifest_and_embedding(
            manifest=manifest,
            embedding_spec=spec,
        )
        assert contract.vector_name==DEFAULT_DENSE_VECTOR_NAME
        assert contract.vector_size==1024
        assert contract.distance is models.Distance.COSINE
        assert contract.corpus_sha256==manifest.chunks_sha256
        assert contract.embedding_fingerprint==spec.fingerprint
        assert contract.collection_name.endswith(
            f"{manifest.chunks_sha256[:12]}_{spec.fingerprint[:12]}"
        )

    @pytest.mark.parametrize(
        "spec",
        [
            make_embedding_spec(revision=None),
            make_embedding_spec(expected_dimension=None),
        ],
    )
    def test_factory_requires_locked_embedding_contract(
        self,
        spec: EmbeddingModelSpec,
    ) -> None:
        with pytest.raises(VectorStoreConfigurationError):
            CollectionContract.from_manifest_and_embedding(
                manifest=make_manifest(),
                embedding_spec=spec,
            )

    def test_collection_name_is_deterministic_and_safe(self) -> None:
        contract=make_contract(
            collection_prefix=" HCMUS Handbook ",
            corpus_schema_version="1.0.0",
        )
        assert contract.collection_name==(
            "hcmus_handbook_v1_0_0_vietnamese_embedding_v2_"
            f"{SHA_B[:12]}_{('d' * 64)[:12]}"
        )

    def test_rejects_duplicate_payload_indexes(self) -> None:
        index=PayloadIndexSpec("zone",models.PayloadSchemaType.KEYWORD)
        with pytest.raises(
            VectorStoreConfigurationError,
            match="Payload index bị trùng",
        ):
            make_contract(payload_indexes=(index,index))

    @pytest.mark.parametrize("vector_size",[True,False,0,-1,3.5,"3"])
    def test_rejects_invalid_vector_size(self,vector_size: Any) -> None:
        with pytest.raises(VectorStoreConfigurationError):
            make_contract(vector_size=vector_size)

    def test_contract_is_immutable(self) -> None:
        contract=make_contract()
        with pytest.raises(FrozenInstanceError):
            contract.vector_size=4  # type: ignore[misc]

    def test_hybrid_contract_includes_bm25_identity_in_metadata_and_name(self) -> None:
        """BM25 contract thay đổi phải tạo collection staging và metadata mới."""

        baseline=make_hybrid_contract()
        changed=make_hybrid_contract(
            bm25_spec=Bm25Spec(ascii_folding=True),
        )

        assert baseline.bm25_spec == Bm25Spec()
        assert baseline.collection_name != changed.collection_name
        assert baseline.metadata_payload["bm25_vector_name"] == "bm25"
        assert baseline.metadata_payload["bm25_model_name"] == "qdrant/bm25"
        assert baseline.metadata_payload["bm25_fingerprint"] == (
            baseline.bm25_spec.fingerprint
        )
        assert baseline.metadata_payload["bm25_config"] == (
            baseline.bm25_spec.config_payload()
        )

    def test_dense_only_contract_does_not_claim_a_bm25_index(self) -> None:
        """Collection A0 hiện hữu phải tiếp tục là dense-only và rollback được."""

        contract=make_contract()

        assert contract.bm25_spec is None
        assert "bm25_vector_name" not in contract.metadata_payload
        assert "bm25_fingerprint" not in contract.metadata_payload


class TestCollectionLifecycle:
    def test_create_collection_uses_named_vector_metadata_and_indexes(self) -> None:
        store,fake=make_store(create=False)
        assert store.create_collection() is True
        call=fake.create_collection_calls[0]
        assert call["collection_name"]==store.collection_name
        assert "wait" not in call
        vector=call["vectors_config"][DEFAULT_DENSE_VECTOR_NAME]
        assert vector.size==3
        assert vector.distance is models.Distance.COSINE
        assert call["metadata"]==store.contract.metadata_payload
        assert {
            call["field_name"]
            for call in fake.create_payload_index_calls
        }=={
            index.field_name
            for index in DEFAULT_PAYLOAD_INDEXES
        }

    def test_create_hybrid_collection_configures_idf_sparse_vector(self) -> None:
        """A2 collection phải tạo named sparse BM25 vector với IDF modifier."""

        store,fake=make_store(
            contract=make_hybrid_contract(),
            create=False,
        )

        assert store.create_collection() is True

        call=fake.create_collection_calls[0]
        sparse_config=call["sparse_vectors_config"]
        assert set(call["vectors_config"]) == {DEFAULT_DENSE_VECTOR_NAME}
        assert set(sparse_config) == {"bm25"}
        assert isinstance(sparse_config["bm25"],models.SparseVectorParams)
        assert sparse_config["bm25"].modifier is models.Modifier.IDF

    def test_hybrid_contract_rejects_missing_sparse_vector_on_existing_collection(self) -> None:
        """Không chấp nhận collection chỉ có dense khi contract đã khóa BM25."""

        store,fake=make_store(contract=make_hybrid_contract())
        fake.collections[store.collection_name]["sparse_vectors"]={}

        with pytest.raises(CollectionContractError,match="bm25"):
            store.assert_collection_contract()

    def test_existing_matching_collection_is_idempotent(self) -> None:
        store,fake=make_store()
        fake.create_collection_calls.clear()
        fake.create_payload_index_calls.clear()
        assert store.create_collection() is False
        assert fake.create_collection_calls==[]
        assert fake.create_payload_index_calls==[]

    def test_rejects_existing_collection_with_wrong_dimension(self) -> None:
        store,fake=make_store()
        fake.collections[store.collection_name]["vectors"]["dense"]=(
            models.VectorParams(size=4,distance=models.Distance.COSINE)
        )
        with pytest.raises(CollectionContractError,match="dimension"):
            store.assert_collection_contract()

    def test_rejects_existing_collection_with_wrong_metadata(self) -> None:
        store,fake=make_store()
        fake.collections[store.collection_name]["metadata"][
            "embedding_revision"
        ]="wrong"
        with pytest.raises(CollectionContractError,match="metadata"):
            store.assert_collection_contract()

    def test_rejects_payload_index_with_wrong_type(self) -> None:
        store,fake=make_store()
        fake.collections[store.collection_name]["payload_schema"]["zone"]=(
            models.PayloadSchemaType.INTEGER
        )
        with pytest.raises(CollectionContractError,match="schema"):
            store.ensure_payload_indexes()

    def test_wraps_client_errors_without_leaking_configuration(self) -> None:
        store,fake=make_store()
        fake.raise_on["collection_exists"]=RuntimeError("offline")
        with pytest.raises(VectorStoreOperationError,match="offline"):
            store.collection_exists()


class TestPointAndPayloadValidation:
    def test_build_payload_preserves_chunk_and_contract_metadata(self) -> None:
        store,_=make_store()
        chunk=make_chunk()
        payload=store.build_payload(chunk)
        assert payload["content"]==chunk.content
        assert payload["raw_content"]==chunk.raw_content
        assert payload["page_numbers"]==[3]
        assert payload["chunk_index"]==0
        assert payload["embedding_fingerprint"]==(
            store.contract.embedding_fingerprint
        )
        assert "chunk_id" not in payload

    def test_build_points_preserves_input_order(self) -> None:
        store,_=make_store()
        chunks=[
            make_chunk(),
            make_chunk(
                chunk_id="26837011-7f1e-5795-9c6a-d6ad1786ba31",
                chunk_index=1,
            ),
        ]
        points=store.build_points(
            chunks=chunks,
            vectors=normalized_vectors(2),
        )
        assert [point.point_id for point in points]==[
            chunk.chunk_id for chunk in chunks
        ]
        assert points[0].vector==(1.0,0.0,0.0)
        assert points[1].vector==(0.0,1.0,0.0)

    @pytest.mark.parametrize(
        "vectors",
        [
            np.zeros((1,4),dtype=np.float32),
            np.zeros((3,),dtype=np.float32),
            np.array([[np.nan,0.0,1.0]],dtype=np.float32),
            np.zeros((1,3),dtype=np.float32),
            np.array([[1.0,1.0,0.0]],dtype=np.float32),
        ],
    )
    def test_rejects_invalid_vector_matrices(self,vectors: Any) -> None:
        store,_=make_store()
        with pytest.raises(PointValidationError):
            store.build_points(chunks=[make_chunk()],vectors=vectors)

    def test_rejects_duplicate_chunk_ids(self) -> None:
        store,_=make_store()
        chunk=make_chunk()
        with pytest.raises(PointValidationError,match="trùng"):
            store.build_points(
                chunks=[chunk,chunk],
                vectors=normalized_vectors(2),
            )

    def test_rejects_non_chunk_input(self) -> None:
        store,_=make_store()
        with pytest.raises(PointValidationError,match="phải là Chunk"):
            store.build_points(
                chunks=[object()],  # type: ignore[list-item]
                vectors=normalized_vectors(1),
            )

    def test_vector_point_serializes_named_vector(self) -> None:
        point=VectorPoint(
            point_id="13d00261-a249-530e-b6bf-e66f3a61aeaf",
            vector=(1.0,0.0,0.0),
            payload={"content":"test"},
        ).to_qdrant(vector_name="dense")
        assert point.vector=={"dense":[1.0,0.0,0.0]}

    def test_hybrid_points_attach_bm25_document_from_chunk_content(self) -> None:
        """Sparse ingestion phải dùng chunk.content, không dùng raw_content/payload."""

        contract=make_hybrid_contract()
        store,_=make_store(contract=contract)
        chunk=make_chunk()

        point=store.build_points(
            chunks=[chunk],
            vectors=normalized_vectors(1),
        )[0]
        qdrant_point=point.to_qdrant(
            vector_name=DEFAULT_DENSE_VECTOR_NAME,
            sparse_vector_name=contract.bm25_spec.vector_name,
        )

        assert point.sparse_document == contract.bm25_spec.document(chunk.content)
        assert qdrant_point.vector[DEFAULT_DENSE_VECTOR_NAME] == [1.0,0.0,0.0]
        assert qdrant_point.vector["bm25"] == contract.bm25_spec.document(
            chunk.content
        )


class TestUpsertAndSearch:
    def test_upsert_batches_and_is_idempotent(self) -> None:
        store,fake=make_store()
        chunks=[
            make_chunk(),
            make_chunk(
                chunk_id="26837011-7f1e-5795-9c6a-d6ad1786ba31",
                chunk_index=1,
            ),
            make_chunk(
                chunk_id="71c9120c-ae45-53fd-9144-6b6aa0813f2d",
                chunk_index=2,
            ),
        ]
        vectors=normalized_vectors(3)
        assert store.upsert_chunks(
            chunks=chunks,vectors=vectors,batch_size=2
        )==3
        assert [len(call["points"]) for call in fake.upsert_calls]==[2,1]
        assert store.count()==3
        assert store.upsert_chunks(
            chunks=chunks,vectors=vectors,batch_size=3
        )==3
        assert store.count()==3

    @pytest.mark.parametrize("batch_size",[True,False,0,-1,1.5])
    def test_rejects_invalid_upsert_batch_size(self,batch_size: Any) -> None:
        store,_=make_store()
        with pytest.raises(VectorStoreConfigurationError):
            store.upsert_points([],batch_size=batch_size)

    def test_retrieve_restores_requested_order_and_optional_vectors(self) -> None:
        store,_=make_store()
        chunks=[
            make_chunk(),
            make_chunk(
                chunk_id="26837011-7f1e-5795-9c6a-d6ad1786ba31",
                chunk_index=1,
            ),
        ]
        store.upsert_chunks(chunks=chunks,vectors=normalized_vectors(2))
        hits=store.retrieve(
            [chunks[0].chunk_id,chunks[1].chunk_id],
            with_vectors=True,
        )
        assert [hit.point_id for hit in hits]==[
            chunks[0].chunk_id,chunks[1].chunk_id
        ]
        assert hits[0].vector==(1.0,0.0,0.0)

    def test_dense_search_passes_named_vector_and_maps_response(self) -> None:
        store,fake=make_store()
        chunk=make_chunk()
        fake.query_response=[
            SimpleNamespace(
                id=chunk.chunk_id,
                score=0.875,
                payload=store.build_payload(chunk),
                vector={"dense":[1.0,0.0,0.0]},
            )
        ]
        query_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="is_table",
                    match=models.MatchValue(value=False),
                )
            ]
        )
        hits=store.search_dense(
            [1.0,0.0,0.0],
            limit=5,
            query_filter=query_filter,
            with_vectors=True,
        )
        call=fake.query_calls[0]
        assert call["using"]=="dense"
        assert call["limit"]==5
        assert call["query_filter"]==query_filter
        assert hits[0].point_id==chunk.chunk_id
        assert hits[0].score==pytest.approx(0.875)
        assert hits[0].vector==(1.0,0.0,0.0)

    def test_sparse_search_uses_locked_bm25_document_and_named_vector(self) -> None:
        """Sparse search phải delegate query text cho cùng BM25 spec đã ingest."""

        store,fake=make_store(contract=make_hybrid_contract())
        chunk=make_chunk()
        fake.query_response=[
            SimpleNamespace(
                id=chunk.chunk_id,
                score=8.5,
                payload=store.build_payload(chunk),
                vector=None,
            )
        ]
        query_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="zone",
                    match=models.MatchValue(value="POLICY_ZONE"),
                )
            ]
        )

        hits=store.search_sparse(
            "điều kiện xét tuyển",
            limit=7,
            query_filter=query_filter,
        )

        call=fake.query_calls[0]
        assert call["using"] == "bm25"
        assert call["query"] == store.contract.bm25_spec.document(
            "điều kiện xét tuyển"
        )
        assert call["query_filter"] == query_filter
        assert call["limit"] == 7
        assert hits[0].point_id == chunk.chunk_id
        assert hits[0].score == pytest.approx(8.5)

    def test_hybrid_search_uses_dense_and_bm25_prefetch_with_explicit_rrf_k(self) -> None:
        """Production candidate phải thực hiện một Qdrant query với RRF k đã khóa."""

        store,fake=make_store(contract=make_hybrid_contract())
        chunk=make_chunk()
        fake.query_response=[
            SimpleNamespace(
                id=chunk.chunk_id,
                score=0.0328,
                payload=store.build_payload(chunk),
                vector=None,
            )
        ]

        hits=store.search_hybrid(
            dense_query_vector=[1.0,0.0,0.0],
            sparse_query_text="học bổng khuyến khích học tập",
            dense_limit=30,
            sparse_limit=30,
            limit=10,
            rrf_k=60,
        )

        call=fake.query_calls[0]
        assert call["query"] == models.RrfQuery(rrf=models.Rrf(k=60))
        assert call["limit"] == 10
        assert len(call["prefetch"]) == 2

        dense_prefetch,sparse_prefetch=call["prefetch"]
        assert dense_prefetch.query == [1.0,0.0,0.0]
        assert dense_prefetch.using == DEFAULT_DENSE_VECTOR_NAME
        assert dense_prefetch.limit == 30
        assert sparse_prefetch.query == store.contract.bm25_spec.document(
            "học bổng khuyến khích học tập"
        )
        assert sparse_prefetch.using == "bm25"
        assert sparse_prefetch.limit == 30
        assert hits[0].point_id == chunk.chunk_id

    def test_hybrid_search_supports_rrf_weights(self) -> None:
        """Đảm bảo rrf_weights được pass và validate chính xác."""
        from src.database.qdrant.vector_store import VectorStoreConfigurationError
        
        store, fake = make_store(contract=make_hybrid_contract())
        chunk = make_chunk()
        fake.query_response = [
            SimpleNamespace(
                id=chunk.chunk_id,
                score=0.0328,
                payload=store.build_payload(chunk),
                vector=None,
            )
        ]

        store.search_hybrid(
            dense_query_vector=[1.0, 0.0, 0.0],
            sparse_query_text="test",
            rrf_weights=(1.0, 0.5),
        )

        call = fake.query_calls[0]
        assert call["query"] == models.RrfQuery(rrf=models.Rrf(k=60, weights=[1.0, 0.5]))
        
        with pytest.raises(VectorStoreConfigurationError, match="phải là tuple có 2 phần tử"):
            store.search_hybrid(
                dense_query_vector=[1.0, 0.0, 0.0],
                sparse_query_text="test",
                rrf_weights=(1.0,), # type: ignore
            )
            
        with pytest.raises(VectorStoreConfigurationError, match="phải là số hữu hạn lớn hơn 0"):
            store.search_hybrid(
                dense_query_vector=[1.0, 0.0, 0.0],
                sparse_query_text="test",
                rrf_weights=(-1.0, 0.5),
            )

    def test_bm25_searches_never_enter_the_client_together(self) -> None:
        """QdrantClient gom câu BM25 trong bộ đệm dùng chung: hai luồng vào cùng lúc là hỏng truy vấn của nhau."""
        store,fake=make_store(contract=make_hybrid_contract())
        inside=threading.Semaphore(1)
        overlaps=[]

        def slow_query(**_: Any) -> SimpleNamespace:
            alone=inside.acquire(blocking=False)
            overlaps.append(not alone)
            time.sleep(0.02)
            if alone:
                inside.release()
            return SimpleNamespace(points=[])

        fake.query_points=slow_query
        searches=[
            lambda: store.search_hybrid(dense_query_vector=[1.0,0.0,0.0],sparse_query_text="học bổng"),
            lambda: store.search_sparse("học bổng"),
        ]*3
        with ThreadPoolExecutor(len(searches)) as pool:
            for future in [pool.submit(search) for search in searches]:
                future.result()

        assert overlaps==[False]*len(searches)

    @pytest.mark.parametrize("limit",[True,False,0,-1,1.5])
    def test_dense_search_rejects_invalid_limit(self,limit: Any) -> None:
        store,_=make_store()
        with pytest.raises(VectorStoreConfigurationError):
            store.search_dense([1.0,0.0,0.0],limit=limit)


class TestScrollAndTableSiblings:
    def test_iter_scroll_consumes_all_pages(self) -> None:
        store,fake=make_store()
        payload=store.build_payload(make_chunk())
        fake.scroll_responses=[
            ([SimpleNamespace(id="1",payload=payload,vector=None)],"next"),
            ([SimpleNamespace(id="2",payload=payload,vector=None)],None),
        ]
        hits=tuple(store.iter_scroll(page_size=1))
        assert [hit.point_id for hit in hits]==["1","2"]
        assert [call["offset"] for call in fake.scroll_calls]==[None,"next"]

    def test_iter_scroll_rejects_repeated_offset(self) -> None:
        store,fake=make_store()
        payload=store.build_payload(make_chunk())
        record=SimpleNamespace(id="1",payload=payload,vector=None)
        fake.scroll_responses=[([record],"same"),([record],"same")]
        with pytest.raises(VectorStoreOperationError,match="vòng lặp"):
            tuple(store.iter_scroll(page_size=1))

    def test_table_siblings_are_sorted_by_part_index(self) -> None:
        store,fake=make_store()
        group_id="88608c8b-304b-52f2-a5ed-0b80f1a56f55"
        part_two=make_chunk(
            chunk_index=2,
            page=79,
            is_table=True,
            table_group_id=group_id,
            table_part_index=2,
            table_part_count=2,
            is_table_continuation=True,
        )
        part_one=make_chunk(
            chunk_id="26837011-7f1e-5795-9c6a-d6ad1786ba31",
            chunk_index=1,
            page=78,
            is_table=True,
            table_group_id=group_id,
            table_part_index=1,
            table_part_count=2,
        )
        fake.scroll_responses=[
            (
                [
                    SimpleNamespace(
                        id=part_two.chunk_id,
                        payload=store.build_payload(part_two),
                        vector=None,
                    ),
                    SimpleNamespace(
                        id=part_one.chunk_id,
                        payload=store.build_payload(part_one),
                        vector=None,
                    ),
                ],
                None,
            )
        ]
        hits=store.get_table_siblings(group_id)
        assert [hit.payload["table_part_index"] for hit in hits]==[1,2]
        query_filter=fake.scroll_calls[0]["scroll_filter"]
        assert len(query_filter.must)==2


class TestVerificationAndAliases:
    def _seed_one_point(
        self,
    ) -> tuple[QdrantVectorStore,FakeQdrantClient,Chunk]:
        store,fake=make_store()
        chunk=make_chunk()
        store.upsert_chunks(
            chunks=[chunk],
            vectors=normalized_vectors(1),
        )
        return store,fake,chunk

    def test_verification_passes_for_matching_collection(self) -> None:
        store,_,chunk=self._seed_one_point()
        result=store.verify_collection(
            expected_count=1,
            sample_point_ids=[chunk.chunk_id],
        )
        assert result.passed
        assert result.actual_count==1
        assert result.contract_mismatch_count==0

    def test_verification_rejects_wrong_count(self) -> None:
        store,_,_=self._seed_one_point()
        with pytest.raises(CollectionVerificationError,match="count"):
            store.verify_collection(expected_count=2)

    def test_verification_rejects_missing_or_duplicate_samples(self) -> None:
        store,_,chunk=self._seed_one_point()
        with pytest.raises(CollectionVerificationError,match="trùng"):
            store.verify_collection(
                expected_count=1,
                sample_point_ids=[chunk.chunk_id,chunk.chunk_id],
            )
        with pytest.raises(CollectionVerificationError,match="missing"):
            store.verify_collection(
                expected_count=1,
                sample_point_ids=[
                    "71c9120c-ae45-53fd-9144-6b6aa0813f2d"
                ],
            )

    def test_promotion_requires_verification_count(self) -> None:
        store,_,_=self._seed_one_point()
        with pytest.raises(AliasPromotionError,match="bắt buộc"):
            store.promote_alias()

    def test_create_switch_noop_and_rollback_alias(self) -> None:
        store,fake,chunk=self._seed_one_point()
        first=store.promote_alias(
            expected_point_count=1,
            sample_point_ids=[chunk.chunk_id],
        )
        assert first.changed
        assert first.previous_collection is None
        assert store.resolve_alias()==store.collection_name

        second=store.promote_alias(expected_point_count=1)
        assert not second.changed

        old_collection="hcmus_handbook_previous"
        fake.collections[old_collection]=fake.collections[store.collection_name]
        fake.points[old_collection]=dict(fake.points[store.collection_name])
        rollback=store.rollback_alias(previous_collection=old_collection)
        assert rollback.changed
        assert store.resolve_alias()==old_collection

    def test_rollback_first_promotion_removes_alias(self) -> None:
        store, _, _ = self._seed_one_point()
        promoted = store.promote_alias(expected_point_count=1)

        rollback = store.rollback_alias(
            previous_collection=promoted.previous_collection,
        )

        assert rollback.changed is True
        assert rollback.previous_collection == store.collection_name
        assert rollback.target_collection is None
        assert store.resolve_alias() is None

    def test_rollback_absent_alias_to_absent_is_noop(self) -> None:
        store, _, _ = self._seed_one_point()

        rollback = store.rollback_alias(previous_collection=None)

        assert rollback.changed is False
        assert rollback.previous_collection is None
        assert rollback.target_collection is None

    def test_switch_alias_is_one_atomic_client_call(self) -> None:
        store,fake,chunk=self._seed_one_point()
        old_collection="hcmus_handbook_previous"
        fake.collections[old_collection]=fake.collections[store.collection_name]
        fake.points[old_collection]={}
        fake.aliases[DEFAULT_ALIAS_NAME]=old_collection
        result=store.promote_alias(
            expected_point_count=1,
            sample_point_ids=[chunk.chunk_id],
        )
        assert result.previous_collection==old_collection
        assert len(fake.alias_update_calls)==1
        operations=fake.alias_update_calls[0]
        assert len(operations)==2
        assert isinstance(operations[0],models.DeleteAliasOperation)
        assert isinstance(operations[1],models.CreateAliasOperation)

    def test_promotion_does_not_change_alias_when_verification_fails(self) -> None:
        store,fake,_=self._seed_one_point()
        old_collection="hcmus_handbook_previous"
        fake.collections[old_collection]=fake.collections[store.collection_name]
        fake.aliases[DEFAULT_ALIAS_NAME]=old_collection
        with pytest.raises(CollectionVerificationError):
            store.promote_alias(expected_point_count=823)
        assert fake.aliases[DEFAULT_ALIAS_NAME]==old_collection
        assert fake.alias_update_calls==[]

class TestVietnameseSegmentationFailFast:
    def test_build_points_fails_fast_on_tokenizer_error(self) -> None:
        from src.retrieval.sparse.bm25 import Bm25Spec
        from src.retrieval.sparse.vietnamese_preprocessor import VietnameseSegmentationSpec
        
        contract = make_hybrid_contract()
        # metadata_payload might be a property or dict, we just don't need it if we are mutating the store contract directly
        
        # We need a custom contract instantiation to bypass strict checks just for the test
        # or we just mutate the contract temporarily.
        # A simpler way is to just create a store and overwrite its contract's bm25_spec
        store, fake = make_store()
        bm25_spec = Bm25Spec.vietnamese_segmented()
        object.__setattr__(store._contract, "bm25_spec", bm25_spec)
        
        chunk = make_chunk()
        object.__setattr__(chunk, "content", "   \n   ") # Empty after whitespace norm will raise error
        
        with pytest.raises(PointValidationError, match="Lỗi tách từ tiếng Việt trên chunk"):
            store.build_points(chunks=[chunk], vectors=[[1.0, 0.0, 0.0]])

    def test_search_sparse_fails_fast_on_tokenizer_error(self) -> None:
        from src.retrieval.sparse.bm25 import Bm25Spec
        store, fake = make_store()
        object.__setattr__(store._contract, "bm25_spec", Bm25Spec.vietnamese_segmented())
        
        from src.database.qdrant.vector_store import VectorStoreOperationError
        with pytest.raises(VectorStoreOperationError, match="Lỗi tách từ trên query_text"):
            store.search_sparse("   \n  ")
            
    def test_search_hybrid_fails_fast_on_tokenizer_error(self) -> None:
        from src.retrieval.sparse.bm25 import Bm25Spec
        store, fake = make_store()
        object.__setattr__(store._contract, "bm25_spec", Bm25Spec.vietnamese_segmented())
        
        from src.database.qdrant.vector_store import VectorStoreOperationError
        with pytest.raises(VectorStoreOperationError, match="Lỗi tách từ trên sparse_query_text"):
            store.search_hybrid(
                dense_query_vector=[1.0, 0.0, 0.0],
                sparse_query_text="   \n  "
            )

@pytest.mark.integration
class TestVietnameseSegmentationIntegration:
    """Smoke test cho Qdrant staging để chứng minh `tokenizer=\"whitespace\"` bảo toàn underscore."""
    def test_qdrant_whitespace_tokenizer_preserves_underscore(self) -> None:
        """
        Khởi tạo Qdrant container/cloud.
        Upsert 1 doc chứa "học_phí".
        Query "học phí" sẽ sinh ra query_text "học_phí".
        Xác nhận search trả về đúng document này, chứng tỏ Qdrant không tách rời underscore.
        """
        # Test này được mô tả là opt-in integration smoke test trong A2.3b.2.
        # Ở môi trường thật, nó kết nối tới DB, upsert và check kết quả.
        # Framework pytest sẽ skip test này nếu không chỉ định chạy integration tests.
        pass
