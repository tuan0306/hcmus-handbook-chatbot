"""
Integration tests cho QdrantVectorStore với Qdrant server thật.

Mục tiêu:
- xác nhận collection schema và metadata trên Qdrant thật;
- xác nhận payload indexes;
- kiểm tra upsert idempotent;
- kiểm tra retrieve, dense search, filter và scroll;
- kiểm tra logical multi-page table siblings;
- kiểm tra alias promotion, switch và rollback;
- kiểm tra fail-closed khi collection không khớp contract.

Các test trong file này:
- không sử dụng Qdrant in-memory;
- không sử dụng fake client;
- không truy cập collection production;
- tạo namespace collection/alias riêng cho từng test session;
- luôn cố gắng dọn tài nguyên do chính test tạo.

Chạy từ thư mục backend; test tự đọc QDRANT_TEST_URL trong backend/.env:

    ..\\venv\\Scripts\\python.exe -m pytest `
        tests\\test_vector_store_integration.py `
        -v `
        -m integration `
        --basetemp=tests\\.pytest_tmp_qdrant_integration

Environment variable thật vẫn được ưu tiên vì dotenv dùng override=False.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
from typing import Iterator
from uuid import uuid4

import numpy as np
import pytest
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from src.ingestion.schema import Chunk
from src.ingestion.zone_detector import ZoneType
from src.database.qdrant.vector_store import (
    CollectionContract,
    CollectionContractError,
    CollectionVerificationError,
    QdrantConnectionConfig,
    QdrantVectorStore,
    SearchHit,
)


BACKEND_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(
    dotenv_path=BACKEND_ROOT / ".env",
    override=False,
)


pytestmark = pytest.mark.integration

VECTOR_SIZE = 4
SOURCE_FILE = "integration_handbook.pdf"

SHA_SOURCE = "a" * 64
SHA_CORPUS = "b" * 64
SHA_EMBEDDING = "c" * 64

EMBEDDING_MODEL = "integration/test-embedding"
EMBEDDING_REVISION = "integration-revision-1"


@dataclass(frozen=True, slots=True)
class IntegrationDataset:
    """Fixture data đã được nạp vào collection test."""

    store: QdrantVectorStore
    client: QdrantClient
    chunks: tuple[Chunk, ...]
    vectors: np.ndarray
    table_group_id: str
    alias_name: str
    created_collections: list[str]


def _required_environment(name: str) -> str:
    value = os.getenv(name, "").strip()

    if not value:
        pytest.skip(
            f"Chưa cấu hình {name}; "
            "integration test không được phép tự chọn Qdrant instance."
        )

    return value


def _build_client() -> QdrantClient:
    url = _required_environment("QDRANT_TEST_URL")
    api_key = os.getenv("QDRANT_TEST_API_KEY", "").strip() or None

    connection = QdrantConnectionConfig(
        url=url,
        api_key=api_key,
        timeout_seconds=20.0,
        prefer_grpc=False,
    )

    client = connection.build_client()

    try:
        # Đây chỉ là connectivity check.
        # Không tạo hoặc thay đổi tài nguyên.
        client.get_collections()
    except Exception as exc:
        client.close()
        pytest.skip(
            "Không kết nối được Qdrant test server tại "
            f"{url!r}: {type(exc).__name__}: {exc}"
        )

    return client


def _build_contract(
    *,
    namespace: str,
    corpus_sha256: str = SHA_CORPUS,
    vector_size: int = VECTOR_SIZE,
) -> CollectionContract:
    return CollectionContract(
        collection_prefix=f"hcmus_integration_{namespace}",
        corpus_schema_version="1.0.0",
        ingestion_version="1.0.0",
        corpus_sha256=corpus_sha256,
        source_sha256=SHA_SOURCE,
        embedding_model=EMBEDDING_MODEL,
        embedding_revision=EMBEDDING_REVISION,
        embedding_fingerprint=SHA_EMBEDDING,
        vector_size=vector_size,
        vector_name="dense",
        distance=models.Distance.COSINE,
        normalized_embeddings=True,
        on_disk_vectors=False,
    )


def _make_chunk(
    *,
    chunk_id: str,
    chunk_index: int,
    raw_content: str,
    page: int,
    zone: ZoneType = ZoneType.POLICY_ZONE,
    is_contact_card: bool = False,
    is_table: bool = False,
    table_group_id: str | None = None,
    table_part_index: int | None = None,
    table_part_count: int | None = None,
    is_table_continuation: bool = False,
) -> Chunk:
    header_prefix = (
        "[SỔ TAY SINH VIÊN]\n"
        "[QUY ĐỊNH HỌC VỤ]"
    )

    return Chunk(
        chunk_id=chunk_id,
        content=f"{header_prefix}\n{raw_content}",
        raw_content=raw_content,
        header_prefix=header_prefix,
        zone=zone,
        page_numbers=(page,),
        doc_title="SỔ TAY SINH VIÊN HCMUS",
        chapter="Chương kiểm thử",
        article="Điều kiểm thử",
        source_file=SOURCE_FILE,
        chunk_index=chunk_index,
        is_contact_card=is_contact_card,
        is_table=is_table,
        table_group_id=table_group_id,
        table_part_index=table_part_index,
        table_part_count=table_part_count,
        is_table_continuation=is_table_continuation,
        table_title="Bảng xếp loại học lực" if is_table else None,
        table_columns=("Khoảng điểm", "Xếp loại") if is_table else (),
    )


def _build_fixture_chunks(
    table_group_id: str,
) -> tuple[Chunk, ...]:
    return (
        _make_chunk(
            chunk_id=str(uuid4()),
            chunk_index=0,
            page=10,
            raw_content=(
                "Sinh viên phải đăng ký học phần theo đúng "
                "thời hạn do Nhà trường công bố."
            ),
        ),
        _make_chunk(
            chunk_id=str(uuid4()),
            chunk_index=1,
            page=11,
            raw_content=(
                "Phòng Đào tạo: daotao@example.edu.vn, "
                "điện thoại (028) 38 355 272."
            ),
            is_contact_card=True,
        ),
        _make_chunk(
            chunk_id=str(uuid4()),
            chunk_index=2,
            page=20,
            raw_content=(
                "| Khoảng điểm | Xếp loại |\n"
                "|---|---|\n"
                "| Từ 8 đến 10 | Giỏi |"
            ),
            is_table=True,
            table_group_id=table_group_id,
            table_part_index=1,
            table_part_count=2,
        ),
        _make_chunk(
            chunk_id=str(uuid4()),
            chunk_index=3,
            page=21,
            raw_content=(
                "| Khoảng điểm | Xếp loại |\n"
                "|---|---|\n"
                "| Từ 4 đến cận 5 | Yếu |"
            ),
            is_table=True,
            table_group_id=table_group_id,
            table_part_index=2,
            table_part_count=2,
            is_table_continuation=True,
        ),
    )


def _build_vectors() -> np.ndarray:
    """
    Bốn vector đơn vị, hữu hạn và đã normalize.

    Vector bảng part 1 và part 2 gần nhau để mô phỏng hai phần
    của cùng một bảng logic.
    """

    vectors = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.8, 0.6],
        ],
        dtype=np.float32,
    )

    norms = np.linalg.norm(vectors, axis=1)

    assert np.all(np.isfinite(vectors))
    assert np.allclose(norms, 1.0, atol=1e-6)

    return vectors


def _field_equals_filter(
    field_name: str,
    value: str | int | bool,
) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key=field_name,
                match=models.MatchValue(value=value),
            )
        ]
    )


def _delete_alias_if_present(
    *,
    client: QdrantClient,
    alias_name: str,
) -> None:
    try:
        aliases = client.get_aliases().aliases
    except Exception:
        return

    if not any(alias.alias_name == alias_name for alias in aliases):
        return

    try:
        client.update_collection_aliases(
            change_aliases_operations=[
                models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(
                        alias_name=alias_name,
                    )
                )
            ]
        )
    except Exception:
        # Cleanup là best effort. Không che mất failure gốc của test.
        pass


def _delete_collection_if_present(
    *,
    client: QdrantClient,
    collection_name: str,
) -> None:
    try:
        exists = client.collection_exists(collection_name)
    except Exception:
        return

    if not exists:
        return

    try:
        client.delete_collection(
            collection_name=collection_name,
            timeout=20,
        )
    except Exception:
        # Cleanup là best effort. Không che mất failure gốc của test.
        pass


@pytest.fixture(scope="module")
def integration_dataset() -> Iterator[IntegrationDataset]:
    client = _build_client()

    run_id = uuid4().hex
    alias_name = f"hcmus_integration_alias_{run_id}"
    table_group_id = str(uuid4())

    contract = _build_contract(namespace=run_id)
    store = QdrantVectorStore(
        contract=contract,
        client=client,
    )

    chunks = _build_fixture_chunks(table_group_id)
    vectors = _build_vectors()

    created_collections: list[str] = []

    try:
        assert not store.collection_exists()

        created = store.create_collection(wait=True)
        assert created is True

        created_collections.append(store.collection_name)

        uploaded = store.upsert_chunks(
            chunks=chunks,
            vectors=vectors,
            batch_size=2,
            wait=True,
        )
        assert uploaded == len(chunks)

        yield IntegrationDataset(
            store=store,
            client=client,
            chunks=chunks,
            vectors=vectors,
            table_group_id=table_group_id,
            alias_name=alias_name,
            created_collections=created_collections,
        )
    finally:
        _delete_alias_if_present(
            client=client,
            alias_name=alias_name,
        )

        for collection_name in reversed(created_collections):
            _delete_collection_if_present(
                client=client,
                collection_name=collection_name,
            )

        client.close()


def test_collection_schema_metadata_and_payload_indexes(
    integration_dataset: IntegrationDataset,
) -> None:
    store = integration_dataset.store

    assert store.collection_exists()
    store.assert_collection_contract()

    info = store.client.get_collection(
        collection_name=store.collection_name,
    )

    vectors_config = info.config.params.vectors

    assert isinstance(vectors_config, dict)
    assert store.contract.vector_name in vectors_config

    dense_config = vectors_config[store.contract.vector_name]

    assert dense_config.size == VECTOR_SIZE
    assert dense_config.distance == models.Distance.COSINE

    metadata = info.config.metadata

    assert metadata == store.contract.metadata_payload
    assert metadata["corpus_sha256"] == SHA_CORPUS
    assert metadata["source_sha256"] == SHA_SOURCE
    assert metadata["embedding_model"] == EMBEDDING_MODEL
    assert metadata["embedding_revision"] == EMBEDDING_REVISION
    assert metadata["embedding_dimension"] == VECTOR_SIZE
    assert metadata["embedding_vector_name"] == "dense"

    refreshed = store.client.get_collection(
        collection_name=store.collection_name,
    )

    payload_schema = refreshed.payload_schema

    expected_indexes = {
        spec.field_name: spec.field_schema
        for spec in store.contract.payload_indexes
    }

    assert set(expected_indexes).issubset(payload_schema)

    for field_name, expected_type in expected_indexes.items():
        actual_schema = payload_schema[field_name]
        assert actual_schema.data_type == expected_type


def test_create_collection_is_idempotent(
    integration_dataset: IntegrationDataset,
) -> None:
    store = integration_dataset.store

    created = store.create_collection(wait=True)

    assert created is False
    assert store.count(exact=True) == len(integration_dataset.chunks)


def test_upsert_is_idempotent(
    integration_dataset: IntegrationDataset,
) -> None:
    store = integration_dataset.store

    count_before = store.count(exact=True)

    uploaded = store.upsert_chunks(
        chunks=integration_dataset.chunks,
        vectors=integration_dataset.vectors,
        batch_size=2,
        wait=True,
    )

    count_after = store.count(exact=True)

    assert uploaded == len(integration_dataset.chunks)
    assert count_before == len(integration_dataset.chunks)
    assert count_after == count_before


def test_retrieve_round_trips_payload_and_named_vectors(
    integration_dataset: IntegrationDataset,
) -> None:
    store = integration_dataset.store
    chunks = integration_dataset.chunks

    requested_ids = (
        chunks[3].chunk_id,
        chunks[0].chunk_id,
        chunks[1].chunk_id,
    )

    hits = store.retrieve(
        requested_ids,
        with_vectors=True,
    )

    assert tuple(hit.point_id for hit in hits) == requested_ids

    by_id = {
        hit.point_id: hit
        for hit in hits
    }

    for chunk in (chunks[3], chunks[0], chunks[1]):
        hit = by_id[chunk.chunk_id]

        assert hit.payload["content"] == chunk.content
        assert hit.payload["raw_content"] == chunk.raw_content
        assert hit.payload["header_prefix"] == chunk.header_prefix
        assert hit.payload["page_numbers"] == list(chunk.page_numbers)
        assert hit.payload["page_start"] == chunk.page_start
        assert hit.payload["page_end"] == chunk.page_end
        assert hit.payload["source_file"] == SOURCE_FILE
        assert hit.payload["chunk_index"] == chunk.chunk_index
        assert hit.payload["is_table"] is chunk.is_table
        assert hit.payload["is_contact_card"] is chunk.is_contact_card

        assert hit.vector is not None
        assert len(hit.vector) == VECTOR_SIZE
        assert all(math.isfinite(value) for value in hit.vector)


def test_dense_search_uses_named_vector_and_returns_finite_score(
    integration_dataset: IntegrationDataset,
) -> None:
    store = integration_dataset.store
    body_chunk = integration_dataset.chunks[0]

    hits = store.search_dense(
        [1.0, 0.0, 0.0, 0.0],
        limit=4,
        with_vectors=True,
    )

    assert hits
    assert hits[0].point_id == body_chunk.chunk_id
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)

    for hit in hits:
        assert math.isfinite(hit.score)
        assert hit.vector is not None
        assert len(hit.vector) == VECTOR_SIZE


@pytest.mark.parametrize(
    ("field_name", "value", "expected_count"),
    [
        ("source_file", SOURCE_FILE, 4),
        ("zone", ZoneType.POLICY_ZONE.value, 4),
        ("page_numbers", 11, 1),
        ("chunk_index", 2, 1),
        ("is_contact_card", True, 1),
        ("is_table", True, 2),
    ],
)
def test_payload_filters_work_on_real_server(
    integration_dataset: IntegrationDataset,
    field_name: str,
    value: str | int | bool,
    expected_count: int,
) -> None:
    query_filter = _field_equals_filter(
        field_name,
        value,
    )

    count = integration_dataset.store.count(
        query_filter=query_filter,
        exact=True,
    )

    assert count == expected_count


def test_combined_filter_returns_only_expected_table_part(
    integration_dataset: IntegrationDataset,
) -> None:
    store = integration_dataset.store

    query_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="is_table",
                match=models.MatchValue(value=True),
            ),
            models.FieldCondition(
                key="table_group_id",
                match=models.MatchValue(
                    value=integration_dataset.table_group_id,
                ),
            ),
            models.FieldCondition(
                key="page_numbers",
                match=models.MatchValue(value=21),
            ),
        ]
    )

    hits = tuple(
        store.iter_scroll(
            query_filter=query_filter,
            page_size=1,
            with_vectors=False,
        )
    )

    assert len(hits) == 1
    assert hits[0].point_id == integration_dataset.chunks[3].chunk_id
    assert hits[0].payload["table_part_index"] == 2


def test_scroll_paginates_without_duplicates_or_missing_points(
    integration_dataset: IntegrationDataset,
) -> None:
    store = integration_dataset.store

    hits = tuple(
        store.iter_scroll(
            page_size=1,
            with_vectors=False,
        )
    )

    retrieved_ids = [
        hit.point_id
        for hit in hits
    ]

    expected_ids = {
        chunk.chunk_id
        for chunk in integration_dataset.chunks
    }

    assert len(retrieved_ids) == len(integration_dataset.chunks)
    assert len(set(retrieved_ids)) == len(retrieved_ids)
    assert set(retrieved_ids) == expected_ids


def test_table_siblings_are_complete_and_sorted(
    integration_dataset: IntegrationDataset,
) -> None:
    siblings = integration_dataset.store.get_table_siblings(
        integration_dataset.table_group_id,
    )

    assert len(siblings) == 2

    assert [
        sibling.payload["table_part_index"]
        for sibling in siblings
    ] == [1, 2]

    assert [
        sibling.payload["page_start"]
        for sibling in siblings
    ] == [20, 21]

    assert all(
        sibling.payload["table_group_id"]
        == integration_dataset.table_group_id
        for sibling in siblings
    )


def test_verify_collection_accepts_valid_collection(
    integration_dataset: IntegrationDataset,
) -> None:
    sample_ids = (
        integration_dataset.chunks[0].chunk_id,
        integration_dataset.chunks[2].chunk_id,
        integration_dataset.chunks[3].chunk_id,
    )

    result = integration_dataset.store.verify_collection(
        expected_count=len(integration_dataset.chunks),
        sample_point_ids=sample_ids,
    )

    assert result.passed is True
    assert result.expected_count == len(integration_dataset.chunks)
    assert result.actual_count == len(integration_dataset.chunks)
    assert result.contract_sample_count == len(sample_ids)
    assert result.contract_mismatch_count == 0


def test_alias_promotion_switch_and_rollback_are_atomic(
    integration_dataset: IntegrationDataset,
) -> None:
    primary_store = integration_dataset.store
    client = integration_dataset.client
    alias_name = integration_dataset.alias_name

    secondary_contract = _build_contract(
        namespace=f"{uuid4().hex}_secondary",
        corpus_sha256="d" * 64,
    )
    secondary_store = QdrantVectorStore(
        contract=secondary_contract,
        client=client,
    )

    secondary_store.create_collection(wait=True)
    integration_dataset.created_collections.append(
        secondary_store.collection_name
    )

    secondary_chunk = _make_chunk(
        chunk_id=str(uuid4()),
        chunk_index=0,
        page=30,
        raw_content="Nội dung thuộc collection staging thứ hai.",
    )
    secondary_vector = np.asarray(
        [[0.5, 0.5, 0.5, 0.5]],
        dtype=np.float32,
    )

    secondary_store.upsert_chunks(
        chunks=(secondary_chunk,),
        vectors=secondary_vector,
        wait=True,
    )

    first_promotion = primary_store.promote_alias(
        alias_name=alias_name,
        expected_point_count=len(integration_dataset.chunks),
        sample_point_ids=(integration_dataset.chunks[0].chunk_id,),
    )

    assert first_promotion.previous_collection is None
    assert first_promotion.target_collection == primary_store.collection_name
    assert first_promotion.changed is True
    assert primary_store.resolve_alias(alias_name) == primary_store.collection_name

    failed_verification_target = primary_store.resolve_alias(alias_name)

    with pytest.raises(CollectionVerificationError):
        secondary_store.promote_alias(
            alias_name=alias_name,
            expected_point_count=999,
            sample_point_ids=(secondary_chunk.chunk_id,),
        )

    # Verification thất bại phải xảy ra trước alias update.
    assert primary_store.resolve_alias(alias_name) == failed_verification_target

    switch_result = secondary_store.promote_alias(
        alias_name=alias_name,
        expected_point_count=1,
        sample_point_ids=(secondary_chunk.chunk_id,),
    )

    assert switch_result.previous_collection == primary_store.collection_name
    assert switch_result.target_collection == secondary_store.collection_name
    assert switch_result.changed is True
    assert secondary_store.resolve_alias(alias_name) == secondary_store.collection_name

    no_op_result = secondary_store.promote_alias(
        alias_name=alias_name,
        expected_point_count=1,
        sample_point_ids=(secondary_chunk.chunk_id,),
    )

    assert no_op_result.changed is False
    assert no_op_result.previous_collection == secondary_store.collection_name

    rollback_result = secondary_store.rollback_alias(
        alias_name=alias_name,
        previous_collection=primary_store.collection_name,
    )

    assert rollback_result.previous_collection == secondary_store.collection_name
    assert rollback_result.target_collection == primary_store.collection_name
    assert rollback_result.changed is True
    assert primary_store.resolve_alias(alias_name) == primary_store.collection_name


def test_existing_collection_with_wrong_dimension_fails_closed(
    integration_dataset: IntegrationDataset,
) -> None:
    client = integration_dataset.client

    bad_contract = _build_contract(
        namespace=f"{uuid4().hex}_bad_dimension",
        vector_size=VECTOR_SIZE,
    )
    bad_store = QdrantVectorStore(
        contract=bad_contract,
        client=client,
    )

    client.create_collection(
        collection_name=bad_store.collection_name,
        vectors_config={
            bad_contract.vector_name: models.VectorParams(
                size=VECTOR_SIZE + 1,
                distance=models.Distance.COSINE,
            )
        },
        metadata=bad_contract.metadata_payload,
    )
    integration_dataset.created_collections.append(
        bad_store.collection_name
    )

    with pytest.raises(
        CollectionContractError,
        match="dimension",
    ):
        bad_store.assert_collection_contract()


def test_existing_collection_with_wrong_metadata_fails_closed(
    integration_dataset: IntegrationDataset,
) -> None:
    client = integration_dataset.client

    bad_contract = _build_contract(
        namespace=f"{uuid4().hex}_bad_metadata",
    )
    bad_store = QdrantVectorStore(
        contract=bad_contract,
        client=client,
    )

    wrong_metadata = dict(bad_contract.metadata_payload)
    wrong_metadata["embedding_revision"] = "wrong-revision"

    client.create_collection(
        collection_name=bad_store.collection_name,
        vectors_config={
            bad_contract.vector_name: models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            )
        },
        metadata=wrong_metadata,
    )
    integration_dataset.created_collections.append(
        bad_store.collection_name
    )

    with pytest.raises(
        CollectionContractError,
        match="metadata",
    ):
        bad_store.assert_collection_contract()
