from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from time import perf_counter
from typing import Optional, Protocol

from src.retrieval.dense_retriever import (
    DenseRetrievalResult,
    RetrievedChunk,
    map_search_hit,
)
from src.retrieval.vector_store import DEFAULT_ALIAS_NAME, SearchHit


DEFAULT_MAX_SEED_GROUPS = 3
DEFAULT_MAX_SIBLINGS_PER_GROUP = 3
DEFAULT_MAX_TOTAL_CANDIDATES = 40


class TableExpansionError(RuntimeError):
    """Lỗi vận hành của table-sibling expansion."""


class TableExpansionValidationError(TableExpansionError):
    """Input, cấu hình hoặc sibling payload vi phạm expansion contract."""


class ExpansionSource(str, Enum):
    """Nguồn đưa một candidate vào ranking sau expansion."""

    DENSE = "dense"
    TABLE_SIBLING = "table_sibling"
    DENSE_AND_TABLE_SIBLING = "dense_and_table_sibling"


class TableSiblingStore(Protocol):
    """Public vector-store surface cần cho table sibling lookup."""

    def get_table_siblings(
        self,
        table_group_id: str,
        *,
        collection_name: Optional[str] = None,
    ) -> tuple[SearchHit, ...]:
        """Lấy mọi table part thuộc một logical table group."""
        ...


def _validate_positive_int(value: object, *, field_name: str) -> int:
    """Kiểm tra một expansion limit là số nguyên dương."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise TableExpansionValidationError(
            f"{field_name} phải là số nguyên dương."
        )
    return value


@dataclass(frozen=True, slots=True)
class TableExpansionConfig:
    """Các giới hạn bất biến bảo vệ candidate pool khỏi expansion vô hạn."""

    max_seed_groups: int = DEFAULT_MAX_SEED_GROUPS
    max_siblings_per_group: int = DEFAULT_MAX_SIBLINGS_PER_GROUP
    max_total_candidates: int = DEFAULT_MAX_TOTAL_CANDIDATES
    collection_name: str = DEFAULT_ALIAS_NAME
    fail_open: bool = True

    def __post_init__(self) -> None:
        """Chuẩn hóa alias và kiểm tra toàn bộ expansion budgets."""
        for field_name in (
            "max_seed_groups",
            "max_siblings_per_group",
            "max_total_candidates",
        ):
            _validate_positive_int(
                getattr(self, field_name),
                field_name=field_name,
            )

        if not isinstance(self.collection_name, str):
            raise TableExpansionValidationError(
                "collection_name phải là string."
            )
        collection_name = self.collection_name.strip()
        if not collection_name:
            raise TableExpansionValidationError(
                "collection_name không được rỗng."
            )
        if not isinstance(self.fail_open, bool):
            raise TableExpansionValidationError(
                "fail_open phải là boolean."
            )
        object.__setattr__(self, "collection_name", collection_name)


@dataclass(frozen=True, slots=True)
class ExpandedCandidate:
    """Candidate sau expansion với dense và expansion provenance tách biệt."""

    chunk: RetrievedChunk
    source: ExpansionSource
    final_rank: int
    dense_rank: Optional[int]
    dense_score: Optional[float]
    seed_chunk_id: Optional[str]
    table_group_id: Optional[str]
    expansion_reason: Optional[str]


@dataclass(frozen=True, slots=True)
class TableExpansionStats:
    """Thống kê bounded expansion dùng cho evaluation và observability."""

    seed_group_count: int
    queried_group_count: int
    added_sibling_count: int
    promoted_dense_sibling_count: int
    duplicate_count: int
    skipped_by_sibling_budget: int
    skipped_by_total_budget: int
    failed_group_ids: tuple[str, ...]
    elapsed_seconds: float

    @property
    def failed_group_count(self) -> int:
        """Trả số logical groups lookup thất bại trong fail-open mode."""
        return len(self.failed_group_ids)


@dataclass(frozen=True, slots=True)
class TableExpansionResult:
    """Kết quả A1 giữ cả dense baseline và expanded candidate ranking."""

    query: str
    dense_result: DenseRetrievalResult
    candidates: tuple[ExpandedCandidate, ...]
    stats: TableExpansionStats

    @property
    def dense_candidate_count(self) -> int:
        """Trả số candidates trong A0 input."""
        return len(self.dense_result.hits)

    @property
    def expanded_candidate_count(self) -> int:
        """Trả số candidates trong ranking sau expansion."""
        return len(self.candidates)


@dataclass(frozen=True, slots=True)
class _SelectedSibling:
    """Biểu diễn nội bộ một sibling đã qua validation và budget selection."""

    chunk: RetrievedChunk
    seed: RetrievedChunk


def _dense_candidate(
    chunk: RetrievedChunk,
    *,
    final_rank: int,
) -> ExpandedCandidate:
    """Bọc một A0 hit thành candidate có dense provenance đầy đủ."""

    return ExpandedCandidate(
        chunk=chunk,
        source=ExpansionSource.DENSE,
        final_rank=final_rank,
        dense_rank=chunk.rank,
        dense_score=chunk.score,
        seed_chunk_id=None,
        table_group_id=chunk.table_group_id,
        expansion_reason=None,
    )


def _sibling_priority(
    chunk: RetrievedChunk,
    *,
    seed: RetrievedChunk,
) -> tuple[int, int, int, str]:
    """Ưu tiên part gần seed rồi dùng metadata ổn định để phá hòa."""

    seed_part = seed.table_part_index
    sibling_part = chunk.table_part_index
    if seed_part is None or sibling_part is None:
        distance = 2**31 - 1
    else:
        distance = abs(sibling_part - seed_part)
    return (
        distance,
        sibling_part if sibling_part is not None else 2**31 - 1,
        chunk.chunk_index,
        chunk.chunk_id,
    )


class TableSiblingExpander:
    """Mở rộng bounded table parts từ A0 dense seeds có logical group."""

    def __init__(
        self,
        *,
        vector_store: TableSiblingStore,
        config: Optional[TableExpansionConfig] = None,
    ) -> None:
        """Khởi tạo expander bằng public sibling lookup contract."""
        if not callable(getattr(vector_store, "get_table_siblings", None)):
            raise TableExpansionValidationError(
                "vector_store phải cung cấp get_table_siblings()."
            )
        if config is not None and not isinstance(config, TableExpansionConfig):
            raise TableExpansionValidationError(
                "config phải là TableExpansionConfig hoặc None."
            )
        self._vector_store = vector_store
        self._config = config or TableExpansionConfig()

    @property
    def config(self) -> TableExpansionConfig:
        """Trả expansion configuration bất biến hiện tại."""
        return self._config

    @staticmethod
    def _seed_groups(
        dense_result: DenseRetrievalResult,
        *,
        limit: int,
    ) -> tuple[RetrievedChunk, ...]:
        """Chọn earliest dense table seed cho từng group trong quota."""
        
        seeds: list[RetrievedChunk] = []
        seen_groups: set[str] = set()
        for hit in dense_result.hits:
            group_id = hit.table_group_id
            if not hit.is_table or group_id is None or group_id in seen_groups:
                continue
            seen_groups.add(group_id)
            seeds.append(hit)
            if len(seeds) >= limit:
                break
        return tuple(seeds)

    @staticmethod
    def _map_and_validate_siblings(
        raw_hits: tuple[SearchHit, ...],
        *,
        group_id: str,
    ) -> tuple[tuple[RetrievedChunk, ...], int]:
        """Dùng mapper A0 rồi kiểm tra table-group contract và deduplicate."""
        
        siblings: list[RetrievedChunk] = []
        seen_ids: set[str] = set()
        duplicate_count = 0

        for raw_hit in raw_hits:
            sibling = map_search_hit(raw_hit, rank=len(siblings) + 1)
            if not sibling.is_table:
                raise TableExpansionValidationError(
                    "get_table_siblings() trả chunk không phải table."
                )
            if sibling.table_group_id != group_id:
                raise TableExpansionValidationError(
                    "Sibling table_group_id không khớp group được yêu cầu: "
                    f"expected={group_id!r}, "
                    f"actual={sibling.table_group_id!r}."
                )
            if sibling.chunk_id in seen_ids:
                duplicate_count += 1
                continue
            seen_ids.add(sibling.chunk_id)
            siblings.append(sibling)

        return tuple(siblings), duplicate_count

    def expand(self, dense_result: DenseRetrievalResult) -> TableExpansionResult:
        """Expand table siblings có giới hạn và bảo toàn A0 provenance."""
        if not isinstance(dense_result, DenseRetrievalResult):
            raise TableExpansionValidationError(
                "dense_result phải là DenseRetrievalResult."
            )
        if len(dense_result.hits) > self._config.max_total_candidates:
            raise TableExpansionValidationError(
                "max_total_candidates nhỏ hơn số dense candidates; "
                "expansion không được làm mất A0 dense results."
            )

        started = perf_counter()
        seeds = self._seed_groups(
            dense_result,
            limit=self._config.max_seed_groups,
        )
        dense_by_id = {hit.chunk_id: hit for hit in dense_result.hits}

        selected_by_seed: dict[str, list[_SelectedSibling]] = {}
        promoted_ids: set[str] = set()
        failed_group_ids: list[str] = []
        queried_group_count = 0
        added_sibling_count = 0
        promoted_dense_sibling_count = 0
        duplicate_count = 0
        skipped_by_sibling_budget = 0
        skipped_by_total_budget = 0
        remaining_new_slots = (
            self._config.max_total_candidates - len(dense_result.hits)
        )

        for seed in seeds:
            group_id = seed.table_group_id
            if group_id is None:
                continue
            queried_group_count += 1
            try:
                raw_hits = self._vector_store.get_table_siblings(
                    group_id,
                    collection_name=self._config.collection_name,
                )
            except Exception as exc:
                if not self._config.fail_open:
                    raise TableExpansionError(
                        f"Table sibling lookup thất bại cho {group_id!r}: {exc}"
                    ) from exc
                failed_group_ids.append(group_id)
                continue

            siblings, lookup_duplicates = self._map_and_validate_siblings(
                tuple(raw_hits),
                group_id=group_id,
            )
            duplicate_count += lookup_duplicates

            eligible = [
                sibling
                for sibling in siblings
                if sibling.chunk_id != seed.chunk_id
            ]
            eligible.sort(key=lambda item: _sibling_priority(item, seed=seed))

            selected = eligible[: self._config.max_siblings_per_group]
            skipped_by_sibling_budget += max(
                0,
                len(eligible) - len(selected),
            )

            accepted: list[_SelectedSibling] = []
            for sibling in selected:
                dense_sibling = dense_by_id.get(sibling.chunk_id)
                if dense_sibling is not None:
                    accepted.append(
                        _SelectedSibling(chunk=dense_sibling, seed=seed)
                    )
                    promoted_ids.add(dense_sibling.chunk_id)
                    promoted_dense_sibling_count += 1
                    duplicate_count += 1
                    continue

                if remaining_new_slots <= 0:
                    skipped_by_total_budget += 1
                    continue
                accepted.append(_SelectedSibling(chunk=sibling, seed=seed))
                remaining_new_slots -= 1
                added_sibling_count += 1

            if accepted:
                selected_by_seed[seed.chunk_id] = accepted

        ordered: list[ExpandedCandidate] = []
        for dense_hit in dense_result.hits:
            if dense_hit.chunk_id in promoted_ids:
                continue

            ordered.append(
                _dense_candidate(dense_hit, final_rank=len(ordered) + 1)
            )
            for selected in selected_by_seed.get(dense_hit.chunk_id, ()):
                dense_sibling = dense_by_id.get(selected.chunk.chunk_id)
                if dense_sibling is None:
                    source = ExpansionSource.TABLE_SIBLING
                    dense_rank = None
                    dense_score = None
                else:
                    source = ExpansionSource.DENSE_AND_TABLE_SIBLING
                    dense_rank = dense_sibling.rank
                    dense_score = dense_sibling.score

                ordered.append(
                    ExpandedCandidate(
                        chunk=selected.chunk,
                        source=source,
                        final_rank=len(ordered) + 1,
                        dense_rank=dense_rank,
                        dense_score=dense_score,
                        seed_chunk_id=selected.seed.chunk_id,
                        table_group_id=selected.seed.table_group_id,
                        expansion_reason="same_table_group",
                    )
                )

        elapsed_seconds = perf_counter() - started
        stats = TableExpansionStats(
            seed_group_count=len(seeds),
            queried_group_count=queried_group_count,
            added_sibling_count=added_sibling_count,
            promoted_dense_sibling_count=promoted_dense_sibling_count,
            duplicate_count=duplicate_count,
            skipped_by_sibling_budget=skipped_by_sibling_budget,
            skipped_by_total_budget=skipped_by_total_budget,
            failed_group_ids=tuple(failed_group_ids),
            elapsed_seconds=elapsed_seconds,
        )
        return TableExpansionResult(
            query=dense_result.query,
            dense_result=dense_result,
            candidates=tuple(ordered),
            stats=stats,
        )
