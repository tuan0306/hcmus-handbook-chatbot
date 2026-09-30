from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from time import perf_counter
from typing import Optional, Protocol, Sequence

from src.retrieval.dense.dense_retriever import (
    DenseRetrievalResult,
    RetrievedChunk,
    map_search_hit,
)
from src.retrieval.hybrid.hybrid_retriever import HybridRetrievalResult
from src.database.qdrant.vector_store import DEFAULT_ALIAS_NAME, SearchHit


DEFAULT_MAX_SEED_GROUPS = 3
DEFAULT_MAX_SIBLINGS_PER_GROUP = 3
DEFAULT_MAX_TOTAL_CANDIDATES = 40


class TableExpansionError(RuntimeError):
    """Lỗi vận hành của table-sibling expansion."""


class TableExpansionValidationError(TableExpansionError):
    """Input, cấu hình hoặc sibling payload vi phạm expansion contract."""


class BaseRetrievalResult(Protocol):
    """Protocol thay thế cho DenseRetrievalResult/HybridRetrievalResult để giảm coupling."""
    @property
    def query(self) -> str: ...
    @property
    def hits(self) -> Sequence[RetrievedChunk]: ...


class ExpansionSource(str, Enum):
    """Nguồn đưa một candidate vào ranking sau expansion."""

    BASE = "base"
    TABLE_SIBLING = "table_sibling"
    BASE_AND_TABLE_SIBLING = "base_and_table_sibling"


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
    
    # Ablation Experiment Flags (P1-P3)
    expand_target_seeds: bool = True
    expand_non_target_seeds: bool = True
    promote_non_target_base_siblings: bool = True
    add_non_target_new_siblings: bool = True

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
    """Candidate sau expansion với base và expansion provenance tách biệt."""

    chunk: RetrievedChunk
    source: ExpansionSource
    final_rank: int
    base_rank: Optional[int]
    base_score: Optional[float]
    seed_chunk_id: Optional[str]
    table_group_id: Optional[str]
    expansion_reason: Optional[str]


@dataclass(frozen=True, slots=True)
class TableExpansionStats:
    """Thống kê bounded expansion dùng cho evaluation và observability."""

    seed_group_count: int
    seed_chunk_ids: tuple[str, ...]
    seed_group_ids: tuple[str, ...]
    queried_group_count: int
    added_sibling_count: int
    promoted_base_sibling_count: int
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
    """Kết quả A1/A3 giữ cả base retrieval result và expanded candidate ranking."""

    query: str
    base_result: BaseRetrievalResult
    candidates: tuple[ExpandedCandidate, ...]
    stats: TableExpansionStats

    @property
    def base_candidate_count(self) -> int:
        """Trả số candidates trong baseline input."""
        return len(self.base_result.hits)

    @property
    def expanded_candidate_count(self) -> int:
        """Trả số candidates trong ranking sau expansion."""
        return len(self.candidates)


@dataclass(frozen=True, slots=True)
class _SelectedSibling:
    """Biểu diễn nội bộ một sibling đã qua validation và budget selection."""

    chunk: RetrievedChunk
    seed: RetrievedChunk


def _base_candidate(
    chunk: RetrievedChunk,
    *,
    final_rank: int,
) -> ExpandedCandidate:
    """Bọc một base hit thành candidate có base provenance đầy đủ."""

    return ExpandedCandidate(
        chunk=chunk,
        source=ExpansionSource.BASE,
        final_rank=final_rank,
        base_rank=chunk.rank,
        base_score=chunk.score,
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
    """Mở rộng bounded table parts từ base table seeds có logical group."""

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
        retrieval_result: BaseRetrievalResult,
        *,
        limit: int,
    ) -> tuple[RetrievedChunk, ...]:
        """[EXPERIMENT-ONLY / FALLBACK] Chọn earliest base table seed cho từng group.
        Trong production path, seed phải được cung cấp tường minh từ TableSeedSelector.
        """
        
        seeds: list[RetrievedChunk] = []
        seen_groups: set[str] = set()
        for hit in retrieval_result.hits:
            group_id = hit.table_group_id
            if not hit.is_table or group_id is None or group_id in seen_groups:
                continue
            seen_groups.add(group_id)
            seeds.append(hit)
            if len(seeds) >= limit:
                break
        return tuple(seeds)

    def _validate_production_seeds(
        self,
        seeds: Sequence[RetrievedChunk],
        retrieval_result: BaseRetrievalResult,
    ) -> tuple[RetrievedChunk, ...]:
        """Kiểm tra seed Phase 4 trước khi thực hiện sibling lookup."""
        if len(seeds) > self._config.max_seed_groups:
            raise TableExpansionValidationError(
                "production_seeds vượt max_seed_groups của expansion."
            )

        base_by_id = {hit.chunk_id: hit for hit in retrieval_result.hits}
        seen_chunk_ids: set[str] = set()
        seen_group_ids: set[str] = set()
        validated: list[RetrievedChunk] = []

        for seed in seeds:
            if seed.chunk_id in seen_chunk_ids:
                raise TableExpansionValidationError(
                    f"production_seeds chứa duplicate chunk_id: {seed.chunk_id!r}."
                )
            seen_chunk_ids.add(seed.chunk_id)

            if seed.chunk_id not in base_by_id:
                raise TableExpansionValidationError(
                    "production seed phải thuộc base retrieval candidates."
                )
            if not (seed.is_table or seed.is_table_continuation):
                raise TableExpansionValidationError(
                    "production seed phải là table hoặc table continuation."
                )
            if seed.table_group_id is None:
                raise TableExpansionValidationError(
                    "production seed phải có table_group_id."
                )
            if seed.table_group_id in seen_group_ids:
                raise TableExpansionValidationError(
                    f"production_seeds chứa nhiều seed cho cùng group: {seed.table_group_id!r}."
                )
            seen_group_ids.add(seed.table_group_id)
            validated.append(seed)

        return tuple(validated)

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

    def expand(
        self,
        retrieval_result: BaseRetrievalResult,
        *,
        target_group_ids: Optional[set[str]] = None,
        production_seeds: Optional[Sequence[RetrievedChunk]] = None,
    ) -> TableExpansionResult:
        """Expand table siblings có giới hạn và bảo toàn provenance.
        
        Args:
            target_group_ids: [EXPERIMENT-ONLY] Không dùng trong production (có thể chứa gold leak).
            production_seeds: Seed đã qua bộ lọc của Phase 4 (TableSeedSelector). Nếu không cấp,
                              sẽ dùng thuật toán heuristic fallback _seed_groups.
        """
        if not isinstance(getattr(retrieval_result, "hits", None), Sequence):
            raise TableExpansionValidationError(
                "retrieval_result phải tuân thủ BaseRetrievalResult protocol."
            )
        if len(retrieval_result.hits) > self._config.max_total_candidates:
            raise TableExpansionValidationError(
                "max_total_candidates nhỏ hơn số base candidates; "
                "expansion không được làm mất base results."
            )

        started = perf_counter()
        
        if production_seeds is not None:
            seeds = self._validate_production_seeds(
                tuple(production_seeds),
                retrieval_result,
            )
        else:
            seeds = self._seed_groups(
                retrieval_result,
                limit=self._config.max_seed_groups,
            )
            
        base_by_id = {hit.chunk_id: hit for hit in retrieval_result.hits}

        selected_by_seed: dict[str, list[_SelectedSibling]] = {}
        promoted_ids: set[str] = set()
        failed_group_ids: list[str] = []
        queried_group_count = 0
        added_sibling_count = 0
        promoted_base_sibling_count = 0
        duplicate_count = 0
        skipped_by_sibling_budget = 0
        skipped_by_total_budget = 0
        remaining_new_slots = (
            self._config.max_total_candidates - len(retrieval_result.hits)
        )

        for seed in seeds:
            group_id = seed.table_group_id
            if group_id is None:
                continue
                
            is_target_seed = True
            if target_group_ids is not None:
                is_target_seed = group_id in target_group_ids
                
            if is_target_seed and not self._config.expand_target_seeds:
                continue
            if not is_target_seed and not self._config.expand_non_target_seeds:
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

            filtered_eligible = []
            for sibling in eligible:
                base_sibling = base_by_id.get(sibling.chunk_id)
                if base_sibling is not None:
                    # Base sibling promotion
                    if not is_target_seed and not self._config.promote_non_target_base_siblings:
                        continue
                else:
                    # New sibling addition
                    if not is_target_seed and not self._config.add_non_target_new_siblings:
                        continue
                filtered_eligible.append(sibling)

            selected = filtered_eligible[: self._config.max_siblings_per_group]
            skipped_by_sibling_budget += max(
                0,
                len(filtered_eligible) - len(selected),
            )

            accepted: list[_SelectedSibling] = []
            for sibling in selected:
                base_sibling = base_by_id.get(sibling.chunk_id)
                if base_sibling is not None:
                    accepted.append(
                        _SelectedSibling(chunk=base_sibling, seed=seed)
                    )
                    promoted_ids.add(base_sibling.chunk_id)
                    promoted_base_sibling_count += 1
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
        for base_hit in retrieval_result.hits:
            if base_hit.chunk_id in promoted_ids:
                continue

            ordered.append(
                _base_candidate(base_hit, final_rank=len(ordered) + 1)
            )
            for selected in selected_by_seed.get(base_hit.chunk_id, ()):
                base_sibling = base_by_id.get(selected.chunk.chunk_id)
                if base_sibling is None:
                    source = ExpansionSource.TABLE_SIBLING
                    base_rank = None
                    base_score = None
                else:
                    source = ExpansionSource.BASE_AND_TABLE_SIBLING
                    base_rank = base_sibling.rank
                    base_score = base_sibling.score

                ordered.append(
                    ExpandedCandidate(
                        chunk=selected.chunk,
                        source=source,
                        final_rank=len(ordered) + 1,
                        base_rank=base_rank,
                        base_score=base_score,
                        seed_chunk_id=selected.seed.chunk_id,
                        table_group_id=selected.seed.table_group_id,
                        expansion_reason="same_table_group",
                    )
                )

        elapsed_seconds = perf_counter() - started
        stats = TableExpansionStats(
            seed_group_count=len(seeds),
            seed_chunk_ids=tuple(s.chunk_id for s in seeds),
            seed_group_ids=tuple(s.table_group_id for s in seeds if s.table_group_id is not None),
            queried_group_count=queried_group_count,
            added_sibling_count=added_sibling_count,
            promoted_base_sibling_count=promoted_base_sibling_count,
            duplicate_count=duplicate_count,
            skipped_by_sibling_budget=skipped_by_sibling_budget,
            skipped_by_total_budget=skipped_by_total_budget,
            failed_group_ids=tuple(failed_group_ids),
            elapsed_seconds=elapsed_seconds,
        )
        return TableExpansionResult(
            query=retrieval_result.query,
            base_result=retrieval_result,
            candidates=tuple(ordered),
            stats=stats,
        )

