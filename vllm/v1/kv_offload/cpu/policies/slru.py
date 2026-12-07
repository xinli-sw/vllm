# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Segmented LRU (SLRU) cache policy for the CPU offloading tier (glm53/kvevict).

Chunks live in one of three segments, evicted in this order:

  cold       chunks deprioritized by the exclusive tier (their content was just
             promoted back to the GPU, so the host copy is redundant); the most
             recently deprioritized chunk goes first, as in LRUCachePolicy;
  probation  chunks of requests that reused no cached prefix (new contexts);
  protected  chunks of requests that continued a cached prefix.

Within a segment the order is least recently used first. The protected segment
holds at most `protected_fraction` of the capacity: past it, its least recently
used evictable chunks move to the most recently used end of probation (classic
SLRU). Eviction takes cold chunks first, then probation, then protected.

Which segment a chunk enters is decided per request, never per chunk, so the
growth tail of a continuing request does not churn through probation:
  - exclusive tier: the connector tags each GPU block with the class of the
    request that last released it (continuing = its prefix hit covered at least
    half of its prompt) and passes the protected keys of a demotion batch with
    `set_segment_hint()`; every other demoted key enters probation;
  - write-through tier: `on_request_finished` moves all keys of a request that
    reused chunks to protected, the others to probation.

The decision uses only prefix-cache hits and prompt sizes (length-blind), and a
hit or miss reads the same bytes as with LRU (only the choice of victims
changes).
"""

import heapq
import os
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import (
    CachePolicy,
    ChunkStatus,
    order_request_keys,
)

# Segments, in eviction order.
_COLD = 0
_PROB = 1
_PROT = 2
_SEGMENTS = (_COLD, _PROB, _PROT)

# (segment, rank, -position): ranks only compare within a segment.
_Rank = tuple[int, int, int]
_HeapEntry = tuple[_Rank, OffloadKey]

DEFAULT_PROTECTED_FRACTION = 0.8


def protected_fraction_from_env() -> float:
    """`VLLM_GLM53_EVICT_PROT` (default 0.8): protected share of the capacity."""
    raw = os.environ.get("VLLM_GLM53_EVICT_PROT", "").strip()
    value = float(raw) if raw else DEFAULT_PROTECTED_FRACTION
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"VLLM_GLM53_EVICT_PROT must be in [0, 1], not {raw}")
    return value


@dataclass(slots=True)
class _RequestRank:
    owner: object
    cache_generation: int
    rank: int


class SLRUCachePolicy(CachePolicy):
    """Segmented LRU with cold / probation / protected segments.

    Like LRUCachePolicy, evictable chunks live in lazy-invalidating min-heaps
    (one per segment), so a chunk's recency and segment can change while it is
    pinned; it re-enters its segment's heap at its rank when it becomes
    evictable again.
    """

    def __init__(
        self, cache_capacity: int, protected_fraction: float | None = None
    ) -> None:
        super().__init__(cache_capacity)
        if protected_fraction is None:
            protected_fraction = protected_fraction_from_env()
        self.protected_fraction = protected_fraction
        self.protected_capacity = int(protected_fraction * cache_capacity)
        self.chunks: dict[OffloadKey, ChunkStatus] = {}
        self._ranks: dict[OffloadKey, _Rank] = {}
        self._evictable: set[OffloadKey] = set()
        self._heaps: tuple[list[_HeapEntry], ...] = ([], [], [])
        self._num_heap_entries = 0
        self._num_protected = 0
        self._next_rank = 0
        self._cold_rank = 0
        self._cache_generation = 0
        # Keys to place in the protected segment on the next insert()/touch()
        # calls (exclusive tier demotions); None = no hint.
        self._hint: Collection[OffloadKey] | None = None
        # Counters since the last take_counters().
        self._counters = [0] * 6

    # --- counters -----------------------------------------------------

    # entered protected, entered probation, protected overflow -> probation,
    # evicted cold, evicted probation, evicted protected
    _C_IN_PROT, _C_IN_PROB, _C_OVERFLOW, _C_EV_COLD, _C_EV_PROB, _C_EV_PROT = range(6)

    def take_counters(self) -> dict[str, int]:
        c = self._counters
        out = {
            "in_prot": c[self._C_IN_PROT],
            "in_prob": c[self._C_IN_PROB],
            "overflow": c[self._C_OVERFLOW],
            "ev_cold": c[self._C_EV_COLD],
            "ev_prob": c[self._C_EV_PROB],
            "ev_prot": c[self._C_EV_PROT],
            "protected": self._num_protected,
            "resident": len(self.chunks),
        }
        self._counters = [0] * 6
        return out

    # --- helpers ------------------------------------------------------

    def _get_request_rank(self, req_context: ReqContext) -> int:
        state = req_context.get_state(_RequestRank)
        if (
            state is None
            or state.owner is not self
            or state.cache_generation != self._cache_generation
        ):
            self._next_rank += 1
            state = _RequestRank(self, self._cache_generation, self._next_rank)
            req_context.set_state(state)
        return state.rank

    def _segment_for(self, key: OffloadKey, default: int) -> int:
        if self._hint is not None:
            return _PROT if key in self._hint else _PROB
        return default

    def _set_rank(self, key: OffloadKey, rank: _Rank) -> None:
        old = self._ranks.get(key)
        if old is not None and old[0] == _PROT:
            self._num_protected -= 1
        self._ranks[key] = rank
        if rank[0] == _PROT:
            self._num_protected += 1
            if old is None or old[0] != _PROT:
                self._counters[self._C_IN_PROT] += 1
        elif rank[0] == _PROB and (old is None or old[0] != _PROB):
            self._counters[self._C_IN_PROB] += 1

    def _push_evictable(self, key: OffloadKey) -> None:
        rank = self._ranks[key]
        heapq.heappush(self._heaps[rank[0]], (rank, key))
        self._num_heap_entries += 1

    def _is_current(self, entry: _HeapEntry) -> bool:
        rank, key = entry
        return key in self._evictable and self._ranks.get(key) == rank

    def _rebuild_heaps(self) -> None:
        heaps: tuple[list[_HeapEntry], ...] = ([], [], [])
        for key in self._evictable:
            rank = self._ranks[key]
            heaps[rank[0]].append((rank, key))
        for heap in heaps:
            heapq.heapify(heap)
        self._heaps = heaps
        self._num_heap_entries = len(self._evictable)

    def _maybe_compact_heaps(self) -> None:
        if self._num_heap_entries < max(64, 2 * len(self._evictable)):
            return
        self._rebuild_heaps()

    def _update_heaps(self, updated_evictable: Sequence[OffloadKey]) -> None:
        if not updated_evictable:
            return
        # Rebuilding is linear and cheaper than k pushes for a long prefix.
        if len(updated_evictable) >= max(64, len(self._evictable) // 4):
            self._rebuild_heaps()
        else:
            for key in updated_evictable:
                self._push_evictable(key)
            self._maybe_compact_heaps()

    def _overflow(self) -> None:
        """Move protected chunks, least recently used first, to the most
        recently used end of probation until the segment fits its capacity.

        Called after each chunk that enters protected (textbook SLRU order).
        Chunks re-ranked in the current batch and not yet pushed are skipped
        (their heap entries are stale): they are the most recent anyway.
        """
        heap = self._heaps[_PROT]
        while self._num_protected > self.protected_capacity and heap:
            entry = heapq.heappop(heap)
            self._num_heap_entries -= 1
            if not self._is_current(entry):
                continue
            key = entry[1]
            self._next_rank += 1
            self._num_protected -= 1
            self._ranks[key] = (_PROB, self._next_rank, 0)
            self._counters[self._C_OVERFLOW] += 1
            self._push_evictable(key)

    def _place(self, keys: Iterable[OffloadKey], default: int | None) -> None:
        """Make resident keys the most recently used of their segment (the
        hint's, else `default`, else the key's own segment; cold -> probation)."""
        updated: list[OffloadKey] = []
        for key in keys:
            old = self._ranks.get(key)
            if old is None:
                continue
            own = old[0] if old[0] != _COLD else _PROB
            segment = self._segment_for(key, own if default is None else default)
            self._next_rank += 1
            self._set_rank(key, (segment, self._next_rank, 0))
            if key in self._evictable:
                updated.append(key)
            if segment == _PROT and self._num_protected > self.protected_capacity:
                self._overflow()
        self._update_heaps(updated)
        if self._num_protected > self.protected_capacity:
            self._overflow()
        self._maybe_compact_heaps()

    # --- CachePolicy --------------------------------------------------

    def set_segment_hint(self, protected_keys: Collection[OffloadKey] | None) -> None:
        self._hint = protected_keys

    @override
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    @override
    def insert(
        self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext
    ) -> None:
        self.chunks[key] = chunk
        segment = self._segment_for(key, _PROB)
        position = req_context.get_offload_key_position(key)
        if position is None:
            self._next_rank += 1
            rank = (segment, self._next_rank, 0)
        else:
            rank = (segment, self._get_request_rank(req_context), -position)
        self._set_rank(key, rank)
        if chunk.ref_cnt == 0:
            self._evictable.add(key)
            self._push_evictable(key)
        if segment == _PROT and self._num_protected > self.protected_capacity:
            self._overflow()
        self._maybe_compact_heaps()

    @override
    def remove(self, key: OffloadKey) -> None:
        del self.chunks[key]
        rank = self._ranks.pop(key, None)
        if rank is not None and rank[0] == _PROT:
            self._num_protected -= 1
        self._evictable.discard(key)

    @override
    def on_request_access(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        # Provisional order during a request (write-through tier), within the
        # key's own segment; the segment is decided at request finish.
        request_rank = self._get_request_rank(req_context)
        updated: list[OffloadKey] = []
        for key in keys:
            position = req_context.get_offload_key_position(key)
            if position is None or key not in self.chunks:
                continue
            old = self._ranks[key]
            segment = old[0] if old[0] != _COLD else _PROB
            rank = (segment, request_rank, -position)
            if old >= rank:
                continue
            self._set_rank(key, rank)
            if key in self._evictable:
                updated.append(key)
        self._update_heaps(updated)
        if self._num_protected > self.protected_capacity:
            self._overflow()

    @override
    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        del insertion_only_keys
        keys = order_request_keys(key_groups, req_context)
        if not keys:
            return
        # Whole request: a request that reused cached chunks continues a
        # context (protected); one that reused none starts one (probation).
        segment = _PROT if reused_keys else _PROB
        self._place(reversed(keys), segment)

    @override
    def touch(self, keys: Iterable[OffloadKey]) -> None:
        self._place(keys, None)

    @override
    def deprioritize(self, keys: Iterable[OffloadKey]) -> None:
        updated: list[OffloadKey] = []
        for key in keys:
            if key not in self.chunks:
                continue
            self._cold_rank -= 1
            self._set_rank(key, (_COLD, self._cold_rank, 0))
            if key in self._evictable:
                updated.append(key)
        self._update_heaps(updated)

    @override
    def clear(self) -> None:
        self.chunks.clear()
        self._ranks.clear()
        self._evictable.clear()
        self._heaps = ([], [], [])
        self._num_heap_entries = 0
        self._num_protected = 0
        self._next_rank = 0
        self._cold_rank = 0
        self._cache_generation += 1

    @override
    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n == 0:
            return []

        selected: list[tuple[_HeapEntry, ChunkStatus]] = []
        selected_keys: set[OffloadKey] = set()
        deferred: list[_HeapEntry] = []
        for segment in _SEGMENTS:
            heap = self._heaps[segment]
            while heap and len(selected) < n:
                entry = heapq.heappop(heap)
                self._num_heap_entries -= 1
                if not self._is_current(entry):
                    continue
                key = entry[1]
                # Re-pinning without a recency change can leave an equivalent
                # lazy entry behind. Select each cache key at most once.
                if key in selected_keys:
                    continue
                if key in protected:
                    deferred.append(entry)
                    continue
                chunk = self.chunks[key]
                assert chunk.ref_cnt == 0
                selected.append((entry, chunk))
                selected_keys.add(key)
            if len(selected) >= n:
                break

        if len(selected) < n:
            for entry, _ in selected:
                self._push_entry(entry)
            for entry in deferred:
                self._push_entry(entry)
            return None

        for entry in deferred:
            self._push_entry(entry)

        candidates: list[tuple[OffloadKey, ChunkStatus]] = []
        for entry, chunk in selected:
            key = entry[1]
            segment = entry[0][0]
            self._evictable.remove(key)
            del self.chunks[key]
            del self._ranks[key]
            if segment == _PROT:
                self._num_protected -= 1
                self._counters[self._C_EV_PROT] += 1
            elif segment == _PROB:
                self._counters[self._C_EV_PROB] += 1
            else:
                self._counters[self._C_EV_COLD] += 1
            candidates.append((key, chunk))
        self._maybe_compact_heaps()
        return candidates

    def _push_entry(self, entry: _HeapEntry) -> None:
        heapq.heappush(self._heaps[entry[0][0]], entry)
        self._num_heap_entries += 1

    @override
    def mark_evictable(self, key: OffloadKey) -> None:
        self._evictable.add(key)
        self._push_evictable(key)
        self._maybe_compact_heaps()

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        self._evictable.remove(key)
