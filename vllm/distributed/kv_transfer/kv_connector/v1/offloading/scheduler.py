# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import time
from collections import Counter
from collections.abc import Collection, Generator, Iterable, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from vllm.config import VllmConfig
from vllm.distributed.kv_events import KVCacheEvent
from vllm.distributed.kv_transfer.kv_connector.utils import yield_req_data
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    ReqId,
    TransferJob,
    TransferJobStatus,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.events import (
    OffloadingEventsTracker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
    _ConnectorMetricName,
    _TransferMetricName,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
    GroupOffloadConfig,
    RequestGroupState,
    RequestOffloadState,
    SchedulerOffloadConfig,
    resolve_mamba_align_size,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers import (
    OnComputeStoreHandler,
    OnHandoffStoreHandler,
    StoreTriggerHandler,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, get_reusable_prefix_length
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LoadStoreSpec,
    Locality,
    LookupResult,
    Medium,
    OffloadingManager,
    OffloadingSpec,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    StoreTrigger,
    TierFilter,
    TierMatcher,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

logger = init_logger(__name__)

# A cache reset fence held this long is reported once.
_RESET_FENCE_WARN_S = 60

KV_LOAD_TIERS_KEY = "kv_load_tiers"
MATCHER_MEDIUM_KEY = "medium"
MATCHER_LOCALITY_KEY = "locality"


def _parse_tier_filter(raw: Any) -> TierFilter:
    """Parse raw kv_transfer_params tier matchers into a TierFilter."""
    if not isinstance(raw, list):
        logger.warning(
            "_parse_tier_filter: expected list, got %s; ignoring",
            type(raw).__name__,
        )
        return TierFilter.ALL
    matchers: list[TierMatcher] = []
    for entry in raw:
        if not isinstance(entry, dict):
            logger.warning("_parse_tier_filter: entry is not a dict; skipping")
            continue
        medium: Medium | None = None
        locality: Locality | None = None
        raw_medium = entry.get(MATCHER_MEDIUM_KEY)
        if raw_medium is not None:
            try:
                medium = Medium(raw_medium.upper())
            except (ValueError, AttributeError):
                logger.warning(
                    "_parse_tier_filter: unknown medium %r; skipping entry",
                    raw_medium,
                )
                continue
        raw_locality = entry.get(MATCHER_LOCALITY_KEY)
        if raw_locality is not None:
            try:
                locality = Locality(raw_locality.upper())
            except (ValueError, AttributeError):
                logger.warning(
                    "_parse_tier_filter: unknown locality %r; skipping entry",
                    raw_locality,
                )
                continue
        matchers.append(TierMatcher(medium=medium, locality=locality))
    if not matchers:
        if not raw:  # input was [] — user explicitly wants nothing
            return TierFilter(matchers=())
        # all entries were invalid — fall back to ALL
        return TierFilter.ALL
    return TierFilter(matchers=tuple(matchers))


class _RequestTokens(NamedTuple):
    num_computed_tokens: int
    num_in_flight_tokens: int
    num_prompt_tokens: int
    num_tokens: int


@dataclass(slots=True)
class _VllmReqContext(ReqContext):
    _scheduler: "OffloadingConnectorScheduler" = field(
        kw_only=True, repr=False, compare=False
    )

    @property
    def _request_tokens(self) -> Request | _RequestTokens:
        tokens = self.get_state(_RequestTokens)
        if tokens is not None:
            return tokens
        return self._scheduler._req_status[self.req_id].req

    @property
    def num_computed_tokens(self) -> int:
        return self._request_tokens.num_computed_tokens

    @property
    def num_in_flight_tokens(self) -> int:
        return self._request_tokens.num_in_flight_tokens

    @property
    def num_prompt_tokens(self) -> int:
        return self._request_tokens.num_prompt_tokens

    @property
    def num_tokens(self) -> int:
        return self._request_tokens.num_tokens


def _create_req_context(
    req: Request, scheduler: "OffloadingConnectorScheduler"
) -> ReqContext:
    params = req.kv_transfer_params
    load_filter = TierFilter.ALL
    if params:
        raw = params.get(KV_LOAD_TIERS_KEY)
        if raw is not None:
            load_filter = _parse_tier_filter(raw)
    return _VllmReqContext(
        req_id=req.request_id,
        kv_transfer_params=params,
        kv_hints=req.kv_hints,
        load_tier_filter=load_filter,
        _scheduler=scheduler,
    )


@dataclass(slots=True)
class _DemoteJob:
    """Exclusive tier: one step's GPU -> host demotion copy, owned by no request."""

    keys: tuple[OffloadKey, ...]
    req_context: ReqContext
    pending_count: int
    failed: bool = False


@dataclass(slots=True)
class _Prefetch:
    """glm53/prestore: lent chunks of one request's hit, READ into the workers'
    staging rows one step before the request's same-step load consumes them."""

    pf_id: int
    # Every key of the hit at prefetch time, pinned on the host until the load
    # (which pins its own) or a release.
    keys: tuple[OffloadKey, ...]
    remote_keys: frozenset[OffloadKey]
    # Staging rows it holds on every worker (one per remote chunk).
    rows: int
    t0: float
    # Scheduler step that issued it; a load in a later step may consume it.
    step: int


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() not in ("", "0", "false", "off")


# glm53/prestore: a waiting request's prefetches are dropped after this long.
_PRESTORE_PREFETCH_TTL_S = 20.0
# glm53/prestore: prefetch rounds (the hit grew new lent chunks) before falling
# back to an async load, and steps a ready prefetch may wait for the step budget.
_PRESTORE_MAX_ROUNDS = 3
_PRESTORE_MAX_BUDGET_DEFERS = 8

# Request id of the synthetic per-step context that demotions are made under.
_DEMOTE_REQ_ID = "__kvtier_demote__"
# Seconds between the exclusive tier's INFO summary lines.
_TIER_LOG_INTERVAL_S = 30.0


class _StoreJobSink:
    """The store-job intake of one handler in one scheduler step."""

    def __init__(
        self, scheduler: "OffloadingConnectorScheduler", trigger: StoreTrigger
    ):
        self._scheduler = scheduler
        self._trigger = trigger
        self.jobs: dict[int, TransferJob] = {}

    def prepare_store(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> PrepareStoreOutput | None:
        output = self._scheduler.manager.prepare_store(
            keys, req_context, trigger=self._trigger
        )
        if output is None:
            self.record_allocation_failure()
        return output

    def record_allocation_failure(self) -> None:
        self._scheduler._connector_stats.increase_counter(
            _ConnectorMetricName.ALLOCATION_FAILURE
        )

    def add_job(
        self,
        req_id: ReqId,
        keys: Collection[OffloadKey],
        src_spec: GPULoadStoreSpec,
        dst_spec: LoadStoreSpec,
        *,
        fenced_block_ids: list[int] | None = None,
        deferred_fence_block_ids: list[int] | None = None,
    ) -> None:
        job_id = self._scheduler._track_store_job(
            req_id,
            keys,
            trigger=self._trigger,
            fenced_block_ids=fenced_block_ids,
            deferred_fence_block_ids=deferred_fence_block_ids,
        )
        self.jobs[job_id] = TransferJob(
            req_id=req_id, src_spec=src_spec, dst_spec=dst_spec
        )


class OffloadingConnectorScheduler:
    """Implementation of Scheduler side methods"""

    _offloading_enabled = True

    def __init__(
        self,
        spec: OffloadingSpec,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        self.config = SchedulerOffloadConfig.from_spec(
            spec, vllm_config, kv_cache_config
        )
        self._group_configs_by_id = {
            config.group_idx: config for config in self.config.kv_group_configs
        }
        # Block IDs are pool-local. Track every group sharing a pool with an
        # offloaded group so other-pool allocations cannot trigger its fences.
        offload_pool_kinds = {
            kv_cache_config.kv_cache_groups[group.group_idx].host_resident
            for group in self.config.kv_group_configs
        }
        self._groups_sharing_offload_pool = frozenset(
            group_idx
            for group_idx, group in enumerate(kv_cache_config.kv_cache_groups)
            if group.host_resident in offload_pool_kinds
        )
        self.manager: OffloadingManager = spec.get_manager()
        # Under async_init the engine serves without offloading until every
        # worker has reported ready.
        self._offloading_enabled = not spec.async_init
        self._ready_ranks: set[int] = set()
        if not self._offloading_enabled:
            logger.info("KV offloading is off until every worker is ready")
        # Direction(s) in which this manager may transfer data. Lookups are
        # skipped when it cannot read, and the store handlers do not run when
        # it cannot write.
        self.access_mode: OffloadAccessMode = spec.access_mode
        self._connector_stats = OffloadingConnectorStats()
        self.num_hash_lookahead_tokens = vllm_config.num_hash_lookahead_tokens

        # The static config facts ride on the first stats payload of this
        # process. A Prometheus child holds the values it received, so one
        # payload is enough.
        self._info_sent = False

        full_attention_groups: list[int] = []
        sliding_window_groups: list[int] = []
        for config_group_idx, group_config in enumerate(self.config.kv_group_configs):
            if group_config.sliding_window_size_in_chunks is None:
                full_attention_groups.append(config_group_idx)
            else:
                sliding_window_groups.append(config_group_idx)

        # sort sliding window groups by window size in decreasing order
        def _sliding_window_sort_key(i: int) -> int:
            val = self.config.kv_group_configs[i].sliding_window_size_in_chunks
            assert val is not None
            return val

        sliding_window_groups.sort(key=_sliding_window_sort_key, reverse=True)

        # used by _lookup
        self._full_attention_groups: tuple[int, ...] = tuple(full_attention_groups)
        self._sliding_window_groups: tuple[int, ...] = tuple(sliding_window_groups)
        self._lookup_groups = self._full_attention_groups + self._sliding_window_groups
        self._mamba_align_size: int | None = resolve_mamba_align_size(
            spec, kv_cache_config
        )

        self._req_status: dict[ReqId, RequestOffloadState] = {}
        self._current_batch_load_jobs: dict[int, TransferJob] = {}
        # Requests loading synchronously in the current engine step
        self._current_batch_sync_loads: set[ReqId] = set()
        self._current_batch_sync_load_bytes = 0
        self._current_batch_jobs_to_flush: set[int] = set()
        # GPU block IDs allocated in the current engine step
        self._current_batch_allocated_block_ids: set[int] = set()
        # if GPU prefix caching is enabled,
        # Track loaded chunks to avoid redundant loads.
        self._chunks_being_loaded: set[OffloadKey] | None = (
            set() if vllm_config.cache_config.enable_prefix_caching else None
        )

        # Job ID counter shared by loads and stores.
        self._job_counter: int = 0
        # Threshold value for stale jobs. All job ids >= _stale_job_threshold are
        # active jobs.
        self._stale_job_threshold: int = 0
        # Jobs flushed by a cache reset -> worker reports still due. Their
        # chunks are released at once, but a worker may still write them (a
        # late DMA) until it reports; the manager learns through
        # on_reset_flushed() once every one has.
        self._reset_fence: dict[int, int] = {}
        self._reset_fence_since = 0.0
        self._job_statuses: dict[int, TransferJobStatus] = {}

        # block_id -> pending store job_ids. Used to track jobs that needs
        # flushing in case a block is re-allocated by the KV cache manager.
        # Populated only for finished requests (running-request blocks are
        # protected by their ref_cnt) and for sliding window blocks (which can
        # be freed before a request finishes).
        self._block_id_to_pending_jobs: dict[int, set[int]] = {}

        self._events_tracker = OffloadingEventsTracker(
            spec.kv_events_config,
            {
                group.group_idx: group.kv_event_group_spec
                for group in self.config.kv_group_configs
            },
            num_hash_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
        )

        # Exclusive tier (kv_connector_extra_config "exclusive": true): chunks
        # enter the host tier when the GPU prefix cache evicts their block
        # (demotion), not when they are computed, and a chunk promoted back to
        # the GPU goes cold on the host. See ExclusiveCPUOffloadingManager.
        self._exclusive = bool(spec.extra_config.get("exclusive", False))
        # (block_id, block hash with group id) evicted by the GPU block pool's
        # allocator since the last build_connector_meta, in eviction order.
        self._evicted_blocks: list[tuple[int, bytes]] = []
        # The same evictions as keys: blocks this step's allocations took from
        # the GPU prefix cache. Their demotion is built at the end of the step
        # (build_connector_meta), so until then they are on neither tier: a
        # lookup later in the same step defers on them (as on a pending store)
        # instead of ending its prefix there and recomputing the rest.
        self._evicted_keys: set[OffloadKey] = set()
        self._demote_jobs: dict[int, _DemoteJob] = {}
        self._offloaded_group_ids = frozenset(
            group.group_idx for group in self.config.kv_group_configs
        )
        self._tier_stats = Counter()
        self._tier_log_time = time.monotonic()
        # Exclusive-tier lookup debug (VLLM_KVTIER_LOOKUP_LOG=<path prefix>).
        self._gpu_pool: Any = None
        self._lookup_debug: Any = None
        if self._exclusive and os.environ.get("VLLM_KVTIER_LOOKUP_LOG"):
            from vllm.distributed.kv_transfer.kv_connector.v1.offloading.lookup_debug import (  # noqa: E501
                LookupDebug,
            )

            self._lookup_debug = LookupDebug(
                os.environ["VLLM_KVTIER_LOOKUP_LOG"],
                int(os.environ.get("VLLM_KVTIER_LOOKUP_HIST", "3000000")),
            )
            logger.info(
                "KV offloading: exclusive-tier lookup debug log %s",
                self._lookup_debug.path,
            )
        if self._exclusive:
            if self.config.blocks_per_chunk != 1:
                raise ValueError("exclusive KV offloading needs blocks_per_chunk 1")
            for group in self.config.kv_group_configs:
                if (
                    group.tokens_per_block != self.config.tokens_per_hash
                    or group.sliding_window_size_in_chunks is not None
                    or group.requires_cow_source
                ):
                    raise ValueError(
                        "exclusive KV offloading supports full-attention groups "
                        "whose block size equals the hash block size"
                    )
            if not hasattr(self.manager, "demote"):
                raise ValueError("exclusive KV offloading needs a demote() manager")
            logger.info(
                "KV offloading: exclusive host tier (demote on GPU eviction, "
                "promoted chunks go cold)"
            )

        # glm53/kvevict: segmented host tier (VLLM_GLM53_EVICT=slru). Each GPU
        # block carries the class of the request that last released it: a
        # request whose prefix hit (GPU + host) covered at least
        # VLLM_GLM53_EVICT_HIT_FRAC of its prompt continues a cached context and
        # its blocks are demoted into the protected segment; the blocks of any
        # other request enter probation. The GPU prefix cache stays LRU.
        self._evict_tags = self._exclusive and (
            getattr(spec, "eviction_policy", "lru") == "slru"
        )
        self._evict_hit_frac = float(
            os.environ.get("VLLM_GLM53_EVICT_HIT_FRAC", "0.5") or 0.5
        )
        # Keys of GPU-cached blocks last released by a continuing request.
        self._prot_keys: set[OffloadKey] = set()
        # This step's allocator evictions that were tagged protected.
        self._evicted_prot_keys: set[OffloadKey] = set()
        self._evict_stats: Counter = Counter()
        if self._evict_tags:
            policy = getattr(self.manager, "_policy", None)
            logger.info(
                "KV offloading: SLRU host tier (glm53/kvevict): protected "
                "fraction %.2f of %d chunks; continuing request = prefix hit "
                ">= %.2f of the prompt",
                getattr(policy, "protected_fraction", float("nan")),
                getattr(policy, "cache_capacity", -1),
                self._evict_hit_frac,
            )

        self._init_prestore(spec)

        handler_classes: list[type[StoreTriggerHandler]] = []
        if self.config.supports_handoff:
            handler_classes.append(OnHandoffStoreHandler)
        if not self._exclusive:
            handler_classes.append(OnComputeStoreHandler)
        self._store_handlers: dict[StoreTrigger, StoreTriggerHandler] = {
            handler_cls.trigger: handler_cls(self.config, self._events_tracker)
            for handler_cls in handler_classes
        }

    # Holds the manager lock for the current schedule(), or None between steps.
    # Read and written only by the scheduler thread, so it needs no
    # synchronization of its own. Declared on the class so an instance built
    # without __init__ still reads None rather than raising.
    _step_region: ExitStack | None = None

    # ------------------------------------------------------------------
    # Manager exclusion
    #
    # The manager is entered from the scheduler thread and, for managers that
    # run one, from a tier-poll thread. Manager methods never take their
    # own lock, so the exclusion boundary lives here. manager.lock may be a
    # no-op for a manager that needs no exclusion; it is entered regardless.
    #
    # schedule() holds one region for the whole step: opened by the first
    # manager-touching hook and closed at the end of build_connector_meta.
    # That span is required, not tidiness -- get_num_new_matched_tokens
    # establishes lookup() HITs that update_state_after_alloc later pins with
    # prepare_load(), and prepare_store() evicts after both. Releasing between
    # them would let another thread evict a block the step already treated as
    # present.
    #
    # Hooks outside schedule() use a short region instead, so the manager is
    # free while the engine runs the model.
    #
    # The step region outlives any single call, so it cannot be a with-block;
    # an ExitStack carries the entered lock from open to close instead.
    # ------------------------------------------------------------------

    def _acquire_step(self) -> None:
        """Open the step-scoped region. Idempotent within a step."""
        if self._step_region is not None:
            return
        region = ExitStack()
        region.enter_context(self.manager.lock)
        self._step_region = region

    def _release_step(self) -> None:
        """Close the step-scoped region, letting other threads in."""
        region = self._step_region
        if region is None:
            return
        self._step_region = None
        region.close()

    @contextmanager
    def _manager_locked(self) -> Generator[None]:
        """Hold the manager for the duration of one hook outside schedule().

        None of these hooks can legitimately run inside the step-scoped region:
        on_new_request comes from add_request, has_pending_push_work from the
        engine's liveness check before schedule(), the rest from output
        processing or a client RPC. So finding the region open here means a
        previous schedule() raised between _acquire_step() and the release in
        build_connector_meta. Recover instead of deadlocking.
        """
        if self._step_region is not None:
            logger.error(
                "Offloading manager lock was left held by a previous "
                "schedule(); releasing it before continuing."
            )
            self._release_step()
        with self.manager.lock:
            yield

    def _maybe_observe_lookup_async_delay(
        self, req_status: RequestOffloadState
    ) -> None:
        start_time = req_status.deferred_lookup_start_time
        if start_time is None:
            return
        req_status.deferred_lookup_start_time = None
        self._connector_stats.observe_histogram(
            _ConnectorMetricName.LOOKUP_ASYNC_DELAY,
            time.monotonic() - start_time,
        )

    def _generate_job_id(self) -> int:
        job_id = self._job_counter
        self._job_counter += 1
        return job_id

    def _remove_pending_job(self, job_id: int, block_ids: list[int] | None) -> None:
        for bid in block_ids or ():
            pending = self._block_id_to_pending_jobs[bid]
            pending.remove(job_id)
            if not pending:
                del self._block_id_to_pending_jobs[bid]

    def _remove_request(self, req_id: ReqId) -> None:
        """Remove the state of a request, and tell each store handler."""
        del self._req_status[req_id]
        for handler in self._store_handlers.values():
            handler.on_request_removed(req_id)

    # ------------------------------------------------------------------
    # Exclusive tier: demotion of GPU prefix-cache evictions
    # ------------------------------------------------------------------

    def bind_gpu_block_pool(self, gpu_block_pool: Any) -> None:
        """Record the cached blocks the GPU allocator evicts (exclusive tier).

        Only evictions made by get_new_blocks() are demoted: blocks dropped by
        a cache reset or by evict_blocks() (e.g. after a failed load, whose
        content is invalid) are not.
        """
        if not self._exclusive:
            return
        pool = gpu_block_pool
        self._gpu_pool = pool
        if getattr(pool, "_kvtier_recording", False):
            return
        evicted = self._evicted_blocks
        evicted_keys = self._evicted_keys
        # glm53/kvevict: the class tag leaves the GPU with the block.
        evict_tags = self._evict_tags
        prot_keys = self._prot_keys
        evicted_prot_keys = self._evicted_prot_keys
        in_alloc = [False]
        orig_get_new_blocks = pool.get_new_blocks
        orig_maybe_evict = pool._maybe_evict_cached_block

        def get_new_blocks(num_blocks: int):
            in_alloc[0] = True
            try:
                return orig_get_new_blocks(num_blocks)
            finally:
                in_alloc[0] = False

        def maybe_evict_cached_block(block) -> bool:
            block_hash = block.block_hash
            if block_hash is not None and not block.is_null:
                if in_alloc[0]:
                    evicted.append((block.block_id, block_hash))
                    key = OffloadKey(block_hash)
                    evicted_keys.add(key)
                    if evict_tags and key in prot_keys:
                        prot_keys.discard(key)
                        evicted_prot_keys.add(key)
                elif evict_tags:
                    prot_keys.discard(OffloadKey(block_hash))
            return orig_maybe_evict(block)

        pool.get_new_blocks = get_new_blocks
        pool._maybe_evict_cached_block = maybe_evict_cached_block
        pool._kvtier_recording = True
        if self._lookup_debug is not None:
            self._debug_wrap_gpu_pool(pool, in_alloc)

    def _debug_wrap_gpu_pool(self, pool: Any, in_alloc: list[bool]) -> None:
        """Lookup debug: note every GPU prefix-cache hash insert and removal."""
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading import (
            lookup_debug as ld,
        )

        dbg = self._lookup_debug
        orig_remove = pool._remove_cached_block_hashes
        orig_insert = pool._insert_block_hash

        def remove_hashes(block):
            removed = orig_remove(block)
            if removed:
                dbg.note(
                    removed,
                    ld.GREM_ALLOC if in_alloc[0] else ld.GREM_OTHER,
                    time.time(),
                )
            return removed

        def insert_hash(block_hash, block, num_tokens):
            orig_insert(block_hash, block, num_tokens)
            dbg.note((block_hash,), ld.GINS, time.time())

        pool._remove_cached_block_hashes = remove_hashes
        pool._insert_block_hash = insert_hash

    def _build_demote_jobs(self, store_jobs: dict[int, TransferJob]) -> set[int]:
        """Turn this step's GPU evictions into one demotion store job."""
        evicted, self._evicted_blocks[:] = list(self._evicted_blocks), []
        self._evicted_keys.clear()
        protected_keys: set[OffloadKey] | None = None
        if self._evict_tags:
            protected_keys = set(self._evicted_prot_keys)
            self._evicted_prot_keys.clear()
        if not evicted:
            return set()
        # Keys in eviction order, grouped by offloaded group in config order.
        block_by_key: dict[OffloadKey, int] = {}
        for block_id, block_hash in evicted:
            key = OffloadKey(block_hash)
            if get_offload_group_idx(key) in self._offloaded_group_ids:
                block_by_key.setdefault(key, block_id)
        if not block_by_key:
            return set()
        group_order = {
            group.group_idx: config_idx
            for config_idx, group in enumerate(self.config.kv_group_configs)
        }
        keys = sorted(
            block_by_key, key=lambda k: group_order[get_offload_group_idx(k)]
        )
        self._tier_stats["evicted"] += len(keys)
        req_context = ReqContext(req_id=_DEMOTE_REQ_ID)
        if protected_keys is not None:
            self._evict_stats["demote_prot"] += sum(
                1 for key in keys if key in protected_keys
            )
            self._evict_stats["demote_prob"] += sum(
                1 for key in keys if key not in protected_keys
            )
            output = self.manager.demote(  # type: ignore[attr-defined]
                keys, req_context, protected_keys=protected_keys
            )
        else:
            output = self.manager.demote(keys, req_context)  # type: ignore[attr-defined]
        if self._lookup_debug is not None:
            self._debug_note_demotion(keys, output)
        if output is None:
            self._connector_stats.increase_counter(
                _ConnectorMetricName.ALLOCATION_FAILURE
            )
            return set()
        if not output.keys_to_store:
            return set()
        num_groups = len(self.config.kv_group_configs)
        group_sizes = [0] * num_groups
        src_block_ids: list[int] = []
        for key in output.keys_to_store:
            group_sizes[group_order[get_offload_group_idx(key)]] += 1
            src_block_ids.append(block_by_key[key])
        job_id = self._generate_job_id()
        store_jobs[job_id] = TransferJob(
            req_id=_DEMOTE_REQ_ID,
            src_spec=GPULoadStoreSpec(
                src_block_ids,
                group_sizes=group_sizes,
                block_indices=[0] * num_groups,
            ),
            dst_spec=output.store_spec,
        )
        self._demote_jobs[job_id] = _DemoteJob(
            keys=tuple(output.keys_to_store),
            req_context=req_context,
            pending_count=self.config.num_workers,
        )
        self._tier_stats["demoted"] += len(output.keys_to_store)
        return {job_id}

    def _complete_demote_job(
        self, job_id: int, job: _DemoteJob, count: int, failed: bool
    ) -> None:
        job.failed |= failed
        job.pending_count -= count
        if job.pending_count > 0:
            return
        del self._demote_jobs[job_id]
        if job.failed and self._lookup_debug is not None:
            from vllm.distributed.kv_transfer.kv_connector.v1.offloading import (
                lookup_debug,
            )

            self._lookup_debug.note(job.keys, lookup_debug.DROP, time.time())
        if job.failed:
            logger.warning(
                "KV offload demotion job %d failed; dropping %d chunk(s)",
                job_id,
                len(job.keys),
            )
        self.manager.complete_store(
            job.keys,
            job.req_context,
            trigger=StoreTrigger.ON_COMPUTE,
            success=not job.failed,
        )

    def _maybe_log_tier(self) -> None:
        now = time.monotonic()
        if now - self._tier_log_time < _TIER_LOG_INTERVAL_S:
            return
        interval = now - self._tier_log_time
        self._tier_log_time = now
        take = getattr(self.manager, "take_tier_counters", None)
        demoted, demote_hits, dropped, promoted = take() if take else (0, 0, 0, 0)
        stats, self._tier_stats = self._tier_stats, Counter()
        logger.info(
            "KV offload exclusive tier (%.0f s): GPU evicted %d blocks, demoted "
            "%d (copied), %d already on host, %d dropped; promoted %d; "
            "lookups deferred on %d chunks in transit to the host",
            interval,
            stats["evicted"],
            demoted,
            demote_hits,
            dropped,
            promoted,
            stats["deferred_in_transit"],
        )
        if self._evict_tags:
            take_pc = getattr(self.manager, "take_policy_counters", None)
            pc = take_pc() if take_pc is not None else None
            es, self._evict_stats = self._evict_stats, Counter()
            if pc is not None:
                logger.info(
                    "KV offload SLRU (%.0f s): requests continuing %d / new %d; "
                    "demoted protected %d / probation %d; entered protected %d, "
                    "probation %d, overflow %d; evicted cold %d, probation %d, "
                    "protected %d; protected %d of %d resident chunks; GPU tags %d",
                    interval,
                    es["req_prot"],
                    es["req_prob"],
                    es["demote_prot"],
                    es["demote_prob"],
                    pc["in_prot"],
                    pc["in_prob"],
                    pc["overflow"],
                    pc["ev_cold"],
                    pc["ev_prob"],
                    pc["ev_prot"],
                    pc["protected"],
                    pc["resident"],
                    len(self._prot_keys),
                )
        if self._lookup_debug is not None:
            logger.info(
                "KV offload lookup debug (%.0f s): %s",
                interval,
                self._lookup_debug.take_summary(),
            )

    def _debug_note_demotion(
        self, keys: list[OffloadKey], output: PrepareStoreOutput | None
    ) -> None:
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading import (
            lookup_debug as ld,
        )

        dbg = self._lookup_debug
        policy = getattr(self.manager, "_policy", None)
        if policy is None:
            return
        now = time.time()
        dbg.note(keys, ld.GEV, now)
        if output is None:
            dbg.note([k for k in keys if policy.get(k) is None], ld.DROP, now)
            return
        stored = set(output.keys_to_store)
        dbg.note(output.keys_to_store, ld.DEM, now)
        dbg.note(
            [k for k in keys if k not in stored and policy.get(k) is not None],
            ld.TOUCH,
            now,
        )
        dbg.note(output.evicted_keys, ld.HEV, now)
        dbg.note(
            [k for k in output.keys_to_retry if policy.get(k) is None], ld.DROP, now
        )

    def _debug_lookup(
        self,
        request: Request,
        req_status: RequestOffloadState,
        num_computed_tokens: int,
        num_hit_tokens: int,
        lookup_s: float,
    ) -> None:
        if not self._full_attention_groups:
            return
        config_group_idx = self._full_attention_groups[0]
        group_config = self.config.kv_group_configs[config_group_idx]
        keys = req_status.group_states[config_group_idx].offload_keys
        policy = getattr(self.manager, "_policy", None)
        pool = self._gpu_pool
        cached = pool.cached_block_hash_to_block if pool is not None else None

        def on_gpu(key: OffloadKey) -> bool:
            return cached is not None and cached.get_one_block(key) is not None

        def host_state(key: OffloadKey) -> int:
            chunk = policy.get(key) if policy is not None else None
            if chunk is None:
                return 0
            return 2 if chunk.is_ready else 1

        self._lookup_debug.lookup(
            request.request_id,
            request.num_tokens,
            keys,
            group_config.tokens_per_chunk,
            num_computed_tokens,
            num_hit_tokens,
            on_gpu,
            host_state,
            {
                "pre": request.num_preemptions,
                "suf_ext": getattr(request, "suf_ext", None),
                "suf_est": getattr(request, "suf_est", None),
                "lf": int(req_status.load_failed),
                "dl": round(lookup_s, 4),
            },
        )

    def _maximal_prefix_lookup(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
        req: Request,
        group_config: GroupOffloadConfig,
        start_chunk_idx: int,
    ) -> int | None:
        """Return the number of consecutive offloaded chunks from the start,
        or None if the backend deferred a lookup."""
        hit_count = 0
        defer_lookup = False
        for local_idx, key in enumerate(keys):
            result = self.manager.lookup(key, req_context)
            match result:
                case LookupResult.HIT | LookupResult.HIT_PENDING:
                    self._events_tracker.record_lookup(
                        req,
                        group_config,
                        start_chunk_idx + local_idx,
                        key,
                    )
                    hit_count += 1
                    defer_lookup |= result is LookupResult.HIT_PENDING
                case LookupResult.RETRY:
                    # Don't break: keep scanning to let manager kick off
                    # async lookups (until a miss is detected).
                    defer_lookup = True
                case LookupResult.MISS:
                    if key not in self._evicted_keys:
                        break
                    # Exclusive tier: evicted from the GPU earlier in this
                    # step, demoted at its end. Pending, like a store in flight.
                    self._events_tracker.record_lookup(
                        req,
                        group_config,
                        start_chunk_idx + local_idx,
                        key,
                    )
                    hit_count += 1
                    defer_lookup = True
                    self._tier_stats["deferred_in_transit"] += 1
        return hit_count if not defer_lookup else None

    def _sliding_window_lookup(
        self,
        keys: Sequence[OffloadKey],
        sliding_window_size: int,
        req_context: ReqContext,
        initial_window_size: int | None = None,
    ) -> int | None:
        """Return the end index (in `keys`) of the last run of
        `sliding_window_size` consecutive hits, scanning from the end.
        The first run may need a larger window for a partial rightmost chunk.
        Returns 0 on miss, None if the backend deferred a lookup."""
        defer_lookup = False
        pending_in_window = False
        consecutive_hits = 0
        required_window = initial_window_size or sliding_window_size
        for idx in range(len(keys) - 1, -1, -1):
            match self.manager.lookup(keys[idx], req_context):
                case LookupResult.HIT:
                    consecutive_hits += 1
                case LookupResult.HIT_PENDING:
                    # Block is in cache, just not readable yet — counts
                    # as hit for the consecutive streak. Don't break:
                    # keep scanning to let manager kick off async lookups.
                    pending_in_window = True
                    consecutive_hits += 1
                case LookupResult.RETRY:
                    # Block location uncertain — does not count as hit.
                    # Don't break: keep scanning to let manager kick off
                    # async lookups.
                    defer_lookup = True
                    consecutive_hits = 0
                    pending_in_window = False
                    required_window = sliding_window_size
                case LookupResult.MISS:
                    consecutive_hits = 0
                    # This gap rules out the incomplete window to its right.
                    pending_in_window = False
                    required_window = sliding_window_size
            if consecutive_hits == required_window:
                return (
                    None if defer_lookup or pending_in_window else idx + required_window
                )
        return None if defer_lookup or pending_in_window else consecutive_hits

    def _lookup_complete_chunks(
        self,
        req_status: RequestOffloadState,
        max_num_new_tokens: int | None = None,
    ) -> tuple[int | None, int | None]:
        """Find how many tokens beyond num_locally_computed_tokens can be loaded.

        Iterates full-attention groups first (prefix lookup), then sliding-window
        groups (suffix lookup). Each group may tighten max_hit_size_tokens, which
        can invalidate an earlier group's result, so the loop re-runs when that
        happens until num_hit_tokens converges.

        Returns the number of hit tokens (None to defer) and the hit boundary
        the full-attention groups proved before any sliding-window/Mamba group
        narrowed it (None if not reached).
        """
        num_computed_tokens = req_status.num_locally_computed_tokens
        max_hit_size_tokens: int = req_status.req.num_tokens
        if self._sliding_window_groups:
            # the last prompt token has to be recomputed to get the logprobs
            # for sliding window attention, we must reduce by 1 to make sure
            # we still have a hit after reduction. Tighter caps below are
            # already supported boundaries and are not reduced.
            max_hit_size_tokens -= 1
        if max_num_new_tokens is not None:
            max_hit_size_tokens = min(
                max_hit_size_tokens, num_computed_tokens + max_num_new_tokens
            )
        if req_status.max_load_tokens is not None:
            max_hit_size_tokens = min(
                max_hit_size_tokens,
                num_computed_tokens + req_status.max_load_tokens,
            )
        if self._sliding_window_groups and self._mamba_align_size is not None:
            # Constrain hit-window to the mamba block size.
            max_hit_size_tokens = round_down(
                max_hit_size_tokens, self._mamba_align_size
            )

        num_hit_tokens: int = 0
        defer_lookup = False
        lookup_groups = self._lookup_groups
        for state in req_status.group_states:
            state.lookup_hit_end_chunk_idx = 0

        full_attention_hit_boundary: int | None = None
        while lookup_groups:
            looked_up_sliding_window: bool = False
            full_attention_deferred = False
            looked_up_full_attention = False
            groups_iter = iter(lookup_groups)
            lookup_groups = ()
            for config_group_idx in groups_iter:
                group_config: GroupOffloadConfig = self.config.kv_group_configs[
                    config_group_idx
                ]
                group_state: RequestGroupState = req_status.group_states[
                    config_group_idx
                ]
                tokens_per_chunk = group_config.tokens_per_chunk
                offload_keys = group_state.offload_keys

                num_keyed_tokens = (
                    len(req_status.req.block_hashes) * self.config.tokens_per_hash
                )
                assert len(offload_keys) >= num_keyed_tokens // tokens_per_chunk

                # Constrain to a chunk-aligned boundary for this group.
                max_hit_size_tokens = min(
                    max_hit_size_tokens, len(offload_keys) * tokens_per_chunk
                )
                if req_status.max_load_tokens is not None:
                    max_hit_size_tokens = round_down(
                        max_hit_size_tokens, tokens_per_chunk
                    )
                if max_hit_size_tokens - num_computed_tokens < tokens_per_chunk:
                    # We can only load less than a chunk, so skip.
                    return 0, full_attention_hit_boundary

                sliding_window_size_in_chunks = (
                    group_config.sliding_window_size_in_chunks
                )
                # Zero cannot pin a junction, so a later confirmed hit may replace it.
                if (
                    sliding_window_size_in_chunks is not None
                    and not full_attention_hit_boundary
                    and not full_attention_deferred
                    and (looked_up_full_attention or not self._full_attention_groups)
                ):
                    # Groups before the first sparse group are full attention.
                    full_attention_hit_boundary = (
                        max_hit_size_tokens if self._full_attention_groups else 0
                    )

                num_chunks = min(
                    cdiv(max_hit_size_tokens, tokens_per_chunk), len(offload_keys)
                )
                start_chunk_idx = num_computed_tokens // tokens_per_chunk
                offload_keys = offload_keys[start_chunk_idx:num_chunks]

                # end index (in the sliced offload_keys) up to which we
                # have backend-confirmed hits
                num_hit_chunks: int | None
                if sliding_window_size_in_chunks is None:
                    looked_up_full_attention = True
                    num_hit_chunks = self._maximal_prefix_lookup(
                        offload_keys,
                        req_status.req_context,
                        req_status.req,
                        group_config,
                        start_chunk_idx,
                    )
                    full_attention_deferred |= num_hit_chunks is None
                    group_state.lookup_hit_end_chunk_idx = start_chunk_idx + (
                        num_hit_chunks or 0
                    )
                else:
                    required_window = sliding_window_size_in_chunks
                    candidate_end = min(
                        max_hit_size_tokens,
                        num_chunks * tokens_per_chunk,
                    )
                    initial_window = group_config.load_window_size_in_chunks(
                        candidate_end
                    )
                    assert initial_window is not None
                    num_hit_chunks = self._sliding_window_lookup(
                        offload_keys,
                        required_window,
                        req_status.req_context,
                        initial_window,
                    )
                if num_hit_chunks == 0:
                    return 0, full_attention_hit_boundary

                if num_hit_chunks is None:
                    defer_lookup = True
                else:
                    max_hit_size_tokens = min(
                        max_hit_size_tokens,
                        tokens_per_chunk * (start_chunk_idx + num_hit_chunks),
                    )

                new_num_hit_tokens = max_hit_size_tokens - num_computed_tokens
                if new_num_hit_tokens < tokens_per_chunk:
                    # We can only load less than a chunk, so skip.
                    return 0, full_attention_hit_boundary

                if new_num_hit_tokens < num_hit_tokens:
                    if defer_lookup:
                        # make another iteration on all groups to check
                        # if we still need to defer lookup
                        defer_lookup = False
                        lookup_groups = self._lookup_groups
                    elif looked_up_sliding_window and not lookup_groups:
                        # we need another iteration to confirm previously looked up
                        # sliding window works with the new_num_hit_tokens
                        lookup_groups = self._sliding_window_groups

                looked_up_sliding_window |= sliding_window_size_in_chunks is not None
                num_hit_tokens = new_num_hit_tokens

        if defer_lookup:
            logger.debug(
                "Offloading manager delayed request %s as backend requested",
                req_status.req.request_id,
            )
            return None, full_attention_hit_boundary

        # Possibly delay the request if any hit chunk is already being loaded.
        if self._chunks_being_loaded:
            for group_config, group_state in zip(
                self.config.kv_group_configs, req_status.group_states
            ):
                tokens_per_chunk = group_config.tokens_per_chunk
                sliding_window_size_in_chunks = group_config.load_window_size_in_chunks(
                    num_computed_tokens + num_hit_tokens
                )
                offload_keys = group_state.offload_keys
                num_chunks = cdiv(
                    num_computed_tokens + num_hit_tokens, tokens_per_chunk
                )
                start_chunk_idx = num_computed_tokens // tokens_per_chunk
                offload_keys = offload_keys[start_chunk_idx:num_chunks]
                if sliding_window_size_in_chunks is not None:
                    offload_keys = offload_keys[-sliding_window_size_in_chunks:]
                if any(key in self._chunks_being_loaded for key in offload_keys):
                    # Hit chunks are being loaded, so delay the request.
                    logger.debug(
                        "Delaying request %s since some of its"
                        " chunks are already being loaded",
                        req_status.req.request_id,
                    )
                    return None, full_attention_hit_boundary

        logger.debug(
            "Request %s hit %s offloaded tokens after %s GPU hit tokens",
            req_status.req.request_id,
            num_hit_tokens,
            num_computed_tokens,
        )

        return num_hit_tokens, full_attention_hit_boundary

    def _lookup(
        self,
        req_status: RequestOffloadState,
        max_num_new_tokens: int | None = None,
    ) -> int | None:
        complete_hit, full_attention_hit_boundary = self._lookup_complete_chunks(
            req_status, max_num_new_tokens
        )
        num_hit_tokens = self._lookup_partial_tail_hit(
            req_status, complete_hit, full_attention_hit_boundary, max_num_new_tokens
        )
        if num_hit_tokens is not None and full_attention_hit_boundary is not None:
            self._maybe_register_shared_prefix_junction(
                req_status, full_attention_hit_boundary, num_hit_tokens
            )
        return num_hit_tokens

    def _lookup_partial_tail_hit(
        self,
        req_status: RequestOffloadState,
        complete_hit: int | None,
        full_attention_hit_boundary: int | None,
        max_num_new_tokens: int | None,
    ) -> int | None:
        """Extend a complete-chunk hit with a partial tail, if supported."""
        req_status.partial_tail_boundary = None
        if complete_hit is None or not self.config.supports_partial_tail:
            return complete_hit

        local_tokens = req_status.num_locally_computed_tokens
        complete_boundary = local_tokens + complete_hit
        tokens_per_hash = self.config.tokens_per_hash
        block_size = self.config.partial_tail_block_size
        # A recurrent group holds state only at a producer's tail, so the
        # full-attention prefix, not the complete hit, bounds the search.
        anchor_boundary = max(complete_boundary, full_attention_hit_boundary or 0)
        anchor_pending = anchor_boundary > complete_boundary and any(
            key in (self._chunks_being_loaded or ())
            for group_config, group_state in zip(
                self.config.kv_group_configs, req_status.group_states
            )
            if not group_config.requires_cow_source
            for key in group_state.offload_keys[
                complete_boundary // block_size : anchor_boundary // block_size
            ]
        )
        if anchor_pending:
            anchor_boundary = complete_boundary
        block_end = anchor_boundary + block_size
        max_boundary = min(
            get_reusable_prefix_length(
                req_status.req.num_prompt_tokens,
                num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
                alignment_tokens=tokens_per_hash,
            ),
            len(req_status.req.block_hashes) * tokens_per_hash,
            block_end - 1,
        )
        if max_num_new_tokens is not None:
            max_boundary = min(max_boundary, local_tokens + max_num_new_tokens)
        if req_status.max_load_tokens is not None:
            max_boundary = min(
                max_boundary,
                local_tokens + req_status.max_load_tokens,
            )
        max_boundary = round_down(max_boundary, tokens_per_hash)
        if max_boundary <= complete_boundary:
            return complete_hit

        # A boundary past the block of anchor_boundary also loads that
        # block's complete chunk. Look it up once, and only if it is needed.
        # Partial tails use one block per chunk, so a block index is a chunk
        # index.
        bridge_chunk_idx = anchor_boundary // block_size
        bridge_boundary = (bridge_chunk_idx + 1) * block_size
        # Bridge keys that the complete-chunk lookup did not confirm.
        unconfirmed_bridge_keys: list[tuple[GroupOffloadConfig, OffloadKey]] = []
        pending = anchor_pending
        if max_boundary >= bridge_boundary:
            for group_config, group_state in zip(
                self.config.kv_group_configs, req_status.group_states
            ):
                if group_config.requires_cow_source:
                    continue
                key = group_state.offload_keys[bridge_chunk_idx]
                pending |= key in (self._chunks_being_loaded or ())
                if group_state.lookup_hit_end_chunk_idx <= bridge_chunk_idx:
                    unconfirmed_bridge_keys.append((group_config, key))
            for _, key in unconfirmed_bridge_keys:
                result = self.manager.lookup(key, req_status.req_context)
                if result is LookupResult.MISS:
                    max_boundary = bridge_boundary - tokens_per_hash
                    break
                pending |= result is not LookupResult.HIT
        bridge_pending = pending
        # A tail of this request may lie below a sibling's longer full-attention
        # prefix. A block-aligned boundary there is a complete chunk, which the
        # complete-chunk lookup already missed.
        for boundary in range(max_boundary, complete_boundary, -tokens_per_hash):
            if boundary <= anchor_boundary and boundary % block_size == 0:
                continue
            loads_bridge = boundary >= bridge_boundary
            hit, boundary_pending = self._lookup_partial_tail(
                req_status, boundary, loads_bridge and bridge_pending
            )
            if hit:
                # The complete-chunk lookup recorded the confirmed bridge keys.
                if loads_bridge:
                    for group_config, key in unconfirmed_bridge_keys:
                        self._events_tracker.record_lookup(
                            req_status.req, group_config, bridge_chunk_idx, key
                        )
                req_status.partial_tail_boundary = boundary
                return boundary - local_tokens
            pending |= boundary_pending

        if pending and complete_hit == 0:
            return None
        return complete_hit

    def _lookup_partial_tail(
        self,
        req_status: RequestOffloadState,
        boundary: int,
        bridge_pending: bool,
    ) -> tuple[bool, bool]:
        """Look up every key a partial-tail hit at `boundary` loads.

        `bridge_pending` is True if a complete chunk that the hit also loads
        is not ready yet.
        Returns `(hit, pending)`. `hit` is True only if every key is ready.
        `pending` is True if no required key missed and a required key or
        bridge chunk is not ready yet.
        """
        req = req_status.req
        req_context = req_status.req_context
        pending = bridge_pending
        boundary_keys: list[tuple[GroupOffloadConfig, OffloadKey]] = []
        for group_config in self.config.kv_group_configs:
            key = req_status.register_boundary_key(group_config.group_idx, boundary)
            # The offload manager can report HIT as soon as the source chunk
            # is ready, while its earlier GPU load is still in flight.  Do
            # not schedule the same partial-tail transfer twice.
            pending |= key in (self._chunks_being_loaded or ())
            result = self.manager.lookup(key, req_context)
            if result is LookupResult.MISS:
                return False, False
            pending |= result is not LookupResult.HIT
            boundary_keys.append((group_config, key))

        if pending:
            return False, True
        for group_config, key in boundary_keys:
            self._events_tracker.record_partial_lookup(req, group_config, boundary, key)
        return True, False

    def _maybe_register_shared_prefix_junction(
        self, req_status: RequestOffloadState, boundary: int, num_hit_tokens: int
    ) -> None:
        """Pin a shared-prefix junction where a sparse group cut the hit, as
        `get_computed_blocks` does for a local hit, so the recompute retains
        the sliding-window/Mamba state at the full-attention hit boundary."""
        if self.config.retention_interval is None:
            return
        if boundary <= req_status.num_locally_computed_tokens + num_hit_tokens:
            return
        request = req_status.req
        # Never lower a junction the local prefix cache already set.
        if boundary > request.shared_prefix_boundary:
            request.shared_prefix_boundary = boundary

    def on_new_request(self, request: Request) -> None:
        """Called when a new request is added to the scheduler."""
        req_context = _create_req_context(request, self)
        req_status = RequestOffloadState(
            config=self.config,
            req=request,
            req_context=req_context,
            offloading_context=RequestOffloadingContext(),
        )
        self._req_status[request.request_id] = req_status
        try:
            with self._manager_locked():
                req_status.offloading_context = self.manager.on_new_request(req_context)
        except Exception:
            del self._req_status[request.request_id]
            raise
        self._events_tracker.on_new_request(
            req_context, request, self.config.kv_group_configs
        )

    def probe_num_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> int:
        """Tokens past `num_computed_tokens` that this tier holds for `request`,
        probed without side effects: no LRU touch, no lookup events, no load
        reservation and no request state change. An admission-ordering estimate
        only (glm53/suf); the scheduler still calls get_num_new_matched_tokens
        when it admits the request.

        Counts consecutive chunks of every full-attention group (the minimum
        over groups). Returns 0 unless the manager's lookup is a pure in-memory
        probe (the CPU managers), since other backends may start async lookups.
        """
        from vllm.v1.kv_offload.base import make_offload_key
        from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

        if (
            not self._offloading_enabled
            or not self.access_mode.can_read
            or request.skip_reading_external_kv
            or not self._full_attention_groups
            or not isinstance(self.manager, CPUOffloadingManager)
        ):
            return 0
        req_status = self._req_status.get(request.request_id)
        req_context = req_status.req_context if req_status is not None else None
        block_hashes = request.block_hashes
        lookup = self.manager.lookup
        hit_end: int | None = None
        for config_group_idx in self._full_attention_groups:
            group_config = self.config.kv_group_configs[config_group_idx]
            stride = group_config.hashes_per_chunk
            tokens_per_chunk = group_config.tokens_per_chunk
            num_chunks = len(block_hashes) // stride
            chunk_idx = num_computed_tokens // tokens_per_chunk
            while chunk_idx < num_chunks:
                key = make_offload_key(
                    block_hashes[stride * (chunk_idx + 1) - 1], group_config.group_idx
                )
                if (
                    lookup(key, req_context) is LookupResult.MISS
                    and key not in self._evicted_keys
                ):
                    break
                chunk_idx += 1
            end = chunk_idx * tokens_per_chunk
            hit_end = end if hit_end is None else min(hit_end, end)
        assert hit_end is not None
        # The last prompt token is always recomputed.
        hit_end = min(hit_end, request.num_tokens - 1)
        return max(0, hit_end - num_computed_tokens)

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
        max_num_new_tokens: int | None = None,
    ) -> tuple[int | None, bool]:
        """Get number of new tokens that can be loaded beyond the
        num_computed_tokens.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request
            max_num_new_tokens (int | None): cap on the number of tokens that
                may be loaded beyond `num_computed_tokens`, if any.

        Returns:
            A tuple with the following elements:
                - The number of tokens that can be loaded beyond what is
                  already computed.
                  If None, it means that the connector needs more time to
                  determine the number of matched tokens, and the scheduler
                  should query for this request again later.
                - `True` if tokens will be loaded asynchronously
                  (between scheduler steps).

        """
        # First manager-touching hook of a step: opens the step-scoped region,
        # closed at the end of build_connector_meta.
        self._acquire_step()

        req_status = self._req_status[request.request_id]
        for group_state in req_status.group_states:
            group_state.block_ids.clear()
        for handler in self._store_handlers.values():
            handler.on_request_restarted(request.request_id)

        if req_status.transfer_jobs:
            logger.debug(
                "Delaying request %s since it still has in-flight transfers",
                request.request_id,
            )
            return None, False

        if request.resumable and self.num_hash_lookahead_tokens:
            # Core may have recomputed block hashes after preemption.
            for group_state in req_status.group_states:
                group_state.offload_keys.clear()
        req_status.update_offload_keys()
        req_status.num_locally_computed_tokens = num_computed_tokens

        num_hit_tokens: int | None
        if (
            request.skip_reading_external_kv
            or req_status.load_failed
            or not self._offloading_enabled
            or not self.access_mode.can_read
        ):
            # A manager that cannot read is never queried, so it serves no
            # external hits; nor does an engine still waiting for its workers
            # (async_init).
            num_hit_tokens = 0
        else:
            lookup_start = time.monotonic()
            num_hit_tokens = self._lookup(req_status, max_num_new_tokens)
            self._connector_stats.observe_histogram(
                _ConnectorMetricName.LOOKUP_SYNC_DELAY,
                time.monotonic() - lookup_start,
            )
            if num_hit_tokens is None:
                if req_status.deferred_lookup_start_time is None:
                    req_status.deferred_lookup_start_time = lookup_start
            else:
                if self._lookup_debug is not None:
                    deferred_since = req_status.deferred_lookup_start_time
                    self._debug_lookup(
                        request,
                        req_status,
                        num_computed_tokens,
                        num_hit_tokens,
                        time.monotonic() - deferred_since
                        if deferred_since is not None
                        else 0.0,
                    )
                self._maybe_observe_lookup_async_delay(req_status)
        if (
            self._evict_tags
            and num_hit_tokens is not None
            and req_status.evict_prot is None
        ):
            # glm53/kvevict: the request's class, decided once, at its first
            # completed lookup (GPU hit + host hit vs its prompt).
            num_cached = num_computed_tokens + num_hit_tokens
            req_status.evict_prot = num_cached > 0 and (
                num_cached >= self._evict_hit_frac * request.num_prompt_tokens
            )
        prestore_sync: bool | None = None
        if self._prestore and num_hit_tokens:
            num_hit_tokens, prestore_sync = self._prestore_decide(
                request, req_status, num_computed_tokens, num_hit_tokens
            )
        req_status.update_num_hit_chunks(num_computed_tokens + (num_hit_tokens or 0))

        if prestore_sync is not None:
            self._current_batch_sync_loads.discard(request.request_id)
            if prestore_sync:
                self._current_batch_sync_loads.add(request.request_id)
            sync_load = prestore_sync
        else:
            sync_load = self._reserve_sync_load(
                req_status, num_computed_tokens, num_hit_tokens
            )
        return num_hit_tokens, bool(num_hit_tokens) and not sync_load

    def _reserve_sync_load(
        self,
        req_status: RequestOffloadState,
        num_computed_tokens: int,
        num_hit_tokens: int | None,
    ) -> bool:
        """Reserve the step's sync-load budget for a hit, if it fits."""
        req_id = req_status.req.request_id
        self._current_batch_sync_loads.discard(req_id)
        # Keep at least one token to compute, or the request can't be scheduled.
        if (
            not self.config.sync_load_budget_bytes
            or not num_hit_tokens
            or num_computed_tokens + num_hit_tokens >= req_status.req.num_tokens
        ):
            return False
        # Overestimates sliding-window and recurrent groups, which load less.
        num_bytes = num_hit_tokens * self.config.kv_bytes_per_token
        budget = self.config.sync_load_budget_bytes
        if self._current_batch_sync_load_bytes + num_bytes > budget:
            return False
        self._current_batch_sync_load_bytes += num_bytes
        self._current_batch_sync_loads.add(req_id)
        return True

    # ------------------------------------------------------------------
    # glm53/prestore: host-tier restores load inside the step that computes
    # their request (same-step, stream-ordered), lent chunks one step early
    # ------------------------------------------------------------------
    #
    # An async load is admitted at step N, submitted after each PP stage's
    # step-N forward, and seen done only when all stages reported it through the
    # aggregated step output (~5-6 step times on a busy PP4 tray), after which
    # the request still has to traverse the pipeline. A same-step load copies
    # the request's prefix on each stage right before that stage's forward of
    # step N (its kernels wait on the copy on the device), so the restore costs
    # the copy time only. Lent (remote) chunks need a NIXL READ first, which no
    # step may wait for on the forward path: their READ is issued in step N
    # (prefetch) and the load runs in step N+1, by when every stage has had
    # about one step time for it.

    def _init_prestore(self, spec: OffloadingSpec) -> None:
        extra = spec.extra_config
        self._prestore = _env_flag("VLLM_PRESTORE") or bool(
            extra.get("prestore", False)
        )
        self._prestore_step = 0
        self._prefetches: dict[ReqId, list[_Prefetch]] = {}
        self._pf_counter = 0
        self._pf_rows_outstanding = 0
        self._pf_budget_defers: Counter[ReqId] = Counter()
        self._current_batch_prefetch_jobs: dict[int, list[int]] = {}
        self._current_batch_prefetch_releases: set[int] = set()
        self._current_batch_prestore_tokens = 0
        self._current_batch_pf_rows = 0
        self._prestore_stats: Counter[str] = Counter()
        self._prestore_log_time = time.monotonic()
        if not self._prestore:
            return
        from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager

        why = None
        if not isinstance(self.manager, CPUOffloadingManager):
            why = "it needs the CPU offloading manager"
        elif self.config.blocks_per_chunk != 1 or self.config.supports_partial_tail:
            why = "it needs blocks_per_chunk 1 and no partial-tail loads"
        elif self._sliding_window_groups:
            why = "it supports full-attention groups only"
        if why is not None:
            logger.warning("prestore (same-step host-tier loads) is off: %s", why)
            self._prestore = False
            return
        self._prestore_step_tokens = int(
            os.environ.get(
                "VLLM_PRESTORE_STEP_TOKENS", extra.get("prestore_step_tokens", 600_000)
            )
        )
        # Lend: chunk ids past the local region live in lenders' memory.
        self._num_local_chunks = int(
            getattr(spec, "num_local_chunks", 0) or getattr(spec, "num_chunks", 0)
        )
        num_remote = int(getattr(spec, "num_remote_chunks", 0) or 0)
        staging_rows = int(getattr(spec, "lend_staging_rows", 0) or 0)
        lend_cfg = getattr(spec, "lend_staging_config", None)
        reserve = getattr(lend_cfg, "store_reserve_rows", None)
        if reserve is None:
            reserve = staging_rows // 2
        # Mirror LendStaging: loads (and prefetches) use the rows beyond the
        # store reserve, in pieces of up to piece_rows.
        reserve = max(0, min(reserve, staging_rows - 1))
        load_share = max(0, staging_rows - reserve)
        piece = max(1, min(int(getattr(lend_cfg, "piece_rows", 2048) or 2048), load_share))
        # Staged prefetches must always leave one full load piece: a queued
        # async lend load (a fallback) whose piece cannot start would wait for
        # rows that only its own request's progress could free (its GPU blocks
        # hold the prefetching request back), i.e. starve.
        max_rows = max(0, load_share - piece)
        default_rows = min(load_share * 3 // 4, max_rows)
        self._prestore_lend = num_remote > 0
        self._pf_rows_cap = min(
            max_rows,
            int(
                os.environ.get(
                    "VLLM_PRESTORE_PREFETCH_ROWS",
                    extra.get("prestore_prefetch_rows", default_rows),
                )
            ),
        )
        logger.info(
            "prestore: host-tier restores load in their own step (stream-ordered), "
            "up to %d tokens per step; lent chunks %s",
            self._prestore_step_tokens,
            (
                f"prefetched one step early (up to {self._pf_rows_cap} staging rows "
                f"per worker of {staging_rows})"
            )
            if self._prestore_lend
            else "none (no lend)",
        )

    @staticmethod
    def _prestore_rec(request: Request, key: str, value: Any = None) -> None:
        """Stamp the optional per-request record (glm53/pcap's record log)."""
        rec = getattr(request, "_pcap_rec", None)
        if not isinstance(rec, dict):
            return
        if value is None:
            rec.setdefault(key, round(time.time(), 4))
        else:
            rec[key] = rec.get(key, 0) + value

    def _prestore_hit_keys(
        self,
        req_status: RequestOffloadState,
        num_computed_tokens: int,
        num_hit_tokens: int,
    ) -> list[OffloadKey]:
        """The keys a same-step load of this hit reads (as in
        update_state_after_alloc, for full-attention groups and one block per
        chunk: from the computed boundary to the hit's end, every group)."""
        end = num_computed_tokens + num_hit_tokens
        keys: list[OffloadKey] = []
        for group_config, group_state in zip(
            self.config.kv_group_configs, req_status.group_states
        ):
            tpc = group_config.tokens_per_chunk
            keys.extend(group_state.offload_keys[num_computed_tokens // tpc : cdiv(end, tpc)])
        return keys

    def _prestore_decide(
        self,
        request: Request,
        req_status: RequestOffloadState,
        num_computed_tokens: int,
        num_hit_tokens: int,
    ) -> tuple[int | None, bool]:
        """Same-step load (True), async load (False) or deferral (None hit)."""
        req_id = request.request_id
        stats = self._prestore_stats
        # A same-step load must leave a token to compute.
        if num_computed_tokens + num_hit_tokens >= request.num_tokens:
            tpc = self.config.kv_group_configs[0].tokens_per_chunk
            num_hit_tokens = (request.num_tokens - 1 - num_computed_tokens) // tpc * tpc
            if num_hit_tokens <= 0:
                return 0, False
        keys = self._prestore_hit_keys(req_status, num_computed_tokens, num_hit_tokens)
        remote: list[OffloadKey] = []
        if self._prestore_lend:
            chunk_ids = self.manager.chunk_ids(keys)  # type: ignore[attr-defined]
            base = self._num_local_chunks
            remote = [k for k, c in zip(keys, chunk_ids) if c >= base]
        prefetches = self._prefetches.get(req_id, [])
        covered: set[OffloadKey] = set()
        for pf in prefetches:
            covered |= pf.remote_keys
        missing = [k for k in remote if k not in covered]
        fits = (
            self._current_batch_prestore_tokens + num_hit_tokens
            <= self._prestore_step_tokens
        )
        if not missing:
            if any(pf.step >= self._prestore_step for pf in prefetches):
                # Issued in this step (a second lookup): its READ has not run.
                stats["defer_fresh"] += 1
                return None, False
            if fits:
                self._current_batch_prestore_tokens += num_hit_tokens
                self._pf_budget_defers.pop(req_id, None)
                # Decisions; a request the scheduler then cannot allocate is
                # decided again next step (loads are counted at consume).
                stats["sync_dec"] += 1
                self._prestore_rec(request, "sld", 1)
                return num_hit_tokens, True
            if prefetches:
                # Rows already staged: wait for the step budget a few steps.
                self._pf_budget_defers[req_id] += 1
                if self._pf_budget_defers[req_id] <= _PRESTORE_MAX_BUDGET_DEFERS:
                    stats["defer_budget"] += 1
                    return None, False
                self._prestore_release_request(req_id)
            stats["async_budget"] += 1
            return num_hit_tokens, False
        # Lent chunks to READ first.
        if (
            len(prefetches) >= _PRESTORE_MAX_ROUNDS
            or self._pf_rows_outstanding + len(missing) > self._pf_rows_cap
        ):
            self._prestore_release_request(req_id)
            stats["async_rows" if prefetches else "async_rows0"] += 1
            return num_hit_tokens, False
        self._prestore_new_prefetch(request, keys, missing)
        return None, False

    def _prestore_new_prefetch(
        self, request: Request, keys: list[OffloadKey], missing: list[OffloadKey]
    ) -> None:
        manager: Any = self.manager
        manager.pin(keys)
        pf_id = self._pf_counter
        self._pf_counter += 1
        remote_ids = manager.chunk_ids(missing)
        pf = _Prefetch(
            pf_id=pf_id,
            keys=tuple(keys),
            remote_keys=frozenset(missing),
            rows=len(missing),
            t0=time.monotonic(),
            step=self._prestore_step,
        )
        self._prefetches.setdefault(request.request_id, []).append(pf)
        self._current_batch_prefetch_jobs[pf_id] = remote_ids
        self._pf_rows_outstanding += pf.rows
        self._current_batch_pf_rows += pf.rows
        self._prestore_stats["prefetches"] += 1
        self._prestore_stats["prefetch_rows"] += pf.rows
        self._prestore_rec(request, "pf0")
        self._prestore_rec(request, "npf", 1)
        self._prestore_rec(request, "pfr", pf.rows)

    def _prestore_release(self, pf: _Prefetch) -> None:
        """Unpin a prefetch's keys; the workers free its rows (next step)."""
        self.manager.unpin(pf.keys)  # type: ignore[attr-defined]
        self._pf_rows_outstanding -= pf.rows
        self._current_batch_prefetch_releases.add(pf.pf_id)
        self._prestore_stats["released"] += 1

    def _prestore_release_request(self, req_id: ReqId) -> None:
        self._pf_budget_defers.pop(req_id, None)
        for pf in self._prefetches.pop(req_id, ()):
            self._prestore_release(pf)

    def _prestore_consume(
        self, request: Request, keys_to_load: list[OffloadKey], sync_load: bool
    ) -> tuple[int, ...]:
        """A load of this request is planned: a same-step load reads its lent
        chunks from the request's prefetches (whose pins its own replace); an
        async load releases them."""
        prefetches = self._prefetches.pop(request.request_id, None)
        self._pf_budget_defers.pop(request.request_id, None)
        if sync_load:
            stats = self._prestore_stats
            stats["load_pf" if prefetches else "load_local"] += 1
            stats["load_blocks"] += len(keys_to_load)
        if not prefetches:
            if sync_load and self._prestore_lend:
                base = self._num_local_chunks
                ids = self.manager.chunk_ids(keys_to_load)  # type: ignore[attr-defined]
                assert all(c < base for c in ids), (
                    "prestore: a same-step load reads lent chunks it did not prefetch"
                )
            return ()
        if not sync_load:
            for pf in prefetches:
                self._prestore_release(pf)
            return ()
        covered: set[OffloadKey] = set()
        for pf in prefetches:
            covered |= pf.remote_keys
        base = self._num_local_chunks
        ids = self.manager.chunk_ids(keys_to_load)  # type: ignore[attr-defined]
        assert all(
            c < base or k in covered for k, c in zip(keys_to_load, ids)
        ), "prestore: a same-step load reads lent chunks it did not prefetch"
        for pf in prefetches:
            # The load pinned what it reads (prepare_load); the workers free the
            # rows once its copy is done.
            self.manager.unpin(pf.keys)  # type: ignore[attr-defined]
            self._pf_rows_outstanding -= pf.rows
        self._prestore_stats["consumed"] += len(prefetches)
        return tuple(pf.pf_id for pf in prefetches)

    def _prestore_expire(self) -> None:
        """Drop prefetches of requests that waited too long since."""
        if not self._prefetches:
            return
        now = time.monotonic()
        stale = [
            req_id
            for req_id, prefetches in self._prefetches.items()
            if now - prefetches[0].t0 > _PRESTORE_PREFETCH_TTL_S
        ]
        for req_id in stale:
            self._prestore_stats["expired"] += 1
            self._prestore_release_request(req_id)

    def _prestore_maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._prestore_log_time < _TIER_LOG_INTERVAL_S:
            return
        interval = now - self._prestore_log_time
        self._prestore_log_time = now
        st, self._prestore_stats = self._prestore_stats, Counter()
        logger.info(
            "prestore (%.0f s): same-step loads %d local + %d prefetched (%d chunks; "
            "%d decisions); prefetches %d (%d rows), consumed %d, released %d "
            "(expired %d); deferred %d (budget %d); async fallbacks: step budget %d, "
            "rows %d/%d; rows held now %d of %d",
            interval,
            st["load_local"],
            st["load_pf"],
            st["load_blocks"],
            st["sync_dec"],
            st["prefetches"],
            st["prefetch_rows"],
            st["consumed"],
            st["released"],
            st["expired"],
            st["prefetches"] + st["defer_fresh"] + st["defer_budget"],
            st["defer_budget"],
            st["async_budget"],
            st["async_rows0"],
            st["async_rows"],
            self._pf_rows_outstanding,
            getattr(self, "_pf_rows_cap", 0),
        )

    def get_external_cache_hit_sources(
        self,
        request: Request,
        num_external_tokens: int,
    ) -> dict[CacheHitSource, int]:
        """Split the accepted external hit by the tier each loaded key came from.

        Attention keys cover only their loaded token ranges; recurrent state
        covers the whole reused prefix. Overlaps report the outermost tier.
        Uncovered tokens, including omitted sliding-window history, are
        `external_unspecified`.
        """
        sources: dict[CacheHitSource, int] = {}
        if num_external_tokens == 0:
            return sources
        req_status = self._req_status[request.request_id]
        start = req_status.num_locally_computed_tokens
        end = start + num_external_tokens

        events: list[tuple[int, int, CacheHitSource]] = [
            (end, 0, CacheHitSource.EXTERNAL_UNSPECIFIED)
        ]
        for lo, hi, key in req_status.load_key_ranges:
            lo, hi = max(start, lo), min(end, hi)
            if lo >= hi:
                continue
            source = CacheHitSource(
                self.manager.get_load_source(key, req_status.req_context)
            )
            events.extend(((lo, 1, source), (hi, -1, source)))

        # Sweep endpoints instead of rescanning every range for each interval.
        active: Counter[CacheHitSource] = Counter()
        position = start
        for boundary, delta, source in sorted(events):
            if boundary > position:
                tiers = [tier for tier, count in active.items() if count > 0]
                tier = (
                    CacheHitSource.outermost(tiers)
                    if tiers
                    else CacheHitSource.EXTERNAL_UNSPECIFIED
                )
                sources[tier] = sources.get(tier, 0) + boundary - position
            active[source] += delta
            position = boundary
        return sources

    def _num_prefix_blocks(self, group_idx: int, local_prefix_tokens: int) -> int:
        """Return the number of shared prefix blocks in a full-attention group."""
        group_config = self._group_configs_by_id.get(group_idx)
        if (
            group_config is None
            or group_config.sliding_window_size_in_chunks is not None
        ):
            return 0
        return local_prefix_tokens // group_config.tokens_per_block

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ):
        req_status = self._req_status[request.request_id]
        # Include allocations made by other connectors in a MultiConnector.
        # Full-attention prefix hits were touched, not allocated.
        num_locally_computed_tokens = req_status.num_locally_computed_tokens
        for group_idx, group_blocks in enumerate(blocks.blocks):
            if group_idx not in self._groups_sharing_offload_pool:
                continue
            num_prefix_blocks = self._num_prefix_blocks(
                group_idx, num_locally_computed_tokens
            )
            self._current_batch_allocated_block_ids.update(
                block.block_id
                for block in group_blocks[num_prefix_blocks:]
                if block.block_id != 0
            )

        if num_external_tokens == 0:
            if self._prestore and request.request_id in self._prefetches:
                # Admitted without a tier load (its hit moved to the GPU): its
                # prefetched rows are free again.
                self._acquire_step()
                self._prestore_release_request(request.request_id)
            return

        # prepare_load() below pins keys that get_num_new_matched_tokens()
        # already saw as HIT, so both must sit inside the same region.
        self._acquire_step()

        sync_load = request.request_id in self._current_batch_sync_loads

        num_cached_tokens = num_locally_computed_tokens + num_external_tokens
        partial_tail_boundary = req_status.partial_tail_boundary
        if partial_tail_boundary is not None:
            assert partial_tail_boundary == num_cached_tokens

        keys_to_load: list[OffloadKey] = []
        req_status.load_key_ranges.clear()
        dst_block_ids: list[int] = []
        # per group
        group_sizes: list[int] = []
        block_indices: list[int] = []
        for group_config, group_state in zip(
            self.config.kv_group_configs, req_status.group_states
        ):
            group_blocks = blocks.blocks[group_config.group_idx]
            tokens_per_block = group_config.tokens_per_block
            tokens_per_chunk = group_config.tokens_per_chunk
            offload_keys = group_state.offload_keys
            num_gpu_blocks = cdiv(num_cached_tokens, tokens_per_block)

            assert len(group_blocks) >= num_gpu_blocks
            # ``load_start_gpu_block_idx``: the index in ``group_blocks`` where the
            # load region begins -- a slice bound, not a count of computed blocks.
            # Scan from the computed boundary, not 0: sparse groups (Mamba,
            # SWA) legitimately hold non-null unhashed blocks below it.
            # Skip nulls (sentinel / out-of-retention padding).
            first_fresh_gpu_block_idx = cdiv(
                num_locally_computed_tokens, tokens_per_block
            )
            load_start_gpu_block_idx = num_gpu_blocks
            for i in range(first_fresh_gpu_block_idx, num_gpu_blocks):
                block = group_blocks[i]
                # Sync-load blocks are hashed at allocation: match by position.
                if not block.is_null and (sync_load or block.block_hash is None):
                    load_start_gpu_block_idx = i
                    break

            assert num_locally_computed_tokens % tokens_per_block == 0
            num_pending_gpu_blocks = num_gpu_blocks - load_start_gpu_block_idx

            if group_config.sliding_window_size_in_chunks is not None:
                assert (
                    num_pending_gpu_blocks
                    <= group_config.sliding_window_size_in_chunks
                    * self.config.blocks_per_chunk
                    + 1
                )

            num_chunks = cdiv(num_cached_tokens, tokens_per_chunk)
            if num_pending_gpu_blocks:
                start_chunk_idx = (
                    load_start_gpu_block_idx // self.config.blocks_per_chunk
                )
                end_chunk_idx = num_chunks - (partial_tail_boundary is not None)
                assert len(offload_keys) >= end_chunk_idx
                group_keys_to_load = offload_keys[start_chunk_idx:end_chunk_idx]
                if partial_tail_boundary is not None:
                    group_keys_to_load.append(
                        req_status.register_boundary_key(
                            group_config.group_idx, partial_tail_boundary
                        )
                    )
                keys_to_load.extend(group_keys_to_load)
                if issubclass(group_config.manager_cls, MambaManager):
                    req_status.load_key_ranges.extend(
                        (num_locally_computed_tokens, num_cached_tokens, key)
                        for key in group_keys_to_load
                    )
                else:
                    for chunk_idx, key in enumerate(
                        group_keys_to_load, start_chunk_idx
                    ):
                        range_start = max(
                            load_start_gpu_block_idx * tokens_per_block,
                            chunk_idx * tokens_per_chunk,
                        )
                        range_end = min(
                            num_cached_tokens, (chunk_idx + 1) * tokens_per_chunk
                        )
                        req_status.load_key_ranges.append((range_start, range_end, key))

            dst_block_ids.extend(
                block.block_id
                for block in group_blocks[load_start_gpu_block_idx:num_gpu_blocks]
            )
            group_sizes.append(num_pending_gpu_blocks)
            block_indices.append(load_start_gpu_block_idx)

        for handler in self._store_handlers.values():
            handler.on_load_scheduled(req_status, num_cached_tokens)

        src_spec = self.manager.prepare_load(keys_to_load, req_status.req_context)
        dst_spec = GPULoadStoreSpec(
            dst_block_ids, group_sizes=group_sizes, block_indices=block_indices
        )
        prefetch_ids: tuple[int, ...] = ()
        if self._prestore:
            prefetch_ids = self._prestore_consume(request, keys_to_load, sync_load)

        load_job_id = self._generate_job_id()
        self._current_batch_load_jobs[load_job_id] = TransferJob(
            req_id=request.request_id,
            src_spec=src_spec,
            dst_spec=dst_spec,
            sync=sync_load,
            prefetch_ids=prefetch_ids,
        )
        # a load can only be issued when no other jobs are pending.
        assert not req_status.transfer_jobs
        req_status.transfer_jobs.add(load_job_id)
        self._job_statuses[load_job_id] = TransferJobStatus(
            req_id=request.request_id,
            pending_count=self.config.num_workers,
            keys=tuple(dict.fromkeys(keys_to_load)),
            is_store=False,
            is_sync_load=sync_load,
        )

        # A sync load completes before this step's forward pass.
        if self._chunks_being_loaded is not None and not sync_load:
            self._chunks_being_loaded.update(keys_to_load)
        req_status.partial_tail_boundary = None

    def _update_req_states(self, scheduler_output: SchedulerOutput) -> None:
        """Update request states from the Scheduler's output."""
        # new_block_ids_end[req_id][i] = end of pre-existing block_ids for
        # the i-th sliding window group (before this step's extend).
        # Used to detect sliding window blocks that got re-allocated.
        new_block_ids_end: dict[str, tuple[int, ...]] = {}

        for req_id, block_id_groups, is_full_table in yield_req_data(scheduler_output):
            req_status = self._req_status[req_id]
            req_status.update_offload_keys()

            if is_full_table:
                for group_state in req_status.group_states:
                    group_state.block_ids.clear()

            if block_id_groups:
                if self._sliding_window_groups:
                    new_block_ids_end[req_id] = tuple(
                        len(req_status.group_states[config_group_idx].block_ids)
                        for config_group_idx in self._sliding_window_groups
                    )
                req_status.update_block_id_groups(block_id_groups)
                local_prefix_tokens = 0
                if is_full_table:
                    local_prefix_tokens = req_status.num_locally_computed_tokens
                    # Core can shorten or discard the hit after connector lookup.
                    # Replay instead moves the execution start without dropping FA.
                    if not req_status.req.replay_start:
                        local_prefix_tokens = min(
                            local_prefix_tokens, req_status.req.num_computed_tokens
                        )
                for group_idx, group_blocks in enumerate(block_id_groups):
                    if group_idx not in self._groups_sharing_offload_pool:
                        continue
                    num_prefix_blocks = self._num_prefix_blocks(
                        group_idx, local_prefix_tokens
                    )
                    self._current_batch_allocated_block_ids.update(
                        bid for bid in group_blocks[num_prefix_blocks:] if bid != 0
                    )

        for copy in scheduler_output.kv_cache_block_copies or ():
            self._current_batch_allocated_block_ids.add(copy.dst_block_id)

        # Zero out stale block_ids in sliding window groups' pending-store
        # positions. Only sliding window groups can have stale entries (blocks
        # freed by remove_skipped_blocks then reallocated). Only positions in
        # [first pending chunk * bsf, end) need checking, where the first
        # pending chunk is the lowest over the handlers and end is the
        # pre-extend length: earlier positions were already offloaded, later
        # ones are fresh allocations from this step.
        if self._sliding_window_groups and self._current_batch_allocated_block_ids:
            blocks_per_chunk = self.config.blocks_per_chunk
            for req_id, req_status in self._req_status.items():
                ends = new_block_ids_end.get(req_id)
                for i, config_group_idx in enumerate(self._sliding_window_groups):
                    group_state = req_status.group_states[config_group_idx]
                    first_live_idxs = (
                        handler.first_live_chunk_idx(req_status, config_group_idx)
                        for handler in self._store_handlers.values()
                    )
                    start = (
                        min(
                            (idx for idx in first_live_idxs if idx is not None),
                            default=0,
                        )
                        * blocks_per_chunk
                    )
                    end = ends[i] if ends is not None else len(group_state.block_ids)
                    for j in range(start, end):
                        if (
                            group_state.block_ids[j]
                            in self._current_batch_allocated_block_ids
                        ):
                            group_state.block_ids[j] = 0

    def _track_store_job(
        self,
        req_id: ReqId,
        keys: Collection[OffloadKey],
        *,
        trigger: StoreTrigger,
        fenced_block_ids: list[int] | None,
        deferred_fence_block_ids: list[int] | None,
    ) -> int:
        """Give a store job a job ID, track it, and return the ID."""
        job_status = TransferJobStatus(
            req_id=req_id,
            pending_count=self.config.num_workers,
            keys=tuple(dict.fromkeys(keys)),
            is_store=True,
            deferred_fence_block_ids=deferred_fence_block_ids,
            fenced_block_ids=fenced_block_ids,
            trigger=trigger,
        )
        job_id = self._generate_job_id()
        req_status = self._req_status[req_id]
        # a store can only be issued when no load is pending.
        if req_status.transfer_jobs:
            any_jid = next(iter(req_status.transfer_jobs))
            any_job = self._job_statuses[any_jid]
            assert any_job.is_store or any_job.is_sync_load
        req_status.transfer_jobs.add(job_id)

        # Watch sliding window blocks as they may get evicted
        # before the request finishes
        for bid in job_status.fenced_block_ids or ():
            self._block_id_to_pending_jobs.setdefault(bid, set()).add(job_id)

        self._job_statuses[job_id] = job_status
        logger.debug(
            "Request %s offloading %d chunks (job %d)",
            job_status.req_id,
            len(job_status.keys),
            job_id,
        )

        if req_status.req.is_finished():
            # Register non-sliding-window blocks for flush detection.
            for bid in job_status.deferred_fence_block_ids or ():
                self._block_id_to_pending_jobs.setdefault(bid, set()).add(job_id)
                if bid in self._current_batch_allocated_block_ids:
                    self._current_batch_jobs_to_flush.add(job_id)
        return job_id

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        # A step that scheduled nothing reaches build_connector_meta without
        # any earlier manager touch, so open the region here too.
        self._acquire_step()
        try:
            return self._build_connector_meta(scheduler_output)
        finally:
            # The step is over: hand the manager back.
            self._release_step()

    def _build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        # Every step reaches here, including the empty steps a held fence
        # keeps the engine taking when no request is left.
        if (
            self._reset_fence
            and time.monotonic() - self._reset_fence_since > _RESET_FENCE_WARN_S
        ):
            logger.warning_once(
                "KV offloading: workers have not reported %d jobs a cache "
                "reset flushed for over %d s",
                len(self._reset_fence),
                _RESET_FENCE_WARN_S,
            )
        self._update_req_states(scheduler_output)
        schedule_end_context = ScheduleEndContext(
            new_req_ids=[req.req_id for req in scheduler_output.scheduled_new_reqs],
            preempted_req_ids=scheduler_output.preempted_req_ids or (),
        )

        # Flush jobs for preempted requests.
        for req_id in scheduler_output.preempted_req_ids or ():
            req_status = self._req_status.get(req_id)
            if req_status is None:
                continue
            # A cache reset can preempt and reload a request in the same step.
            # These new loads have not been submitted to the worker yet.
            jobs_to_flush = (
                req_status.transfer_jobs - self._current_batch_load_jobs.keys()
            )
            if not jobs_to_flush:
                continue
            any_jid = next(iter(jobs_to_flush))
            any_job = self._job_statuses[any_jid]
            assert any_job.is_store or any_job.is_sync_load
            self._current_batch_jobs_to_flush.update(jobs_to_flush)

        # Flush jobs that contain re-allocated blocks.
        if (
            self._block_id_to_pending_jobs
            and not self._block_id_to_pending_jobs.keys().isdisjoint(
                self._current_batch_allocated_block_ids
            )
        ):
            self._current_batch_jobs_to_flush.update(
                jid
                for bid in self._current_batch_allocated_block_ids
                if bid in self._block_id_to_pending_jobs
                for jid in self._block_id_to_pending_jobs[bid]
            )

        store_jobs: dict[int, TransferJob] = {}
        if self._offloading_enabled and self.access_mode.can_write:
            # Chunks skipped while offloading was off are still offered:
            # stored indices have not moved. A manager that cannot write is
            # offered no chunks, so it issues no store, and no GPU block is
            # fenced for a transfer that would never happen.
            for handler in self._store_handlers.values():
                sink = _StoreJobSink(self, handler.trigger)
                handler.build_store_jobs(scheduler_output, self._req_status, sink)
                store_jobs |= sink.jobs
        demote_jobs: set[int] = set()
        if self._exclusive:
            if self._offloading_enabled and self.access_mode.can_write:
                # After every lookup/prepare_load of the step, as for stores.
                demote_jobs = self._build_demote_jobs(store_jobs)
            else:
                self._evicted_blocks.clear()
                self._evicted_keys.clear()
                self._evicted_prot_keys.clear()
            self._maybe_log_tier()
        if self._prestore:
            self._prestore_expire()
        meta = OffloadingConnectorMetadata(
            load_jobs=self._current_batch_load_jobs,
            store_jobs=store_jobs,
            jobs_to_flush=self._current_batch_jobs_to_flush,
            offloading_enabled=self._offloading_enabled,
            demote_jobs=demote_jobs,
            prestore=self._prestore,
            prefetch_jobs=self._current_batch_prefetch_jobs,
            prefetch_releases=self._current_batch_prefetch_releases,
        )
        if self._prestore:
            self._current_batch_prefetch_jobs = {}
            self._current_batch_prefetch_releases = set()
            self._current_batch_prestore_tokens = 0
            self._current_batch_pf_rows = 0
            self._prestore_step += 1
            self._prestore_maybe_log()

        # All prepare_store calls for finished requests have been issued.
        # Signal on_request_finished and clean up state where possible.
        for req_id in scheduler_output.finished_req_ids or ():
            req_status = self._req_status.get(req_id)
            if req_status is None:
                continue
            req_status.finished_signaled = True
            self.manager.on_request_finished(req_status.req_context)
            if not req_status.transfer_jobs:
                self._remove_request(req_id)
        self._current_batch_load_jobs = {}
        self._current_batch_sync_loads = set()
        self._current_batch_sync_load_bytes = 0
        self._current_batch_jobs_to_flush = set()
        self._current_batch_allocated_block_ids = set()

        # Last manager call of the step, after every prepare_store and
        # on_request_finished above. on_schedule_end is documented as running at
        # the end of the step, and callers rely on that to bound the step's
        # exclusive access to the manager.
        self.manager.on_schedule_end(schedule_end_context)
        return meta

    def has_pending_push_work(self) -> bool:
        """Whether the engine must keep stepping.

        While True, build_connector_meta() and update_connector_output()
        continue to be called even when no requests are scheduled.

        Must use a short region, never the step-scoped one. The engine asks this
        before schedule() and returns early when the answer is False, so a
        step-scoped acquire here would never reach build_connector_meta's
        release and would hold the manager for good -- which is precisely the
        state an idle engine settles into.

        A cache reset fence also keeps it stepping: the flush must reach the
        workers and their reports come back before on_reset_flushed().
        """
        if self._job_statuses or self._reset_fence or self._demote_jobs:
            return True
        with self._manager_locked():
            return self.manager.has_pending_work()

    def update_connector_output(self, connector_output: KVConnectorOutput):
        """Update KVConnector state from worker-side connectors output.

        Args:
            connector_output (KVConnectorOutput): the worker-side
                connectors output.

        """
        with self._manager_locked():
            self._update_connector_output(connector_output)

    def _update_connector_output(self, connector_output: KVConnectorOutput):
        meta = connector_output.kv_connector_worker_meta
        if not isinstance(meta, OffloadingWorkerMetadata):
            assert meta is None
            meta = OffloadingWorkerMetadata()
        if not self._offloading_enabled and meta.ready_ranks:
            self._ready_ranks |= meta.ready_ranks
            if len(self._ready_ranks) >= self.config.num_workers:
                self._offloading_enabled = True
                logger.info(
                    "KV offloading enabled: all %d workers ready",
                    self.config.num_workers,
                )
        if not meta.transfer_stats.is_empty():
            transfer_stats = OffloadingConnectorStats()
            if not meta.transfer_stats.load.is_empty():
                transfer_stats.increase_counter(
                    _TransferMetricName.LOAD_BYTES,
                    meta.transfer_stats.load.bytes,
                )
                transfer_stats.increase_counter(
                    _TransferMetricName.LOAD_TIME,
                    meta.transfer_stats.load.time,
                )
                for size in meta.transfer_stats.load.sizes:
                    transfer_stats.observe_histogram(
                        _TransferMetricName.LOAD_SIZE, size
                    )
            if not meta.transfer_stats.store.is_empty():
                transfer_stats.increase_counter(
                    _TransferMetricName.STORE_BYTES,
                    meta.transfer_stats.store.bytes,
                )
                transfer_stats.increase_counter(
                    _TransferMetricName.STORE_TIME,
                    meta.transfer_stats.store.time,
                )
                for size in meta.transfer_stats.store.sizes:
                    transfer_stats.observe_histogram(
                        _TransferMetricName.STORE_SIZE, size
                    )
            self._connector_stats.aggregate(transfer_stats)

        for job_id, count in meta.completed_jobs.items():
            assert count > 0
            if job_id < self._stale_job_threshold:
                if job_id in self._reset_fence:
                    self._reset_fence[job_id] -= count
                    if self._reset_fence[job_id] <= 0:
                        del self._reset_fence[job_id]
                        if not self._reset_fence:
                            self.manager.on_reset_flushed()
                            logger.info(
                                "KV offloading: workers reported every job "
                                "the cache reset flushed"
                            )
                logger.debug(
                    "Skipping stale completed job %d (pre-reset counter: %d)",
                    job_id,
                    self._stale_job_threshold,
                )
                continue
            demote_job = self._demote_jobs.get(job_id)
            if demote_job is not None:
                self._complete_demote_job(
                    job_id, demote_job, count, job_id in meta.failed_jobs
                )
                continue
            job_status = self._job_statuses[job_id]
            if job_id in meta.failed_jobs:
                job_status.failed = True
            job_status.pending_count -= count
            if job_status.pending_count > 0:
                continue
            assert job_status.pending_count == 0

            req_status = self._req_status[job_status.req_id]
            if job_status.is_store:
                if job_status.failed:
                    logger.warning(
                        "KV offload store job %d failed; dropping %d chunk(s) "
                        "from the CPU cache rather than publishing them.",
                        job_id,
                        len(job_status.keys),
                    )
                assert job_status.trigger is not None
                self.manager.complete_store(
                    job_status.keys,
                    req_status.req_context,
                    trigger=job_status.trigger,
                    success=not job_status.failed,
                )
            else:
                if job_status.failed:
                    logger.warning(
                        "KV offload load job %d failed; request %s will not "
                        "load from the offloaded cache again.",
                        job_id,
                        job_status.req_id,
                    )
                    req_status.load_failed = True
                self.manager.complete_load(job_status.keys, req_status.req_context)
                if self._lookup_debug is not None:
                    from vllm.distributed.kv_transfer.kv_connector.v1.offloading import (  # noqa: E501
                        lookup_debug,
                    )

                    self._lookup_debug.note(
                        job_status.keys, lookup_debug.PROM, time.time()
                    )
                if self._chunks_being_loaded:
                    self._chunks_being_loaded.difference_update(job_status.keys)
            if self._block_id_to_pending_jobs:
                # Sliding window blocks are tracked from store creation
                # and must be cleaned up unconditionally.
                self._remove_pending_job(job_id, job_status.fenced_block_ids)
                # Non-sliding-window blocks are only tracked after
                # request_finished, so only clean up for finished requests.
                if req_status.req.is_finished():
                    self._remove_pending_job(
                        job_id, job_status.deferred_fence_block_ids
                    )

            del self._job_statuses[job_id]
            req_status.transfer_jobs.remove(job_id)
            if req_status.finished_signaled and not req_status.transfer_jobs:
                self._remove_request(job_status.req_id)

    def get_stats(self) -> OffloadingConnectorStats | None:
        stats: OffloadingConnectorStats | None = None
        if not self._connector_stats.is_empty():
            stats = self._connector_stats
            self._connector_stats = OffloadingConnectorStats()

        with self._manager_locked():
            manager_stats = self.manager.get_stats()
        if manager_stats is not None:
            if stats is None:
                stats = manager_stats
            else:
                stats.aggregate(manager_stats)

        if not self._info_sent:
            if stats is None:
                stats = OffloadingConnectorStats()
            # Sent even when the manager reports no facts, so that the metric
            # exists whenever offloading runs.
            stats.set_info(self.manager.config_info())
            self._info_sent = True

        return stats

    def request_finished(
        self,
        request: Request,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Called when a request has finished, before its blocks are freed.

        Returns:
            True if the request is being saved/sent asynchronously and blocks
            should not be freed until the request_id is returned from
            get_finished().
            Optional KVTransferParams to be included in the request outputs
            returned by the engine.

        """
        req_status = self._req_status.get(request.request_id)
        req_context = (
            req_status.req_context
            if req_status is not None
            else _create_req_context(request, self)
        )
        # Freeze at logical completion, independent of deferred tier callbacks.
        req_context.set_state(
            _RequestTokens(
                request.num_computed_tokens,
                request.num_in_flight_tokens,
                request.num_prompt_tokens,
                request.num_tokens,
            )
        )

        if req_status is None:
            # Untracked request (offloading never started): no in-flight jobs,
            # nothing was deferred, so finalize immediately.
            with self._manager_locked():
                self.manager.on_new_request(req_context)
                self.manager.on_request_finished(req_context)
            return False, None

        self._maybe_observe_lookup_async_delay(req_status)
        if self._prestore and request.request_id in self._prefetches:
            with self._manager_locked():
                self._prestore_release_request(request.request_id)

        # Update offload keys with final block hash so the store handlers can
        # create store jobs for the last block(s) on the next schedule step.
        req_status.update_offload_keys()
        if self._evict_tags:
            self._tag_request_blocks(req_status)

        # Keep req_status alive: the store handlers process finished_req_ids
        # on the next step, and the cleanup follows their store jobs.
        # Register deferred fences so future block reuse triggers a flush via
        # _block_id_to_pending_jobs.
        for job_id in req_status.transfer_jobs:
            job_status = self._job_statuses[job_id]
            for bid in job_status.deferred_fence_block_ids or ():
                self._block_id_to_pending_jobs.setdefault(bid, set()).add(job_id)

        return False, None

    def _tag_request_blocks(self, req_status: RequestOffloadState) -> None:
        """glm53/kvevict: tag the request's GPU blocks with its class; the last
        request to release a block decides the segment it is demoted into."""
        protected = bool(req_status.evict_prot)
        for group_state in req_status.group_states:
            if protected:
                self._prot_keys.update(group_state.offload_keys)
            else:
                self._prot_keys.difference_update(group_state.offload_keys)
        self._evict_stats["req_prot" if protected else "req_prob"] += 1

    def take_events(self) -> Iterable[KVCacheEvent]:
        """Drain pending KV cache events.

        Complete metadata is available only when self-describing KV events
        are enabled, and only for full-attention groups. Other shapes retain
        the previous placeholder payload so consumers can ignore them.

        Yields:
            `BlockStored` or `BlockRemoved` events corresponding to
            the underlying `OffloadingEvent` stream.

        """
        # Drain the manager eagerly, inside the region. manager.take_events() is
        # itself a generator whose backing list is cleared once exhausted, so
        # iterating it lazily would both hold the manager for as long as the
        # consumer takes and let a concurrent writer append events that the
        # clear then discards unpublished.
        with self._manager_locked():
            manager_events = list(self.manager.take_events())
        # Still a generator, so callers testing the result for truthiness keep
        # seeing a non-empty object the way they do today.
        yield from self._events_tracker.take_events(manager_events)

    def reset_cache(self) -> None:
        """Reset the offloading manager cache, evicting all stored chunks."""
        # reset_cache cannot be called in the middle of a schedule step.
        # _current_batch_jobs_to_flush may still hold a previous reset's flush
        # set if no step ran since; the new ids are merged into it.
        assert not self._current_batch_load_jobs
        assert not self._current_batch_sync_loads
        assert not self._current_batch_allocated_block_ids

        # Held for the whole reset. manager.reset_cache() drains tiers by
        # polling them itself, so a tier-poll thread locked out here loses
        # nothing; it simply skips rounds until the reset completes.
        with self._manager_locked():
            self._reset_cache()

    def _reset_cache(self) -> None:
        # Flush all in-flight jobs
        self._current_batch_jobs_to_flush.update(self._job_statuses.keys())
        # Exclusive tier: in-flight demotions join the reset fence.
        self._evicted_blocks.clear()
        self._evicted_keys.clear()
        self._evicted_prot_keys.clear()
        self._prot_keys.clear()
        if self._demote_jobs:
            self._current_batch_jobs_to_flush.update(self._demote_jobs.keys())
            self._reset_fence.update(
                (job_id, job.pending_count) for job_id, job in self._demote_jobs.items()
            )
            self._reset_fence_since = time.monotonic()
            self._demote_jobs.clear()

        for req_id, status in list(self._req_status.items()):
            if status.req.is_finished():
                if not status.finished_signaled:
                    self.manager.on_request_finished(status.req_context)
                self._remove_request(req_id)

        # glm53/prestore: the reset drops every chunk (and its pins); the
        # workers free the prefetches' staging rows.
        for prefetches in self._prefetches.values():
            for pf in prefetches:
                self._current_batch_prefetch_releases.add(pf.pf_id)
        self._prefetches.clear()
        self._pf_rows_outstanding = 0

        # Reset offloading manager cache
        self.manager.reset_cache()

        for status in self._req_status.values():
            status.transfer_jobs.clear()
            status.partial_tail_boundary = None

        # Discard jobs and save job_counter to be able to discard worker responses
        self._stale_job_threshold = self._job_counter
        if self._job_statuses:
            self._reset_fence.update(
                (job_id, job.pending_count)
                for job_id, job in self._job_statuses.items()
            )
            self._reset_fence_since = time.monotonic()
            logger.info(
                "KV offloading: waiting for workers to report %d jobs "
                "flushed by the cache reset",
                len(self._reset_fence),
            )
        elif not self._reset_fence:
            self.manager.on_reset_flushed()
        self._job_statuses.clear()
        self._block_id_to_pending_jobs.clear()
        for handler in self._store_handlers.values():
            handler.reset()

        # The manager pool is empty; pending event payloads and announced
        # reference counts are stale.
        self._events_tracker.reset()

        # Note: _current_batch_jobs_to_flush is intentionally NOT cleared.
        # The load flush IDs collected above must be delivered to workers.
        if self._chunks_being_loaded is not None:
            self._chunks_being_loaded.clear()

    def shutdown(self) -> None:
        self.manager.shutdown()
