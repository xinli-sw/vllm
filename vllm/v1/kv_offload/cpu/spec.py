# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from typing import Any

from typing_extensions import override

from vllm.distributed.device_communicators.shm_broadcast import check_shm_free_space
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    OffloadingCounterMetadata,
    OffloadingGaugeMetadata,
    OffloadingHistogramMetadata,
    OffloadingManager,
    OffloadingMetricMetadata,
    OffloadingSpec,
    OffloadingWorker,
)
from vllm.v1.kv_offload.config import OffloadingConfig
from vllm.v1.kv_offload.cpu.common import CPUOffloadingInfo, CPUOffloadingMetrics
from vllm.v1.kv_offload.cpu.gpu_worker import CPUOffloadingWorker
from vllm.v1.kv_offload.cpu.lend import (
    RemoteChunkTransport,
    parse_lend_config,
    remote_rows_per_peer,
)
from vllm.v1.kv_offload.cpu.lend_staging import LendStagingConfig
from vllm.v1.kv_offload.cpu.manager import (
    CPUOffloadingManager,
    ExclusiveCPUOffloadingManager,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import (
    REGION_SEGMENTS,
    AnonymousOffloadRegion,
    SharedOffloadRegion,
)

logger = init_logger(__name__)


def _all_workers_barrier() -> None:
    """Block until every worker rank has reached this point (gloo cpu group).

    A superset of the node-local mmap openers suffices: once the barrier
    releases, every worker sharing the region file has mapped it."""
    from vllm.distributed.parallel_state import (
        get_inner_dp_world_group,
        get_world_group,
    )

    try:
        group = get_inner_dp_world_group()
    except AssertionError:
        group = get_world_group()
    group.barrier()


class CPUOffloadingSpec(OffloadingSpec):
    BLOCK_SIZE_ALIGNMENT = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    SHARED_REGION_PER_RANK = True

    @classmethod
    def build_metric_definitions(
        cls, extra_config: dict[str, Any]
    ) -> dict[str, OffloadingMetricMetadata]:
        definitions: dict[str, OffloadingMetricMetadata] = {
            CPUOffloadingMetrics.CPU_CACHE_USAGE_PERC: OffloadingGaugeMetadata(
                documentation=(
                    "Fraction of CPU KV-cache space currently pinned by active "
                    "transfers (0.0 = idle, 1.0 = saturated). Sustained high "
                    "values indicate transfers (stores or promotions) may be "
                    "dropped due to insufficient capacity."
                ),
            ),
            CPUOffloadingMetrics.CPU_CACHE_WRITE_USAGE_PERC: OffloadingGaugeMetadata(
                documentation=(
                    "Fraction of CPU KV-cache space currently pinned by "
                    "in-flight stores that have not yet "
                    "completed (0.0 = idle, 1.0 = saturated)."
                ),
            ),
            CPUOffloadingMetrics.CPU_CACHE_READ_USAGE_PERC: OffloadingGaugeMetadata(
                documentation=(
                    "Fraction of CPU KV-cache space currently pinned by "
                    "in-flight loads that have not yet "
                    "completed (0.0 = idle, 1.0 = saturated)."
                ),
            ),
            CPUOffloadingMetrics.CPU_ALLOCATION_SIZE: OffloadingHistogramMetadata(
                documentation=(
                    "Histogram of the number of CPU chunks requested by each "
                    "KV offload prepare_store call."
                ),
                buckets=(1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144),
            ),
        }
        store_threshold = int(extra_config.get("store_threshold", 0))
        if store_threshold >= 2:
            definitions[CPUOffloadingMetrics.STORES_SKIPPED] = (
                OffloadingCounterMetadata(
                    documentation=(
                        "Number of KV offload stores skipped because the reuse "
                        "threshold was not reached."
                    ),
                )
            )
        return definitions

    def __init__(self, config: OffloadingConfig):
        super().__init__(config)

        # Pre-fault and pin the region in the background; the engine serves
        # without offloading until every worker is ready.
        self.async_init = bool(self.extra_config.get("async_init", False))
        if self.async_init and not current_platform.is_cuda():
            # Pinning would race graph capture without a capture-mode guard.
            logger.warning("async_init needs CUDA; setting the CPU tier up now")
            self.async_init = False
        # Pause between background pin calls, as a multiple of each call's time.
        self.async_init_pin_pace = float(
            self.extra_config.get("async_init_pin_pace", 2.0)
        )
        if not 0 <= self.async_init_pin_pace < float("inf"):
            raise ValueError("async_init_pin_pace must be a finite number >= 0")

        cpu_bytes_to_use = self.extra_config.get("cpu_bytes_to_use")
        if not cpu_bytes_to_use:
            raise Exception(
                "cpu_bytes_to_use must be specified in kv_connector_extra_config"
            )

        world_size = config.parallel.world_size
        self.num_chunks = 0
        self.kv_bytes_per_chunk = 0
        self.cpu_page_size_per_worker = 0
        self.replicated_layout = config.replicated_layout and self._uses_shared_region()
        if config.worker_kv_bytes_per_block > 0 and world_size > 0:
            num_copies = 1 if self.replicated_layout else world_size
            kv_bytes_per_block = config.worker_kv_bytes_per_block * num_copies
            kv_bytes_per_chunk = kv_bytes_per_block * self.blocks_per_chunk

            # calculate cpu_page_size_per_worker
            self.cpu_page_size_per_worker = kv_bytes_per_chunk // num_copies

            # calculate num_chunks
            aligned_kv_bytes_per_chunk = round_up(
                kv_bytes_per_chunk, self.BLOCK_SIZE_ALIGNMENT
            )
            shared_row_chunks = int(cpu_bytes_to_use) // aligned_kv_bytes_per_chunk
            if (
                self.SHARED_REGION_PER_RANK
                and self._uses_shared_region()
                and not self.replicated_layout
            ):
                aligned_kv_bytes_per_chunk = world_size * round_up(
                    self.cpu_page_size_per_worker, self.BLOCK_SIZE_ALIGNMENT
                )
            self.num_chunks = int(cpu_bytes_to_use) // aligned_kv_bytes_per_chunk
            if self.num_chunks < shared_row_chunks and config.parallel.rank == 0:
                logger.info(
                    "Per-rank CPU offload regions page-align each rank's slot: "
                    "%d chunks fit in cpu_bytes_to_use, %d fewer than with one "
                    "shared row per chunk.",
                    self.num_chunks,
                    shared_row_chunks - self.num_chunks,
                )

            # Expose aligned_kv_bytes_per_chunk as
            # kv_bytes_per_chunk. Note that this might contain
            # some padding. i.e. each offloaded chunk is of the form,
            # |--- W0-C0---|---- W1-C0---| ... |---- Wn-C0---| *** maybe-pad *** |
            # or |--- C0 (single copy) ---| *** maybe-pad *** |
            self.kv_bytes_per_chunk = aligned_kv_bytes_per_chunk

        # Lend: chunk ids past the local region live in lenders' host memory
        # (kv_connector_extra_config "lend": {"peers": [{"addr", "offset",
        # "bytes"}]}); see vllm/v1/kv_offload/cpu/lend.py.
        self.lend_peers = parse_lend_config(self.extra_config.get("lend"))
        self.num_local_chunks = self.num_chunks
        self.num_remote_chunks = 0
        self.lend_row_bytes = 0
        self.lend_staging_rows = 0
        self.lend_staging_config = LendStagingConfig.from_lend_config(
            self.extra_config.get("lend")
        )
        if self.lend_peers:
            if self.replicated_layout or self.blocks_per_chunk != 1:
                raise ValueError(
                    "lend needs per-rank (non-replicated) regions and blocks_per_chunk 1"
                )
            self.lend_row_bytes = round_up(
                self.cpu_page_size_per_worker, self.BLOCK_SIZE_ALIGNMENT
            )
            self.num_remote_chunks = sum(
                remote_rows_per_peer(peer, world_size, self.lend_row_bytes)
                for peer in self.lend_peers
            )
            self.num_chunks = self.num_local_chunks + self.num_remote_chunks
            # Host staging rows per worker for the remote hop (extra host memory,
            # on top of cpu_bytes_to_use): a job's remote chunks need one row
            # each while in flight (a restore and the demotions it causes).
            lend_cfg = self.extra_config.get("lend")
            staging_bytes = int(
                (lend_cfg.get("staging_bytes") if isinstance(lend_cfg, dict) else None)
                or 8 * 2**30
            )
            self.lend_staging_rows = max(1, staging_bytes // self.lend_row_bytes)
            logger.info(
                "Lend: %d local + %d remote CPU chunks from %d lender(s), %d host "
                "staging rows per worker (%.2f GiB); staging %s",
                self.num_local_chunks,
                self.num_remote_chunks,
                len(self.lend_peers),
                self.lend_staging_rows,
                self.lend_staging_rows * self.lend_row_bytes / 2**30,
                self.lend_staging_config,
            )

        self.cpu_info = CPUOffloadingInfo.from_config(
            config, self.num_chunks, self.kv_bytes_per_chunk
        )

        # scheduler-side
        self._manager: OffloadingManager | None = None

        # worker-side
        self._worker: CPUOffloadingWorker | None = None

        self.eviction_policy: str = self.extra_config.get("eviction_policy", "lru")
        self.cache_policy_module_path: str | None = self.extra_config.get(
            "cache_policy_module_path"
        )
        # Exclusive host tier: chunks enter on GPU prefix-cache eviction
        # (demotion) instead of on compute, and promoted chunks go cold.
        self.exclusive: bool = bool(self.extra_config.get("exclusive", False))
        # glm53/kvevict: VLLM_GLM53_EVICT=slru selects the segmented LRU for the
        # host tier (default off: the configured policy, LRU unless set).
        evict_env = os.environ.get("VLLM_GLM53_EVICT", "").strip().lower()
        if evict_env == "slru":
            self.eviction_policy = "slru"
            self.cache_policy_module_path = None
        elif evict_env not in ("", "0", "off", "lru"):
            raise ValueError(f"VLLM_GLM53_EVICT must be slru or off, not {evict_env}")
        # "host_memory": "anonymous" backs per-rank (non-replicated) regions with
        # anonymous memory instead of /dev/shm files, so the tier can exceed the
        # /dev/shm tmpfs size. Default "shm".
        host_memory = str(self.extra_config.get("host_memory", "shm"))
        if host_memory not in ("shm", "anonymous"):
            raise ValueError(f"host_memory must be shm or anonymous, not {host_memory}")
        self.anonymous_host_memory: bool = host_memory == "anonymous"
        if self.exclusive and self.blocks_per_chunk != 1:
            raise ValueError("exclusive CPU offloading needs blocks_per_chunk 1")

    @classmethod
    @override
    def config_info_keys(cls, extra_config: dict[str, Any]) -> tuple[str, ...]:
        """Return the label names CPUOffloadingManager.config_info() fills."""
        return CPUOffloadingInfo.config_info_keys()

    @override
    def get_manager(self) -> OffloadingManager:
        if not self._manager:
            # store_threshold: how many times a chunk must be offered for
            # storage before it is eligible for CPU offloading.  Values < 2
            # disable filtering (a threshold of 1 equals no filter; 0 is the
            # default).
            store_threshold = int(self.extra_config.get("store_threshold", 0))

            # Maximum entries in the internal tracker's LRU table.
            max_tracker_size = int(self.extra_config.get("max_tracker_size", 64_000))

            manager_cls: type[CPUOffloadingManager] = CPUOffloadingManager
            if self.exclusive:
                # The exclusive tier reorders the policy on demotion/promotion
                # (touch / deprioritize): LRU, or SLRU (glm53/kvevict).
                if (
                    self.eviction_policy not in ("lru", "slru")
                    or self.cache_policy_module_path
                ):
                    raise ValueError(
                        "exclusive CPU offloading needs eviction_policy lru or slru"
                    )
                if store_threshold >= 2:
                    raise ValueError("exclusive CPU offloading takes no store_threshold")
                manager_cls = ExclusiveCPUOffloadingManager

            self._manager = manager_cls(
                num_chunks=self.num_chunks,
                cache_policy=self.eviction_policy,
                cache_policy_module_path=self.cache_policy_module_path,
                enable_events=self.kv_events_config.enable_kv_cache_events,
                store_threshold=store_threshold,
                max_tracker_size=max_tracker_size,
                info=self.cpu_info,
            )
        return self._manager

    def _uses_shared_region(self) -> bool:
        """Whether the worker CPU buffer is the shared mmap region (vs a private
        per-rank tensor); replicated-layout dedup is gated on this being True."""
        return (
            current_platform.is_cuda_alike() and not current_platform.is_rocm()
        ) or current_platform.is_xpu()

    def create_worker(self, kv_caches: CanonicalKVCaches) -> CPUOffloadingWorker:
        mmap_region: SharedOffloadRegion | None = None
        prefault_shard: tuple[int, int] | None = None
        # num_chunks == 0 would size the region to zero bytes, which cannot be
        # mmap'd; fall back to the tensor path (empty tensors) as before.
        num_local_chunks = self.num_local_chunks
        # The region holds the local chunks plus the lend staging rows.
        region_chunks = num_local_chunks + self.lend_staging_rows
        if self.lend_peers and (self.replicated_layout or not self._uses_shared_region()):
            raise ValueError("lend needs per-rank host regions (non-replicated layout)")
        if self._uses_shared_region() and region_chunks > 0:
            # Replicated layout shares one region. Otherwise workers use
            # independent regions keyed by their logical rank.
            engine_id = self.config.engine_id
            row_bytes = self.kv_bytes_per_chunk
            world_size = self.config.parallel.world_size
            worker_index = self.config.parallel.rank
            if self.replicated_layout:
                prefault_shard = (worker_index, world_size)
            else:
                engine_id += f"_{worker_index}"
                row_bytes = round_up(
                    self.cpu_page_size_per_worker, self.BLOCK_SIZE_ALIGNMENT
                )
                if not self.anonymous_host_memory:
                    # Every rank checks its node's aggregate before any
                    # pre-faults.
                    try:
                        check_shm_free_space(
                            region_chunks
                            * row_bytes
                            * self.config.parallel.local_world_size,
                            allocation_name="CPU KV offload regions in /dev/shm",
                        )
                    finally:
                        _all_workers_barrier()

            if self.anonymous_host_memory and not self.replicated_layout:
                # Per-rank region in anonymous memory: not bounded by /dev/shm.
                mmap_region = AnonymousOffloadRegion(
                    engine_id=engine_id,
                    num_chunks=region_chunks,
                    rank=0,
                    kv_bytes_per_chunk=row_bytes,
                    cpu_page_size=self.cpu_page_size_per_worker,
                    populate=not self.async_init,
                )
            else:
                mmap_region = SharedOffloadRegion(
                    engine_id=engine_id,
                    num_chunks=region_chunks,
                    rank=0,
                    kv_bytes_per_chunk=row_bytes,
                    cpu_page_size=self.cpu_page_size_per_worker,
                    barrier=_all_workers_barrier if self.replicated_layout else None,
                    num_segments=REGION_SEGMENTS,
                    private=not self.replicated_layout,
                    populate_shard=None if self.async_init else prefault_shard,
                    populate=not self.async_init,
                )
        remote = None
        if self.lend_peers:
            assert mmap_region is not None
            region = mmap_region

            def remote() -> RemoteChunkTransport:
                # Called by the worker once the region is pinned.
                return self._create_lend_transport(kv_caches, region, num_local_chunks)

        try:
            return CPUOffloadingWorker(
                kv_caches=kv_caches,
                blocks_per_chunk=self.blocks_per_chunk,
                num_cpu_chunks=num_local_chunks,
                remote=remote,
                num_staging_rows=self.lend_staging_rows,
                lend_config=self.lend_staging_config,
                lend_name=f"lend w{self.config.parallel.rank}",
                mmap_region=mmap_region,
                defer_host_setup=self.async_init,
                prefault_shard=prefault_shard,
                pin_pace=self.async_init_pin_pace,
            )
        except Exception:
            if mmap_region is not None:
                mmap_region.cleanup()
            raise

    def _create_lend_transport(
        self,
        kv_caches: CanonicalKVCaches,
        mmap_region: SharedOffloadRegion,
        num_local_chunks: int,
    ):
        """NIXL transport for this worker's slot of the remote (lent) chunks.

        A remote row mirrors the worker's local row (the canonical tensors'
        pages one after the other), so a staging row of the host region moves
        to or from a lender row as one contiguous block of used_bytes."""
        used_bytes = 0
        for t in kv_caches.tensors:
            used_bytes += t.page_size_bytes * self.blocks_per_chunk
        assert used_bytes <= self.lend_row_bytes
        staging_base = (
            mmap_region.base_tensor.data_ptr() + num_local_chunks * self.lend_row_bytes
        )
        return RemoteChunkTransport(
            self.lend_peers,
            rank=self.config.parallel.rank,
            world_size=self.config.parallel.world_size,
            row_bytes=self.lend_row_bytes,
            used_bytes=used_bytes,
            staging_base=staging_base,
            num_staging_rows=self.lend_staging_rows,
            name_prefix=f"lend-{self.config.engine_id}",
        )

    @override
    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if not self._worker:
            if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
                raise Exception(
                    "CPU Offloading is currently only supported on CUDA-alike "
                    "and XPU GPUs"
                )
            self._worker = self.create_worker(kv_caches)

        assert self._worker is not None
        return self._worker
