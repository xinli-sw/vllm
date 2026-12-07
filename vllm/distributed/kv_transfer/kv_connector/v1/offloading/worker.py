# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import time
from collections import defaultdict

import numpy as np
from dataclasses import replace

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    derive_canonical_mappings,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
)
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    group_kernel_blocks,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingSpec,
    OffloadingWorker,
)
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

logger = init_logger(__name__)


class OffloadingConnectorWorker:
    """Implementation of Worker side methods."""

    def __init__(
        self,
        spec: OffloadingSpec,
        vllm_config: "VllmConfig",
        kv_cache_config: KVCacheConfig,
    ):
        self.spec = spec
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.worker: OffloadingWorker | None = None
        # Non-writers still ack: pending_count waits for world_size per job.
        self._is_store_writer = (
            not self.spec.replicated_layout
            or self.spec.config.canonical_layout
            or self.spec.config.parallel.rank == 0
        )

        # job_id -> req_id for in-flight loads (None for sync loads).
        self._load_jobs: dict[int, ReqId | None] = {}
        self._failed_recving: set[ReqId] = set()
        self._unsubmitted_store_jobs: list[
            tuple[int, GPULoadStoreSpec, LoadStoreSpec]
        ] = []
        self._connector_worker_meta = OffloadingWorkerMetadata()
        # Under async_init, report readiness once.
        self._report_ready = self.spec.async_init
        # glm53/prestore D8: same-step loads copied layer by layer, each layer's
        # kernels waiting only for their own layer (VLLM_PRESTORE_LAYERED=1).
        self._layered_enabled = os.environ.get(
            "VLLM_PRESTORE_LAYERED", "0"
        ).strip().lower() not in ("", "0", "false", "off")
        # Per offloaded group: the model layer index of each canonical ref.
        self._ref_layers: list[list[int]] | None = None
        # Layered same-step load jobs of the step being run.
        self._layered_jobs: set[int] = set()
        # glm53/d8fix engagement: layered steps vs per-layer waits (30 s INFO line).
        self._d8_steps = 0
        self._d8_waits = 0
        self._d8_layers: set[int] = set()
        self._d8_log_t = time.monotonic()
        # glm53/prestore graceful path: GPU blocks of same-step loads whose lent
        # chunks could not be read (reported via get_block_ids_with_load_errors,
        # recomputed by the scheduler), and those jobs (reported as failed).
        self._load_error_blocks: set[int] = set()
        self._failed_sync_jobs: set[int] = set()

    def _init_worker(self, kv_caches: CanonicalKVCaches) -> None:
        self._kv_caches = kv_caches
        self.worker = self.spec.get_worker(kv_caches)
        self.worker.start_deferred_setup()

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        kv_cache_config = self.kv_cache_config
        selected_group_ids = get_offloading_group_ids(kv_cache_config)
        selected_groups = tuple(
            kv_cache_config.kv_cache_groups[group_id] for group_id in selected_group_ids
        )
        mappings = derive_canonical_mappings(
            self.vllm_config, kv_cache_config, kv_caches
        )

        # layer_name -> (num_blocks, page_size_bytes) tensor
        tensors_per_block: dict[str, tuple[torch.Tensor, ...]] = {}
        # layer_name -> size of (un-padded) page in bytes
        unpadded_page_size_bytes: dict[str, int] = {}
        # layer_name -> size of page in bytes
        page_size_bytes: dict[str, int] = {}
        for kv_cache_group in selected_groups:
            assert not kv_cache_group.host_resident
            num_blocks = kv_cache_config.num_blocks
            per_layer_specs = kv_cache_group.kv_cache_specs
            for layer_name, layer_kv_cache_spec in per_layer_specs.items():
                ref = group_kernel_blocks(kv_caches[layer_name], num_blocks)
                page = layer_kv_cache_spec.page_size_bytes
                # A padded page split into kernel blocks spreads its padding
                # over them, but offloading copies the payload from page start.
                if (
                    isinstance(layer_kv_cache_spec, AttentionSpec)
                    and page > layer_kv_cache_spec.unpadded_page_size_bytes
                    and kv_caches[layer_name].shape[0] != num_blocks
                ):
                    raise NotImplementedError(
                        "KV offloading does not support padded KV pages split "
                        f"into kernel blocks (layer {layer_name}). Use an "
                        "attention backend that takes the full block size."
                    )
                elem_size = ref.element_size()
                byte_offset = ref.storage_offset() * elem_size
                # Packed layouts (e.g. DSv4) interleave layers per block, so the
                # attention tensor's stride(0) (the manager-block stride) exceeds
                # page_size_bytes; other layouts have stride(0) == page_size_bytes.
                block_stride_bytes = (
                    ref.stride(0) * elem_size
                    if isinstance(layer_kv_cache_spec, AttentionSpec)
                    else page
                )
                tensors_per_block[layer_name] = (
                    torch.tensor([], dtype=torch.int8, device=ref.device).set_(
                        ref.untyped_storage(),
                        byte_offset,
                        (num_blocks, page),
                        (block_stride_bytes, 1),
                    ),
                )
                page_size_bytes[layer_name] = page

                if isinstance(layer_kv_cache_spec, AttentionSpec):
                    unpadded_page_size_bytes[layer_name] = (
                        layer_kv_cache_spec.unpadded_page_size_bytes
                    )
                elif isinstance(layer_kv_cache_spec, MambaSpec):
                    unpadded_page_size_bytes[layer_name] = replace(
                        layer_kv_cache_spec, page_size_padded=None
                    ).page_size_bytes
                else:
                    raise NotImplementedError

        # Packed layouts (e.g. DSv4) interleave all layers within each manager
        # block: a layer view's block stride exceeds its page size. Offload the
        # whole packed block as a single transfer region.
        packed_layer_name = next(
            (
                layer_name
                for layer_name, (tensor,) in tensors_per_block.items()
                if tensor.stride(0) != tensor.shape[1]
            ),
            None,
        )
        if (
            packed_layer_name is not None
            and kv_cache_config.hisparse_host_num_blocks is None
        ):
            (tensor,) = tensors_per_block[packed_layer_name]
            num_blocks = tensor.shape[0]
            block_stride = tensor.stride(0)
            packed_tensor = tensor.as_strided(
                (num_blocks, block_stride),
                (block_stride, 1),
                storage_offset=0,
            )
            self._init_worker(
                CanonicalKVCaches(
                    [CanonicalKVCacheTensor(packed_tensor, block_stride)],
                    [[CanonicalKVCacheRef(0, block_stride)] for _ in selected_groups],
                )
            )
            return

        block_tensors: list[CanonicalKVCacheTensor] = []
        block_data_refs: dict[str, list[CanonicalKVCacheRef]] = defaultdict(list)
        # Layers that alias the same bytes (cache groups overlay each other) share
        # one transfer region: exactly the views with equal address and strides.
        aliased_layers: dict[tuple[int, tuple[int, ...]], list[str]] = defaultdict(list)
        for layer_name, layer_tensors in tensors_per_block.items():
            view = layer_tensors[0]
            aliased_layers[(view.data_ptr(), view.stride())].append(layer_name)

        for tensor_layer_names in aliased_layers.values():
            assert len({len(tensors_per_block[n]) for n in tensor_layer_names}) == 1

            first_layer_name = tensor_layer_names[0]
            for tensor in tensors_per_block[first_layer_name]:
                block_tensors.append(
                    CanonicalKVCacheTensor(
                        tensor=tensor,
                        page_size_bytes=page_size_bytes[first_layer_name],
                    )
                )

                curr_tensor_idx = len(block_tensors) - 1
                for layer_name in tensor_layer_names:
                    mapping = (
                        mappings.get(layer_name)
                        if len(tensors_per_block[first_layer_name]) == 1
                        else None
                    )
                    assert (
                        mapping is None
                        or mapping.local_page_size_bytes
                        == unpadded_page_size_bytes[layer_name]
                    )
                    block_data_refs[layer_name].append(
                        CanonicalKVCacheRef(
                            tensor_idx=curr_tensor_idx,
                            page_size_bytes=(unpadded_page_size_bytes[layer_name]),
                            mapping=mapping,
                        )
                    )

        group_data_refs: list[list[CanonicalKVCacheRef]] = []
        for kv_cache_group in selected_groups:
            group_refs: list[CanonicalKVCacheRef] = []
            for layer_name in kv_cache_group.layer_names:
                group_refs += block_data_refs[layer_name]
            group_data_refs.append(group_refs)
        if self._layered_enabled:
            self._ref_layers = _ref_layer_indices(selected_groups, group_data_refs)

        canonical_kv_caches = CanonicalKVCaches(
            tensors=block_tensors,
            group_data_refs=group_data_refs,
        )

        self._init_worker(canonical_kv_caches)

    def _submit_demotions(self, metadata: OffloadingConnectorMetadata) -> None:
        """Exclusive tier: copy this step's evicted GPU blocks to the host now.

        Their blocks are reused by this step, so the step's kernels are ordered
        after the copies on the device (stream wait); the host does not block.
        """
        assert self.worker is not None
        submitted: set[int] = set()
        for job_id in metadata.demote_jobs:
            entry = metadata.store_jobs.pop(job_id, None)
            if entry is None:
                continue
            if not self._is_store_writer:
                self._connector_worker_meta.mark_completed(job_id)
                continue
            assert isinstance(entry.src_spec, GPULoadStoreSpec)
            device_ptrs = resolve_device_pointers(entry.src_spec, self._kv_caches)
            success = self.worker.submit_store(job_id, device_ptrs, entry.dst_spec)
            assert success
            submitted.add(job_id)
        if submitted:
            self.worker.stream_wait(submitted)

    def handle_preemptions(self, kv_connector_metadata: OffloadingConnectorMetadata):
        assert self.worker is not None
        # A layered load of the previous step is fully waited for before this
        # step touches any block (normally done in prepare_store_kv already).
        self.finish_layered()

        if kv_connector_metadata.demote_jobs:
            self._submit_demotions(kv_connector_metadata)

        # Pop jobs_to_flush from store_jobs into _unsubmitted_store_jobs
        # so the existing submission loop below submits them before wait().
        if kv_connector_metadata.jobs_to_flush:
            for job_id in kv_connector_metadata.jobs_to_flush:
                entry = kv_connector_metadata.store_jobs.pop(job_id, None)
                if entry is not None:
                    if not self._is_store_writer:
                        self._connector_worker_meta.mark_completed(job_id)
                        continue
                    assert isinstance(entry.src_spec, GPULoadStoreSpec)
                    self._unsubmitted_store_jobs.append(
                        (job_id, entry.src_spec, entry.dst_spec)
                    )

        # Submit deferred stores from previous step (and jobs_to_flush above).
        for job_id, src_spec, dst_spec in self._unsubmitted_store_jobs:
            assert isinstance(src_spec, GPULoadStoreSpec)
            device_ptrs = resolve_device_pointers(src_spec, self._kv_caches)
            success = self.worker.submit_store(job_id, device_ptrs, dst_spec)
            assert success
        self._unsubmitted_store_jobs.clear()

        # glm53/prestore: start the READs of lent chunks that a same-step load
        # consumes in a later step (this stage reaches that step about one step
        # time from now), then drop prefetches the scheduler gave up on.
        if kv_connector_metadata.prefetch_jobs or kv_connector_metadata.prefetch_releases:
            submit_prefetch = getattr(self.worker, "submit_prefetch", None)
            release_prefetch = getattr(self.worker, "release_prefetch", None)
            for pf_id, remote_ids in kv_connector_metadata.prefetch_jobs.items():
                if submit_prefetch is not None:
                    submit_prefetch(pf_id, remote_ids)
            for pf_id in kv_connector_metadata.prefetch_releases:
                if release_prefetch is not None:
                    release_prefetch(pf_id)

        if kv_connector_metadata.jobs_to_flush:
            self.worker.wait(kv_connector_metadata.jobs_to_flush)

    def start_kv_transfers(
        self, metadata: OffloadingConnectorMetadata, layered_ok: bool = False
    ):
        """layered_ok: this step's forward calls wait_for_layer_load() for
        every attention layer (piecewise / eager), so prestore D8 may copy
        same-step loads layer by layer."""
        assert self.worker is not None
        layered = (
            layered_ok
            and metadata.prestore
            and self._layered_enabled
            and self._ref_layers is not None
            and hasattr(self.worker, "wait_load_layer")
        )
        if not metadata.offloading_enabled:
            assert not metadata.store_jobs and not metadata.load_jobs
        for job_id, src_spec, dst_spec in self._unsubmitted_store_jobs:
            assert isinstance(src_spec, GPULoadStoreSpec)
            device_ptrs = resolve_device_pointers(src_spec, self._kv_caches)
            success = self.worker.submit_store(job_id, device_ptrs, dst_spec)
            assert success
        self._unsubmitted_store_jobs.clear()

        sync_job_ids: set[int] = set()
        for job_id, entry in metadata.load_jobs.items():
            assert isinstance(entry.dst_spec, GPULoadStoreSpec)
            device_ptrs = resolve_device_pointers(entry.dst_spec, self._kv_caches)
            if entry.sync:
                # Its request already runs this step: no finished_recving.
                sync_job_ids.add(job_id)
                self._load_jobs[job_id] = None
                if entry.prefetch_ids or layered:
                    # glm53/prestore: its lent chunks wait in staging rows; D8
                    # copies it layer by layer.
                    success = self.worker.submit_load(
                        job_id,
                        entry.src_spec,
                        device_ptrs,
                        expedited=True,
                        prefetch_ids=entry.prefetch_ids or None,
                        ref_layers=self._ref_layers if layered else None,
                    )
                else:
                    success = self.worker.submit_load(
                        job_id, entry.src_spec, device_ptrs, expedited=True
                    )
            else:
                self._load_jobs[job_id] = entry.req_id
                success = self.worker.submit_load(job_id, entry.src_spec, device_ptrs)
            assert success
        take_load_errors = getattr(self.worker, "take_load_errors", None)
        if sync_job_ids and take_load_errors is not None:
            for job_id, positions in take_load_errors().items():
                entry = metadata.load_jobs[job_id]
                assert isinstance(entry.dst_spec, GPULoadStoreSpec)
                dst = np.asarray(entry.dst_spec.block_ids)
                self._load_error_blocks.update(int(b) for b in dst[positions])
                self._failed_sync_jobs.add(job_id)
                logger.warning(
                    "prestore: same-step load job %d (request %s): %d block(s) not "
                    "loaded; reported for recompute",
                    job_id,
                    entry.req_id,
                    len(positions),
                )
        if sync_job_ids:
            stream_wait_loads = getattr(self.worker, "stream_wait_loads", None)
            if metadata.prestore and stream_wait_loads is not None:
                # glm53/prestore: order this step's kernels after the copies on
                # the device instead of blocking the host (as demotions do). D8:
                # up to the stage's first layer only; wait_for_layer_load waits
                # for the next layer as each attention layer starts.
                stream_wait_loads(sync_job_ids, first_layer_only=layered)
                if layered:
                    self._layered_jobs = set(sync_job_ids)
                    self._d8_steps += 1
            else:
                self.worker.wait(sync_job_ids)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """prestore D8: called by the attention layer (MLA) before it runs; the
        next layer's indexer reads its cache before that layer's hook, so wait
        for the copies up to the next layer."""
        if not self._layered_jobs:
            return
        from vllm.model_executor.models.utils import extract_layer_index

        try:
            layer = extract_layer_index(layer_name)
        except Exception:
            self.finish_layered()
            return
        self.worker.wait_load_layer(self._layered_jobs, layer)  # type: ignore[union-attr]
        self._d8_waits += 1
        self._d8_layers.add(layer)

    def finish_layered(self) -> None:
        """prestore D8: the current stream waits for every layered copy."""
        if self._layered_jobs:
            self.worker.stream_wait_loads(self._layered_jobs)  # type: ignore[union-attr]
            self._layered_jobs = set()
        if self._d8_steps:
            now = time.monotonic()
            if now - self._d8_log_t >= 30.0:
                # Engagement check: every layered step should show one wait per
                # attention layer of this stage (waits ~ steps x layers); zero
                # waits with layered steps means the forward never ordered its
                # reads after the per-layer copies.
                layers = self._d8_layers
                logger.info(
                    "prestore D8 layer waits (%.0f s): layered steps %d, per-layer "
                    "waits %d (%d layers, %s..%s)",
                    now - self._d8_log_t,
                    self._d8_steps,
                    self._d8_waits,
                    len(layers),
                    min(layers) if layers else "-",
                    max(layers) if layers else "-",
                )
                self._d8_steps = 0
                self._d8_waits = 0
                self._d8_layers = set()
                self._d8_log_t = now

    def prepare_store_kv(self, metadata: OffloadingConnectorMetadata):
        # The forward is enqueued: nothing may read a layered load's blocks
        # past this point without its copies (e.g. a layer without the hook).
        self.finish_layered()
        for job_id, entry in metadata.store_jobs.items():
            if not self._is_store_writer:
                # Gate before queueing: no _unsubmitted_store_jobs entry.
                self._connector_worker_meta.mark_completed(job_id)
                continue
            # NOTE(orozery): defer the store to the beginning of the next
            # engine step, so that offloading starts AFTER transfers related
            # to token sampling, thereby avoiding delays to token generation.
            assert isinstance(entry.src_spec, GPULoadStoreSpec)
            self._unsubmitted_store_jobs.append(
                (job_id, entry.src_spec, entry.dst_spec)
            )

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        """Returns:
        tuple of (finished_sending, finished_recving). Stores never
        emit finished_sending — the scheduler tracks store completion
        via kv_connector_worker_meta.completed_jobs and fences any
        block reuse via jobs_to_flush. Loads still emit
        finished_recving so the base scheduler can resume requests
        blocked on remote KV (and free aborted-during-load reqs).

        """
        assert self.worker is not None
        finished_recving: set[str] = set()
        for transfer_result in self.worker.get_finished():
            job_id = transfer_result.job_id
            is_load = job_id in self._load_jobs
            if not transfer_result.success:
                self._connector_worker_meta.mark_completed(job_id, success=False)
                req_id = self._load_jobs.pop(job_id, None)
                if is_load and req_id is None:
                    # Its request already ran this step on the unloaded KV,
                    # which failed_recving cannot undo.
                    raise RuntimeError(f"KV offload sync load job {job_id} failed")
                if req_id is not None:
                    self._failed_recving.add(req_id)
                    finished_recving.add(req_id)
                continue
            if job_id in self._failed_sync_jobs:
                # prestore: its unread blocks were reported as load errors;
                # the request recomputes them and does not use the tier again.
                self._failed_sync_jobs.discard(job_id)
                self._load_jobs.pop(job_id, None)
                self._connector_worker_meta.mark_completed(job_id, success=False)
                continue
            if (
                transfer_result.transfer_time is not None
                and transfer_result.transfer_size is not None
            ):
                if is_load:
                    stats = self._connector_worker_meta.transfer_stats.load
                else:
                    stats = self._connector_worker_meta.transfer_stats.store
                stats.record(
                    transfer_result.transfer_size,
                    transfer_result.transfer_time,
                )

            self._connector_worker_meta.mark_completed(job_id)
            req_id = self._load_jobs.pop(job_id, None)
            if req_id is not None:
                finished_recving.add(req_id)

        return set(), finished_recving

    def get_block_ids_with_load_errors(self) -> set[int]:
        """GPU blocks of this step's same-step loads left unloaded (prestore)."""
        out, self._load_error_blocks = self._load_error_blocks, set()
        return out

    def take_failed_recving(self) -> set[ReqId]:
        """Drain the requests whose load failed since the last call."""
        failed_recving, self._failed_recving = self._failed_recving, set()
        return failed_recving

    def build_connector_worker_meta(self) -> OffloadingWorkerMetadata | None:
        """Return job completions, and readiness under async_init, since the
        last call."""
        if self._report_ready and self.worker is not None and self.worker.is_ready():
            self._connector_worker_meta.ready_ranks = {self.spec.config.parallel.rank}
            self._report_ready = False
        if (
            not self._connector_worker_meta.completed_jobs
            and not self._connector_worker_meta.ready_ranks
        ):
            return None
        meta = self._connector_worker_meta
        self._connector_worker_meta = OffloadingWorkerMetadata()
        return meta

    def shutdown(self) -> None:
        self._unsubmitted_store_jobs.clear()
        self._load_jobs.clear()
        self._failed_recving.clear()
        self._connector_worker_meta = OffloadingWorkerMetadata()
        if self.worker is not None:
            self.worker.shutdown()


def _ref_layer_indices(
    selected_groups, group_data_refs: list[list[CanonicalKVCacheRef]]
) -> list[list[int]] | None:
    """Model layer index of each canonical ref, per offloaded group, when every
    layer has exactly one ref (prestore D8); None otherwise (no layering)."""
    from vllm.model_executor.models.utils import extract_layer_index

    out: list[list[int]] = []
    for group, refs in zip(selected_groups, group_data_refs):
        names = list(group.layer_names)
        if len(names) != len(refs):
            return None
        try:
            out.append([extract_layer_index(n) for n in names])
        except Exception:
            return None
    return out
