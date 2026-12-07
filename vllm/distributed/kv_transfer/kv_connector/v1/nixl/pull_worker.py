# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull-specific (READ) worker-side logic for the NIXL connector."""

import math
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds, EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
    _RegionPairs,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    HB_NOTIF_PREFIX,
    NixlConnectorMetadata,
    ReqId,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    ReadSpec,
    _is_attention_spec,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

# Post READs from a dedicated thread (default on). "0" posts them on the
# caller's thread, as before.
_ASYNC_POST_ENV = "VLLM_NIXL_ASYNC_POST"
# Optional control file, re-read at most once a second: "0" or "1" switches
# posting mode at runtime (in-server A/B). A missing file means the default.
_ASYNC_POST_CTRL_ENV = "VLLM_NIXL_ASYNC_POST_CTRL"
# READ watchdog: a request whose READs have been outstanding this long (s)
# fences its remote engine on this rank, so no new READ follows it onto a path
# that has stopped completing. NIXL cannot abort a posted READ (UCX does not
# cancel RMA), so the request keeps its handles and blocks; the scheduler's KV
# load watchdog (VLLM_KV_LOAD_TIMEOUT_S) fails it with its blocks held until
# the READs end. "0" disables.
_READ_TIMEOUT_ENV = "VLLM_NIXL_READ_TIMEOUT_S"
_READ_TIMEOUT_DEFAULT_S = 60.0


@dataclass
class _PendingPost:
    """A READ handed to the poster thread, not yet harvested."""

    future: Future
    dst_engine_id: str
    remote_rank: int


class NixlPullConnectorWorker(NixlBaseConnectorWorker):
    """Pull-specific (READ) worker logic."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        # Registration generation of each remote engine's loaded agent.
        self._remote_registration_generations: dict[EngineId, int] = {}

        # Off-thread READ posting. Building a READ's descriptor ids and calling
        # make_prepped_xfer + transfer costs host time linear in blocks x layer
        # regions (~0.1 ms per 1K tokens of a long-context pull). On the main
        # thread it delays this rank's next lock-step collective (the MTP
        # drafter's EP all2all, or the next step), so with data parallelism a
        # burst of load starts on one rank stalls every rank. NIXL releases the
        # GIL in makeXferReq/postXferReq and the agent runs with
        # NIXL_THREAD_SYNC_RW, so one poster thread overlaps them with the
        # forward. The main thread keeps all bookkeeping: it harvests finished
        # posts and holds a request out of completion polling until every READ
        # of it has been posted.
        self._async_post_capable = bool(getattr(self, "_nixl_sync_rw", False))
        self._async_post_default = os.environ.get(_ASYNC_POST_ENV, "1") not in (
            "0",
            "false",
            "False",
        )
        self._async_post_ctrl = os.environ.get(_ASYNC_POST_CTRL_ENV) or None
        self._async_post_ctrl_state: tuple[float, bool] = (
            -math.inf,
            self._async_post_default,
        )
        self._post_executor: ThreadPoolExecutor | None = None
        # Per request, the READs handed to the poster in posting order.
        self._pending_posts: dict[ReqId, list[_PendingPost]] = {}
        # Requests whose READ failed on the poster: their later READs are not
        # posted (as the synchronous path returns early). Written by the
        # poster, cleared by the main thread once all posts are harvested.
        self._post_failed: set[ReqId] = set()
        if self._async_post_default and not self._async_post_capable:
            logger.info_once(
                "NIXL agent has no thread sync mode: posting READs on the "
                "main thread."
            )

        # READ watchdog (see _READ_TIMEOUT_ENV).
        self._read_timeout_s = float(
            os.environ.get(_READ_TIMEOUT_ENV, _READ_TIMEOUT_DEFAULT_S)
        )
        # Request -> when its first READ was handed out (monotonic clock).
        self._read_started: dict[ReqId, float] = {}
        self._read_timed_out: set[ReqId] = set()

    def _use_async_post(self) -> bool:
        """Whether READs started now go to the poster thread."""
        if not self._async_post_capable:
            return False
        ctrl = self._async_post_ctrl
        if ctrl is None:
            return self._async_post_default
        now = time.monotonic()
        checked, value = self._async_post_ctrl_state
        if now - checked >= 1.0:
            try:
                with open(ctrl) as f:
                    value = f.read().strip() not in ("0", "")
            except OSError:
                value = self._async_post_default
            self._async_post_ctrl_state = (now, value)
        return value

    def _check_read_watchdog(self) -> None:
        """Fence the remote engine of a request whose READs stopped completing."""
        now = time.monotonic()
        for req_id, started in list(self._read_started.items()):
            if req_id not in self._recving_metadata:
                self._read_started.pop(req_id, None)
                self._read_timed_out.discard(req_id)
                continue
            if req_id in self._read_timed_out or now - started < self._read_timeout_s:
                continue
            posted = len(self._recving_transfers.get(req_id, ()))
            queued = len(self._pending_posts.get(req_id, ()))
            if not posted and not queued:
                continue
            self._read_timed_out.add(req_id)
            meta = self._recving_metadata[req_id]
            engine_id = meta.remote.engine_id if meta.remote is not None else None
            logger.warning(
                "NIXL READ watchdog: %s has had READs outstanding for %.0f s "
                "from remote engine %s (%d posted, %d queued) on TP rank %d; "
                "fencing that engine on this rank. The request keeps its "
                "blocks until its READs end (NIXL cannot abort a posted READ).",
                req_id,
                now - started,
                engine_id,
                posted,
                queued,
                self.tp_rank,
            )
            if engine_id is not None and engine_id in self._remote_agents:
                # Same route as a lost connection: new reads from the engine
                # fail fast; its state is released once these READs end.
                self._failed_remote_engines.add(engine_id)
                self._disconnected_remote_engines.add(engine_id)

    def _submit_read_post(
        self,
        request_id: str,
        dst_engine_id: str,
        remote_rank: int,
        local_xfer_side_handle: int,
        remote_xfer_side_handle: int,
        local_desc_kwargs: dict[str, Any],
        remote_desc_kwargs: dict[str, Any],
        notif_id: bytes,
    ) -> None:
        if self._post_executor is None:
            self._post_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="vllm-nixl-read-poster"
            )
        future = self._post_executor.submit(
            self._post_read,
            request_id,
            local_xfer_side_handle,
            remote_xfer_side_handle,
            local_desc_kwargs,
            remote_desc_kwargs,
            notif_id,
        )
        self._pending_posts.setdefault(request_id, []).append(
            _PendingPost(future, dst_engine_id, remote_rank)
        )

    def _post_read(
        self,
        request_id: str,
        local_xfer_side_handle: int,
        remote_xfer_side_handle: int,
        local_desc_kwargs: dict[str, Any],
        remote_desc_kwargs: dict[str, Any],
        notif_id: bytes,
    ) -> tuple[int | None, BaseException | None]:
        """Poster thread: build the descriptor ids and post one READ.

        Returns (handle, error). Touches no bookkeeping besides _post_failed.
        """
        if request_id in self._post_failed:
            # An earlier READ of this request failed: post (and notify) nothing.
            return None, None
        handle = None
        try:
            remote_ids = self._compute_desc_ids(**remote_desc_kwargs)
            local_ids = self._compute_desc_ids(**local_desc_kwargs)
            assert len(local_ids) == len(remote_ids)
            # int32 C-contiguous ids are passed to NIXL without a copy.
            handle = self.nixl_wrapper.make_prepped_xfer(
                "READ",
                local_xfer_side_handle,
                np.ascontiguousarray(local_ids, dtype=np.int32),
                remote_xfer_side_handle,
                np.ascontiguousarray(remote_ids, dtype=np.int32),
                notif_msg=notif_id,
            )
            self.nixl_wrapper.transfer(handle)
            return handle, None
        except BaseException as e:  # noqa: BLE001 - reported by the harvester
            self._post_failed.add(request_id)
            return handle, e

    def _harvest_read_posts(self) -> None:
        """Main thread: collect posted READs, in posting order per request."""
        if not self._pending_posts:
            return
        for req_id, posts in list(self._pending_posts.items()):
            while posts and posts[0].future.done():
                post = posts.pop(0)
                if post.future.cancelled():
                    continue
                try:
                    handle, error = post.future.result()
                except BaseException as e:  # noqa: BLE001
                    handle, error = None, e
                if error is None:
                    if handle is not None:
                        self._recving_transfers[req_id].append(handle)
                    continue
                self._log_failure(
                    failure_type="transfer_setup_failed",
                    req_id=req_id,
                    msg="Deferring failure reporting until outstanding "
                    "transfers finish",
                    error=error,
                    dst_engine_id=post.dst_engine_id,
                    remote_rank=post.remote_rank,
                )
                if not self._handle_failed_transfer(
                    req_id, handle, self._recv_failures, error=error
                ):
                    assert handle is not None
                    self._recving_transfers[req_id].append(handle)
            if not posts:
                del self._pending_posts[req_id]
                self._post_failed.discard(req_id)

    def get_transfer_results(self):
        self._harvest_read_posts()
        if self._read_started and self._read_timeout_s > 0:
            self._check_read_watchdog()
        results = super().get_transfer_results()
        if self._read_started:
            for req_id in results.finished_recving:
                self._read_started.pop(req_id, None)
                self._read_timed_out.discard(req_id)
        return results

    def _pop_done_transfers(
        self, transfers: dict[str, list[int]]
    ) -> tuple[set[str], set[str]]:
        if transfers is not self._recving_transfers or not (
            self._pending_posts
        ):
            return super()._pop_done_transfers(transfers)
        hold = set(self._pending_posts)
        # A request with READs still on the poster is
        # not done: hold it out.
        held = {req_id: transfers.pop(req_id) for req_id in hold if req_id in transfers}
        try:
            done, failed = super()._pop_done_transfers(transfers)
        finally:
            for req_id, handles in held.items():
                transfers[req_id] = handles
        return done, failed

    def _engines_with_inflight_transfers(self) -> set[EngineId]:
        engines = super()._engines_with_inflight_transfers()
        # A READ still on the poster will use the remote engine's handles.
        for req_id in list(self._pending_posts):
            meta = self._recving_metadata.get(req_id)
            if meta is not None and meta.remote is not None:
                engines.add(meta.remote.engine_id)
        return engines

    def shutdown(self) -> None:
        executor = getattr(self, "_post_executor", None)
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
            self._post_executor = None
            try:
                self._harvest_read_posts()
            except Exception:
                logger.exception("NIXL READ harvest failed at shutdown.")
        super().shutdown()

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        """Start loading by triggering non-blocking nixl_xfer.
        We check for these trnxs to complete in each step().
        """
        # Heartbeats keep P's blocks alive while requests wait on D. Sent first so
        # replicated-PCP ranks > 0 (which return early) and this step's reads see
        # this round's renewals.
        self._send_heartbeats(metadata)

        kvx1 = getattr(self, "_kvx1", None)
        if kvx1 is not None and getattr(metadata, "kvx1_verify", None):
            kvx1.verify(metadata.kvx1_verify)
        for req_id, meta in metadata.reqs_to_recv.items():
            if kvx1 is not None:
                # Same metadata on every TP worker: one decision per request.
                kvx1.req_mode[req_id] = bool(getattr(metadata, "kvx1_dedup", True))
            meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.local_block_ids, self._physical_blocks_per_logical_kv_block
            )
            assert meta.remote is not None
            # Remote block IDs are kept logical here; expanded in
            # _read_blocks_for_req using the remote engine's phys ratio.
            remote_engine_id = meta.remote.engine_id
            logger.debug(
                "start_load_kv for request %s from remote engine %s. "
                "Num local_block_ids: %s. Num remote_block_ids: %s. ",
                req_id,
                remote_engine_id,
                len(meta.local_physical_block_ids),
                len(meta.remote.block_ids),
            )
            # Full local hits and aborted cleanup only notify P; no recv is awaited.
            # On a full local hit:
            # - Notification failure must not fail the request: its KV is local.
            # - Receive completion must not be reported: num_external_tokens == 0,
            #   so the scheduler never entered WAITING_FOR_REMOTE_KVS to begin with.
            # Aborted cleanup requests have already been removed from the scheduler.
            if meta.awaiting_kvs or any(meta.local_block_ids):
                self._recving_metadata[req_id] = meta
            self._read_blocks_for_req(req_id, meta)

        # Start transfers for requests whose handshakes have now finished.
        while not self._ready_requests.empty():
            self._read_blocks_for_req(*self._ready_requests.get_nowait())

        if self.pcp_rank > 0 and not self.pcp_dcp_sharded:
            # Replicated-KV PCP: only PCP rank 0 serves the KV, so this rank
            # has nothing to send. Report the requests as sent right away so
            # the scheduler-side aggregation (world_size workers, and any
            # sibling connector inside a MultiConnector) still completes.
            self._replicated_pcp_done_sending.update(metadata.reqs_to_send)
            return

        # Keep around the requests that have been part of a batch. This is
        # needed because async scheduling pushes the misalignment between the
        # moment in which requests expiration is set (P side) and the moment in
        # which blocks are read from D. As P can now more easily lag behind D
        # while processing the next batch, we make sure to only set an
        # expiration for requests that have not been read from D yet.
        for req_id in metadata.reqs_in_batch:
            self._reqs_to_process.add(req_id)

        # Remove all requests that are not to be processed (eg aborted).
        for req_id in metadata.reqs_not_processed:
            self._reqs_to_process.discard(req_id)
            # We should never get an abort after setting an expiry timer
            assert req_id not in self._reqs_to_send

        # Add to requests that are waiting to be read and track expiration.
        # Deadlines are stamped with the scheduler process's perf_counter,
        # which is not comparable to ours when the worker runs in another
        # process on another node (perf_counter epochs differ by boot time).
        # Rebase the remaining TTL onto our clock; broadcast latency only
        # lengthens the lease, which is the safe direction. A cross-node
        # epoch gap larger than the TTL otherwise expires the lease on
        # arrival and the blocks are freed before D reads them.
        now_local = time.perf_counter()
        for req_id, expiration_time in metadata.reqs_to_send.items():
            if req_id in self._reqs_to_process:
                if metadata.scheduler_clock:
                    expiration_time = now_local + (
                        expiration_time - metadata.scheduler_clock
                    )
                self._reqs_to_send[req_id] = expiration_time

    def _is_remote_read_expired(self, meta: ReqMeta) -> bool:
        """Whether the remote's lease on the blocks has (nearly) run out, after
        which they may hold other requests' KV. Uses the exported deadline, rebased
        by the clock offset and extended by our heartbeats' renewals."""
        remote = meta.remote
        assert remote is not None
        clock_offset = self._engine_clock_offset.get(remote.engine_id)
        # No read for a full local hit; no deadline (older peer): read as before.
        if (
            not meta.local_physical_block_ids
            or remote.blocks_expiry_time is None
            or clock_offset is None
        ):
            return False
        deadline = max(
            remote.blocks_expiry_time - clock_offset,
            self._remote_leases.get((remote.engine_id, remote.request_id), -math.inf),
        )
        return time.perf_counter() + self._lease_safety_margin >= deadline

    def _get_lease_lapsed_recvs(self, done_recving: set[ReqId]) -> set[ReqId]:
        """Completed reads that may have overlapped the remote's lease expiry,
        so the blocks could have been recycled while being read."""
        lapsed: set[ReqId] = set()
        for req_id in done_recving:
            meta = self._recving_metadata.get(req_id)
            if meta is None or meta.remote is None:
                continue
            # Completion is observed no earlier than it happened: conservative.
            if self._is_remote_read_expired(meta):
                logger.debug(
                    "Lease of %s (remote %s on engine %s) may have run out "
                    "before its read completed",
                    req_id,
                    meta.remote.request_id,
                    meta.remote.engine_id,
                )
                self.xfer_stats.record_declined_expired_read()
                lapsed.add(req_id)
        return lapsed

    def _read_blocks_for_req(self, req_id: str, meta: ReqMeta):
        assert meta.remote is not None and self.transfer_topo is not None
        engine_id = meta.remote.engine_id
        if engine_id in self._invalid_remote_engines:
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )
            return
        generation = meta.remote.registration_generation
        if self._remote_registration_generations.get(engine_id, 0) < generation:
            # The remote registered its KV cache again, eg after a sleep.
            if engine_id in self._remote_agents:
                self._cleanup_remote_engine(engine_id, log_eviction=False)
            self._remote_registration_generations[engine_id] = generation
        if engine_id not in self._remote_agents:
            # Also re-handshakes queued requests that outlived invalid-peer cleanup.
            self._background_nixl_handshake(req_id, engine_id, meta)
            return
        if self._is_remote_read_expired(meta):
            # Warn once per engine; each decline is counted and debug-logged.
            logger.warning_once(
                "Declining remote KV reads from engine %s whose lease ran out "
                "before the read (router held the request longer than "
                "kv_lease_duration?); kv_load_failure_policy applies. Counted "
                "in vllm:nixl_num_declined_expired_reads.",
                engine_id,
            )
            logger.debug(
                "Declined expired remote read for %s (remote %s on engine %s)",
                req_id,
                meta.remote.request_id,
                engine_id,
            )
            self.xfer_stats.record_declined_expired_read()
            # Reported separately from transport failures, so only the state
            # cleanup side of _handle_failed_transfer runs here.
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )
            return

        # Update last activity from this remote. Mind that cleanup is done on main
        # thread (this one), so we don't race on this structure.
        self._engine_last_active[engine_id] = time.perf_counter()
        if self._read_timeout_s > 0:
            self._read_started.setdefault(req_id, time.monotonic())

        plan = self.tp_mappings[engine_id]
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        tp_ratio = self.transfer_topo.tp_ratio(remote_info.remote_tp_size)
        # Post this request's READs on the poster thread. Kept synchronous:
        # mixed DRAM/device reads, and remote TP > local TP, which notifies the
        # unread remote ranks right after posting.
        async_post = (
            tp_ratio > 0 and not self._mixed_mem_types and self._use_async_post()
        )

        dcp_active = self.dcp_size > 1 or remote_info.remote_dcp_size > 1
        different_block_sizes = (
            self.block_size != remote_info.remote_block_size
            or remote_info.remote_physical_blocks_per_logical
            != self._physical_blocks_per_logical_kv_block
        )
        block_size_ratio = self.transfer_topo.block_size_ratio(
            remote_info.remote_block_size
        )
        local_block_ids = meta.local_physical_block_ids
        if (
            local_block_ids
            and different_block_sizes
            and not dcp_active
            and meta.remote.num_tokens is None
        ):
            # P's block size is only known after the handshake, so this is the
            # earliest point to reject a pull the blocks can't be paired for.
            logger.error_once(
                "Declining remote reads from engine %s: different P/D block "
                "sizes require remote_num_tokens in kv_transfer_params. Make "
                "the proxy forward it.",
                engine_id,
            )
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )
            return

        if any(len(group) > 0 for group in meta.local_block_ids):
            # The scheduler waits for finished_recving from *every* worker.
            # Under DCP a rank's slice can legitimately come out empty when its
            # interleaved positions fall past the end of the sequence. _read_blocks
            # then takes the notify-only path without registering a transfer.
            # Seed the entry so this rank still reports completion.
            self._recving_transfers.setdefault(req_id, [])

        # One stage per PP rank of the remote; a PP=1 remote is a single stage.
        stages = self._remote_stages[engine_id]
        num_groups = len(meta.local_block_ids)

        def group_ids(block_ids: BlockIds, rank: int) -> list[list[int]]:
            return [
                list(block_ids[g]) if rank in plan.source_ranks_per_group[g] else []
                for g in range(num_groups)
            ]

        if not local_block_ids:
            # Region expansion cannot index empty groups. Pass empty specs to
            # _read_blocks so its existing cache-hit notification path runs.
            read_specs = [
                ReadSpec(remote_rank=rank, local_block_ids=[], remote_block_ids=[])
                for rank in plan.all_source_ranks
            ]
        elif not all(stage.pairs.groups_match for stage in stages.values()):
            # The two sides put some layer in different cache groups: read each
            # region at its own blocks. PP remotes must match cache groups.
            stage = self._single_remote_stage(engine_id)
            pairs = stage.pairs
            remote_region_groups = stage.region_group_ids
            local_region_groups = self.region_group_ids or remote_region_groups
            if pairs.remote != pairs.local or len(pairs.local) != self.num_regions:
                raise NotImplementedError(
                    "Different NIXL cache-group layouts need the same KV regions "
                    "on both sides"
                )
            if not self.use_mla or self._has_mamba:
                raise NotImplementedError(
                    "Different NIXL cache-group layouts are only supported for "
                    "pure MLA models"
                )
            if dcp_active and self._dcp_replicated_groups:
                raise NotImplementedError(
                    "Region-mapped NIXL pulls with DCP do not support "
                    "DCP-replicated MLA draft groups"
                )
            if self.block_size != remote_info.remote_block_size:
                raise NotImplementedError(
                    "Region-mapped NIXL transfers require matching physical block sizes"
                )
            remote_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.remote.block_ids,
                remote_info.remote_physical_blocks_per_logical,
            )
            remote_by_region = self._block_ids_by_region(
                remote_physical_block_ids, remote_region_groups
            )
            local_by_region = self._block_ids_by_region(
                local_block_ids, local_region_groups
            )
            num_computed_blocks = None
            num_remote_blocks = None
            if (
                meta.remote.num_tokens is not None
                and meta.local_num_computed_blocks
                and all(group >= 0 for group in local_region_groups)
                and all(group >= 0 for group in remote_region_groups)
            ):
                transfer_groups = self.kv_cache_config.transfer_group_ids
                num_computed_blocks = [
                    meta.local_num_computed_blocks[transfer_groups[group]]
                    * self._physical_blocks_per_logical_kv_block
                    for group in local_region_groups
                ]
                num_remote_blocks = cdiv(
                    meta.remote.num_tokens, remote_info.remote_block_size
                )
            elif any(local_by_region) and (
                dcp_active
                or remote_info.remote_physical_blocks_per_logical
                != self._physical_blocks_per_logical_kv_block
            ):
                raise NotImplementedError(
                    "Region-mapped pulls with DCP or different logical block sizes "
                    "require remote_num_tokens, per-group prefix counts "
                    "and unshared regions"
                )
            read_specs = [
                ReadSpec(
                    rank,
                    *self._apply_prefix_caching_by_region(
                        local_by_region,
                        remote_by_region,
                        num_computed_blocks=num_computed_blocks,
                        num_remote_blocks=num_remote_blocks,
                        remote_rank=rank,
                        remote_dcp_size=remote_info.remote_dcp_size,
                    ),
                    block_ids_by_region=True,
                )
                for rank in plan.all_source_ranks
            ]
            meta.region_blocks_to_zero = [
                list(blocks[sum(len(spec.local_block_ids[r]) for spec in read_specs) :])
                for r, blocks in enumerate(local_by_region)
            ]
        elif not dcp_active and different_block_sizes:
            assert meta.remote.num_tokens is not None
            meta.remote.block_ids = self._logical_to_kernel_block_ids(
                meta.remote.block_ids,
                remote_info.remote_physical_blocks_per_logical,
            )
            local_ids, remote_ids, meta.covered_sub_blocks = (
                self._pair_blocks_by_last_token(
                    meta.local_physical_block_ids,
                    meta.remote.block_ids,
                    meta.remote.num_tokens,
                    block_size_ratio,
                    remote_info.remote_physical_blocks_per_logical,
                )
            )
            read_specs = [
                ReadSpec(
                    remote_rank=rank,
                    local_block_ids=group_ids(local_ids, rank),
                    remote_block_ids=group_ids(remote_ids, rank),
                )
                for rank in plan.all_source_ranks
            ]
        else:
            remote_logical_block_ids = meta.remote.block_ids
            meta.remote.block_ids = self._logical_to_kernel_block_ids(
                remote_logical_block_ids,
                remote_info.remote_physical_blocks_per_logical,
            )

            read_specs = []
            for rank in plan.all_source_ranks:
                if dcp_active:
                    local_ids = group_ids(meta.local_block_ids, rank)
                    remote_ids = group_ids(remote_logical_block_ids, rank)
                    for g in range(num_groups):
                        if not local_ids[g] or not _is_attention_spec(
                            self._group_spec_types[g]
                        ):
                            continue
                        if g in self._dcp_replicated_groups:
                            # Every remote rank holds the whole group: read it
                            # from one rank, paired as a non-DCP read (end-trim
                            # the remote to the blocks D still needs).
                            ranks = plan.source_ranks_per_group[g]
                            if rank != ranks[self.tp_rank % len(ranks)]:
                                local_ids[g] = remote_ids[g] = []
                                continue
                            num_local = len(local_ids[g])
                            assert num_local <= len(remote_ids[g]), (
                                f"Group {g}: decode needs {num_local} blocks, "
                                f"prefill sent {len(remote_ids[g])}"
                            )
                            remote_ids[g] = remote_ids[g][-num_local:]
                            continue
                        local_ids[g], remote_ids[g] = self._apply_dcp_prefix_caching(
                            local_ids[g],
                            remote_ids[g],
                            remote_rank=rank,
                            local_dcp_size=self.dcp_size,
                            local_dcp_rank=self.dcp_rank,
                            remote_dcp_size=remote_info.remote_dcp_size,
                            local_num_computed_blocks=(
                                meta.local_num_computed_blocks[g]
                            ),
                        )
                    local_physical_ids = self._logical_to_kernel_block_ids(
                        local_ids, self._physical_blocks_per_logical_kv_block
                    )
                    remote_physical_ids = self._logical_to_kernel_block_ids(
                        remote_ids,
                        remote_info.remote_physical_blocks_per_logical,
                    )
                    # DCP requires equal logical block sizes, so the lists start
                    # and end at the same token and pair by position.
                    if block_size_ratio > 1:
                        local_physical_ids, remote_physical_ids = (
                            self._map_block_ids_for_block_size_ratio(
                                local_physical_ids,
                                remote_physical_ids,
                                block_size_ratio,
                            )
                        )
                else:
                    local_physical_ids = group_ids(meta.local_physical_block_ids, rank)
                    remote_physical_ids = group_ids(meta.remote.block_ids, rank)
                read_specs.append(
                    ReadSpec(
                        remote_rank=rank,
                        local_block_ids=local_physical_ids,
                        remote_block_ids=remote_physical_ids,
                    )
                )

        # D may have to perform multiple reads from different remote ranks.
        # Pure MLA reads once because its cache is replicated. Hybrid
        # MLA+SSM still needs one read per SSM source rank. With DCP, pure
        # MLA may also read from multiple ranks (disjoint token slices).
        if self.use_mla and tp_ratio < 0 and not self._has_mamba and not dcp_active:
            assert len(read_specs) == 1

        # kvx1 TP-dedup: with replicated MLA KV read from a TP-1 remote, this rank
        # reads only the stages it owns and pushes them to its TP peers when they
        # land. Every TP rank evaluates the same conditions, so all take one path.
        kvx1 = getattr(self, "_kvx1", None)
        dedup = (
            kvx1 is not None
            and kvx1.req_mode.pop(req_id, True)
            and self.use_mla
            and not self._has_mamba
            and not self._mixed_mem_types
            and not dcp_active
            and not different_block_sizes
            and remote_info.remote_tp_size == 1
            and len(read_specs) == 1
            and all(stage.pairs.groups_match for stage in stages.values())
        )
        if dedup:
            kvx1.engaged_reqs.add(req_id)
        if kvx1 is not None and kvx1.verify_on and len(read_specs) == 1:
            kvx1.note_footprint(
                req_id, dedup, stages.values(), read_specs[0].local_block_ids
            )

        for i, spec in enumerate(read_specs):
            remote_block_size = remote_info.remote_block_size
            logger.debug(
                "Remote agent %s available, calling _read_blocks"
                " on remote rank %s with remote block size %s for req %s",
                meta.remote.engine_id,
                spec.remote_rank,
                remote_block_size,
                req_id,
            )
            # Get side handles.
            if tp_ratio < 0 and (not self.use_mla or len(read_specs) > 1):
                # Remote tp_size > local tp_size: we must perform multiple
                # reads. Get the memory chunk onto which we will write to.
                split_key = (tp_ratio, remote_block_size)
                local_xfer_side_handle = self.src_xfer_handles_by_tp_ratio[split_key][i]
                local_dram_handle = (
                    self._dram_src_handles_by_tp_ratio[split_key][i]
                    if self._mixed_mem_types
                    else None
                )
            else:
                # Single read from remote, we write to the whole memory region.
                # Also handle remote block size different from local block size.
                local_xfer_side_handle = self.src_xfer_handles_by_block_size[
                    remote_block_size
                ]
                local_dram_handle = (
                    self._dram_src_handles_by_block_size[remote_block_size]
                    if self._mixed_mem_types
                    else None
                )

            # Read every stage of the remote rank; each holds a slice of the
            # layers when the remote is pipeline-parallel.
            for stage in stages.values():
                if dedup and not kvx1.owns_stage(stage.pp_rank):
                    # A TP peer reads this stage and pushes it here; tell P this
                    # consumer is done with it (P frees after every consumer).
                    self._kvx1_notify_stage(
                        req_id,
                        meta,
                        engine_id,
                        stage.pp_rank,
                        spec.remote_rank,
                        plan.local_consumers,
                    )
                    continue
                # Once a read routes the request to failure reporting, the
                # scheduler may free and reuse its blocks, so no sibling READs
                # may be posted (and P must not be notified).
                if not self._read_blocks(
                    read_spec=spec,
                    request_id=req_id,
                    dst_engine_id=engine_id,
                    remote_request_id=meta.remote.request_id,
                    local_xfer_side_handle=local_xfer_side_handle,
                    local_dram_handle=local_dram_handle,
                    remote_xfer_side_handle=stage.xfer_side_handles[spec.remote_rank],
                    expected_consumers=plan.local_consumers,
                    awaiting_kvs=meta.awaiting_kvs,
                    region_pairs=stage.pairs,
                    remote_region_num_blocks=stage.region_num_blocks,
                    remote_agent=self._remote_agents[engine_id][
                        (stage.pp_rank, spec.remote_rank)
                    ],
                    async_post=async_post,
                    kvx1_record=dedup,
                ):
                    return

        if self.use_mla and tp_ratio < 0 and len(read_specs) == 1:
            # ..but we still need to notify the other remote ranks that we
            # have the blocks we need so they can update the request state.
            # Same thing for DCP (tp_size == dcp_size), so the raw tp_ratio already
            # reflects whether any remote replica is left unchosen.
            notif_id = f"{meta.remote.request_id}:{plan.local_consumers}".encode()
            remote_agents = self._remote_agents[meta.remote.engine_id]
            for rank_to_notify, agent in remote_agents.items():
                # Every PP stage of the chosen rank was read and notified.
                if rank_to_notify[1] != read_specs[0].remote_rank:
                    try:
                        self.nixl_wrapper.send_notif(agent, notif_msg=notif_id)
                    except Exception as e:
                        self._log_failure(
                            failure_type="notification_failed",
                            msg="Remote rank will not update request state. "
                            "This may indicate network issues.",
                            req_id=req_id,
                            error=e,
                            dst_engine_id=meta.remote.engine_id,
                            remote_rank=rank_to_notify[1],
                            remote_agent_name=agent,
                        )
                        self.xfer_stats.record_failed_notification()

    def _kvx1_notify_stage(
        self,
        req_id: str,
        meta: ReqMeta,
        engine_id: str,
        pp_rank: int,
        remote_rank: int,
        consumers: int,
    ) -> None:
        """kvx1 TP-dedup: the "done" notification for a stage a TP peer reads."""
        assert meta.remote is not None
        notif_id = f"{meta.remote.request_id}:{consumers}".encode()
        agent = self._remote_agents[engine_id][(pp_rank, remote_rank)]
        try:
            self.nixl_wrapper.send_notif(agent, notif_msg=notif_id)
        except Exception as e:
            self._log_failure(
                failure_type="notification_failed",
                msg="P worker blocks will be freed after timeout. "
                "This may indicate network issues.",
                req_id=req_id,
                error=e,
                dst_engine_id=engine_id,
                remote_rank=remote_rank,
                remote_agent_name=agent,
            )
            self.xfer_stats.record_failed_notification()

    def _read_blocks(
        self,
        read_spec: ReadSpec,
        dst_engine_id: str,
        request_id: str,
        remote_request_id: str,
        local_xfer_side_handle: int,
        local_dram_handle: int | None,
        remote_xfer_side_handle: int,
        expected_consumers: int,
        awaiting_kvs: bool,
        region_pairs: _RegionPairs,
        remote_region_num_blocks: list[int],
        remote_agent: str,
        async_post: bool = False,
        kvx1_record: bool = False,
    ) -> bool:
        """Post a READ point-to-point xfer request from a single local worker to
        a single remote worker.

        With `async_post`, the descriptor ids are built and the READ is posted
        on the poster thread; failures are then reported when harvested.

        The caller resolves the remote region mapping, block counts and
        notification agent.

        Returns True when the read was posted (or was unnecessary), False
        when the request was routed to failure reporting — the caller must
        not post further transfers for it.
        """
        assert self.transfer_topo is not None
        remote_rank = read_spec.remote_rank
        local_block_ids = read_spec.local_block_ids
        remote_block_ids = read_spec.remote_block_ids

        remote_info = self.transfer_topo.get_engine_info(dst_engine_id)
        block_size_ratio = self.transfer_topo.block_size_ratio(
            remote_info.remote_block_size
        )
        # NOTE(rob): having the staging blocks be on the READER side is
        # not going to work well (since we will have to call rearrange tensors).
        # after we detect the txn is complete (which means we cannot make the
        # read trxn async easily). If we want to make "READ" happen cleanly,
        # then we will need to have the staging blocks on the remote side.

        # NOTE(rob): according to nvidia the staging blocks are used to
        # saturate IB with heterogeneous TP sizes.

        # Number of local workers that will notify this producer worker.
        # Propagate on notification so dst worker can wait before freeing.
        notif_id = f"{remote_request_id}:{expected_consumers}".encode()
        pairs = region_pairs
        by_region = read_spec.block_ids_by_region

        # Full prefix cache hit, or none of the blocks are in a cache group the
        # remote holds layers of: just notify P that we have the blocks we need.
        read_keys = (
            range(len(local_block_ids))
            if self._has_mamba
            else set(pairs.local if by_region else pairs.group)
        )
        if not any(
            len(ids) > 0 and key in read_keys for key, ids in enumerate(local_block_ids)
        ):
            # A full prefix cache hit is indicated with an empty list.
            try:
                self.nixl_wrapper.send_notif(remote_agent, notif_msg=notif_id)
            except Exception as e:
                self._log_failure(
                    failure_type="notification_failed",
                    msg="P worker blocks will be freed after timeout. "
                    "This may indicate network issues.",
                    req_id=request_id,
                    error=e,
                    dst_engine_id=dst_engine_id,
                    remote_rank=remote_rank,
                    remote_agent_name=remote_agent,
                )
                self.xfer_stats.record_failed_notification()
            # Report even on notification failure: the KV is already local, and
            # an unreported parked request would hold its blocks forever.
            # Notify-only recvs must stay unreported (scheduler asserts).
            if awaiting_kvs:
                self._recving_transfers.setdefault(request_id, [])
            return True

        if not read_spec.block_ids_by_region:
            assert (
                len(remote_block_ids)
                == len(local_block_ids)
                == len(self.kv_cache_config.transfer_groups)
            )
            if not (self.dcp_size > 1 or remote_info.remote_dcp_size > 1):
                local_block_ids, remote_block_ids = self._apply_prefix_caching(
                    decode_block_ids=local_block_ids,
                    prefill_block_ids=remote_block_ids,
                    decode_physical_per_logical=(
                        self._physical_blocks_per_logical_kv_block
                    ),
                    prefill_physical_per_logical=(
                        remote_info.remote_physical_blocks_per_logical
                    ),
                )

        if kvx1_record:
            # kvx1 TP-dedup: the regions and (prefix-trimmed) blocks this READ fills,
            # pushed to the TP peers once it lands.
            self._kvx1.record_plan(
                request_id, list(pairs.local), list(pairs.group), local_block_ids
            )

        # NOTE (nicolo) With homogeneous TP, each TP worker loads KV from
        # corresponding rank. With heterogeneous TP, fixing D>P, the D tp
        # workers will issue xfers to parts of the P worker remote kv caches.

        # Get descs ids. Pair k reads remote region pairs.remote[k] into local
        # region pairs.local[k], at its cache group's blocks (its own regions'
        # blocks for region-mapped reads).
        remote_desc_kwargs: dict[str, Any] = dict(
            block_ids=remote_block_ids,
            dst_num_blocks=self.dst_num_blocks[dst_engine_id],
            block_size_ratio=None,
            physical_blocks_per_logical=remote_info.remote_physical_blocks_per_logical,
            region_num_blocks=remote_region_num_blocks,
            pairs=(pairs.remote, pairs.remote if by_region else pairs.group),
            ssm_regions=pairs.remote_ssm_regions,
        )
        local_desc_kwargs: dict[str, Any] = dict(
            block_ids=local_block_ids,
            dst_num_blocks=self.dst_num_blocks[self.engine_id],
            block_size_ratio=block_size_ratio,
            physical_blocks_per_logical=self._physical_blocks_per_logical_kv_block,
            region_num_blocks=self.region_num_blocks or None,
            pairs=(pairs.local, pairs.local if by_region else pairs.group),
        )
        if async_post:
            # Snapshot the id lists: the poster reads them after we return.
            remote_desc_kwargs["block_ids"] = [list(g) for g in remote_block_ids]
            local_desc_kwargs["block_ids"] = [list(g) for g in local_block_ids]
            self._submit_read_post(
                request_id=request_id,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_rank,
                local_xfer_side_handle=local_xfer_side_handle,
                remote_xfer_side_handle=remote_xfer_side_handle,
                local_desc_kwargs=local_desc_kwargs,
                remote_desc_kwargs=remote_desc_kwargs,
                notif_id=notif_id,
            )
            return True
        remote_block_descs_ids = self._compute_desc_ids(**remote_desc_kwargs)
        local_block_descs_ids = self._compute_desc_ids(**local_desc_kwargs)

        assert len(local_block_descs_ids) == len(remote_block_descs_ids)

        # Prepare transfer with Nixl.
        handle = None
        try:
            if self._mixed_mem_types:
                self._read_blocks_mixed(
                    request_id=request_id,
                    local_block_size_key=remote_info.remote_block_size,
                    local_device_handle=local_xfer_side_handle,
                    local_dram_handle=local_dram_handle,
                    remote_xfer_side_handle=remote_xfer_side_handle,
                    local_block_descs_ids=local_block_descs_ids,
                    remote_block_descs_ids=remote_block_descs_ids,
                    notif_agent=remote_agent,
                    notif_id=notif_id,
                )
                return True
            handle = self.nixl_wrapper.make_prepped_xfer(
                "READ",
                local_xfer_side_handle,
                local_block_descs_ids,
                remote_xfer_side_handle,
                remote_block_descs_ids,
                notif_msg=notif_id,
            )

            # Begin async xfer.
            self.nixl_wrapper.transfer(handle)

            # Use handle to check completion in future step().
            self._recving_transfers[request_id].append(handle)
            return True
        except Exception as e:
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=request_id,
                msg="Deferring failure reporting until outstanding transfers finish",
                error=e,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_rank,
            )
            if not self._handle_failed_transfer(
                request_id, handle, self._recv_failures, error=e
            ):
                assert handle is not None
                self._recving_transfers[request_id].append(handle)
            return False

    def _read_blocks_mixed(
        self,
        request_id: str,
        local_block_size_key: int,
        local_device_handle: int,
        local_dram_handle: int | None,
        remote_xfer_side_handle: int,
        local_block_descs_ids: np.ndarray,
        remote_block_descs_ids: np.ndarray,
        notif_agent: str,
        notif_id: bytes,
    ) -> None:
        """Split a READ across the local DRAM and device descriptor lists."""
        desc_is_dram = self._desc_is_dram_by_block_size[local_block_size_key]
        desc_pos = self._desc_pos_by_block_size[local_block_size_key]
        local_ids = np.asarray(local_block_descs_ids)
        remote_ids = np.asarray(remote_block_descs_ids)
        is_dram = desc_is_dram[local_ids]

        if self._skip_dram_xfer:
            # TP rank 0 reads the DRAM (shared host pool) part for every
            # local rank; keep only the device part. Register the request
            # even if nothing is left, so it still completes and notifies.
            keep = ~is_dram
            local_ids = local_ids[keep]
            remote_ids = remote_ids[keep]
            is_dram = is_dram[keep]
            self._recving_transfers.setdefault(request_id, [])
        assert local_dram_handle is not None or not is_dram.any()
        reads = (
            (is_dram, local_dram_handle),
            (~is_dram, local_device_handle),
        )
        handles: list[int] = []
        try:
            for mask, local_handle in reads:
                if mask.any():
                    handles.append(
                        self.nixl_wrapper.make_prepped_xfer(
                            "READ",
                            local_handle,
                            desc_pos[local_ids[mask]],
                            remote_xfer_side_handle,
                            remote_ids[mask],
                        )
                    )
        except Exception:
            for handle in handles:
                if not self._try_release_xfer_handle(request_id, handle):
                    self._recving_transfers[request_id].append(handle)
            raise

        self._pending_recv_notifs.setdefault(request_id, []).append(
            (notif_agent, notif_id)
        )
        for i, handle in enumerate(handles):
            try:
                self.nixl_wrapper.transfer(handle)
            except Exception:
                for unstarted in handles[i:]:
                    if not self._try_release_xfer_handle(request_id, unstarted):
                        self._recving_transfers[request_id].append(unstarted)
                raise
            self._recving_transfers[request_id].append(handle)

    def _get_new_notifs(self) -> set[str]:
        """Get req_ids which got a remote xfer message. When multiple consumers
        are reading from the same producer (heterogeneous TP or DCP
        scenario), wait for all consumers to be done pulling.

        Also handles heartbeat notifications (HB_NOTIF_PREFIX + "req1,req2") by
        extending the lease on the referenced requests.
        """
        assert self.transfer_topo is not None
        notified_req_ids: set[str] = set()
        for notifs in self.nixl_wrapper.get_new_notifs().values():
            for notif in notifs:
                msg = notif.decode("utf-8")

                # Handle heartbeat messages from D-side.
                if msg.startswith(HB_NOTIF_PREFIX):
                    self._handle_heartbeat(msg[len(HB_NOTIF_PREFIX) :])
                    continue

                req_id, expected_consumers = msg.rsplit(":", 1)
                if (
                    req_id not in self._reqs_to_send
                    and req_id not in self._reqs_to_process
                ):
                    self.xfer_stats.record_notification_after_expiry()
                    logger.error(
                        "Potentially invalid KV blocks for "
                        "unrecognized request %s were retrieved by "
                        "a decode worker. They may have expired.",
                        req_id,
                    )
                    continue

                # Every reader of this req_id reports the same count (it's
                # derived from aggregate topology, not the specific rank),
                # so repeated notifications never disagree on it.
                self.expected_consumer_notifications_by_req[req_id] = int(
                    expected_consumers
                )

                self.consumer_notification_counts_by_req[req_id] += 1
                # Wait all consumers (D) to be done reading before freeing.
                if (
                    self.consumer_notification_counts_by_req[req_id]
                    == self.expected_consumer_notifications_by_req[req_id]
                ):
                    notified_req_ids.add(req_id)
                    del self.consumer_notification_counts_by_req[req_id]
                    del self.expected_consumer_notifications_by_req[req_id]
                    self._reqs_to_process.remove(req_id)
                    self._reqs_to_send.pop(req_id, None)
        return notified_req_ids
