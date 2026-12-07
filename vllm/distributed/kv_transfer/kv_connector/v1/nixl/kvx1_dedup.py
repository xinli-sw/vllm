# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP-dedup pull for replicated MLA KV (knob VLLM_KVX1_DEDUP).

Stock NIXL pull with an MLA model, P at TP 1 and D at TP > 1: every D TP rank reads the
whole (replicated) KV from every P pipeline stage, so P's NICs send each request's KV
tp_size times. Measured at the MID x 188 shape (DP8 x TP4 decode, PP4 prefill trays):
4.00 replicas per imported token, and the P-GPU NIC egress queue is most of the KV wait.

With VLLM_KVX1_DEDUP=1 (D side only; P is unchanged):
  * D TP rank r READs only the P stages s with s % tp_size == r. For every other stage it
    sends P the usual "done" notification at once, so P still frees a request's blocks
    after all tp_size consumers have reported (the owner reports when its READ lands).
  * When this rank's READs have landed, it pushes the regions it read (the request's
    blocks only) into its TP peers' KV caches over NVLink: the peers' KV buffers are
    mapped with CUDA IPC at registration, and one copy-kernel launch per request on a
    side stream writes all peers (read once, write tp_size - 1 times).
  * The rank reports the request finished only after its push has landed. The scheduler
    already waits for every TP worker's report, so a request runs only when every region
    is present on every rank. Copies the same bytes: bit-exact by construction.

Engagement is decided per request from state every TP rank shares (the knob, remote
TP / DCP / block size / cache-group layout, and a collective check that IPC mapping
succeeded on all ranks), so all ranks take the same path.
"""

from __future__ import annotations

import ctypes
import os
import time
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV = "VLLM_KVX1_DEDUP"
_CHUNK_BYTES = 1 << 18  # split long contiguous runs into 256 KB kernel work items
_PUSH_CTAS = int(os.environ.get("VLLM_KVX1_PUSH_CTAS", "32"))
# Optional file holding the push kernel's CTA count, re-read at most once a second (in-server
# sweeps of the push's SM footprint; each rank pushes independently, so no cross-rank agreement).
_CTAS_CTRL_ENV = "VLLM_KVX1_PUSH_CTAS_CTRL"
_ctas_state: list[Any] = [-1e18, _PUSH_CTAS]


def _push_ctas() -> int:
    ctrl = os.environ.get(_CTAS_CTRL_ENV)
    if not ctrl:
        return _PUSH_CTAS
    now = time.monotonic()
    if now - _ctas_state[0] >= 1.0:
        try:
            with open(ctrl) as f:
                _ctas_state[1] = max(1, int(f.read().strip()))
        except (OSError, ValueError):
            _ctas_state[1] = _PUSH_CTAS
        _ctas_state[0] = now
    return int(_ctas_state[1])
_STATS_PERIOD_S = 30.0

# Push stream priority: VLLM_KVX1_PUSH_PRIO ("normal" (default) / "high"), or the ctrl file
# VLLM_KVX1_PUSH_PRIO_CTRL (re-read at most once a second; per rank). Same-server A/Bs at C280
# (decode step at matched rows + context vs stock): normal / 32 CTAs +0.25 ms (r4), high / 8 CTAs
# +0.66 ms, normal / 8 CTAs +2.87 ms (r6: a longer push holds SMs that the decode graph's
# persistent kernels wait for). So the default stays normal priority with 32 CTAs.
_PRIO_ENV = "VLLM_KVX1_PUSH_PRIO"
_PRIO_CTRL_ENV = "VLLM_KVX1_PUSH_PRIO_CTRL"
_prio_state: list[Any] = [-1e18, True]


def _push_high_prio() -> bool:
    default = os.environ.get(_PRIO_ENV, "normal").strip().lower() == "high"
    ctrl = os.environ.get(_PRIO_CTRL_ENV)
    if not ctrl:
        return default
    now = time.monotonic()
    if now - _prio_state[0] >= 1.0:
        try:
            with open(ctrl) as f:
                _prio_state[1] = f.read().strip().lower() == "high"
        except OSError:
            _prio_state[1] = default
        _prio_state[0] = now
    return bool(_prio_state[1])

# Debug (VLLM_KVX1_VERIFY=1): once the scheduler has every TP worker's finished_recving for a
# loaded request, each rank compares every KV region of the request's loaded blocks (the last
# one excepted) with its TP peers' copies, which must be byte-identical (MLA KV is replicated).
# Runs for stock and dedup loads alike (stock is the control).
_VERIFY_ENV = "VLLM_KVX1_VERIFY"
# GPUDirect RDMA flush before each push: VLLM_KVX1_FLUSH (default 1), or the ctrl file
# VLLM_KVX1_FLUSH_CTRL ("1" / "0", re-read at most once a second; per rank, no agreement needed).
_FLUSH_ENV = "VLLM_KVX1_FLUSH"
_FLUSH_CTRL_ENV = "VLLM_KVX1_FLUSH_CTRL"
_flush_ctrl_state: list[Any] = [-1e18, True]


def verify_requested() -> bool:
    return os.environ.get(_VERIFY_ENV, "0") not in ("0", "", "false", "False", "off")


def _flush_on() -> bool:
    default = os.environ.get(_FLUSH_ENV, "1") not in ("0", "", "false", "False", "off")
    ctrl = os.environ.get(_FLUSH_CTRL_ENV)
    if not ctrl:
        return default
    now = time.monotonic()
    if now - _flush_ctrl_state[0] >= 1.0:
        try:
            with open(ctrl) as f:
                _flush_ctrl_state[1] = f.read().strip() not in ("0", "")
        except OSError:
            _flush_ctrl_state[1] = default
        _flush_ctrl_state[0] = now
    return bool(_flush_ctrl_state[1])


def dedup_requested() -> bool:
    return os.environ.get(ENV, "0") not in ("0", "", "false", "False", "off")


# In-server A/B: an optional control file ("1" / "0"), re-read by the scheduler process at
# most once a second; its value rides in the step's connector metadata to every TP worker.
_CTRL_ENV = "VLLM_KVX1_DEDUP_CTRL"
_ctrl_state: list[Any] = [-1e18, True]


def scheduler_mode() -> bool:
    """Scheduler process: whether this step's new loads use the TP-dedup pull."""
    ctrl = os.environ.get(_CTRL_ENV)
    if not ctrl:
        return True
    now = time.monotonic()
    if now - _ctrl_state[0] >= 1.0:
        try:
            with open(ctrl) as f:
                _ctrl_state[1] = f.read().strip() not in ("0", "")
        except OSError:
            _ctrl_state[1] = True
        _ctrl_state[0] = now
    return bool(_ctrl_state[1])


# ------------------------------------------------------------------ CUDA IPC --
# Peer KV buffers are opened with the driver API in THIS process's current context
# (with lazy peer access), so the push kernel can store to them over NVLink and no
# context is created on the peers' devices (torch's IPC rebuild would open them under
# the owner's device index, i.e. in a new context on that GPU).
class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_ubyte * 64)]


_CU: Any = None


def _libcuda():
    global _CU
    if _CU is None:
        lib = ctypes.CDLL("libcuda.so.1")
        lib.cuMemGetAddressRange_v2.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_uint64,
        ]
        lib.cuIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), ctypes.c_uint64]
        lib.cuIpcOpenMemHandle_v2.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            _IpcHandle,
            ctypes.c_uint,
        ]
        for fn in (
            lib.cuMemGetAddressRange_v2,
            lib.cuIpcGetMemHandle,
            lib.cuIpcOpenMemHandle_v2,
        ):
            fn.restype = ctypes.c_int
        _CU = lib
    return _CU


def _ipc_export(ptr: int) -> tuple[bytes, int, int]:
    """(handle bytes, offset of ptr in its allocation, allocation size)."""
    lib = _libcuda()
    base, size = ctypes.c_uint64(), ctypes.c_size_t()
    rc = lib.cuMemGetAddressRange_v2(ctypes.byref(base), ctypes.byref(size), ptr)
    if rc != 0:
        raise RuntimeError("cuMemGetAddressRange failed (%d)" % rc)
    h = _IpcHandle()
    rc = lib.cuIpcGetMemHandle(ctypes.byref(h), base.value)
    if rc != 0:
        raise RuntimeError("cuIpcGetMemHandle failed (%d)" % rc)
    return bytes(h.reserved), int(ptr - base.value), int(size.value)


def _ipc_open(handle: bytes) -> int:
    lib = _libcuda()
    h = _IpcHandle()
    ctypes.memmove(ctypes.addressof(h), handle, 64)
    dptr = ctypes.c_uint64()
    # CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS
    rc = lib.cuIpcOpenMemHandle_v2(ctypes.byref(dptr), h, 1)
    if rc != 0:
        raise RuntimeError("cuIpcOpenMemHandle failed (%d)" % rc)
    return int(dptr.value)


# --------------------------------------------------- VMM (extensible KV cache) --
# The extensible KV cache maps physical chunks (cuMemCreate, FABRIC-exportable when NIXL
# runs on device memory with an IMEX channel) into one VA reservation; legacy IPC rejects
# such memory (cuIpcGetMemHandle -> CUDA_ERROR_INVALID_VALUE). Each chunk is exported as a
# FABRIC handle; a peer imports every chunk and maps it into one reservation of its own at
# the owner's offsets, then grants its device access (P2P over NVLink).
_FABRIC = 0x8  # CU_MEM_HANDLE_TYPE_FABRIC
_PROBE_STEP = 2 << 20  # chunks are mapped at >= 2 MiB granularity


class _FabricHandle(ctypes.Structure):
    _fields_ = [("data", ctypes.c_ubyte * 64)]


class _MemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _MemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _MemLocation), ("flags", ctypes.c_int)]


_VMM_READY = [False]


def _libcuda_vmm():
    lib = _libcuda()
    if not _VMM_READY[0]:
        u64, sz = ctypes.c_uint64, ctypes.c_size_t
        lib.cuMemRetainAllocationHandle.argtypes = [ctypes.POINTER(u64), ctypes.c_void_p]
        lib.cuMemExportToShareableHandle.argtypes = [
            ctypes.c_void_p, u64, ctypes.c_int, ctypes.c_ulonglong]
        lib.cuMemImportFromShareableHandle.argtypes = [
            ctypes.POINTER(u64), ctypes.c_void_p, ctypes.c_int]
        lib.cuMemAddressReserve.argtypes = [
            ctypes.POINTER(u64), sz, sz, u64, ctypes.c_ulonglong]
        lib.cuMemMap.argtypes = [u64, sz, sz, u64, ctypes.c_ulonglong]
        lib.cuMemSetAccess.argtypes = [u64, sz, ctypes.POINTER(_MemAccessDesc), sz]
        lib.cuMemRelease.argtypes = [u64]
        for fn in (
            lib.cuMemRetainAllocationHandle,
            lib.cuMemExportToShareableHandle,
            lib.cuMemImportFromShareableHandle,
            lib.cuMemAddressReserve,
            lib.cuMemMap,
            lib.cuMemSetAccess,
            lib.cuMemRelease,
        ):
            fn.restype = ctypes.c_int
        _VMM_READY[0] = True
    return lib


def _merge_intervals(iv: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for lo, hi in sorted(iv):
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [(a, b) for a, b in out]


def _vmm_chunks(intervals: list[tuple[int, int]], base: int) -> list[tuple[int, int, bytes]]:
    """FABRIC-export the physical chunks mapped under the committed `intervals` (the
    extensible KV cache reserves more VA than it maps: segments' uncommitted tails are
    holes). Returns (offset from `base`, size, handle) per chunk; each chunk's true start
    is found by walking back while the same allocation stays mapped."""
    lib = _libcuda_vmm()

    def handle_at(a: int) -> int | None:
        h = ctypes.c_uint64()
        if lib.cuMemRetainAllocationHandle(ctypes.byref(h), ctypes.c_void_p(a)) != 0:
            return None
        lib.cuMemRelease(h.value)
        return int(h.value)

    runs: list[list[int]] = []  # [chunk start, end, handle value]
    for lo, hi in intervals:
        a = lo - lo % _PROBE_STEP
        while a < hi:
            hv = handle_at(a)
            if hv is None:
                raise RuntimeError("no mapping at +%d inside a committed range" % (a - base))
            if runs and runs[-1][2] == hv and runs[-1][1] == a:
                runs[-1][1] = a + _PROBE_STEP
            elif runs and runs[-1][2] == hv and runs[-1][1] > a:
                pass  # already covered (overlapping probe)
            else:
                start = a
                while start - _PROBE_STEP >= base and handle_at(start - _PROBE_STEP) == hv:
                    start -= _PROBE_STEP
                runs.append([start, a + _PROBE_STEP, hv])
            a += _PROBE_STEP
    out = []
    for first, last, hv in runs:
        h = ctypes.c_uint64()
        rc = lib.cuMemRetainAllocationHandle(ctypes.byref(h), ctypes.c_void_p(first))
        if rc != 0 or int(h.value) != hv:
            raise RuntimeError("chunk handle changed at +%d (%d)" % (first - base, rc))
        fh = _FabricHandle()
        rc = lib.cuMemExportToShareableHandle(ctypes.byref(fh), h.value, _FABRIC, 0)
        lib.cuMemRelease(h.value)
        if rc != 0:
            raise RuntimeError("cuMemExportToShareableHandle(FABRIC) failed (%d)" % rc)
        out.append((first - base, last - first, bytes(fh.data)))
    return out


def _vmm_map(chunks: list[tuple[int, int, bytes]], device_index: int) -> int:
    """Import a peer's chunks into one new reservation at the owner's offsets; its base."""
    lib = _libcuda_vmm()
    span = max(o + n for o, n, _ in chunks)
    va = ctypes.c_uint64()
    rc = lib.cuMemAddressReserve(ctypes.byref(va), span, _PROBE_STEP, 0, 0)
    if rc != 0:
        raise RuntimeError("cuMemAddressReserve failed (%d)" % rc)
    desc = _MemAccessDesc(_MemLocation(1, device_index), 3)  # DEVICE, PROT_READWRITE
    for off, size, hb in chunks:
        fh = _FabricHandle()
        ctypes.memmove(ctypes.addressof(fh), hb, 64)
        h = ctypes.c_uint64()
        rc = lib.cuMemImportFromShareableHandle(ctypes.byref(h), ctypes.byref(fh), _FABRIC)
        if rc != 0:
            raise RuntimeError("cuMemImportFromShareableHandle(FABRIC) failed (%d)" % rc)
        rc = lib.cuMemMap(va.value + off, size, 0, h.value, 0)
        if rc != 0:
            raise RuntimeError("cuMemMap failed (%d)" % rc)
        rc = lib.cuMemSetAccess(va.value + off, size, ctypes.byref(desc), 1)
        if rc != 0:
            raise RuntimeError("cuMemSetAccess failed (%d)" % rc)
        lib.cuMemRelease(h.value)  # the mapping keeps the allocation alive
    return int(va.value)


# GPUDirect RDMA writes that NIXL reports complete need not be visible yet to this GPU's
# own kernels (stock consumes them a scheduler step later; the push reads them at once):
# flush them to the owner before the push kernel reads the landed KV.
_FLUSH_STATE: dict[str, Any] = {"fn": None, "bad": False}


def _flush_rdma_writes() -> bool:
    st = _FLUSH_STATE
    if st["bad"]:
        return False
    if st["fn"] is None:
        lib = _libcuda()
        fn = lib.cuFlushGPUDirectRDMAWrites
        fn.argtypes = [ctypes.c_int, ctypes.c_int]
        fn.restype = ctypes.c_int
        st["fn"] = fn
    # CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX, ..._TO_OWNER
    rc = st["fn"](0, 100)
    if rc != 0:
        st["bad"] = True
        logger.warning("kvx1 dedup: cuFlushGPUDirectRDMAWrites failed (%d); not flushing", rc)
        return False
    return True


_KERNEL: Any = None


def _push_kernel():
    """Copy-rows kernel: table rows [src, nwords, dst_0 .. dst_{NPEER-1}] (int64 addresses
    and 8-byte word counts). Persistent grid; each row is read once and written NPEER times."""
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _kvx1_push_rows(tab_ptr, n_rows, fence_ptr, NPEER: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        offs = tl.arange(0, BLOCK)
        for i in range(pid, n_rows, nprog):
            row = tab_ptr + i * (2 + NPEER)
            src = tl.load(row).to(tl.pointer_type(tl.int64))
            nw = tl.load(row + 1)
            for w in range(0, nw, BLOCK):
                m = (w + offs) < nw
                v = tl.load(src + w + offs, mask=m, volatile=True)
                for p in tl.static_range(NPEER):
                    dst = tl.load(row + 2 + p).to(tl.pointer_type(tl.int64))
                    tl.store(dst + w + offs, v, mask=m)
        # Release at system scope: this CTA's peer (NVLink) stores are visible to other
        # devices before the kernel's completion event is observed.
        tl.atomic_add(fence_ptr + pid, 0, sem="release", scope="sys")

    _KERNEL = _kvx1_push_rows
    return _KERNEL


_CMP_KERNEL: Any = None


def _cmp_kernel():
    """Compare-rows kernel (VLLM_KVX1_VERIFY): rows [local, nwords, peer_0 ..]; out[row, p] is
    the number of 8-byte words where peer p's copy differs from the local one."""
    global _CMP_KERNEL
    if _CMP_KERNEL is not None:
        return _CMP_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _kvx1_cmp_rows(tab_ptr, n_rows, out_ptr, NPEER: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        offs = tl.arange(0, BLOCK)
        for i in range(pid, n_rows, nprog):
            row = tab_ptr + i * (2 + NPEER)
            src = tl.load(row).to(tl.pointer_type(tl.int64))
            nw = tl.load(row + 1)
            for p in tl.static_range(NPEER):
                dst = tl.load(row + 2 + p).to(tl.pointer_type(tl.int64))
                bad = tl.zeros([BLOCK], dtype=tl.int32)
                for w in range(0, nw, BLOCK):
                    m = (w + offs) < nw
                    a = tl.load(src + w + offs, mask=m, other=0, volatile=True)
                    b = tl.load(dst + w + offs, mask=m, other=0, volatile=True)
                    bad += (a != b).to(tl.int32)
                tl.store(out_ptr + i * NPEER + p, tl.sum(bad, axis=0))

    _CMP_KERNEL = _kvx1_cmp_rows
    return _CMP_KERNEL


class KvDedup:
    """Per-worker state of the TP-dedup pull. Create with `KvDedup.setup(worker, kv_caches)`."""

    def __init__(self, worker, peer_region_bases: np.ndarray):
        self.tp_rank = worker.tp_rank
        self.tp_size = worker.world_size
        self.device = torch.device("cuda", torch.cuda.current_device())
        bases = worker.kv_caches_base_addr[worker.engine_id][worker.tp_rank]
        self.region_base = np.asarray(bases, dtype=np.int64)
        self.region_stride = np.asarray(worker.block_stride_per_layer, dtype=np.int64)
        self.region_len = np.asarray(worker.block_len_per_layer, dtype=np.int64)
        self.region_end = self.region_base + self.region_stride * np.asarray(
            worker.region_num_blocks, dtype=np.int64
        )
        # [num_peers, num_regions]: the peers' region bases, mapped into this process.
        self.peer_region_base = peer_region_bases
        self.num_peers = peer_region_bases.shape[0]
        self.stream = torch.cuda.Stream(device=self.device)
        # Lower number = higher priority; out-of-range values map to the highest.
        self.stream_hi = torch.cuda.Stream(device=self.device, priority=-5)
        self._fence: torch.Tensor | None = None
        # req_id -> list of (local regions, cache groups, local block ids per group)
        self.plans: dict[str, list[tuple[list[int], list[int], list[list[int]]]]] = {}
        # req_id -> (event, t_launch, nbytes, nrows, host_ms)
        self.pushing: dict[str, tuple[torch.cuda.Event, float, int, int, float]] = {}
        self.engaged_reqs: set[str] = set()
        # req_id -> the scheduler's per-step decision (metadata.kvx1_dedup).
        self.req_mode: dict[str, bool] = {}
        self._first_push_logged = False
        # VLLM_KVX1_VERIFY state: region -> cache group; req_id -> (dedup, flushed, local
        # block ids per group); in-flight compares; totals per mode.
        self.verify_on = verify_requested()
        self.region_group: dict[int, int] = {}
        self.footprint: dict[str, tuple[bool, list[list[int]]]] = {}
        self.push_flushed: dict[str, bool] = {}
        self.verifying: list[tuple] = []
        self._vst: dict[str, list[int]] = {}
        self._stats_t0 = time.monotonic()
        self._st: dict[str, list[float]] = {"ms": [], "host_ms": [], "gb": []}

    # ---------------------------------------------------------------- setup --
    @classmethod
    def setup(cls, worker, kv_caches: dict[str, torch.Tensor]) -> KvDedup | None:
        """Collective over the TP group (every TP rank calls it from register_kv_caches)."""
        if not dedup_requested():
            return None
        from vllm.distributed.parallel_state import get_tp_group

        tp_size = worker.world_size
        reason = None
        if tp_size <= 1:
            return None
        if not worker.use_mla or worker._has_mamba:
            reason = "not a pure MLA model"
        elif worker.use_host_buffer or worker._mixed_mem_types:
            reason = "host-buffer / mixed-memory KV registration"
        elif worker.dcp_size > 1 or getattr(worker, "pcp_dcp_sharded", False):
            reason = "DCP / PCP"
        payload: Any = None
        if reason is None:
            torch.cuda.synchronize()
            bases = [int(b) for b in worker.kv_caches_base_addr[worker.engine_id][worker.tp_rank]]
            ends = [
                b + int(n) * int(st)
                for b, n, st in zip(
                    bases, worker.region_num_blocks, worker.block_stride_per_layer
                )
            ]
            span_lo, span_hi = min(bases), max(ends)
            offsets = [b - span_lo for b in bases]
            intervals = _merge_intervals(list(zip(bases, ends)))
            vbase = span_lo - span_lo % _PROBE_STEP
            try:
                # cudaMalloc'd KV (extensible KV cache off): legacy CUDA IPC.
                allocs: dict[bytes, int] = {}
                handles: list[bytes] = []
                region_loc = []
                for b in bases:
                    hb, off, _ = _ipc_export(b)
                    if hb not in allocs:
                        allocs[hb] = len(handles)
                        handles.append(hb)
                    region_loc.append((allocs[hb], off))
                payload = ("ipc", worker.tp_rank, offsets, region_loc, handles)
            except Exception as e_ipc:  # noqa: BLE001
                try:
                    # VMM-mapped KV (extensible KV cache): FABRIC handles per chunk.
                    chunks = _vmm_chunks(intervals, vbase)
                    payload = ("vmm", worker.tp_rank, offsets, span_lo - vbase, chunks)
                except Exception as e_vmm:  # noqa: BLE001
                    reason = "IPC export failed: legacy %r; VMM %r" % (e_ipc, e_vmm)
        group = get_tp_group().cpu_group
        gathered: list[Any] = [None] * tp_size
        torch.distributed.all_gather_object(gathered, (reason, payload), group=group)
        reasons = [g[0] for g in gathered if g[0] is not None]
        peer_bases = None
        if not reasons:
            try:
                mine = payload
                peers = sorted(
                    (g[1] for g in gathered if g[1][1] != worker.tp_rank),
                    key=lambda x: x[1],
                )
                rows = []
                dev = torch.cuda.current_device()
                for pl in peers:
                    kind, prank, offsets = pl[0], pl[1], pl[2]
                    if offsets != mine[2]:
                        raise RuntimeError("TP peer %d has a different KV layout" % prank)
                    if kind == "ipc":
                        region_loc, handles = pl[3], pl[4]
                        mapped = [_ipc_open(hb) for hb in handles]
                        rows.append([mapped[i] + off for (i, off) in region_loc])
                    else:
                        head, chunks = pl[3], pl[4]
                        va = _vmm_map(chunks, dev)
                        rows.append([va + head + o for o in offsets])
                peer_bases = np.asarray(rows, dtype=np.int64)
                kinds = sorted({pl[0] for pl in peers})
            except Exception as e:  # noqa: BLE001
                reasons.append("IPC map failed on rank %d: %r" % (worker.tp_rank, e))
        # Engage only if every rank mapped its peers.
        ok: list[Any] = [None] * tp_size
        torch.distributed.all_gather_object(ok, not reasons, group=group)
        if not all(ok):
            logger.warning(
                "kvx1 dedup: NOT engaged on TP rank %d (%s); stock pulls.",
                worker.tp_rank,
                "; ".join(reasons) or "another TP rank could not map its peers",
            )
            return None
        assert peer_bases is not None
        # Prove every peer mapping with a kernel read-back before trusting it: each rank
        # writes a marker into the first 8 bytes of its first region, every rank copies
        # its peers' markers into local memory with the push kernel, then restores.
        dedup = cls(worker, peer_bases)
        warm_err = None
        try:
            dedup._warmup()
        except Exception as e:  # noqa: BLE001
            warm_err = "kernel warmup failed on rank %d: %r" % (worker.tp_rank, e)
        # _readback always runs both of its barriers, so ranks cannot deadlock.
        verdict = dedup._readback(group, skip=warm_err is not None) or warm_err
        okv: list[Any] = [None] * tp_size
        torch.distributed.all_gather_object(okv, verdict, group=group)
        bad = [v for v in okv if v is not None]
        if bad:
            logger.warning("kvx1 dedup: NOT engaged on TP rank %d (%s); stock pulls.",
                           worker.tp_rank, "; ".join(bad))
            return None
        logger.info(
            "kvx1 dedup: engaged on TP rank %d of %d (reads P stages s %% %d == %d, "
            "pushes to %d peers over NVLink; %d regions; peer KV via %s)",
            worker.tp_rank,
            tp_size,
            tp_size,
            worker.tp_rank,
            peer_bases.shape[0],
            peer_bases.shape[1],
            payload[0],
        )
        return dedup

    # ------------------------------------------------------------ read side --
    def owns_stage(self, pp_rank: int) -> bool:
        return pp_rank % self.tp_size == self.tp_rank

    def record_plan(
        self,
        req_id: str,
        regions: list[int],
        groups: list[int],
        local_block_ids: list[list[int]],
    ) -> None:
        self.plans.setdefault(req_id, []).append(
            (list(regions), list(groups), [list(g) for g in local_block_ids])
        )

    # ------------------------------------------------------------ push side --
    def _rows(self, req_id: str) -> np.ndarray | None:
        """Kernel table for req_id: rows [src, nwords, dst per peer] (vectorized)."""
        plans = self.plans.pop(req_id, None)
        if not plans:
            return None
        by_group: dict[int, tuple[set[int], list[int]]] = {}
        for regions, groups, block_ids in plans:
            for r, g in zip(regions, groups):
                if g < len(block_ids) and len(block_ids[g]):
                    entry = by_group.setdefault(g, (set(), block_ids[g]))
                    entry[0].add(int(r))
        tab = self._table(by_group)
        return None if tab is None else tab[0]

    def _table(self, by_group: dict[int, tuple[set[int], list[int]]]):
        """(table, row region, row first block) over {group: (regions, blocks)}: rows
        [src, nwords, dst per peer], one per (region, run of consecutive blocks), cut into
        256 KB pieces. None if empty."""
        srcs, dsts, nbs, rgs, bks = [], [], [], [], []
        for _, (regs_set, blocks) in by_group.items():
            b = np.unique(np.asarray(blocks, dtype=np.int64))
            if not b.size:
                continue
            regs = np.asarray(sorted(regs_set), dtype=np.int64)
            stride = self.region_stride[regs]
            blen = self.region_len[regs]
            dense = stride == blen
            if dense.any():
                # runs of consecutive blocks, one row per (region, run)
                brk = np.flatnonzero(np.diff(b) != 1) + 1
                starts = np.concatenate(([0], brk))
                lens = np.diff(np.concatenate((starts, [len(b)])))
                b0 = b[starts]
                rd = regs[dense]
                off = b0[None, :] * self.region_stride[rd][:, None]
                srcs.append((self.region_base[rd][:, None] + off).ravel())
                nbs.append((lens[None, :] * self.region_len[rd][:, None]).ravel())
                dsts.append(
                    (self.peer_region_base[:, rd][:, :, None] + off[None]).reshape(
                        self.num_peers, -1
                    )
                )
                rgs.append(np.repeat(rd, len(b0)))
                bks.append(np.tile(b0, len(rd)))
            if (~dense).any():
                rs = regs[~dense]
                off = b[None, :] * self.region_stride[rs][:, None]
                srcs.append((self.region_base[rs][:, None] + off).ravel())
                nbs.append(
                    np.broadcast_to(self.region_len[rs][:, None], off.shape).ravel()
                )
                dsts.append(
                    (self.peer_region_base[:, rs][:, :, None] + off[None]).reshape(
                        self.num_peers, -1
                    )
                )
                rgs.append(np.repeat(rs, len(b)))
                bks.append(np.tile(b, len(rs)))
        if not srcs:
            return None
        src = np.concatenate(srcs)
        nbytes = np.concatenate(nbs)
        dst = np.concatenate(dsts, axis=1)
        rg = np.concatenate(rgs)
        bk = np.concatenate(bks)
        # Chunk long runs into fixed work items for the persistent grid.
        pieces = (nbytes + _CHUNK_BYTES - 1) // _CHUNK_BYTES
        if pieces.max() > 1:
            rep = np.repeat(np.arange(len(nbytes)), pieces)
            k = np.arange(len(rep)) - np.repeat(np.cumsum(pieces) - pieces, pieces)
            o = k * _CHUNK_BYTES
            nbytes = np.minimum(_CHUNK_BYTES, nbytes[rep] - o)
            src = src[rep] + o
            dst = dst[:, rep] + o[None, :]
            rg = rg[rep]
            bk = bk[rep] + o // self.region_stride[rg]
        tab = np.empty((len(src), 2 + self.num_peers), dtype=np.int64)
        tab[:, 0] = src
        tab[:, 1] = nbytes // 8
        tab[:, 2:] = dst.T
        return tab, rg, bk

    def _launch(self, tab: np.ndarray, push: bool = False) -> torch.cuda.Event:
        stream = self.stream_hi if push and _push_high_prio() else self.stream
        with torch.cuda.stream(stream):
            t = torch.from_numpy(tab).pin_memory().to(self.device, non_blocking=True)
            grid = (max(1, min(_push_ctas(), tab.shape[0])),)
            if self._fence is None or self._fence.numel() < grid[0]:
                self._fence = torch.zeros(max(256, grid[0]), dtype=torch.int32, device=self.device)
            _push_kernel()[grid](t, tab.shape[0], self._fence, NPEER=self.num_peers, BLOCK=1024)
            ev = torch.cuda.Event()
            ev.record(stream)
        return ev

    def _warmup(self) -> None:
        """Compile the kernel at boot (row counts both divisible and not by 16), local copies only."""
        scratch = torch.zeros(1 << 16, dtype=torch.int64, device=self.device)
        base = scratch.data_ptr()
        for n in (17, 32):
            tab = np.zeros((n, 2 + self.num_peers), dtype=np.int64)
            tab[:, 0] = base
            tab[:, 1] = 128
            for p in range(self.num_peers):
                tab[:, 2 + p] = base + 8 * 1024 * (p + 1)
            self._launch(tab).synchronize()
            if self.verify_on:
                try:
                    out = torch.zeros(n * self.num_peers, dtype=torch.int32, device=self.device)
                    _cmp_kernel()[(4,)](torch.from_numpy(tab).to(self.device), n, out,
                                        NPEER=self.num_peers, BLOCK=1024)
                    torch.cuda.synchronize()
                except Exception as e:  # noqa: BLE001
                    logger.error("kvx1 verify: compare kernel failed at warmup (%r); verify off", e)
                    self.verify_on = False
        del scratch

    def _readback(self, group, skip: bool = False) -> str | None:
        """Marker read-back through every peer mapping, by a kernel. None = all proved.

        One marker in the first word of the first region of every committed interval
        (the extensible KV cache's segments are separated by unmapped VA). Collective over
        the TP group: both barriers always run, whatever fails locally."""
        err = None
        firsts, hi = [], -1
        for i in np.argsort(self.region_base).tolist():
            b = int(self.region_base[i])
            if b >= hi:
                firsts.append(i)
            hi = max(hi, int(self.region_end[i]))
        words = [int(self.region_base[i]) for i in firsts]
        nw = len(words)
        np_ = self.num_peers
        old = None
        try:
            if skip:
                raise RuntimeError("skipped")
            old = torch.zeros(nw, dtype=torch.int64, device=self.device)
            loc = torch.tensor(
                [0x6B76783100000000 + (self.tp_rank << 16) + k for k in range(nw)],
                dtype=torch.int64,
                device=self.device,
            )
            for k, w in enumerate(words):  # save my words, then write the markers
                self._launch(np.array([[w, 1] + [old.data_ptr() + 8 * k] * np_],
                                      dtype=np.int64)).synchronize()
                self._launch(np.array([[loc.data_ptr() + 8 * k, 1] + [w] * np_],
                                      dtype=np.int64)).synchronize()
        except Exception as e:  # noqa: BLE001
            err = "marker write on rank %d: %r" % (self.tp_rank, e)
        torch.distributed.barrier(group=group)
        got = None
        try:
            if err is None:
                out = torch.zeros(np_ * nw, dtype=torch.int64, device=self.device)
                for p in range(np_):
                    for k, i in enumerate(firsts):
                        src = int(self.peer_region_base[p, i])
                        dst = out.data_ptr() + 8 * (p * nw + k)
                        self._launch(np.array([[src, 1] + [dst] * np_],
                                              dtype=np.int64)).synchronize()
                got = out.cpu().tolist()
        except Exception as e:  # noqa: BLE001
            err = "peer read on rank %d: %r" % (self.tp_rank, e)
        torch.distributed.barrier(group=group)
        try:
            if old is not None:
                for k, w in enumerate(words):
                    self._launch(np.array([[old.data_ptr() + 8 * k, 1] + [w] * np_],
                                          dtype=np.int64)).synchronize()
        except Exception as e:  # noqa: BLE001
            err = err or "restore on rank %d: %r" % (self.tp_rank, e)
        if err is not None:
            return err
        peer_ranks = [r for r in range(self.tp_size) if r != self.tp_rank]
        want = [0x6B76783100000000 + (r << 16) + k for r in peer_ranks for k in range(nw)]
        if got != want:
            bad = [(i, hex(g), hex(w)) for i, (g, w) in enumerate(zip(got or [], want)) if g != w]
            return "rank %d read-back mismatch over %d intervals: %s" % (
                self.tp_rank, nw, bad[:4])
        logger.info("kvx1 dedup: read-back PASS on TP rank %d (%d peers x %d intervals)",
                    self.tp_rank, np_, nw)
        return None

    def start_push(self, req_id: str) -> bool:
        """Launch the push of this rank's regions for req_id. False: nothing to push."""
        t0 = time.perf_counter()
        tab = self._rows(req_id)
        if tab is None:
            return False
        nbytes = int(tab[:, 1].sum()) * 8
        ev = self._launch(tab, push=True)
        host_ms = 1e3 * (time.perf_counter() - t0)
        self.pushing[req_id] = (ev, time.perf_counter(), nbytes, tab.shape[0], host_ms)
        if not self._first_push_logged:
            self._first_push_logged = True
            logger.info(
                "kvx1 dedup: first push on TP rank %d: %d rows, %.1f MB to each of %d peers"
                " (host %.2f ms)",
                self.tp_rank,
                tab.shape[0],
                nbytes / 1e6,
                self.num_peers,
                host_ms,
            )
        return True

    def hold_and_release(
        self, done_recving: set[str], failed: set[str]
    ) -> tuple[set[str], set[str]]:
        """Hold this step's landed requests until their push lands; release landed pushes."""
        out = set()
        flushed = False
        if any(r in self.engaged_reqs and r not in failed for r in done_recving):
            flushed = _flush_on() and _flush_rdma_writes()
        for req_id in done_recving:
            self.req_mode.pop(req_id, None)
            if req_id in failed:
                self.footprint.pop(req_id, None)
            if self.verify_on and req_id in self.engaged_reqs:
                self.push_flushed[req_id] = flushed
            if req_id in failed or req_id not in self.engaged_reqs:
                self.plans.pop(req_id, None)
                self.engaged_reqs.discard(req_id)
                out.add(req_id)
                continue
            try:
                started = self.start_push(req_id)
            except Exception as e:  # noqa: BLE001
                logger.error("kvx1 dedup: push launch failed for %s: %r", req_id, e)
                self.engaged_reqs.discard(req_id)
                failed.add(req_id)
                out.add(req_id)
                continue
            if not started:
                self.engaged_reqs.discard(req_id)
                out.add(req_id)
        now = time.perf_counter()
        for req_id, (ev, t_launch, nbytes, nrows, host_ms) in list(self.pushing.items()):
            if ev.query():
                del self.pushing[req_id]
                self.engaged_reqs.discard(req_id)
                out.add(req_id)
                self._st["ms"].append(1e3 * (now - t_launch))
                self._st["host_ms"].append(host_ms)
                self._st["gb"].append(nbytes * self.num_peers / 1e9)
        if self.verifying:
            self.poll_verify()
        self._maybe_log_stats()
        return out, failed

    # ---------------------------------------------------------------- verify --
    def note_footprint(self, req_id: str, dedup: bool, stages, local_block_ids) -> None:
        """VLLM_KVX1_VERIFY: remember a loaded request's blocks (and the region -> group map)."""
        if not self.region_group:
            for stage in stages:
                for r, g in zip(stage.pairs.local, stage.pairs.group):
                    self.region_group[int(r)] = int(g)
        while len(self.footprint) > 4096:
            self.footprint.pop(next(iter(self.footprint)))
        self.footprint[req_id] = (bool(dedup), [list(g) for g in local_block_ids])

    def verify(self, req_ids) -> None:
        """Launch the replica compare for requests every TP worker has finished loading."""
        if not self.verify_on:
            return
        try:
            self._verify(req_ids)
        except Exception as e:  # noqa: BLE001 - a debug aid must never take the engine down
            logger.error("kvx1 verify: launch failed (%r); verify off", e)
            self.verify_on = False

    def _verify(self, req_ids) -> None:
        for req_id in req_ids:
            fp = self.footprint.pop(req_id, None)
            if fp is None:
                continue
            dedup, block_ids = fp
            by_group: dict[int, tuple[set[int], list[int]]] = {}
            for r, g in self.region_group.items():
                if g < len(block_ids) and len(block_ids[g]) > 1:
                    # The last block may already take this step's decode tokens.
                    by_group.setdefault(g, (set(), block_ids[g][:-1]))[0].add(r)
            res = self._table(by_group) if by_group else None
            if res is None:
                continue
            tab, rg, bk = res
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                t = torch.from_numpy(tab).pin_memory().to(self.device, non_blocking=True)
                out = torch.zeros(tab.shape[0] * self.num_peers, dtype=torch.int32,
                                  device=self.device)
                grid = (max(1, min(132, tab.shape[0])),)
                _cmp_kernel()[grid](t, tab.shape[0], out, NPEER=self.num_peers, BLOCK=1024)
                ev = torch.cuda.Event()
                ev.record(self.stream)
            flushed = self.push_flushed.pop(req_id, None)
            self.verifying.append((req_id, dedup, flushed, tab, rg, bk, t, out, ev))

    def poll_verify(self) -> None:
        try:
            self._poll_verify()
        except Exception as e:  # noqa: BLE001
            logger.error("kvx1 verify: poll failed (%r); verify off", e)
            self.verify_on = False
            self.verifying = []

    def _poll_verify(self) -> None:
        keep = []
        peer_ranks = [r for r in range(self.tp_size) if r != self.tp_rank]
        for item in self.verifying:
            req_id, dedup, flushed, tab, rg, bk, t, out, ev = item
            if not ev.query():
                keep.append(item)
                continue
            bad = out.view(-1, self.num_peers).cpu().numpy()
            mode = "dedup" if dedup else "stock"
            st = self._vst.setdefault(mode, [0, 0, 0])
            st[0] += 1
            mb = float(tab[:, 1].sum()) * 8 / 1e6
            rows_bad = bad > 0
            if rows_bad.any():
                st[1] += 1
                st[2] += int(bad.sum())
                i, p = (int(x) for x in np.argwhere(rows_bad)[0])
                regs = np.unique(rg[rows_bad.any(axis=1)])
                logger.warning(
                    "kvx1 verify (TP rank %d): %s %s flush %s: MISMATCH in %d of %d rows "
                    "(%.1f MB per peer); bad words per peer %s; %d regions %s; first: "
                    "region %d block %d vs TP rank %d",
                    self.tp_rank, req_id, mode, flushed, int(rows_bad.any(axis=1).sum()),
                    len(tab), mb, {peer_ranks[q]: int(bad[:, q].sum())
                                   for q in range(self.num_peers)},
                    len(regs), regs[:12].tolist(), int(rg[i]), int(bk[i]), peer_ranks[p])
            else:
                logger.info(
                    "kvx1 verify (TP rank %d): %s %s flush %s: identical (%d rows, %.1f MB "
                    "per peer)", self.tp_rank, req_id, mode, flushed, len(tab), mb)
        self.verifying = keep

    def _maybe_log_stats(self) -> None:
        now = time.monotonic()
        if now - self._stats_t0 < _STATS_PERIOD_S:
            return
        ms = sorted(self._st["ms"])
        if ms:
            logger.info(
                "kvx1 dedup (%.0f s, TP rank %d): pushes %d, %.1f GB written to peers; "
                "push ms p50 %.1f p90 %.1f max %.1f; host ms mean %.2f; in flight %d",
                now - self._stats_t0,
                self.tp_rank,
                len(ms),
                sum(self._st["gb"]),
                ms[len(ms) // 2],
                ms[int(0.9 * (len(ms) - 1))],
                ms[-1],
                sum(self._st["host_ms"]) / len(ms),
                len(self.pushing),
            )
        if self._vst:
            logger.info("kvx1 verify totals (TP rank %d): %s", self.tp_rank, "; ".join(
                "%s %d reqs, %d mismatching (%d words)" % (k, v[0], v[1], v[2])
                for k, v in sorted(self._vst.items())))
        self._stats_t0 = now
        self._st = {"ms": [], "host_ms": [], "gb": []}
