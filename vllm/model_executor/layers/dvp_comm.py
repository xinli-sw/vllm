# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-shot DP-group collectives for the DP vocab-parallel LM head, any world size.

vLLM's CustomAllreduce (whose MNNVL Lamport all-gather mtail D3 uses) is compiled for
world sizes 2-16, so DEP32 (32 DP ranks over 8 trays of one NVL72) falls back to NCCL,
whose ring all-gather is latency-bound at 32 ranks (31 hops, ~80-110 us per head
evaluation for 0.1-0.6 MB per rank). This communicator runs on a torch symmetric-memory
buffer over the DP group (multicast + unicast peer mappings) with two JIT kernels
(``csrc/dvp_comm.cu``, built with FlashInfer's toolchain):

* ``custom_all_gather(x)``: one multicast store per payload packet (one NVLink hop), then
  every rank polls its own buffer (Lamport sentinels): the row gather of every head
  evaluation and the (max, id) pair gather of the greedy draft heads;
* ``all_to_all_rows(local, maxc)``: the verify head's logits return. Rank i stores the
  rows of rank j (block j of its ``[dp * maxc, S]`` slice logits) straight into rank j's
  buffer, and rank j writes them into ``[maxc, dp * S]`` = its rows' logits over the
  whole vocab (no NCCL all-to-all, no permute).

Pure data movement: every non-NaN payload arrives bit for bit (see the .cu header).
Both calls are CUDA-graph safe (device-side stage state) and must be made by every rank
of the group in the same order, as the DP vocab-parallel head does (lock-step DP).
"""

from __future__ import annotations

import functools
import hashlib
import logging
import os
from pathlib import Path

import torch
import torch.distributed as dist

logger = logging.getLogger("vllm." + __name__)

_CSRC = Path(__file__).parent / "csrc" / "dvp_comm.cu"
_STAGES = 3

REARM_ENV = "VLLM_DVP_REARM"
_REARM_FEATURE = "dvp_rearm"


@functools.cache
def rearm_mode() -> str:
    """kdraft K1, ``VLLM_DVP_REARM``: every all-gather re-arms the stage of the
    previous call on this channel with its own grid. The greedy draft heads'
    (value, id) pair gathers run 1-2 CTAs (16 rows x 16 ranks of 8-byte pairs),
    and each re-arms the previous draft-row gather's stage (3.1 MB at DEP16 L16):
    ~27 us instead of ~11 per pair gather, three per step at K3 (DEP16 L16
    profile). ``auto`` / ``1`` (default): launch at least
    ``VLLM_DVP_REARM_CTAS`` (128) CTAs per all-gather, the extra ones only re-arm;
    ``0``: grid from the payload only (stock); ``ab``: lock-step A/B (arm 1 on).
    Pure launch geometry: the payload and the protocol are unchanged."""
    raw = os.environ.get(REARM_ENV, "auto").strip().lower() or "auto"
    if raw in ("auto", "1", "on"):
        return "1"
    if raw in ("0", "off"):
        return "0"
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            # The draft heads run inside the drafter's FULL graphs, captured per
            # arm once a feature is registered; the verify head runs eagerly.
            lab.register(_REARM_FEATURE)
            return "ab"
        except (ImportError, TypeError):
            logger.warning("%s=ab needs lockstep_ab; on", REARM_ENV)
            return "1"
    logger.warning("%s=%s not understood; on", REARM_ENV, raw)
    return "1"


V3_ENV = "VLLM_DVP_COMM_V"
_V3_FEATURE = "dvp_v3"
_V3_STAGES = 2


def _round128(n: int) -> int:
    return (n + 127) // 128 * 128


@functools.cache
def v3_mode() -> str:
    """kdraft2 DVP v3, ``VLLM_DVP_COMM_V``: the row gathers (payloads of at least
    ``VLLM_DVP_V3_MIN_BYTES``, default 64 KiB: the greedy pair gathers stay on v1)
    and the verify all-to-all move with bulk async copies (TMA) and complete on
    per-sender counters instead of v1's per-packet Lamport sentinels (no re-arm, no
    sanitizing; every bit moves unchanged). ``1`` (default): v1; ``3``: v3;
    ``ab``: lock-step A/B (arm 1 = v3). Pure transport."""
    raw = os.environ.get(V3_ENV, "1").strip().lower() or "1"
    if raw in ("1", "v1", "0", "off"):
        return "1"
    if raw in ("3", "v3", "on"):
        return "3"
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_V3_FEATURE)
            return "ab"
        except (ImportError, TypeError):
            logger.warning("%s=ab needs lockstep_ab; v1", V3_ENV)
            return "1"
    logger.warning("%s=%s not understood; v1", V3_ENV, raw)
    return "1"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        logger.warning("%s=%r is not an integer; %d", name, os.environ.get(name), default)
        return default


def _mc_bulk() -> bool:
    """Build the bulk-multicast gather (multimem.cp.async.bulk: CUDA 13.5 ptxas, sm_100+).
    ``VLLM_DVP_V3_MC_BULK``: default on when the v3 transport is requested."""
    raw = os.environ.get("VLLM_DVP_V3_MC_BULK", "")
    if raw:
        return raw == "1"
    return os.environ.get(V3_ENV, "1").strip().lower() in ("3", "v3", "on", "ab")


@functools.cache
def _module():
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    digest = hashlib.sha256(_CSRC.read_bytes()).hexdigest()[:10]
    nvcc_flags = current_compilation_context.get_nvcc_flags_list()
    tag = ""
    if _mc_bulk():
        # v3 gather mode 2 (bulk multicast copies): needs multimem.cp.async.bulk in ptxas.
        nvcc_flags = list(nvcc_flags) + ["-DDVP3_MC_BULK"]
        tag = "_mcb"
    spec = gen_jit_spec(
        f"dvp_comm_{digest}{tag}",
        [_CSRC],
        extra_cuda_cflags=nvcc_flags,
        extra_include_paths=[str(jit_env.FLASHINFER_CSRC_DIR)],
    )
    return spec.build_and_load()


def _round16(n: int) -> int:
    return (n + 15) // 16 * 16


class DVPComm:
    """One-shot all-gather / all-to-all over a DP group (see the module doc).

    `cpu_group`: the group's gloo process group (symmetric-memory rendezvous).
    `max_gather_bytes`: largest per-rank all-gather payload; `max_a2a_bytes`: largest
    per-rank all-to-all receive (maxc * dp * S * itemsize).
    """

    def __init__(
        self,
        cpu_group,
        device: torch.device,
        max_gather_bytes: int,
        max_a2a_bytes: int,
        use_multicast: bool = True,
        v3: bool | None = None,
    ) -> None:
        import torch.distributed._symmetric_memory as symm_mem

        self.disabled = True
        self.rank = dist.get_rank(group=cpu_group)
        self.world_size = dist.get_world_size(group=cpu_group)
        self.device = device
        self.max_gather_bytes = _round16(max_gather_bytes)
        self.ag_stage = self.max_gather_bytes * self.world_size
        self.a2a_stage = _round16(max_a2a_bytes)
        self.ag_off = 0
        self.a2a_off = _STAGES * self.ag_stage
        total = self.a2a_off + _STAGES * self.a2a_stage
        # kdraft2 v3 regions: 2 gather stages, 2 all-to-all stages, then per-sender
        # 64-bit completion counters (gather, all-to-all), all in the symmetric buffer.
        self.v3 = (v3_mode() != "1") if v3 is None else bool(v3)
        if self.v3:
            self.ag3_off = _round128(total)
            self.a2a3_off = self.ag3_off + _V3_STAGES * self.ag_stage
            # counters [2 call parities][world] per channel
            self.cnt3_ag_off = _round128(self.a2a3_off + _V3_STAGES * self.a2a_stage)
            self.cnt3_a2a_off = self.cnt3_ag_off + _round128(16 * self.world_size)
            total = self.cnt3_a2a_off + _round128(16 * self.world_size)
        # Build before any rank allocates; every rank learns whether all could,
        # so the group takes the same path (a failure leaves NCCL in place).
        built = 1
        try:
            _module()
        except Exception as e:  # noqa: BLE001
            logger.warning("dvp_comm: JIT build failed: %s", e)
            built = 0
        flag = torch.tensor([built], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=cpu_group)
        if int(flag.item()) == 0:
            raise RuntimeError("dvp_comm: the JIT module did not build on every rank")
        buf = symm_mem.empty(total, dtype=torch.uint8, device=device)
        handle = symm_mem.rendezvous(buf, cpu_group.group_name)
        peers = [
            handle.get_buffer(r, (total,), torch.uint8, storage_offset=0).data_ptr()
            for r in range(self.world_size)
        ]
        self.multicast_ptr = int(handle.multicast_ptr)
        mc = torch.tensor([1 if (use_multicast and self.multicast_ptr) else 0], dtype=torch.int32)
        dist.all_reduce(mc, op=dist.ReduceOp.MIN, group=cpu_group)
        self.use_mc = bool(mc.item())
        # Sentinel 0xFFFFFFFF in every word of every stage; stage state zeroed.
        buf.fill_(0xFF)
        self.state = torch.zeros(2, 8, dtype=torch.int32, device=device)
        if self.v3:
            buf[self.cnt3_ag_off : self.cnt3_a2a_off + _round128(16 * self.world_size)].zero_()
            # [0] gather, [1] all-to-all: stage, arrivals, packets per sender so far
            self.state3 = torch.zeros(2, 4, dtype=torch.int64, device=device)
            self.peers3_ag = torch.tensor(
                [p + self.ag3_off for p in peers], dtype=torch.int64, device=device
            )
            self.peers3_a2a = torch.tensor(
                [p + self.a2a3_off for p in peers], dtype=torch.int64, device=device
            )
            self.pcnt3_ag = torch.tensor(
                [p + self.cnt3_ag_off for p in peers], dtype=torch.int64, device=device
            )
            self.pcnt3_a2a = torch.tensor(
                [p + self.cnt3_a2a_off for p in peers], dtype=torch.int64, device=device
            )
            self.sms = torch.cuda.get_device_properties(device).multi_processor_count
            # Defaults (kdraft2 bench); each overridable per call (bench) or by env.
            # Bench winners at DEP16 L16 / L12 (kd2_bench.py, verify head in context
            # -16.1 / -14.0 us): bulk-multicast gather (mode 2) on 48 CTAs with 16 KiB
            # items, bulk all-to-all on 64 CTAs, both zero copy.
            self.v3_min_bytes = _env_int("VLLM_DVP_V3_MIN_BYTES", 65536)
            self.v3_ag_mode = _env_int("VLLM_DVP_V3_AG_MODE", 2 if _mc_bulk() else 0)
            self.v3_ag_ctas = _env_int(
                "VLLM_DVP_V3_AG_CTAS", 48 if self.v3_ag_mode == 2 else 64
            )
            self.v3_ag_chunk = _env_int("VLLM_DVP_V3_AG_CHUNK", 16384)
            self.v3_a2a_ctas = _env_int("VLLM_DVP_V3_A2A_CTAS", 64)
            self.v3_a2a_chunk = _env_int("VLLM_DVP_V3_A2A_CHUNK", 0)  # 0: one row per item
            self.v3_a2a_sm = _env_int("VLLM_DVP_V3_A2A_SM", 0)
            self.v3_zero_copy = _env_int("VLLM_DVP_V3_ZC", 1)
            self._v3_logged: set[str] = set()
        self.peers_ag = torch.tensor(
            [p + self.ag_off for p in peers], dtype=torch.int64, device=device
        )
        self.peers_a2a = torch.tensor(
            [p + self.a2a_off for p in peers], dtype=torch.int64, device=device
        )
        self.local_ptr = buf.data_ptr()
        self._buf, self._handle = buf, handle  # keep alive
        self.ctas = 4 * torch.cuda.get_device_properties(device).multi_processor_count
        self.pdl = os.environ.get("VLLM_DVP_COMM_PDL", "1") != "0"
        self.rearm_ctas = max(0, int(os.environ.get("VLLM_DVP_REARM_CTAS", "128")))
        self._rearm_logged = False
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)
        self.disabled = False
        # Attributes dvp_fast's checks read on a CustomAllreduce.
        self.mnnvl_multicast_ptr = self.multicast_ptr
        self.fully_connected = True
        logger.info(
            "dvp_comm: DP world %d, rank %d, %s, gather <= %d B/rank, all-to-all <= %d B, "
            "%.1f MiB symmetric; kdraft K1 all-gather re-arm over >= %d CTAs: %s",
            self.world_size,
            self.rank,
            "multicast" if self.use_mc else "unicast fan-out",
            self.max_gather_bytes,
            self.a2a_stage,
            total / 2**20,
            self.rearm_ctas,
            rearm_mode(),
        )

    def _min_ctas(self) -> int:
        """kdraft K1: the all-gather's minimum grid for this call (0 = stock)."""
        mode = rearm_mode()
        if mode == "0":
            return 0
        if mode == "ab":
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is not None and lab.current_arm() != 1:
                return 0
        return self.rearm_ctas

    def custom_all_gather(self, x: torch.Tensor) -> torch.Tensor | None:
        """Dim-0 all-gather ([n, ...] -> [world * n, ...]), or None if x does not fit."""
        if self.disabled:
            return None
        x = x.contiguous()
        nbytes = x.numel() * x.element_size()
        if nbytes == 0 or nbytes % 16 or nbytes > self.max_gather_bytes:
            return None
        out = torch.empty((x.shape[0] * self.world_size,) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)
        min_ctas = self._min_ctas()
        if min_ctas > 0 and not self._rearm_logged:
            n_pkt = nbytes // 16
            gy = (self.world_size + 7) // 8
            if (n_pkt + 127) // 128 * gy < min_ctas:
                self._rearm_logged = True
                logger.info(
                    "kdraft K1 engaged: dvp all-gather of %d B/rank (%d packets) on >= %d CTAs "
                    "(payload grid %d) [rank %d]",
                    nbytes,
                    n_pkt,
                    min_ctas,
                    (n_pkt + 127) // 128 * gy,
                    self.rank,
                )
        _module().dvp_all_gather(
            x,
            out,
            self.multicast_ptr + self.ag_off,
            self.local_ptr + self.ag_off,
            self.state[0],
            self.ag_stage,
            self.rank,
            self.world_size,
            nbytes,
            self.peers_ag,
            self.use_mc,
            self.pdl,
            min_ctas,
        )
        return out

    def all_to_all_rows(self, local: torch.Tensor, maxc: int) -> torch.Tensor | None:
        """[world * maxc, S] (block j = rows of rank j) -> [maxc, world * S]: this rank's
        rows over every rank's slice, rank i's slice at columns [i * S, (i + 1) * S)."""
        if self.disabled:
            return None
        local = local.contiguous()
        n, s = local.shape
        row_bytes = s * local.element_size()
        if (
            n != maxc * self.world_size
            or local.element_size() != 2
            or row_bytes % 16
            or n * row_bytes > self.a2a_stage
        ):
            return None
        out = torch.empty((maxc, self.world_size * s), dtype=local.dtype, device=local.device)
        _module().dvp_all_to_all(
            local,
            out,
            self.local_ptr + self.a2a_off,
            self.peers_a2a,
            self.state[1],
            self.a2a_stage,
            self.rank,
            self.world_size,
            maxc,
            row_bytes,
            self.ctas,
            self.pdl,
        )
        return out

    # ------------------------------------------------------------------ v3 (kdraft2)
    def v3_active(self) -> bool:
        """Whether this call takes the v3 transport (VLLM_DVP_COMM_V; A/B arm)."""
        if not self.v3:
            return False
        mode = v3_mode()
        if mode == "3":
            return True
        if mode == "ab":
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            return lab is not None and lab.current_arm() == 1
        return False

    def _log_v3(self, what: str, nbytes: int, **cfg) -> None:
        if what not in self._v3_logged:
            self._v3_logged.add(what)
            logger.info(
                "kdraft2 DVP v3 engaged: %s of %d B/rank, %s [rank %d]",
                what,
                nbytes,
                ", ".join(f"{k} {v}" for k, v in cfg.items()),
                self.rank,
            )

    def all_gather_v3(
        self,
        x: torch.Tensor,
        mode: int | None = None,
        ctas: int | None = None,
        chunk: int | None = None,
        zero_copy: bool | None = None,
    ) -> torch.Tensor | None:
        """Dim-0 all-gather on the v3 transport, or None if x does not fit.
        mode 0: SM multimem stores; 1: bulk fan-out to every peer; 2: bulk multicast.
        zero_copy: the result is a view of the receive stage (valid until the next
        v3 gather; the DVP head consumes it before its next collective)."""
        if self.disabled or not self.v3:
            return None
        x = x.contiguous()
        nbytes = x.numel() * x.element_size()
        if nbytes == 0 or nbytes % 16 or nbytes > self.max_gather_bytes:
            return None
        mode = self.v3_ag_mode if mode is None else mode
        ctas = self.v3_ag_ctas if ctas is None else ctas
        chunk = self.v3_ag_chunk if chunk is None else chunk
        zc = bool(self.v3_zero_copy if zero_copy is None else zero_copy)
        if mode in (0, 2) and not self.use_mc:
            mode = 1
        ctas = max(1, min(int(ctas), self.sms))
        shape = (x.shape[0] * self.world_size,) + tuple(x.shape[1:])
        if zc:
            out = (
                self._buf[self.ag3_off : self.ag3_off + nbytes * self.world_size]
                .view(x.dtype)
                .view(shape)
            )
        else:
            out = torch.empty(shape, dtype=x.dtype, device=x.device)
        self._log_v3("gather", nbytes, mode=mode, ctas=ctas, chunk=chunk, zero_copy=zc)
        _module().dvp_all_gather_v3(
            x,
            out,
            self.peers3_ag,
            self.pcnt3_ag,
            self.local_ptr + self.cnt3_ag_off,
            (self.multicast_ptr + self.ag3_off) if self.use_mc else 0,
            (self.multicast_ptr + self.cnt3_ag_off) if self.use_mc else 0,
            self.state3[0],
            self.ag_stage,
            self.rank,
            self.world_size,
            nbytes,
            mode,
            ctas,
            chunk,
            self.pdl,
            zc,
        )
        return out

    def all_to_all_v3(
        self,
        local: torch.Tensor,
        maxc: int,
        ctas: int | None = None,
        chunk: int | None = None,
        sm_push: bool | None = None,
        zero_copy: bool | None = None,
        full_cols: int | None = None,
        col_base: int = 0,
    ) -> torch.Tensor | None:
        """`all_to_all_rows` on the v3 transport ([world * maxc, S] -> [maxc, world * S]),
        or None if it does not fit. zero_copy: the result is a view of the receive stage
        (valid until the next v3 all-to-all). Column chunks (verify GEMM / all-to-all
        overlap): `local` holds columns [col_base, col_base + S) of every sender's slice of
        `full_cols` columns; with zero_copy, successive chunk calls fill one output."""
        if self.disabled or not self.v3:
            return None
        local = local.contiguous()
        n, s = local.shape
        row_bytes = s * local.element_size()
        fc = s if full_cols is None else int(full_cols)
        full_bytes = fc * local.element_size()
        cb = int(col_base) * local.element_size()
        if (
            n != maxc * self.world_size
            or local.element_size() != 2
            or row_bytes % 16
            or full_bytes % 16
            or cb % 16
            or cb + row_bytes > full_bytes
            or n * full_bytes > self.a2a_stage
        ):
            return None
        ctas = self.v3_a2a_ctas if ctas is None else ctas
        chunk = self.v3_a2a_chunk if chunk is None else chunk
        if chunk <= 0:
            # one bulk item per row when it fits a ring slot, else equal 16-byte-multiple pieces
            pieces = -(-row_bytes // 24576)
            chunk = -(-row_bytes // pieces // 16) * 16
        sm = bool(self.v3_a2a_sm if sm_push is None else sm_push)
        zc = bool(self.v3_zero_copy if zero_copy is None else zero_copy)
        ctas = max(1, min(int(ctas), self.sms))
        if zc:
            out = (
                self._buf[self.a2a3_off : self.a2a3_off + maxc * self.world_size * full_bytes]
                .view(local.dtype)
                .view(maxc, self.world_size * fc)
            )
        elif fc != s:
            return None  # column chunks need zero copy (one output filled by successive calls)
        else:
            out = torch.empty((maxc, self.world_size * s), dtype=local.dtype, device=local.device)
        self._log_v3("all-to-all", n * row_bytes, ctas=ctas, chunk=chunk, sm_push=sm, zero_copy=zc)
        _module().dvp_all_to_all_v3(
            local,
            out,
            self.peers3_a2a,
            self.pcnt3_a2a,
            self.local_ptr + self.cnt3_a2a_off,
            self.state3[1],
            self.a2a_stage,
            self.rank,
            self.world_size,
            maxc,
            row_bytes,
            ctas,
            chunk,
            1 if sm else 0,
            self.pdl,
            zc,
            full_bytes,
            cb,
        )
        return out
