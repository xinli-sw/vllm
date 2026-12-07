# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""htd3: a vendored, runtime-compiled copy of FlashInfer's Lamport MoE dispatch for the target NVFP4 MoE layers.

``csrc/htd3_lamport.cuh`` is FlashInfer's ``moe_alltoall_lamport.cuh`` (the nightly image's build, sha256 c370c287...)
with its namespace renamed and optional phase stamps; ``csrc/htd3_a2a.cu`` launches its dispatch kernel exactly as
FlashInfer's ``lamportDispatch`` does (NVFP4, top-8, no rank mask) and its combine kernel with zero local tokens as the
round's close (moex a1f's close; FlashInfer's host bookkeeping only knows its own rounds). The receive rows, ids,
weights, receive-source masks and the routing table land in FlashInfer's own workspace regions, so everything after the
dispatch reads the same bytes at the same addresses (Q1 by construction; checked by the unit test).

`VLLM_HTD3_A2A` (default ``0``):
  ``0`` / ``off``  FlashInfer's dispatch (stock).
  ``1`` / ``on``   the vendored dispatch on every step it can carry (FlashInfer's Lamport conditions + moex a1f).
  ``stamp``        the vendored dispatch built with -DHTD3_STAMP: per-CTA phase stamps into a device ring, dumped by
                   a thread (debug / profiling only; see VLLM_HTD3_STAMP_*).
  ``hs`` / ``idsf`` / ``fix1``  H2 variants of the vendored dispatch (same bytes to the same addresses, Q1):
                   hs = hidden-state vector loaded with the D1 loads; idsf = ids / weights rows sent before the data;
                   fix1 = both; one = the receive polls up to 16 sources per round (one round at EP16; FlashInfer
                   polls 8 per round); fix2 = hs + idsf + one; fix3 = fix2 + each received vector copied out /
                   re-armed in the spin it lands; ``fix2r`` / ``fix3r`` = fix2 / fix3 + early routing (H3': the
                   CuTe MoE's moe_sort is replaced by a single-CTA routing kernel that starts on per-slot ids-ready
                   flags the dispatch publishes after D4, so it overlaps the data receive); ``s<arm>`` = stamped.
  ``fix3rl``       fix3r + kVarLightPublish (128): the ids-ready flag published by thread 0's release store after the CTA
                   barrier, without the full fence before it (exact: the same bytes, only an ordering fence dropped; the
                   memory-ordering argument is in csrc/htd3_lamport.cuh).
  ``ab``           lock-step A/B: arm 0 FlashInfer, arm 1 vendored; ``<arm0>:<arm1>`` with any two arms above.
It engages only where moex a1f takes the round's combine (its close is ours), on the shared instance, for steps the
Lamport transport carries; anything else takes FlashInfer's dispatch.

Stamps (``stamp`` arms): VLLM_HTD3_STAMP_DIR (output dir, required), VLLM_HTD3_STAMP_RING (rounds, power of two,
default 128), VLLM_HTD3_STAMP_CTAS (records per round, default 128), VLLM_HTD3_STAMP_PLAN (``sessdir:<dir>:<o1,..>``,
``sess:<glob>:<o1,..>`` or ``at:<t1>,..``), VLLM_HTD3_STAMP_EPOCH (period: epoch-aligned snapshots, default 256),
VLLM_HTD3_STAMP_EPOCH_WIN (s, default 0.5), VLLM_HTD3_STAMP_SNAPS (snapshots per window, default 2).
Records: see the stamp section of csrc/htd3_lamport.cuh.
"""

from __future__ import annotations

import datetime
import functools
import glob
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_ENV = "VLLM_HTD3_A2A"
_FEATURE = "htd3_a2a"
# arm -> (stamped build, variant bits of csrc/htd3_lamport.cuh: 1 = kVarHsEarly, 2 = kVarIdsFirst, 4 = kVarOneRound,
# 8 = kVarStream, 16 = kVarIdsReady: the dispatch publishes per-slot ids-ready flags and the CuTe MoE's routing runs
# as htd3's early routing kernel (H3') instead of moe_sort)
_ARM_SPEC = {
    "on": (False, 0),
    "stamp": (True, 0),
    "hs": (False, 1),
    "idsf": (False, 2),
    "fix1": (False, 3),
    "sfix1": (True, 3),
    "one": (False, 4),
    "sone": (True, 4),
    "fix2": (False, 7),
    "sfix2": (True, 7),
    "fix3": (False, 15),
    "sfix3": (True, 15),
    "fix2r": (False, 23),
    "fix3r": (False, 31),
    "sfix3r": (True, 31),
    # fix3r + kVarLightPublish (128): ids_ready published without the full fence (exact)
    "fix3rl": (False, 31 | 128),
    "sfix3rl": (True, 31 | 128),
}
_ARMS = ("off",) + tuple(_ARM_SPEC)
_CSRC = Path(__file__).parent / "csrc" / "htd3_a2a.cu"
_HDR = Path(__file__).parent / "csrc" / "htd3_lamport.cuh"
_CACHELINE = 128
_STAMP_WORDS = 96


@functools.cache
def _resolve() -> tuple[str, str] | None:
    raw = os.environ.get(_ENV, "0").strip().lower() or "0"
    if raw in ("0", "off"):
        return None
    if raw in ("1", "on"):
        return ("on", "on")
    if raw == "stamp":
        return ("stamp", "stamp")
    if raw == "ab":
        return ("off", "on")
    parts = raw.split(":")
    if len(parts) == 1:
        parts = parts * 2
    if len(parts) != 2 or any(p not in _ARMS for p in parts):
        raise ValueError(f"{_ENV}={raw!r}: expected 0, 1, stamp, ab or <arm>:<arm> with arms in {_ARMS}")
    return (parts[0], parts[1])


@functools.cache
def mode() -> tuple[str, str] | None:
    arms = _resolve()
    if arms is None:
        return None
    from . import moex_tail

    if not moex_tail._lamport_validated():
        logger.warning("htd3: FlashInfer's Lamport all-to-all differs from the vendored build; %s ignored", _ENV)
        return None
    if arms[0] != arms[1]:
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

        lab = get_lockstep_ab()
        if lab is None:
            raise ValueError(f"{_ENV}={arms[0]}:{arms[1]}: an A/B needs the lock-step A/B controller")
        lab.register(_FEATURE, target_graphs=True)
    for a in set(arms):
        if a != "off":
            _module(_ARM_SPEC[a][0])  # build now, never inside a CUDA-graph capture
    _module(False)  # the close
    logger.info("htd3 vendored Lamport dispatch: arms %s", arms)
    return arms


def _current() -> str:
    arms = mode()
    if arms is None:
        return "off"
    if arms[0] == arms[1]:
        return arms[0]
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return arms[1] if lab is None or lab.current_arm() == 1 else arms[0]


@functools.cache
def _module(stamp: bool):
    """JIT-build csrc/htd3_a2a.cu with FlashInfer's toolchain (module name carries the sources' hash)."""
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    digest = hashlib.sha256(_CSRC.read_bytes() + _HDR.read_bytes()).hexdigest()[:10]
    flags = current_compilation_context.get_nvcc_flags_list()
    if stamp:
        flags = flags + ["-DHTD3_STAMP"]
    spec = gen_jit_spec(
        f"htd3_a2a_{'stamp_' if stamp else ''}{digest}",
        [_CSRC],
        extra_cuda_cflags=flags,
        extra_include_paths=[str(jit_env.FLASHINFER_CSRC_DIR), str(_CSRC.parent)],
    )
    return spec.build_and_load()


def _align(n: int, a: int) -> int:
    return (n + a - 1) // a * a


# ---------------------------------------------------------------------------- FlashInfer workspace layout
class _Layout(SimpleNamespace):
    pass


def layout(comm, top_k: int) -> _Layout:
    """Byte offsets of FlashInfer's Lamport regions in a rank's slice: its lamportLandingLayout (NVFP4 rows), the
    round state, the routing table and the combine input region (csrc/nvlink_one_sided_alltoall.cu)."""
    cached = getattr(comm, "_htd3_layout", None)
    if cached is not None:
        return cached
    idx = comm._index
    meta = comm.metainfo
    max_t = int(meta[idx.LAMPORT_MAX_NUM_TOKENS_INDEX])
    hidden = int(meta[idx.LAMPORT_HIDDEN_SIZE_INDEX])
    rows = comm.ep_size * max_t
    a = int(idx.WORKSPACE_ALIGNMENT)
    topk_row = 16 * ((top_k + 3) // 4)
    payload = _align(rows * (hidden // 2), a)
    scale = _align(rows * (hidden // 16), a)  # NVFP4 wire scale rows = H / 16 bytes
    weights = _align(rows * topk_row, a)
    ids_set = _align(rows * topk_row, a)
    landing = int(meta[idx.LAMPORT_LANDING_OFFSET_INDEX])
    combine = int(meta[idx.LAMPORT_COMBINE_LANDING_OFFSET_INDEX])
    lay = _Layout(
        hidden=hidden,
        max_t=max_t,
        payload_off=landing,
        scale_off=landing + payload,
        weights_off=landing + payload + scale,
        ids_off=landing + payload + scale + weights,
        ids_set=ids_set,
        combine_landing=combine,
        state=int(meta[idx.LAMPORT_STATE_OFFSET_INDEX]),
        ttr=int(meta[idx.TOPK_TARGET_RANKS_OFFSET_INDEX]),
        recv=int(meta[idx.LAMPORT_RECV_OFFSET_INDEX]),
        recv_size=int(meta[idx.LAMPORT_RECV_SIZE_INDEX]),
        combine_input=int(meta[idx.COMBINE_INPUT_OFFSET_INDEX]),
        timeout=int(comm.config.timeout_sec),
        pdl=bool(getattr(comm, "_enable_pdl", True)),
    )
    if lay.ids_off + 2 * ids_set != combine:
        raise RuntimeError(
            f"htd3: FlashInfer's Lamport landing layout is not the expected NVFP4 one "
            f"(ids end {lay.ids_off + 2 * ids_set} vs combine landing {combine})"
        )
    comm._htd3_layout = lay
    return lay


def recv_offsets(lay: _Layout, ep: int, T: int, payloads) -> list[int]:
    """FlashInfer's moeA2ADispatchOp receive offsets of a Lamport step: payload i's [ep, T, cols] buffer starts at
    the previous one's end aligned to a cache line, from the Lamport receive region."""
    out = []
    cur = lay.recv
    for t in payloads:
        out.append(cur)
        cur = _align(cur + ep * T * t.shape[1] * t.element_size(), _CACHELINE)
    if cur > lay.recv + lay.recv_size:
        raise RuntimeError("htd3: receive buffers exceed the Lamport receive region")
    return out


# --------------------------------------------------------------------------------------------- stamps
_PHASE = re.compile(r"phase (\S+): .* start (\d\d):(\d\d):(\d\d)")


class _Ring:
    """Device ring of stamp records and its dumper thread (kmoe2 DSTAMP's design: planned wall-clock windows,
    epoch-aligned snapshots so that every rank's ring covers the same rounds)."""

    def __init__(self, dev: torch.device, ep_rank: int, ep_size: int, epoch_word: torch.Tensor) -> None:
        self.ring = int(os.environ.get("VLLM_HTD3_STAMP_RING", "128"))
        if self.ring <= 0 or self.ring & (self.ring - 1):
            raise ValueError("VLLM_HTD3_STAMP_RING must be a power of two")
        self.ctas = int(os.environ.get("VLLM_HTD3_STAMP_CTAS", "128"))
        self.buf = torch.zeros(self.ring * self.ctas * _STAMP_WORDS, dtype=torch.int32, device=dev)
        self.dev, self.ep_rank, self.ep_size = dev, ep_rank, ep_size
        self.epoch_word = epoch_word
        self.period = int(os.environ.get("VLLM_HTD3_STAMP_EPOCH", "256") or 0)
        self.win = float(os.environ.get("VLLM_HTD3_STAMP_EPOCH_WIN", "0.5") or 0.5)
        self.max_snaps = int(os.environ.get("VLLM_HTD3_STAMP_SNAPS", "2") or 2)
        self.out = os.environ.get("VLLM_HTD3_STAMP_DIR", "")
        self.plan = os.environ.get("VLLM_HTD3_STAMP_PLAN", "")
        if self.out and self.plan:
            os.makedirs(self.out, exist_ok=True)
            threading.Thread(target=self._run, name="htd3-stamp", daemon=True).start()
        logger.info("htd3 stamps: ring %d rounds x %d CTAs (%.1f MiB), dir %s, plan %s, epoch period %d",
                    self.ring, self.ctas, self.buf.numel() * 4 / (1 << 20), self.out or "-", self.plan or "-",
                    self.period)

    def _planned(self) -> list[tuple[float, str]]:
        kind, _, rest = self.plan.partition(":")
        out = []
        if kind == "at":
            for i, x in enumerate(rest.split(",")):
                if x.strip():
                    out.append((float(x), f"at{i}"))
        elif kind in ("sess", "sessdir"):
            pat, _, offs = rest.rpartition(":")
            if kind == "sessdir":
                pat = os.path.join(pat, "session_*.log")
            offsets = [float(x) for x in offs.split(",") if x.strip()]
            today = datetime.date.today()
            for path in glob.glob(pat):
                try:
                    lines = open(path, errors="replace").read().splitlines()
                except OSError:
                    continue
                for ln in lines:
                    m = _PHASE.search(ln)
                    if not m:
                        continue
                    t0 = datetime.datetime(today.year, today.month, today.day, int(m.group(2)), int(m.group(3)),
                                           int(m.group(4))).timestamp()
                    if t0 > time.time() + 60:  # a phase that started before midnight
                        t0 -= 86400
                    for o in offsets:
                        out.append((t0 + o, f"{m.group(1)}_{int(o)}"))
        return out

    def _run(self) -> None:
        try:
            torch.cuda.set_device(self.dev)
            stream = torch.cuda.Stream(device=self.dev)
            host = torch.empty(self.buf.shape, dtype=torch.int32, pin_memory=True)
            ep_host = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        except Exception as e:  # noqa: BLE001
            logger.warning("htd3 stamps: dumper disabled (%s)", e)
            return
        done: set[str] = set()

        def epoch_now() -> int:
            with torch.cuda.stream(stream):
                ep_host.copy_(self.epoch_word, non_blocking=True)
            stream.synchronize()
            return int(ep_host[0])

        def save(label: str, planned: float, extra: dict, need_epoch: int | None = None) -> bool:
            w0 = time.time()
            with torch.cuda.stream(stream):
                host.copy_(self.buf, non_blocking=True)
            stream.synchronize()
            w1 = time.time()
            if need_epoch is not None:
                # a lock-step A/B stamps only its stamp arm's rounds: keep a snapshot only if the round just before the
                # multiple was stamped (every rank runs the same arm on the same epochs, so all ranks agree)
                rec = host.numpy().view("uint32").reshape(self.ring, self.ctas, _STAMP_WORDS)
                if int(rec[need_epoch & (self.ring - 1), 0, 0]) != need_epoch:
                    return False
            base = os.path.join(self.out, f"{label}_ep{self.ep_rank:02d}")
            try:
                host.numpy().view("uint32").tofile(base + ".u32")
                with open(base + ".json", "w") as f:
                    json.dump(dict(label=label, planned=planned, copy_start=w0, copy_end=w1, ep_rank=self.ep_rank,
                                   ep_size=self.ep_size, ring=self.ring, ctas=self.ctas, words=_STAMP_WORDS,
                                   host=os.uname().nodename, cuda_dev=str(self.dev), **extra), f)
            except OSError as e:
                logger.warning("htd3 stamps: save %s failed: %s", base, e)
            return True

        while True:
            try:
                plan = self._planned()
            except Exception as e:  # noqa: BLE001
                logger.warning("htd3 stamps: plan error %s", e)
                plan = []
            now = time.time()
            for t, label in sorted(plan):
                if label in done:
                    continue
                if t + self.win < now:
                    done.add(label)
                    continue
                if t - self.win > now + 1.5:
                    continue
                dt = t - self.win - time.time()
                if dt > 0:
                    time.sleep(dt)
                nsnap = 0
                if self.period:
                    # every rank snapshots right after the same epoch multiples (at most max_snaps per window)
                    last = epoch_now()
                    while time.time() < t + self.win and nsnap < self.max_snaps:
                        cur = epoch_now()
                        if cur // self.period > last // self.period:
                            mult = (cur // self.period) * self.period
                            if save(f"{label}_e{mult}", t, dict(epoch_at_copy=cur, epoch_multiple=mult),
                                    need_epoch=mult - 1):
                                nsnap += 1
                            cur = epoch_now()
                        last = cur
                        time.sleep(0.0003)
                else:
                    save(label, t, dict(epoch_at_copy=epoch_now()))
                    nsnap = 1
                logger.info("htd3 stamps: window %s: %d snapshot(s)", label, nsnap)
                done.add(label)
                now = time.time()
            time.sleep(1.0)


_RINGS: dict = {}


def _ring_for(comm, lay: _Layout) -> _Ring | None:
    key = (comm.ep_rank, comm.ep_size)
    r = _RINGS.get(key)
    if r is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        ws = comm.workspace
        mine = ws[comm.ep_rank]
        epoch_word = mine.narrow(0, lay.state, 4).view(torch.int32)
        r = _Ring(ws.device, comm.ep_rank, comm.ep_size, epoch_word)
        _RINGS[key] = r
    return r


# ------------------------------------------------------------------------------------------- H3' handoff
_READY: dict = {}  # (ep_rank, ep_size) -> int32 [max tokens per rank], generation flags (never reset)
_EARLY: list = [None]  # the open round's early-routing handle (set by dispatch, taken by the CuTe MoE's routing)


def _ready_for(comm, lay: _Layout) -> torch.Tensor | None:
    key = (comm.ep_rank, comm.ep_size)
    buf = _READY.get(key)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        buf = torch.zeros(max(int(lay.max_t), 1), dtype=torch.int32, device=comm.workspace.device)
        _READY[key] = buf
    return buf


def early_route(ids: torch.Tensor, num_experts: int, top_k: int, local_offset: int, num_local: int, tile: int,
                pdl: bool):
    """H3': moe_sort's six outputs for the CuTe MoE from the early routing kernel, if this call's ids are the receive
    ids of a round the vendored dispatch opened with kVarIdsReady; else None (moe_sort runs)."""
    h = _EARLY[0]
    _EARLY[0] = None
    if h is None or ids.data_ptr() != h["ids_ptr"] or ids.dim() != 2 or ids.shape[0] * top_k > 8192:
        return None
    if ids.dtype != torch.int32 or not ids.is_contiguous() or num_local > 256:
        return None
    from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_permuted_tokens, get_max_num_tiles

    m = ids.shape[0]
    dev = ids.device
    max_tiles = get_max_num_tiles(m, top_k, num_local, tile)
    max_perm = get_max_num_permuted_tokens(m, top_k, num_local, tile)
    i32 = dict(dtype=torch.int32, device=dev)
    tile2e = torch.empty((max_tiles,), **i32)
    mnlim = torch.empty((max_tiles,), **i32)
    e2p = torch.empty((m, top_k), **i32)
    p2e = torch.empty((max_perm,), **i32)
    padded = torch.empty((1,), **i32)
    ntiles = torch.empty((1,), **i32)
    comm, lay = h["comm"], h["lay"]
    _module(False).htd3_route_early(ids, tile2e, mnlim, e2p, p2e, padded, ntiles, h["ready"], comm.workspace,
                                    lay.state, comm.ep_rank, int(h["T"]), int(local_offset), int(num_local),
                                    int(tile), lay.timeout, bool(pdl))
    key = ("route", int(h["T"]), torch.cuda.is_current_stream_capturing())
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info("htd3: early routing engaged (H3'; %d tokens per rank, tile %d; %s)", key[1], tile,
                    "capture" if key[2] else "run")
    return tile2e, mnlim, e2p, p2e, padded, ntiles


# ------------------------------------------------------------------------------------------- dispatch
_LOGGED: set = set()


def dispatch(pf, communication, dispatch_x, dispatch_x_sf, topk_ids, topk_weights, tokens_per_rank: int):
    """The vendored dispatch of this step, or None when it does not engage (FlashInfer's dispatch then runs)."""
    _EARLY[0] = None
    arm = _current()
    if arm == "off":
        return None
    from . import moex_tail

    if pf.moex_combine is not moex_tail._a1f_combine:
        return None  # the round's close must be ours (moex a1f hands it over)
    if communication is not pf.all2all_manager.get_communication():
        return None  # an extra instance (mtail D4)
    T = int(tokens_per_rank)
    if (
        not communication.lamport_enabled
        or getattr(communication, "_lamport_format", None) != "NVFP4"
        or communication.config.enable_rank_mask
        or dispatch_x_sf is None
        or topk_weights is None
        or dispatch_x.dim() != 2
        or dispatch_x_sf.dim() != 2
        or not dispatch_x.is_contiguous()
        or not dispatch_x_sf.is_contiguous()
        or not topk_ids.is_contiguous()
        or not topk_weights.is_contiguous()
        or topk_ids.dtype != torch.int32
        or topk_ids.shape[1] != 8
        or not communication._lamport_carries(T, dispatch_x, dispatch_x_sf, topk_weights, None)
    ):
        return None
    ep, rank = communication.ep_size, communication.ep_rank
    lay = layout(communication, 8)
    payloads = [dispatch_x, dispatch_x_sf, topk_ids, topk_weights]
    offs = recv_offsets(lay, ep, T, payloads)
    params = communication.params
    stamp, variant = _ARM_SPEC[arm]
    ring = _ring_for(communication, lay) if stamp else None
    ready = _ready_for(communication, lay) if variant & 16 else None
    if variant & 16 and ready is None:
        variant &= ~16  # no flag buffer yet (first call inside a capture): the CuTe MoE runs moe_sort
    x_u8 = dispatch_x.view(torch.uint8) if dispatch_x.dtype != torch.uint8 else dispatch_x
    sf_u8 = dispatch_x_sf.view(torch.uint8) if dispatch_x_sf.dtype != torch.uint8 else dispatch_x_sf
    tag = getattr(pf, "_htd3_tag", 0) | (variant << 8)
    if getattr(pf, "_kb7e_w", None) is not None:
        # kb7e B7 e1h: paced L2 prefetch of this layer's FC1 first-wave weights on a side stream (forked before the
        # dispatch kernel, so it runs during the exchange; VLLM_KB7E_PF)
        from . import kb7e_pf

        kb7e_pf.launch(pf, T)
    _module(stamp).htd3_dispatch(
        x_u8,
        sf_u8,
        topk_ids,
        topk_weights,
        communication.workspace,
        lay.payload_off,
        lay.scale_off,
        lay.weights_off,
        lay.ids_off,
        lay.ids_set,
        lay.combine_landing,
        lay.state,
        lay.ttr,
        offs[0],
        offs[1],
        offs[2],
        offs[3],
        rank,
        T,
        int(params.num_experts),
        int(params.invalid_expert_id),
        lay.timeout,
        lay.pdl,
        ring.buf if ring is not None else None,
        ring.ring if ring is not None else 0,
        ring.ctas if ring is not None else 0,
        tag,
        variant,
        ready,
    )
    key = (arm, T, torch.cuda.is_current_stream_capturing())
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info("htd3: vendored Lamport dispatch engaged (%s; %d tokens per rank; %s)", arm, T,
                    "capture" if key[2] else "run")
    communication._round = {
        "tokens_per_rank": T,
        "local_num_tokens": int(topk_ids.shape[0]),
        "combine_offset": lay.combine_input,
        "lamport": True,
        "htd3": True,
    }
    communication._state["round_owner"] = communication
    recv = [
        communication._workspace_view(off, t.dtype, (ep, T, t.shape[1])).flatten(0, 1)
        for off, t in zip(offs, payloads, strict=True)
    ]
    if variant & 16:
        _EARLY[0] = dict(ready=ready, comm=communication, lay=lay, T=T, ids_ptr=recv[2].data_ptr())
    return SimpleNamespace(
        hidden_states=recv[0],
        hidden_states_scale=recv[1],
        topk_ids=recv[2],
        topk_weights=recv[3],
        tokens_per_rank=T,
    )


def make_close(comm, rnd: dict, payload: torch.Tensor):
    """The close of a round the vendored dispatch opened (moex a1f runs it where it runs FlashInfer's zero-token
    combine): FlashInfer's Lamport combine kernel with zero local tokens, vendored."""
    lay = layout(comm, 8)
    T = int(rnd["tokens_per_rank"])
    mod = _module(False)

    def close() -> None:
        mod.htd3_combine(
            payload,
            None,
            0,
            comm.workspace,
            lay.payload_off,
            lay.scale_off,
            lay.weights_off,
            lay.ids_off,
            lay.ids_set,
            lay.combine_landing,
            lay.state,
            lay.ttr,
            comm.ep_rank,
            T,
            8,
            lay.timeout,
            lay.pdl,
        )

    return close


# -------------------------------------------------------------------------------------------- install
def install(layers) -> None:
    """Every forward (the arm is baked into each arm's graphs): point the target NVFP4 layers' prepare/finalize at
    the vendored dispatch (arms on / stamp), or restore FlashInfer's (arm off). Leaves frecv's hook alone."""
    arms = mode()
    if arms is None:
        return
    from . import frecv, moex_tail

    choice = _current()
    want = dispatch if choice != "off" else None
    tag = 0
    for layer in layers:
        kernel = moex_tail._kernel_of(layer)
        pf = getattr(kernel, "prepare_finalize", None)
        if pf is None or not hasattr(pf, "moex_dispatch"):
            continue
        if pf.moex_dispatch is frecv.dispatch:
            continue  # frecv owns this layer's dispatch
        if not hasattr(pf, "_kb7e_w") and os.environ.get("VLLM_KB7E_PF", "0").strip().lower() not in ("", "0", "off"):
            from . import kb7e_pf

            kb7e_pf.attach(layer, kernel, pf)
        if not hasattr(pf, "_htd3_tag"):
            pf._htd3_tag = tag
        tag += 1
        if pf.moex_dispatch is not want:
            pf.moex_dispatch = want
        if any(a != "off" and _ARM_SPEC[a][1] & 16 for a in arms) and not _READY \
                and not torch.cuda.is_current_stream_capturing():
            try:
                comm = pf.all2all_manager.get_communication()
                if comm.lamport_enabled and getattr(comm, "_lamport_format", None) == "NVFP4":
                    _ready_for(comm, layout(comm, 8))
            except Exception as e:  # noqa: BLE001
                logger.warning("htd3: no ids-ready buffer (%s)", e)
        if any(a != "off" and _ARM_SPEC[a][0] for a in arms) and not _RINGS \
                and not torch.cuda.is_current_stream_capturing():
            # the stamp ring is allocated (and zeroed) in an eager forward (the profile / dummy runs), never inside
            # a capture, so every captured graph carries its address
            try:
                comm = pf.all2all_manager.get_communication()
                if comm.lamport_enabled and getattr(comm, "_lamport_format", None) == "NVFP4":
                    _ring_for(comm, layout(comm, 8))
            except Exception as e:  # noqa: BLE001
                logger.warning("htd3 stamps: no ring (%s)", e)
