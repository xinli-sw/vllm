# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""frecv: the fused receive of the target NVFP4 MoE layers on FlashInfer's one-sided Lamport transport.

One dispatch kernel (``csrc/frecv.cu``) replaces FlashInfer's ``moeA2ALamportDispatchKernel`` on the steps the
Lamport transport carries: it lands the received token rows raw (canonical NVFP4, the bits FlashInfer's receive
rows hold) directly in the ``[ep*T, H/2]`` / ``[ep*T, H/16]`` tensors the routed MoE's FC1 gathers from (no copy-out,
no re-arm in the dispatch), and writes the call's trtllm-gen routing metadata slot in the same pass (moex's (b1)
fold), so the routed op skips its routing kernel. Its round close re-arms the landed rows and the round's ids rows
and advances the epoch, on moex a1f's side stream, in place of FlashInfer's zero-token combine.

`VLLM_FRECV` (default ``auto``): ``auto`` = on at attention TP > 1 where moex a1f takes the combine (the MID DP8xTP4
recipe), off elsewhere (HT at TP 1 needs its own A/B and exactness pair first: set ``1`` explicitly); ``0`` = the kill switch; ``1`` / ``on``;
``ab`` = lock-step A/B (arm 0 FlashInfer's dispatch, arm 1 frecv); ``<arm0>:<arm1>`` with arms ``off`` / ``on``. It
engages on a step only where moex a1f takes the combine, the step fits the Lamport transport and
``T <= VLLM_FRECV_MAX_TOKENS`` (64); every other step takes FlashInfer's dispatch. Requires FlashInfer's validated
Lamport build (the a1f header hash).

Exactness: FC1 reads the same bits (canonicalization as FlashInfer's wire format), the op runs the same tactic (the
slot's tile is learned from the autotuner per row count, as in moex b1), the row order within an expert is free.
"""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_ENV = "VLLM_FRECV"
_FEATURE = "frecv"
_ARMS = ("off", "on")
_CSRC = Path(__file__).parent / "csrc" / "frecv.cu"
_ASSUMED_CLOCK_HZ = 2_000_000_000
_NUM_BUFFERS = 3
_ALIGN = 1 << 16


def _auto_on() -> bool:
    """`auto`: on at attention TP > 1 (the MID recipe, where it was measured and gated) where moex a1f (or fcomb's a2,
    which keeps a1f's combine hook and frecv's close) is the MoE tail of every arm. Off at TP 1 (HT) until its own
    lock-step A/B (DEP32 L10 / DEP16 L12, a1f in both arms) and a TP 1 exactness pair: use VLLM_FRECV=1 there."""
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        if get_tensor_model_parallel_world_size() <= 1:
            return False
        from . import moex_tail

        arms, _ = moex_tail._resolve()
    except Exception:  # noqa: BLE001 - no TP group (not a served model)
        return False
    return arms is not None and all(a in ("a1f", "a1fs", "a2") for a in arms)


@functools.cache
def _resolve() -> tuple[str, str] | None:
    raw = os.environ.get(_ENV, "auto").strip().lower() or "auto"
    if raw in ("0", "off"):
        return None
    if raw == "auto":
        return ("on", "on") if _auto_on() else None
    if raw in ("1", "on"):
        return ("on", "on")
    if raw == "ab":
        return ("off", "on")
    parts = raw.split(":")
    if len(parts) == 1:
        parts = parts * 2
    if len(parts) != 2 or any(p not in _ARMS for p in parts):
        raise ValueError(f"{_ENV}={raw!r}: expected 0, 1, ab or <arm>:<arm> with arms in {_ARMS}")
    return (parts[0], parts[1])


def requested() -> bool:
    arms = _resolve()
    return arms is not None and "on" in arms


def max_tokens() -> int:
    return int(os.environ.get("VLLM_FRECV_MAX_TOKENS", "64"))


@functools.cache
def mode() -> tuple[str, str] | None:
    arms = _resolve()
    if arms is None:
        return None
    if arms[0] != arms[1]:
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

        lab = get_lockstep_ab()
        if lab is None:
            raise ValueError(f"{_ENV}={arms[0]}:{arms[1]}: an A/B needs the lock-step A/B controller")
        lab.register(_FEATURE, target_graphs=True)
    from . import moex_route, moex_tail

    if not moex_tail._lamport_validated():
        logger.warning("frecv: FlashInfer's Lamport all-to-all differs from the validated build; frecv off")
        return None
    _module()  # build now, never inside a CUDA-graph capture
    moex_route._watch_tactics()  # the slot's tile = the autotuner's tactic tile per row count
    logger.info("frecv fused receive: arms %s (max %d tokens per rank)", arms, max_tokens())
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
def _module():
    """JIT-build csrc/frecv.cu with FlashInfer's toolchain (module name carries the source hash)."""
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    digest = hashlib.sha256(_CSRC.read_bytes()).hexdigest()[:10]
    spec = gen_jit_spec(
        f"frecv_{digest}",
        [_CSRC],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list(),
        extra_include_paths=[str(jit_env.FLASHINFER_CSRC_DIR)],
    )
    return spec.build_and_load()


def _align(n: int, a: int = _ALIGN) -> int:
    return (n + a - 1) // a * a


# ------------------------------------------------------------------------------------------- buffers
class Buffers:
    """frecv's landing rows on every EP rank (one MNNVL allocation, every slice mapped here): _NUM_BUFFERS buffers
    of [ep * T_cap] payload rows (H/2 bytes) and scale rows (H/16 bytes), armed with the sentinels; plus this rank's
    local receive-id / weight rows, the per-slot re-arm masks and the routing scratch."""

    def __init__(self, ws: torch.Tensor, ep: int, rank: int, tcap: int, hidden: int, top_k: int, mem=None):
        self.mem = mem  # keeps the MNNVL allocation alive
        self.ws = ws  # [ep, bytes] uint8, rank r's slice = ws[r]
        self.ep, self.rank, self.tcap, self.top_k = ep, rank, tcap, top_k
        self.pay_bytes = hidden // 2
        self.sc_bytes = hidden // 16
        pay_region = _align(ep * tcap * self.pay_bytes)
        sc_region = _align(ep * tcap * self.sc_bytes)
        self.pay_region, self.sc_region = pay_region, sc_region
        self.pay_off = [b * (pay_region + sc_region) for b in range(_NUM_BUFFERS)]
        self.sc_off = [o + pay_region for o in self.pay_off]
        dev = ws.device
        self.recv_ids = torch.empty((ep * tcap, top_k), dtype=torch.int32, device=dev)
        self.recv_w = torch.empty((ep * tcap, top_k), dtype=torch.float32, device=dev)
        self.rearm = torch.zeros(tcap, dtype=torch.int64, device=dev)
        self.scratch = torch.zeros(160, dtype=torch.int32, device=dev)
        self._views: dict = {}

    @staticmethod
    def nbytes(ep: int, tcap: int, hidden: int) -> int:
        return _NUM_BUFFERS * (_align(ep * tcap * (hidden // 2)) + _align(ep * tcap * (hidden // 16)))

    def arm(self) -> None:
        """Arm this rank's slice (payload words 0x88888888, scale words 0xFFFFFFFF)."""
        mine = self.ws[self.rank]
        for b in range(_NUM_BUFFERS):
            mine.narrow(0, self.pay_off[b], self.pay_region).fill_(0x88)
            mine.narrow(0, self.sc_off[b], self.sc_region).fill_(0xFF)

    def views(self, beta: int, T: int, x_dtype: torch.dtype, sf_dtype: torch.dtype):
        key = (beta, T, x_dtype, sf_dtype)
        got = self._views.get(key)
        if got is None:
            mine = self.ws[self.rank]
            m = self.ep * T
            x = mine.narrow(0, self.pay_off[beta], m * self.pay_bytes).view(m, self.pay_bytes)
            sf = mine.narrow(0, self.sc_off[beta], m * self.sc_bytes).view(m, self.sc_bytes)
            got = (
                x.view(x_dtype),
                sf.view(sf_dtype),
                self.recv_ids[:m],
                self.recv_w[:m],
            )
            self._views[key] = got
        return got


_BUF: dict = {}


def ensure_buffers(pf, hidden_size: int, top_k: int) -> None:
    """At the prepare/finalize construction of a target NVFP4 layer (collective, the same order on every EP
    rank): allocate and arm frecv's MNNVL landing rows once per process, then barrier the EP group."""
    if not requested():
        return
    mgr = pf.all2all_manager
    comm = mgr.get_communication()
    if getattr(comm, "_lamport_format", None) != "NVFP4" or not comm.lamport_enabled:
        return
    key = (comm.ep_rank, comm.ep_size)
    if key in _BUF:
        return
    from flashinfer.comm.mnnvl import MnnvlMemory

    tcap = min(max_tokens(), int(comm.lamport_max_tokens))
    size = Buffers.nbytes(comm.ep_size, tcap, hidden_size)
    mem = MnnvlMemory(comm._state["mnnvl_mem"].mapping, size)
    ws = mem.as_torch_strided_tensor(torch.uint8)
    buf = Buffers(ws, comm.ep_size, comm.ep_rank, tcap, hidden_size, top_k, mem=mem)
    buf.arm()
    torch.cuda.synchronize()
    import torch.distributed as dist

    dist.barrier(group=mgr.cpu_group)
    _BUF[key] = buf
    if comm.ep_rank == 0:
        logger.info(
            "frecv: %d landing buffers of %d rows per rank (%.1f MiB of MNNVL per rank)",
            _NUM_BUFFERS,
            comm.ep_size * tcap,
            size / (1 << 20),
        )


# ---------------------------------------------------------------------------- FlashInfer workspace layout
class _Layout(SimpleNamespace):
    pass


def fi_layout(comm, top_k: int, hidden: int) -> _Layout:
    """Byte offsets of FlashInfer's Lamport regions in a rank's slice (its lamportRegionBytes / LandingLayout)."""
    cached = getattr(comm, "_frecv_layout", None)
    if cached is not None:
        return cached
    idx = comm._index
    meta = comm.metainfo
    max_t = int(meta[idx.LAMPORT_MAX_NUM_TOKENS_INDEX])
    rows = comm.ep_size * max_t
    a = int(idx.WORKSPACE_ALIGNMENT)
    topk_row = 16 * ((top_k + 3) // 4)
    payload = _align(rows * (hidden // 2), a)
    scale = _align(rows * (hidden // 16), a)
    weights = _align(rows * topk_row, a)
    ids_set = _align(rows * topk_row, a)
    landing = int(meta[idx.LAMPORT_LANDING_OFFSET_INDEX])
    combine = int(meta[idx.LAMPORT_COMBINE_LANDING_OFFSET_INDEX])
    weights_off = landing + payload + scale
    ids_off = weights_off + weights
    if ids_off + 2 * ids_set != combine:
        raise RuntimeError(
            f"frecv: FlashInfer's Lamport landing layout is not the expected one "
            f"(ids end {ids_off + 2 * ids_set} vs combine landing {combine})"
        )
    state = int(meta[idx.LAMPORT_STATE_OFFSET_INDEX])
    lay = _Layout(
        ids_off=ids_off,
        ids_set=ids_set,
        weights_off=weights_off,
        state=state,
        mask=state + 128,  # kLamportSourceMaskOffset = kCachelineAlignment
        ttr=int(meta[idx.TOPK_TARGET_RANKS_OFFSET_INDEX]),
        combine_input=int(meta[idx.COMBINE_INPUT_OFFSET_INDEX]),
        timeout=int(comm.config.timeout_sec) * _ASSUMED_CLOCK_HZ,
        pdl=bool(getattr(comm, "_enable_pdl", True)),
    )
    comm._frecv_layout = lay
    return lay


# ----------------------------------------------------------------------------------- CuTe routing slot
# mstep: with the CuTe DSL swap-AB MoE (VLLM_GLM53_CUTE_SWAPAB, the MID decode recipe) the routed op never uses the
# trtllm-gen slot: it runs FlashInfer's moe_sort (the trtllm routing kernel, route tile 32) after the dispatch, a
# ~5 us/layer head on the critical path. frecv's routing CTA can write moe_sort's outputs instead (tile 32, the
# permuted map in expanded indices): tile -> local expert, tile -> MN limit, e2p [m, K], p2e, padded total, tiles.
# The CuTe path then skips moe_sort. Exact: same kernels and tactic; the row order within an expert is free.
_CUTE_ENV = "VLLM_GLM53_CUTE_SLOT"
_CUTE_FEATURE = "cuteslot"


@functools.cache
def _cute_resolve() -> tuple[str, str] | None:
    raw = os.environ.get(_CUTE_ENV, "auto").strip().lower() or "auto"
    if raw in ("0", "off"):
        return None
    if raw in ("auto", "1", "on"):
        return ("on", "on")
    if raw == "ab":
        return ("off", "on")
    raise ValueError(f"{_CUTE_ENV}={raw!r}: expected auto, 0, 1 or ab")


@functools.cache
def cute_slot_mode() -> tuple[str, str] | None:
    arms = _cute_resolve()
    if arms is None or not requested():
        return None
    try:
        from vllm.model_executor.layers.fused_moe import glm53_cute_swapab
    except ImportError:
        return None
    if not glm53_cute_swapab.enabled():
        return None
    if arms[0] != arms[1]:
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

        lab = get_lockstep_ab()
        if lab is None:
            raise ValueError(f"{_CUTE_ENV}=ab needs the lock-step A/B controller")
        lab.register(_CUTE_FEATURE, target_graphs=True)
    logger.info("frecv CuTe routing slot (moe_sort folded into the dispatch receive): arms %s", arms)
    return arms


def _cute_slot_current() -> str:
    arms = cute_slot_mode()
    if arms is None:
        return "off"
    if arms[0] == arms[1]:
        return arms[0]
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return arms[1] if lab is None or lab.current_arm() == 1 else arms[0]


class CuteSlot:
    """moe_sort's outputs for one call size m (persistent: CUDA graphs bake the addresses; the target layers run
    one after another and each consumes its slot before the next layer's dispatch rewrites it)."""

    cute_slot = True  # duck-typed marker for the experts (no import of this module there)

    def __init__(self, m: int, top_k: int, num_experts: int, num_local: int, tile: int, dev) -> None:
        from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_tiles

        e = m * top_k
        max_tiles = get_max_num_tiles(m, top_k, num_local, tile)  # moe_sort's own buffer sizes
        i32 = dict(dtype=torch.int32, device=dev)
        self.m, self.top_k, self.tile = m, top_k, tile
        self.tile2e = torch.empty(max_tiles, **i32)
        self.lim = torch.empty(max_tiles, **i32)
        self.e2p = torch.empty((m, top_k), **i32)
        self.p2e = torch.empty(max_tiles * tile, **i32)
        self.total = torch.zeros(1, **i32)
        self.nne = torch.zeros(1, **i32)
        self.w = torch.empty(e, dtype=torch.float32, device=dev)  # the kernel's weights copy (unused by CuTe)
        self.ntpe = torch.empty(num_experts, **i32)  # tokens per expert (unused by CuTe)
        self.rlist = torch.empty(2 * e, **i32)  # the lean routing CTA's (entry, code) list scratch

    def kernel_args(self):
        # FlashInfer's slot order in frecv_dispatch: total, e2p, p2(t|e), weights, ntpe, cta_batch, cta_mn, nne
        return (self.total, self.e2p, self.p2e, self.w, self.ntpe, self.tile2e, self.lim, self.nne)

    def routing(self):
        """(tile_idx_to_expert_idx, tile_idx_to_mn_limit, expanded_idx_to_permuted_idx, permuted_idx_to_expanded_idx,
        total_num_padded_tokens, num_non_exiting_tiles): moe_sort's return order."""
        return (self.tile2e, self.lim, self.e2p, self.p2e, self.total, self.nne)


_CUTE_SLOTS: dict = {}
_CUTE_LOGGED: set = set()


def _cute_slot_for(m: int, top_k: int, num_experts: int, num_local: int, dev) -> "CuteSlot | None":
    from vllm.model_executor.layers.fused_moe import glm53_cute_swapab

    # kgemm R64: one slot per (m, route tile); the first eager call at size m builds every arm's.
    tile = glm53_cute_swapab.route_tile()
    got = _CUTE_SLOTS.get((m, tile))
    if got is None and not torch.cuda.is_current_stream_capturing():
        for t in glm53_cute_swapab.route_tiles():
            if (m, t) not in _CUTE_SLOTS:
                _CUTE_SLOTS[(m, t)] = CuteSlot(m, top_k, num_experts, num_local, t, dev)
        got = _CUTE_SLOTS.get((m, tile))
    return got


# --------------------------------------------------------------------------------------- routing slot
_HOOK: list = [None]


def _route_hook(experts):
    """moex b1's per-process RouteHook (tile learning from eager self-routed calls) with the slot handed over by
    frecv's dispatch of the same call."""
    if _HOOK[0] is None:
        from .moex_route import RouteHook

        class FrecvRouteHook(RouteHook):
            pending = None

            def slot(self, topk_ids, topk_weights):
                s = self.pending
                self.pending = None
                return s

        _HOOK[0] = FrecvRouteHook(experts)
    return _HOOK[0]


# ------------------------------------------------------------------------------------------- dispatch
_LOGGED: set = set()


class _LayerState:
    __slots__ = ("beta", "hook", "cute")

    def __init__(self, beta: int, hook, cute: bool = False) -> None:
        self.beta = beta
        self.hook = hook
        self.cute = cute  # mstep: the layer's experts carry the CuTe swap-AB weights


def dispatch(pf, communication, dispatch_x, dispatch_x_sf, topk_ids, topk_weights, tokens_per_rank: int):
    """frecv's dispatch of this step, or None when it does not engage (FlashInfer's dispatch then runs)."""
    st = getattr(pf, "_frecv", None)
    if st is None or _current() != "on":
        return None
    from . import moex_tail

    if pf.moex_combine is not moex_tail._a1f_combine:
        return None  # the round's combine must be moex a1f (it hands the close to frecv)
    if communication is not pf.all2all_manager.get_communication():
        return None  # an extra instance (mtail D4)
    buf = _BUF.get((communication.ep_rank, communication.ep_size))
    T = int(tokens_per_rank)
    if (
        buf is None
        or not communication.lamport_enabled
        or T > buf.tcap
        or T > int(communication.lamport_max_tokens)
        or communication.config.enable_rank_mask
        or dispatch_x_sf is None
        or dispatch_x.dim() != 2
        or dispatch_x_sf.dim() != 2
        or not dispatch_x.is_contiguous()
        or not dispatch_x_sf.is_contiguous()
        or topk_weights is None
        or not topk_weights.is_contiguous()
        or not topk_ids.is_contiguous()
        or topk_weights.dtype != torch.float32
        or topk_ids.dtype != torch.int32
        or dispatch_x.element_size() != 1
        or dispatch_x.shape[1] != buf.pay_bytes
        or dispatch_x_sf.shape[1] * dispatch_x_sf.element_size() != buf.sc_bytes
        or topk_ids.shape[1] != buf.top_k
    ):
        return None
    lay = fi_layout(communication, buf.top_k, buf.pay_bytes * 2)
    ep, rank = communication.ep_size, communication.ep_rank
    m = ep * T
    x_view, sf_view, ids_view, w_view = buf.views(st.beta, T, dispatch_x.dtype, dispatch_x_sf.dtype)
    params = communication.params
    num_experts = int(params.num_experts)
    num_local = num_experts // ep
    hook = st.hook
    slot = None
    tile = 0
    slot_flags = 0
    cute_on = False
    if hook is not None and st.cute and _cute_slot_current() == "on" and num_local <= 64:
        from vllm.model_executor.layers.fused_moe import glm53_cute_swapab

        cute_on = glm53_cute_swapab.active() and glm53_cute_swapab.decode_sized(m, buf.top_k, num_experts)
    if cute_on:
        cslot = _cute_slot_for(m, buf.top_k, num_experts, num_local, dispatch_x.device)
        if torch.cuda.is_current_stream_capturing():
            if cslot is not None:
                slot, tile = cslot, cslot.tile
                slot_flags = 1 | (2 if os.environ.get("VLLM_FRECV_LEAN_ROUTE", "1") != "0" else 0)
            if ("cute", m) not in _LOGGED:
                _LOGGED.add(("cute", m))
                logger.info("frecv: captured %d rows: %s", m, "CuTe routing slot, tile %d (moe_sort skipped)"
                            % cslot.tile if cslot is not None else "no CuTe slot (no eager call at this size)")
    elif (
        hook is not None
        and torch.cuda.is_current_stream_capturing()
        and num_local <= 64
        and os.environ.get("VLLM_FRECV_SLOT", "1") != "0"  # 0: rows only, the op routes itself (pricing)
    ):
        got = hook.learned.get(m)
        if got is not None and got.tile & (got.tile - 1):
            got = None  # a non-power-of-two tile (192): the op routes itself
        if got is not None:
            slot, tile = got.slot, got.tile
        if m not in _LOGGED:
            _LOGGED.add(m)
            logger.info("frecv: captured %d rows: %s", m, "no routing slot (the op routes itself)"
                        if got is None else f"routing slot, tile {got.tile}")
    sf_u8 = dispatch_x_sf.view(torch.uint8) if dispatch_x_sf.dtype != torch.uint8 else dispatch_x_sf
    x_u8 = dispatch_x.view(torch.uint8) if dispatch_x.dtype != torch.uint8 else dispatch_x
    s = slot
    _module().frecv_dispatch(
        x_u8,
        sf_u8,
        topk_ids,
        topk_weights,
        communication.workspace,
        lay.ids_off,
        lay.ids_set,
        lay.weights_off,
        lay.state,
        lay.mask,
        lay.ttr,
        buf.ws,
        buf.pay_off[st.beta],
        buf.sc_off[st.beta],
        buf.recv_ids,
        buf.recv_w,
        buf.rearm,
        buf.scratch,
        *(
            (None,) * 8
            if s is None
            else s.kernel_args()
            if slot_flags
            else (
                s.total_num_padded_tokens,
                s.expanded_idx_to_permuted_idx,
                s.permuted_idx_to_token_idx,
                s.expert_weights,
                s.num_tokens_per_expert,
                s.cta_idx_xy_to_batch_idx,
                s.cta_idx_xy_to_mn_limit,
                s.num_non_exiting_ctas,
            )
        ),
        int(tile),
        rank,
        T,
        num_experts,
        rank * num_local,
        num_local,
        int(params.invalid_expert_id),
        lay.timeout,
        lay.pdl,
        slot_flags,
        slot.rlist if (slot_flags & 2) else None,
    )
    if hook is not None:
        hook.pending = slot
    communication._round = {
        "tokens_per_rank": T,
        "local_num_tokens": int(topk_ids.shape[0]),
        "combine_offset": lay.combine_input,
        "lamport": True,
        "frecv": (st.beta, T),
    }
    communication._state["round_owner"] = communication
    return SimpleNamespace(
        hidden_states=x_view,
        hidden_states_scale=sf_view,
        topk_ids=ids_view,
        topk_weights=w_view,
        tokens_per_rank=T,
    )


def make_close(comm, rnd: dict):
    """The close of a frecv round (moex a1f runs it on its side stream in place of FlashInfer's zero-token
    combine): re-arm the landed rows and the round's ids rows, advance the epoch."""
    beta, T = rnd["frecv"]
    buf = _BUF[(comm.ep_rank, comm.ep_size)]
    lay = fi_layout(comm, buf.top_k, buf.pay_bytes * 2)
    mod = _module()

    def close() -> None:
        mod.frecv_close(
            comm.workspace,
            lay.ids_off,
            lay.ids_set,
            lay.state,
            buf.ws,
            buf.pay_off[beta],
            buf.sc_off[beta],
            buf.rearm,
            comm.ep_rank,
            T,
            buf.top_k,
            buf.pay_bytes,
            buf.sc_bytes,
            lay.pdl,
        )

    return close


# -------------------------------------------------------------------------------------------- install
_BETAS: dict = {}


def install(layers) -> None:
    """Every forward (the arm is baked into each arm's graphs): point the target NVFP4 layers' prepare/finalize
    at frecv's dispatch (arm on) and their experts at the routing-slot hook (both arms: eager calls learn the
    tiles). Layer i's landing buffer is i % 3 over the target layers (the last one moved off the first one's)."""
    arms = mode()
    if arms is None:
        return
    cute_slot_mode()  # mstep: resolve (and register its lock-step feature) before any capture
    from . import moe_finalize, moex_tail

    choice = _current()
    if _HOOK[0] is not None:
        _HOOK[0].pending = None
    targets = []
    for layer in layers:
        kernel = moex_tail._kernel_of(layer)
        pf = getattr(kernel, "prepare_finalize", None)
        experts = moe_finalize._experts_of(layer)
        if pf is None or experts is None or not hasattr(pf, "moex_dispatch"):
            continue
        mgr = getattr(pf, "all2all_manager", None)
        try:
            comm = mgr.get_communication()
        except Exception:  # noqa: BLE001
            continue
        if getattr(comm, "_lamport_format", None) != "NVFP4" or (comm.ep_rank, comm.ep_size) not in _BUF:
            continue
        targets.append((pf, experts))
    if not targets:
        return
    if not _BETAS:
        betas = [i % _NUM_BUFFERS for i in range(len(targets))]
        if len(betas) >= 2 and betas[-1] == betas[0]:
            betas[-1] = next(b for b in range(_NUM_BUFFERS) if b not in (betas[0], betas[-2]))
        for (pf, _), b in zip(targets, betas):
            _BETAS[id(pf)] = b
    for pf, experts in targets:
        st = getattr(pf, "_frecv", None)
        if st is None:
            st = _LayerState(_BETAS.get(id(pf), 0), _route_hook(experts),
                             getattr(experts, "_glm53_cute", None) is not None)
            pf._frecv = st
        want = dispatch if choice == "on" else None
        if pf.moex_dispatch is not want:
            pf.moex_dispatch = want
        if getattr(experts, "routing_metadata_hook", None) is not st.hook:
            experts.routing_metadata_hook = st.hook
