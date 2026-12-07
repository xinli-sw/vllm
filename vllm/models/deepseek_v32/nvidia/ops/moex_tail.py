# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""moex: the MoE tail of the target layers on FlashInfer's one-sided Lamport transport.

`VLLM_MOEX_TAIL=auto` (the default): ``a1f`` where mtail's M1 finalize hook is active and the GLM-5.3 decode
GEMM table is on: at TP > 1 with `VLLM_GLM53_DECODE_GEMM=1` (the MID DP8xTP4 recipe, where it was measured,
bit-exact: a1 vs M1 -0.278 / -0.195 ms/step at L8 / L3, a1f vs a1 another -0.082 / -0.079), and at TP 1 (DEP
decode, where the table is on by default; htk: a1f vs M1 -0.791 ms/step at DEP32 L10 K4, bit-exact at DEP4 K3),
on the layers whose MoE takes the one-sided Lamport transport; nothing elsewhere. Off when
`VLLM_GLM53_FINALIZE` is explicitly ``0`` (M1 off) or in its ``ab`` / ``verify`` test modes.
`VLLM_MOEX_TAIL=0` is the kill switch.

`VLLM_MOEX_TAIL=<arm0>[:<arm1>]`, each arm one of:
  ``stock``  FlashInfer's own finalize (do_finalize=True), then the Lamport combine.
  ``m1``     mtail's M1 finalize over real receive rows (``moe_finalize.hook``), then the combine.
  ``a1``     moex (a1): one kernel finalizes each real receive row and stores it straight into its
             source rank's Lamport combine landing row (the combine's send phase), then FlashInfer's
             Lamport combine kernel only receives and reduces (its send phase finds nothing to send).
  ``a1f``    a1 plus the receive side in the same kernel: it also polls this rank's tokens' partials and
             reduces them in the fence order (FlashInfer's own device code), so no combine kernel sits on
             the critical path; FlashInfer's combine then runs on a side stream with zero local tokens,
             only re-arming the round's ids rows, advancing the epoch and closing its host bookkeeping
             (joined before the next dispatch and at the end of the target forward).
  ``a1fs``   a1f plus the runner's shared + routed add folded into the same kernel (bit-exact: one fp32 add,
             one bf16 rounding, as the torch add); the shared-expert stream is joined before the kernel.
  ``a1v``    ``m1``, plus a1's arithmetic into a scratch buffer, compared bit for bit with m1's rows
             (exactness check; eager / un-captured calls only, logs every 200 calls).
One value applies to every step; two values register a lock-step A/B feature (per-arm target graphs).
Calls that do not take the Lamport transport (prefill, the fence path) finalize with ``m1`` in every
arm except ``stock``.

Landing protocol (shared with a later FC2-epilogue sender, (a2)): see ``csrc/moex_tail.cu``.

kh1b (H1b, `VLLM_KHTMOE_H1B=0|1|ab`, default 0): where a1f / a1fs takes a call's combine (a Lamport round that
is not frecv's, the call fits), the CuTe FC2 epilogue pushes every single-local-expert receive row's partial into
the a1f landing rows itself (exact, Q1: the same one-k FMA, rounding and canonicalization) and the finPush kernel
skips exactly those rows. Engages only with the CuTe swap-AB FC2 (exact epilogue, route tile < 128). The decision is
made once per call before FC2 (``h1b_target``) and carried on the UnfinalizedMoEOutput (``h1b_own``), so FC2 and
finPush always agree; a pushed call that a1f would not take raises instead of double-sending.
`VLLM_KHTMOE_H1B_MIN_T` (default 0): engage only at >= this many tokens per rank.

kdec1 (H1b on frecv rounds, the MID DP8xTP4 decode; `VLLM_KDEC1_H1B=0|1|ab`, default 0): the same FC2-epilogue push
on the rounds frecv's fused receive opened (VLLM_KHTMOE_H1B keeps governing the other rounds only). Nothing else
changes: frecv writes FlashInfer's recv_source_mask itself (the same word a1f clears), and its CuTe routing slot holds
moe_sort's outputs (the producer reads the slot's expanded -> permuted map, the very tensor finPush skips by). The
frecv close re-arms its own rows from its re-arm mask, which neither FC2 nor finPush touches.
`VLLM_KDEC1_H1B_MIN_T` (default 0): engage only at >= this many tokens per rank. `VLLM_KDEC1_H1B_WAVE=1|0|ab`
(default 1): finish a frecv-round H1b call with the one-wave finPush (kcomb a1w + skip) where it fits one resident
wave (any T: MID's T = 9-28 fits), 0 = the 4-lane finPush with the skip; ab = lock-step A/B (arm 1 one-wave).
"""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path
from typing import NamedTuple

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_ENV = "VLLM_MOEX_TAIL"
_FEATURE = "moex_tail"
_ARMS = ("stock", "m1", "a1", "a1f", "a1fs", "a1v")


# a1 writes FlashInfer's Lamport combine protocol itself (landing rows, sentinels, receive-source
# masks), so `auto` engages only on the FlashInfer build it was validated with: the sha256 of
# flashinfer/comm/moe_alltoall_lamport.cuh in the nightly c2cc003c5b64 image.
_LAMPORT_SHA256 = "c370c2874485af81693f55ffb5fa9c75e8b440a6aa35593ce55632d65ed40951"


def _lamport_validated() -> bool:
    try:
        from flashinfer.jit import env as jit_env

        header = jit_env.FLASHINFER_INCLUDE_DIR / "flashinfer" / "comm" / "moe_alltoall_lamport.cuh"
        return hashlib.sha256(header.read_bytes()).hexdigest() == _LAMPORT_SHA256
    except Exception:  # noqa: BLE001
        return False


def _auto_on() -> bool:
    """`auto`: on where M1 is active with the decode GEMM table: TP > 1 with the table forced on, and TP 1
    (DEP decode), where the table's own auto is on (see the module doc)."""
    if os.environ.get("VLLM_GLM53_FINALIZE", "").strip().lower() in ("0", "ab", "verify"):
        return False
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        get_tensor_model_parallel_world_size()  # raises without a TP group (not a served model)
        from vllm.models.deepseek_v32.nvidia import glm53_decode_gemm

        if glm53_decode_gemm.requested_mode() != "1":
            return False
    except Exception:  # noqa: BLE001 - no TP group (not a served model)
        return False
    if not _lamport_validated():
        logger.warning(
            "moex a1 (auto): FlashInfer's Lamport all-to-all differs from the validated build; off"
        )
        return False
    return True


@functools.cache
def _resolve() -> tuple[tuple[str, str] | None, bool]:
    """(arms or None, auto), without side effects."""
    raw = os.environ.get(_ENV, "auto").strip().lower() or "auto"
    if raw in ("0", "off"):
        return None, False
    if raw == "auto":
        return (("a1f", "a1f"), True) if _auto_on() else (None, True)
    parts = raw.split(":")
    if len(parts) == 1:
        parts = parts * 2
    if len(parts) != 2 or any(p not in _ARMS for p in parts):
        raise ValueError(f"{_ENV}={raw!r}: expected <arm>[:<arm>] with arms in {_ARMS}")
    return (parts[0], parts[1]), False


def requested() -> bool:
    """True if any arm runs the do_finalize=False path (the warmup must tune it)."""
    arms, _ = _resolve()
    return arms is not None and any(a != "stock" for a in arms)


@functools.cache
def mode() -> tuple[str, str] | None:
    arms, auto = _resolve()
    if arms is None:
        return None
    if arms[0] != arms[1]:
        from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

        lab = get_lockstep_ab()
        if lab is None:
            raise ValueError(f"{_ENV}={arms[0]}:{arms[1]}: an A/B needs the lock-step A/B controller")
        lab.register(_FEATURE, target_graphs=True)
    logger.info("moex MoE tail: arms %s%s", arms, " (auto)" if auto else "")
    if not auto and any(a in ("a1", "a1f", "a1fs", "a1v") for a in arms) and not _lamport_validated():
        logger.warning("moex: FlashInfer's Lamport all-to-all differs from the build a1 was validated on")
    if any(a in ("a1", "a1f", "a1fs", "a1v") for a in arms):
        # Build the kernel and its counters now, never inside a CUDA-graph capture.
        _module()
        _a1_state(torch.cuda.current_device())
    if any(a in ("a1f", "a1fs") for a in arms):
        # kdec1: resolve (and register the lock-step features of) H1b on frecv rounds at init.
        _kdec1_arms()
        _kdec1_wave_arms()
    return arms


def _current_choice() -> str:
    arms = mode()
    assert arms is not None
    if arms[0] == arms[1]:
        return arms[0]
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return arms[1] if lab is None or lab.current_arm() == 1 else arms[0]


def _kernel_of(layer):
    mlp = getattr(layer, "mlp", None)
    runner = getattr(mlp, "experts", None)
    routed = getattr(runner, "routed_experts", None)
    qm = getattr(routed, "quant_method", None)
    return getattr(qm, "moe_kernel", None)


def _comm_manager_of(layer):
    """The one-sided all2all manager of the layer's prepare/finalize, or None."""
    kernel = _kernel_of(layer)
    pf = getattr(kernel, "prepare_finalize", None)
    mgr = getattr(pf, "all2all_manager", None)
    if mgr is None or not hasattr(mgr, "get_communication"):
        return None
    return mgr


def _lamport_round(mgr) -> dict | None:
    """The open round of a Lamport dispatch on this manager's communication, else None."""
    try:
        comm = mgr.get_communication()
    except Exception:
        return None
    rnd = getattr(comm, "_round", None)
    if not rnd or not rnd.get("lamport"):
        return None
    return rnd


# ----------------------------------------------------------------------------------- the kernel
_CSRC = Path(__file__).parent / "csrc" / "moex_tail.cu"


@functools.cache
def _module():
    """JIT-build csrc/moex_tail.cu with FlashInfer's toolchain (cached in its JIT dir; the module
    name carries the source hash so an edited source never loads a stale build)."""
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    digest = hashlib.sha256(_CSRC.read_bytes()).hexdigest()[:10]
    nvcc_flags = current_compilation_context.get_nvcc_flags_list()
    spec = gen_jit_spec(
        f"moex_tail_{digest}",
        [_CSRC],
        extra_cuda_cflags=nvcc_flags + ["-DENABLE_BF16"],
        extra_include_paths=[str(jit_env.FLASHINFER_CSRC_DIR)],
    )
    return spec.build_and_load()


class _A1State:
    """Per-process device state of (a1): the per-token-slot counters that close the combine's
    send phase (zeroed once; every kernel leaves them zero)."""

    def __init__(self, device: torch.device) -> None:
        self.counters = torch.zeros(1024, dtype=torch.int32, device=device)


@functools.cache
def _a1_state(device_index: int) -> _A1State:
    return _A1State(torch.device("cuda", device_index))


def _layout(comm) -> tuple[int, int]:
    """(combine landing offset, receive-source mask offset) in a rank's workspace slice."""
    cached = getattr(comm, "_moex_layout", None)
    if cached is None:
        idx = comm._index
        meta = comm.metainfo
        combine = int(meta[idx.LAMPORT_COMBINE_LANDING_OFFSET_INDEX])
        # Round state: int32 words on their own 128-byte cache line, then the uint64
        # receive-source masks (kLamportSourceMaskOffset = kCachelineAlignment).
        mask = int(meta[idx.LAMPORT_STATE_OFFSET_INDEX]) + 128
        cached = (combine, mask)
        comm._moex_layout = cached
        logger.info_once("moex a1: combine landing at %d, source masks at %d", combine, mask)
    return cached


def _ksplit(num_rows: int, hidden: int, topk: int) -> int:
    """The stock finalize's top-k split (finalizeKernelSmallBatch) for this call, else 1."""
    if -(-hidden // 256) * min(8192, num_rows) < 1184 and 4 < topk <= 64 and hidden % 8 == 0:
        k = 1
        while k * 4 < topk:
            k *= 2
        return k
    return 1


_ASSUMED_CLOCK_HZ = 2_000_000_000


def a1_full_launch(unfinalized, own_out: torch.Tensor, out: torch.Tensor, comm, rnd: dict, shared=None):
    """a1 + the receive/reduce of this rank's tokens into `out` [local_num_tokens, H]. With kh1b
    (unfinalized.h1b_own), the FC2 epilogue already pushed the one-k rows: finPush skips them."""
    skip_single = bool(unfinalized.h1b_own)
    if skip_single and own_out.data_ptr() != unfinalized.h1b_own:
        raise RuntimeError("kh1b: FC2 pushed the own rows into a different combine input buffer")
    rows = unfinalized.gemm2_permuted
    w = unfinalized.expert_weights
    idx = unfinalized.expanded_idx_to_permuted_idx
    tokens = int(rnd["tokens_per_rank"])
    combine_off, mask_off = _layout(comm)
    index = comm._index
    state_off = int(comm.metainfo[index.LAMPORT_STATE_OFFSET_INDEX])
    ttr_off = int(comm.metainfo[index.TOPK_TARGET_RANKS_OFFSET_INDEX])
    st = _a1_state(rows.device.index)
    if skip_single and _h1b_wave(tokens, own_out.shape[-1], rows.device.index, bool(rnd.get("frecv"))):
        # kh1b: the multi-expert rows that remain after the FC2 push in one resident wave (kcomb a1w).
        _module().moex_fin_push_wave(
            rows,
            w,
            idx,
            own_out,
            comm.workspace,
            combine_off,
            mask_off,
            st.counters,
            int(comm.ep_rank),
            int(comm.ep_size),
            tokens,
            1,
            bool(getattr(comm, "_enable_pdl", True)),
            out,
            int(out.shape[0]),
            state_off,
            ttr_off,
            int(comm.config.timeout_sec) * _ASSUMED_CLOCK_HZ,
            shared,
            True,
        )
        return
    _module().moex_fin_push(
        rows,
        w,
        idx,
        own_out,
        comm.workspace,
        combine_off,
        mask_off,
        st.counters,
        int(comm.ep_rank),
        int(comm.ep_size),
        tokens,
        _ksplit(idx.shape[0], own_out.shape[-1], idx.shape[1]),
        own_out,
        False,
        bool(getattr(comm, "_enable_pdl", True)),
        out,
        int(out.shape[0]),
        True,
        state_off,
        ttr_off,
        int(comm.config.timeout_sec) * _ASSUMED_CLOCK_HZ,
        shared,
        skip_single,
    )


def a1_launch(unfinalized, output: torch.Tensor, comm, rnd: dict, dry: torch.Tensor | None = None):
    """Finalize every real receive row of this round and store it into its source's Lamport
    combine landing row (own rows into `output`, the combine input buffer). With `dry`, every row
    goes into `dry` [ep*T, H] instead and nothing is sent (exactness check)."""
    rows = unfinalized.gemm2_permuted
    w = unfinalized.expert_weights
    idx = unfinalized.expanded_idx_to_permuted_idx
    tokens = int(rnd["tokens_per_rank"])
    combine_off, mask_off = _layout(comm)
    st = _a1_state(rows.device.index)
    _module().moex_fin_push(
        rows,
        w,
        idx,
        output,
        comm.workspace,
        combine_off,
        mask_off,
        st.counters,
        int(comm.ep_rank),
        int(comm.ep_size),
        tokens,
        _ksplit(idx.shape[0], output.shape[-1], idx.shape[1]),
        dry if dry is not None else output,
        dry is not None,
        bool(getattr(comm, "_enable_pdl", True)),
        output,
        0,
        False,
        0,
        0,
        0,
        None,
        False,
    )


def _fits(unfinalized, output: torch.Tensor, comm, rnd: dict) -> bool:
    idx = unfinalized.expanded_idx_to_permuted_idx
    rows = unfinalized.gemm2_permuted
    t, topk = idx.shape
    return (
        not unfinalized.route_major
        and output.dim() == 2
        and output.dtype == torch.bfloat16
        and rows.dtype == torch.bfloat16
        and output.shape[0] == t
        and t == comm.ep_size * int(rnd["tokens_per_rank"])
        and int(rnd["tokens_per_rank"]) <= 1024
        and output.shape[1] % 1024 == 0
        and rows.shape[-1] == output.shape[1]
        and rows.stride(-1) == 1
        and output.is_contiguous()
        and idx.is_contiguous()
        and unfinalized.expert_weights.is_contiguous()
        and unfinalized.expert_weights.dtype in (torch.bfloat16, torch.float32)
        and topk in (1, 2, 4, 6, 8)
        and comm.ep_size <= 64
    )


def _m1(unfinalized, output: torch.Tensor) -> None:
    from . import moe_finalize

    moe_finalize.hook(unfinalized, output)


class _Verify:
    def __init__(self) -> None:
        self.calls = 0
        self.rows = 0
        self.equal = 0
        self.maxd = 0.0


_verify = _Verify()


def _make_hook(choice: str, mgr):
    if choice == "m1":
        return _m1

    def hook(unfinalized, output: torch.Tensor) -> None:
        if unfinalized.h1b_own:
            raise RuntimeError("kh1b: an H1b-pushed call reached a non-a1f moex tail")
        rnd = _lamport_round(mgr)
        if rnd is None:
            _m1(unfinalized, output)
            return
        comm = mgr.get_communication()
        if not _fits(unfinalized, output, comm, rnd):
            _m1(unfinalized, output)
            return
        if choice == "a1":
            a1_launch(unfinalized, output, comm, rnd)
            return
        # a1v: m1 into output, a1's arithmetic into scratch, compare the real rows
        _m1(unfinalized, output)
        if torch.cuda.is_current_stream_capturing():
            return
        dry = torch.zeros_like(output)
        a1_launch(unfinalized, output, comm, rnd, dry=dry)
        real = (unfinalized.expanded_idx_to_permuted_idx >= 0).any(dim=1)
        a = dry[real].view(torch.int16)
        b = output[real].view(torch.int16)
        v = _verify
        v.calls += 1
        v.rows += int(real.sum())
        v.equal += int((a == b).all(dim=1).sum())
        if real.any():
            v.maxd = max(v.maxd, float((dry[real].float() - output[real].float()).abs().max()))
        if v.calls % 200 == 0:
            logger.info(
                "[moex-a1-verify] calls=%d rows %d equal %d max|d| %.3g",
                v.calls,
                v.rows,
                v.equal,
                v.maxd,
            )

    return hook


# ------------------------------------------------------------------------------- a1 full (a1f)
_STASH: dict[int, tuple] = {}
# a1fs: the MoE runner sets the layer's SharedExperts here around its routed call when it may fold the
# shared + routed add; _FOLDED tells it the kernel did.
_CURRENT_SHARED: list = [None]
_FOLDED: list = [False]


def runner_begin(runner) -> None:
    _FOLDED[0] = False
    _CURRENT_SHARED[0] = getattr(runner, "_shared_experts", None) if getattr(runner, "_moex_fold_shared", False) else None


def runner_end() -> bool:
    _CURRENT_SHARED[0] = None
    folded = _FOLDED[0]
    _FOLDED[0] = False
    return folded
_PENDING_C4: list = []  # closures that close a finished round (FlashInfer combine, zero local tokens)
_PENDING_EV: list = []  # side-stream events of launched closes not yet joined
_SIDE: dict[int, torch.cuda.Stream] = {}
_EMPTY: dict[tuple, torch.Tensor] = {}


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    s = _SIDE.get(device.index)
    if s is None:
        s = torch.cuda.Stream(device=device)
        _SIDE[device.index] = s
    return s


def _launch_closes() -> None:
    for fn in _PENDING_C4:
        fn()
    _PENDING_C4.clear()


_KMOE_CLOSE_FEATURE = "kmoeclose"
_kmoe_close_cache: list[str] = []


def _kmoe_close_mode() -> str:
    """kmoe B1 (VLLM_KMOE_CLOSE_EARLY = 0 | 1 | ab, default 0): launch a frecv round's close on the side
    stream right after the round's a1f combine instead of at the next MoE layer's start, so it runs during
    the add3 and the next attention block and never gates the next dispatch (it does in ~20% of MID
    layers today). Same kernel and arguments; only its position in the graph changes (Q1)."""
    if _kmoe_close_cache:
        return _kmoe_close_cache[0]
    import os

    raw = os.environ.get("VLLM_KMOE_CLOSE_EARLY", "0").strip().lower() or "0"
    if raw not in ("0", "1", "ab"):
        logger.warning("VLLM_KMOE_CLOSE_EARLY=%s not understood; 0", raw)
        raw = "0"
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_KMOE_CLOSE_FEATURE, target_graphs=True)
        except (ImportError, TypeError):
            logger.warning("VLLM_KMOE_CLOSE_EARLY=ab needs lockstep_ab; 1")
            raw = "1"
    if raw != "0":
        logger.info("kmoe: frecv round close launched right after a1f (%s; FULL graphs only)", raw)
    _kmoe_close_cache.append(raw)
    return raw


def _kmoe_close_min_rows() -> int:
    """kmoe2 row gate (VLLM_KMOE_CLOSE_EARLY_MIN_ROWS, default 0 = no gate): B1 engages only on steps with at least
    this many tokens per rank (decided per captured graph size)."""
    import os

    return int(os.environ.get("VLLM_KMOE_CLOSE_EARLY_MIN_ROWS", "0") or 0)


def _kmoe_close_full_graph() -> bool:
    """kmoe3: B1 engages only in FULL CUDA-graph forwards (the uniform decode steps it was built and timed for).
    Its side-stream close is joined before the next dispatch, which a breakable PIECEWISE capture puts in a later
    segment: the next attention's eager break ends the segment with the fork unjoined
    (cudaErrorStreamCaptureUnjoined, kmoe2-hx-cand-dp4). PIECEWISE and eager forwards keep the stock position
    (the close at the next target MoE layer's start, in the dispatch's segment)."""
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    return (
        is_forward_context_available()
        and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
    )


_kmoe_close_seen: set = set()


def _kmoe_close_note(key: str, msg: str, *args) -> None:
    """One log line per process and path (the rig's engagement check)."""
    if key not in _kmoe_close_seen:
        _kmoe_close_seen.add(key)
        logger.info(msg, *args)


def _kmoe_close_early(tokens: int | None = None) -> bool:
    mode = _kmoe_close_mode()
    if mode == "0":
        return False
    if not _kmoe_close_full_graph():
        _kmoe_close_note("off", "kmoe: B1 not engaged in a non-FULL forward (stock close position; %s tokens per rank)",
                         tokens)
        return False
    if tokens is not None and tokens < _kmoe_close_min_rows():
        return False
    if mode == "1":
        return True
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is not None and lab.current_arm() == 1


def _launch_pending_on_side(device: torch.device) -> None:
    """Fork the current stream to the side stream, launch the pending round closes there and record
    the event that `join_pending` joins before the next dispatch."""
    if not _PENDING_C4:
        return
    import tvm_ffi

    main = torch.cuda.current_stream(device)
    side = _side_stream(device)
    fork = torch.cuda.Event()
    fork.record(main)
    side.wait_event(fork)
    with tvm_ffi.use_torch_stream(torch.cuda.stream(side)):
        _launch_closes()
    done = torch.cuda.Event()
    done.record(side)
    _PENDING_EV.append(done)


def runner_layer_start(device: torch.device) -> None:
    """At the start of a target MoE layer (same CUDA-graph capture segment as its dispatch): close the
    previous layer's round on a side stream, overlapping the router."""
    if not _PENDING_C4:
        return
    import tvm_ffi

    main = torch.cuda.current_stream(device)
    side = _side_stream(device)
    fork = torch.cuda.Event()
    fork.record(main)
    side.wait_event(fork)
    with tvm_ffi.use_torch_stream(torch.cuda.stream(side)):
        _launch_closes()
    done = torch.cuda.Event()
    done.record(side)
    _PENDING_EV.append(done)


def join_pending(_pf=None) -> None:
    """Before a dispatch on the instance, and at the end of the target forward: every pending round
    close is launched (on the current stream if not yet) and joined."""
    if _PENDING_C4:
        _launch_closes()
    if _PENDING_EV:
        stream = torch.cuda.current_stream()
        for ev in _PENDING_EV:
            stream.wait_event(ev)
        _PENDING_EV.clear()


def _a1f_combine(pf, output: torch.Tensor, fused_expert_output: torch.Tensor) -> bool:
    entry = _STASH.pop(id(pf), None)
    if entry is None:
        return False
    unfinalized, mgr = entry
    comm = mgr.get_communication()
    rnd = comm._round
    shared = None
    sh = _CURRENT_SHARED[0]
    if sh is not None:
        # a1fs: fold the runner's shared + routed add; join the shared-expert stream first.
        out_t = sh._output[sh._output_idx]
        if (
            out_t is not None
            and out_t.dtype == torch.bfloat16
            and out_t.dim() == 2
            and out_t.shape[0] == output.shape[0]
            and out_t.shape[1] == output.shape[1]
            and out_t.stride(1) == 1
        ):
            sh.wait()
            shared = out_t
            _FOLDED[0] = True
    a1_full_launch(unfinalized, fused_expert_output, output, comm, rnd, shared)
    # The round's close: FlashInfer's combine with zero local tokens sends nothing (the masks are
    # clear), receives nothing, re-arms the round's ids rows, advances the epoch and closes its host
    # bookkeeping. It must precede the next dispatch on this instance; it is launched at the next
    # target MoE layer's start (side stream) or at the latest before that dispatch / at the end of the
    # target forward (current stream).
    tokens = int(rnd["tokens_per_rank"])
    key = (output.device.index, output.shape[-1], output.dtype)
    empty = _EMPTY.get(key)
    if empty is None:
        empty = torch.empty((0, output.shape[-1]), dtype=output.dtype, device=output.device)
        _EMPTY[key] = empty
    payload = fused_expert_output.view(comm.ep_size, tokens, -1)
    combine_offset = rnd["combine_offset"]
    if rnd.get("frecv"):
        # frecv's round: its own close re-arms the landed rows and the ids rows and advances the epoch.
        from . import frecv

        _PENDING_C4.append(frecv.make_close(comm, rnd))
        comm._round = None
        comm._state["round_owner"] = None
        if _kmoe_close_early(tokens):
            _kmoe_close_note("on", "kmoe: B1 engaged: round close on the side stream in a FULL graph (%s tokens per rank)",
                             tokens)
            _launch_pending_on_side(output.device)
        return True
    if rnd.get("htd3"):
        # htd3: a round the vendored Lamport dispatch opened (FlashInfer's host bookkeeping does not know it): its
        # close is the vendored copy of the same zero-local-token combine kernel, launched where this one would be.
        from . import htd3_a2a

        _PENDING_C4.append(htd3_a2a.make_close(comm, rnd, payload))
        comm._round = None
        comm._state["round_owner"] = None
        return True

    def close() -> None:
        comm._module.moe_a2a_combine(
            payload,
            0,
            comm.workspace,
            comm.metainfo,
            tokens,
            comm.ep_rank,
            comm.ep_size,
            comm.params.top_k,
            combine_offset,
            False,
            comm.config.use_low_precision_combine,
            False,
            comm.config.enable_rank_mask,
            None,
            empty,
            comm.config.timeout_sec,
            comm._enable_pdl,
            True,
        )

    _PENDING_C4.append(close)
    comm._round = None
    comm._state["round_owner"] = None
    return True


def _make_a1f_hook(pf, mgr):
    def hook(unfinalized, output: torch.Tensor) -> None:
        rnd = _lamport_round(mgr)
        if rnd is not None:
            comm = mgr.get_communication()
            if _fits(unfinalized, output, comm, rnd):
                _STASH[id(pf)] = (unfinalized, mgr)
                return
        if unfinalized.h1b_own:
            # FC2 already landed the one-k rows; M1 + the stock combine would send them again.
            raise RuntimeError("kh1b: an H1b-pushed call does not fit moex a1f")
        _m1(unfinalized, output)

    hook._kh1b = (pf, mgr)  # kh1b: h1b_target() finds this call's combine through the hook
    return hook


# ---------------------------------------------------------------------------------------- kh1b
_H1B_ENV = "VLLM_KHTMOE_H1B"
_H1B_FEATURE = "kh1b"
_h1b_seen: set = set()


@functools.cache
def _h1b_arms() -> tuple[bool, bool]:
    """kh1b arms (arm 0, arm 1): `0` (default) off, `1` on, `ab` lock-step A/B (arm 1 on; per-arm target
    graphs)."""
    raw = os.environ.get(_H1B_ENV, "0").strip().lower() or "0"
    if raw in ("0", "off"):
        return False, False
    if raw in ("1", "on"):
        arms = (True, True)
    elif raw == "ab":
        arms = (False, True)
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_H1B_FEATURE, target_graphs=True)
        except (ImportError, TypeError):
            logger.warning("%s=ab needs lockstep_ab; 1", _H1B_ENV)
            arms = (True, True)
    else:
        logger.warning("%s=%s not understood; 0", _H1B_ENV, raw)
        return False, False
    logger.info("kh1b: H1b (FC2-epilogue combine push of one-k rows) arms %s", arms)
    return arms


def _h1b_wanted() -> bool:
    a0, a1 = _h1b_arms()
    if a0 == a1:
        return a0
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is not None and lab.current_arm() == 1


@functools.cache
def _h1b_min_tokens() -> int:
    return int(os.environ.get("VLLM_KHTMOE_H1B_MIN_T", "0") or 0)


@functools.cache
def _h1b_wave_on() -> bool:
    """VLLM_KHTMOE_H1B_WAVE (default 1): finish an H1b call with the one-wave finPush (kcomb a1w + the
    skip) where its grid (T x H/1024 CTAs) fits one resident wave (<= 4 per SM); 0 = the 4-lane finPush."""
    return (os.environ.get("VLLM_KHTMOE_H1B_WAVE", "1").strip() or "1") != "0"


@functools.cache
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _h1b_wave(tokens: int, hidden: int, device_index: int, frecv_round: bool = False) -> bool:
    on = _kdec1_wave_wanted() if frecv_round else _h1b_wave_on()
    return on and tokens * (hidden // 1024) <= 4 * _sm_count(device_index)


# ---------------------------------------------------------------------------------------- kdec1
_KDEC1_ENV = "VLLM_KDEC1_H1B"
_KDEC1_FEATURE = "kdec1h1b"
_KDEC1_WAVE_ENV = "VLLM_KDEC1_H1B_WAVE"
_KDEC1_WAVE_FEATURE = "kdec1wave"


def _ab_arms(env: str, feature: str, default: str, what: str) -> tuple[bool, bool]:
    """(arm 0, arm 1) of a 0 | 1 | ab knob; `ab` registers a lock-step feature (per-arm target graphs)."""
    raw = os.environ.get(env, default).strip().lower() or default
    if raw in ("0", "off"):
        arms = (False, False)
    elif raw in ("1", "on"):
        arms = (True, True)
    elif raw == "ab":
        arms = (False, True)
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(feature, target_graphs=True)
        except (ImportError, TypeError):
            logger.warning("%s=ab needs lockstep_ab; 1", env)
            arms = (True, True)
    else:
        logger.warning("%s=%s not understood; %s", env, raw, default)
        on = default in ("1", "on")
        arms = (on, on)
    if raw != default or any(arms):
        logger.info("kdec1: %s arms %s", what, arms)
    return arms


def _arm_of(arms: tuple[bool, bool]) -> bool:
    if arms[0] == arms[1]:
        return arms[0]
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is not None and lab.current_arm() == 1


@functools.cache
def _kdec1_arms() -> tuple[bool, bool]:
    """kdec1 arms (arm 0, arm 1) of H1b on frecv rounds: `0` (default) off, `1` on, `ab` lock-step A/B."""
    return _ab_arms(_KDEC1_ENV, _KDEC1_FEATURE, "0", "H1b on frecv rounds (FC2-epilogue push of one-k rows)")


@functools.cache
def _kdec1_wave_arms() -> tuple[bool, bool]:
    """kdec1: the finPush that follows a frecv-round H1b FC2: one-wave (default) or the 4-lane kernel."""
    if not any(_kdec1_arms()):
        return True, True  # inert (no frecv-round H1b call); no log line, no feature
    return _ab_arms(_KDEC1_WAVE_ENV, _KDEC1_WAVE_FEATURE, "1", "one-wave finPush after a frecv-round H1b FC2")


def _kdec1_wanted() -> bool:
    return _arm_of(_kdec1_arms())


def _kdec1_wave_wanted() -> bool:
    return _arm_of(_kdec1_wave_arms())


@functools.cache
def _kdec1_min_tokens() -> int:
    return int(os.environ.get("VLLM_KDEC1_H1B_MIN_T", "0") or 0)


def h1b_note(tokens: int, frecv_round: bool = False) -> None:
    """One engagement line per process, round kind, cudagraph mode and capture state (the rig's engagement check)."""
    try:
        from vllm.forward_context import get_forward_context, is_forward_context_available

        mode = (
            str(get_forward_context().cudagraph_runtime_mode)
            if is_forward_context_available()
            else "no forward context"
        )
    except Exception:  # noqa: BLE001
        mode = "?"
    capturing = torch.cuda.is_current_stream_capturing()
    key = (mode, capturing, frecv_round)
    if key not in _h1b_seen:
        _h1b_seen.add(key)
        if frecv_round:
            logger.info(
                "kdec1: H1b engaged on a frecv round: FC2 epilogue pushes one-k rows (cudagraph %s, %s) at %d "
                "tokens per rank (finPush %s)",
                mode,
                "capture" if capturing else "run",
                tokens,
                "one-wave" if _kdec1_wave_wanted() else "4-lane",
            )
        else:
            logger.info(
                "kh1b: H1b engaged: FC2 epilogue pushes one-k rows (cudagraph %s, %s) at %d tokens per rank",
                mode,
                "capture" if capturing else "run",
                tokens,
            )


class H1bTarget(NamedTuple):
    """Where the FC2 epilogue pushes (glm53_swapab launch_finalize_gemm(h1b=...)); idx is moe_sort's
    expanded -> permuted map, attached by the CuTe pipeline after moe_sort."""

    ep: int
    rank: int
    mask_addr: int  # this rank's recv_source_mask [T] (uint64)
    land_addr: int  # rank 0's Lamport combine landing region as mapped here; + s * stride for rank s
    stride: int  # bytes between rank slices of the workspace
    own_addr: int  # the combine input buffer (= the experts' output) [ep * T, H] bf16
    idx: torch.Tensor | None = None
    frecv: bool = False  # kdec1: the round is frecv's (its CuTe routing slot / moe_sort map + FlashInfer's mask)


def h1b_target(hook, topk_ids: torch.Tensor, topk_weights: torch.Tensor, output, hidden: int):
    """kh1b: this call's FC2 push target, or None. Non-None only where the a1f hook will stash the call
    (an a1f / a1fs combine on an open Lamport round, and the call passes _fits), so finPush always runs
    with the matching skip. Rounds of frecv's fused receive engage under kdec1's knob (VLLM_KDEC1_H1B),
    the others under kh1b's (VLLM_KHTMOE_H1B)."""
    ctx = getattr(hook, "_kh1b", None)
    if ctx is None:
        return None
    _h1b_arms()  # both knobs resolved (their lock-step features registered) at the first call, as before
    _kdec1_arms()
    pf, mgr = ctx
    if getattr(pf, "moex_combine", None) is not _a1f_combine:
        return None
    rnd = _lamport_round(mgr)
    if rnd is None:
        return None
    frecv_round = bool(rnd.get("frecv"))
    if frecv_round:
        if not _kdec1_wanted():
            return None
    elif not _h1b_wanted():
        return None
    comm = mgr.get_communication()
    tokens = int(rnd["tokens_per_rank"])
    ep = int(comm.ep_size)
    ws = comm.workspace
    if not (
        output is not None
        and output.dim() == 2
        and output.dtype == torch.bfloat16
        and output.is_contiguous()
        and output.shape[1] == hidden
        and hidden % 1024 == 0
        and topk_ids.dim() == 2
        and topk_ids.shape[0] == ep * tokens == output.shape[0]
        and topk_ids.shape[1] in (1, 2, 4, 6, 8)
        and topk_weights.dtype in (torch.bfloat16, torch.float32)
        and 0 < tokens <= 1024
        and 1 < ep <= 64
        and ws.dim() == 2
        and ws.shape[0] == ep
        and ws.dtype == torch.uint8
    ):
        return None
    if tokens < (_kdec1_min_tokens() if frecv_round else _h1b_min_tokens()):
        return None
    if _ksplit(ep * tokens, hidden, int(topk_ids.shape[1])) > 1:
        # The stock small-batch split adds the second group's +0 to a one-k partial (-0 -> +0); the
        # epilogue reproduces the KSPLIT 1 chain only (kh1b unit check, T 3 with edge weights).
        return None
    combine_off, mask_off = _layout(comm)
    base = ws.data_ptr()
    stride = int(ws.stride(0))
    rank = int(comm.ep_rank)
    return H1bTarget(
        ep=ep,
        rank=rank,
        mask_addr=base + rank * stride + mask_off,
        land_addr=base + combine_off,
        stride=stride,
        own_addr=output.data_ptr(),
        frecv=frecv_round,
    )


def install(layers) -> None:
    """Point the target MoE layers' experts at this step's tail (called once per forward; under
    CUDA-graph capture the choice is baked into each arm's graphs). In `auto`, a layer without the
    one-sided transport is left untouched (M1 / stock)."""
    from . import moe_finalize

    choice = _current_choice()
    auto = _resolve()[1]
    fused = choice in ("a1f", "a1fs")
    key = "a1f" if fused else choice
    for layer in layers:
        experts = moe_finalize._experts_of(layer)
        if experts is None:
            continue
        kernel = _kernel_of(layer)
        pf = getattr(kernel, "prepare_finalize", None)
        target = None
        if choice != "stock":
            cache = getattr(layer, "_moex_tail_hooks", None)
            if cache is None:
                cache = {}
                layer._moex_tail_hooks = cache
            target = cache.get(key)
            if target is None:
                mgr = _comm_manager_of(layer)
                one_sided = mgr is not None and (
                    not fused or (pf is not None and hasattr(pf, "moex_combine"))
                )
                if auto and not one_sided:
                    cache[key] = False  # auto: no one-sided transport here
                    continue
                if fused:
                    target = _m1 if mgr is None or pf is None else _make_a1f_hook(pf, mgr)
                else:
                    target = _m1 if mgr is None else _make_hook(choice, mgr)
                cache[key] = target
            elif target is False:
                continue
        if pf is not None and hasattr(pf, "moex_combine"):
            want = _a1f_combine if fused else None
            if pf.moex_combine is not want:
                pf.moex_combine = want
            if pf.moex_before_dispatch is not join_pending:
                pf.moex_before_dispatch = join_pending
        runner = getattr(getattr(layer, "mlp", None), "experts", None)
        if runner is not None:
            runner._moex_fold_shared = choice == "a1fs"
            runner._moex_layer_start = True
        if experts.post_gemm2_hook is not target:
            experts.post_gemm2_hook = target
