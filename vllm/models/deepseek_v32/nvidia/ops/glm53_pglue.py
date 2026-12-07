# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""pkern3 K3 exact glue pack for GLM-5.3 prefill (P) trays (``VLLM_GLM53_PGLUE``, default off).

Every item is bit-identical to the stock path it replaces (Q1) and engages only on eager calls with more than
``VLLM_GLM53_PGLUE_MIN_TOKENS`` rows (default 256: prefill steps; decode-sized calls and CUDA-graph captures keep
the stock path). Items:

* ``remap``: the sparse MLA index group converts its logical top-k to physical KV rows ONCE per group for prefill
  rows (stock converts per layer above the group workspace's 257 decode rows); the other layers of the group reuse
  the result. Same function, same inputs.
* ``add3``: the MoE ``shared + routed`` add is folded into the next layer's fused residual add + RMSNorm
  (csrc/pglue.cu N1, the stock C++ kernel's arithmetic and reduction order).
* ``qpack``: the W_UK BMM writes the FP8 query directly (glm53_ukq_prefill: persistent tcgen05 GEMM whose epilogue
  rounds to BF16 and packs E4M3, as cuBLAS + fused_q), and csrc/pglue.cu rope_pack does fused_q's RoPE / indexer part:
  the 64 KB/token BF16 round trip of ql_nope is gone.
* ``normq``: the post-attention fused add + RMSNorm also writes the routed experts' NVFP4 input (csrc/pglue.cu N2:
  the stock norm's arithmetic, then cvt_fp16_to_fp4_sf_major's on the stored BF16 rows); the MoE prepare takes it
  instead of re-reading the normed rows (fused_moe/utils.py _nvfp4_quantize, matched on storage, shape, strides and
  the global scale tensor). Engages only where that quant is the non-swizzled NVFP4 one of a no-EP/DP prepare.
* ``union``: the 2-token sparse MLA union lists (glm53_smla_union U1 builder): the same sets and membership flags as
  the stock builder in about half the time (token 0 hashed, token 1 probed and emitted, token 0 emitted from
  registers). Entry order is arbitrary in both (the stock builder's atomic emission varies it run to run).

Values: ``0`` / unset (off), ``1`` / ``all`` (every item), a comma list (``remap,add3``), ``ab`` (boot planned,
off until the per-call value names items). Read per call from ``os.environ``, so the same-server A/B toggles it
through ``/collective_rpc pkern_setenv``; or, with ``VLLM_GLM53_PGLUE_CTRL=<file>`` (and a non-0 boot value such
as ``ab``), from the file's last ``pglue=<value>`` token (re-read <= 1/s; the faithful rig's replay segments).
"""

from __future__ import annotations

import functools
import hashlib
import os
import time
from pathlib import Path

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

ITEMS = ("remap", "add3", "qpack", "normq", "union")
_ENV = "VLLM_GLM53_PGLUE"
_CSRC = Path(__file__).parent / "csrc" / "pglue.cu"
_stats = {"remap_conv": 0, "remap_reuse": 0, "add3": 0, "add3_rows": 0, "qpack": 0, "qpack_rows": 0,
          "normq": 0, "normq_rows": 0, "normq_taken": 0, "union": 0, "union_rows": 0}


@functools.lru_cache(maxsize=32)
def _parse(raw: str) -> frozenset:
    raw = raw.strip().lower()
    if raw in ("", "0", "off", "ab"):
        return frozenset()
    if raw in ("1", "on", "all"):
        return frozenset(ITEMS)
    items = frozenset(x.strip() for x in raw.replace("+", ",").split(",") if x.strip())
    unknown = items - set(ITEMS)
    if unknown:
        logger.warning("%s=%s: unknown items %s ignored", _ENV, raw, sorted(unknown))
    return items & frozenset(ITEMS)


@functools.cache
def min_tokens() -> int:
    return int(os.environ.get("VLLM_GLM53_PGLUE_MIN_TOKENS", "256") or 256)


def boot_requested() -> bool:
    return os.environ.get(_ENV, "0").strip().lower() not in ("", "0", "off")


_CTRL = os.environ.get("VLLM_GLM53_PGLUE_CTRL", "").strip()
_ctrl_state = [0.0, None]


def _raw() -> str:
    """The per-call value: VLLM_GLM53_PGLUE, or the last `pglue=<value>` token of the VLLM_GLM53_PGLUE_CTRL file
    (re-read at most once a second; the faithful rig's replay writes it at segment boundaries)."""
    if _CTRL:
        now = time.monotonic()
        if now - _ctrl_state[0] >= 1.0:
            _ctrl_state[0] = now
            try:
                with open(_CTRL) as f:
                    toks = [t[6:] for t in f.read().split() if t.startswith("pglue=")]
            except OSError:
                toks = []
            if toks and toks[-1] != _ctrl_state[1]:
                logger.info("pglue ctrl %s: %s -> %s", _CTRL, _ctrl_state[1], toks[-1])
                _ctrl_state[1] = toks[-1]
        if _ctrl_state[1] is not None:
            return _ctrl_state[1]
    return os.environ.get(_ENV, "0")


def on(item: str, rows: int | None = None) -> bool:
    """Per-call switch: the item is named in VLLM_GLM53_PGLUE (or its control file), the call has more than the row
    floor, and no CUDA graph is being captured (captured graphs keep the stock path)."""
    if item not in _parse(_raw()):
        return False
    if rows is not None and rows <= min_tokens():
        return False
    return not torch.cuda.is_current_stream_capturing()


def _log_once(key: str, msg: str, *args) -> None:
    n = _stats[key]
    if n == 1 or n % 20000 == 0:
        logger.info(msg, *args)


# ----------------------------------------------------------------------------------- N1: add3 + RMSNorm
@functools.cache
def _module():
    """JIT-build csrc/pglue.cu with FlashInfer's toolchain, WITHOUT fast math (IEEE division, as vLLM's _C); the
    module name carries the source hash."""
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    digest = hashlib.sha256(_CSRC.read_bytes()).hexdigest()[:10]
    spec = gen_jit_spec(
        f"glm53_pglue_{digest}_nf",
        [_CSRC],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list(),
        extra_include_paths=[str(jit_env.FLASHINFER_CSRC_DIR)],
        use_fast_math=False,
    )
    return spec.build_and_load()


def prebuild() -> None:
    """Compile the module at boot when the knob is set (so the first prefill step does not stall on nvcc)."""
    if boot_requested():
        _module()
        from . import glm53_ukq_prefill

        glm53_ukq_prefill._compiled(glm53_ukq_prefill.DEFAULT_CONFIG)
        logger.info("pglue: %s=%s (items per call: %s; min rows %d)", _ENV, os.environ.get(_ENV),
                    ",".join(ITEMS), min_tokens())


_dumps: dict = {}


def _maybe_dump(kind: str, **tensors) -> None:
    """VLLM_GLM53_PGLUE_DUMP=<dir>: save the inputs of the first VLLM_GLM53_PGLUE_DUMP_N (2) calls of each kind with
    >= 1024 rows per worker (their first VLLM_GLM53_PGLUE_DUMP_ROWS (2048) rows), for the bit-exact unit test on
    captured activations (pglue_test.py --caps)."""
    d = os.environ.get("VLLM_GLM53_PGLUE_DUMP", "")
    if not d:
        return
    n = _dumps.get(kind, 0)
    first = next(iter(tensors.values()))
    if n >= int(os.environ.get("VLLM_GLM53_PGLUE_DUMP_N", "2")) or first.shape[0] < 1024:
        return
    _dumps[kind] = n + 1
    os.makedirs(d, exist_ok=True)
    rows = min(first.shape[0], int(os.environ.get("VLLM_GLM53_PGLUE_DUMP_ROWS", "2048")))
    path = os.path.join(d, f"{kind}_pid{os.getpid()}_n{n}_r{rows}of{first.shape[0]}.pt")
    torch.save({k: ((v[:rows] if v.dim() > 1 and v.shape[0] == first.shape[0] else v).detach().clone().cpu()
                    if isinstance(v, torch.Tensor) else v) for k, v in tensors.items()}, path)
    logger.info("pglue dump: %s", path)


def _fits(*ts: torch.Tensor) -> bool:
    for t in ts:
        if t.dtype != torch.bfloat16 or t.stride(-1) != 1 or t.data_ptr() % 16:
            return False
        if t.dim() == 2 and t.stride(0) % 8:
            return False
    return True


def add3_rms_norm(
    shared: torch.Tensor,
    routed: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """residual <- bf16(bf16(shared + routed) + residual); shared <- rmsnorm(residual) * w, bit for bit the stock
    `shared + routed` then C++ fused_add_rms_norm. Returns (shared, residual), or None (caller: stock)."""
    if (
        shared.dim() != 2
        or shared.shape != routed.shape
        or shared.shape != residual.shape
        or weight.dim() != 1
        or weight.shape[0] != shared.shape[1]
        or shared.shape[1] % 8
        or not weight.is_contiguous()
        or not _fits(shared, routed, residual, weight)
    ):
        return None
    import tvm_ffi

    _maybe_dump("add3", shared=shared, routed=routed, residual=residual, weight=weight, eps=float(eps))
    with tvm_ffi.use_torch_stream(torch.cuda.current_stream(shared.device)):
        _module().pglue_add3_rms_norm(shared, routed, residual, weight, float(eps))
    _stats["add3"] += 1
    _stats["add3_rows"] += shared.shape[0]
    _log_once("add3", "pglue add3: shared + routed folded into the fused add + RMSNorm (%d calls, %d rows so far)",
              _stats["add3"], _stats["add3_rows"])
    return shared, residual


# ----------------------------------------------------------------------------------- Q1: RoPE / indexer pack
@functools.cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def rope_pack(positions: torch.Tensor, q_pe: torch.Tensor, rope_cache: torch.Tensor, q_scale: torch.Tensor,
              mqa: torch.Tensor, index_q: torch.Tensor | None = None, index_rope_cache: torch.Tensor | None = None,
              index_weights: torch.Tensor | None = None, index_q_fp8: torch.Tensor | None = None,
              index_weights_out: torch.Tensor | None = None, weight_scale: float = 0.0,
              interleave: bool = True) -> None:
    """fused_q's RoPE + indexer work for prefill rows (csrc/pglue.cu rope_pack): mqa[:, :, 512:] and, with index_q,
    index_q_fp8 / index_weights_out; the NoPE part mqa[:, :, :512] is the W_UK GEMM's (glm53_ukq_prefill)."""
    import tvm_ffi

    has_idx = index_q is not None
    with tvm_ffi.use_torch_stream(torch.cuda.current_stream(q_pe.device)):
        _module().pglue_rope_pack(
            positions, q_pe, rope_cache, q_scale.view(1), mqa.view(torch.uint8),
            index_q if has_idx else None, index_rope_cache if has_idx else None,
            index_weights if has_idx else None,
            index_q_fp8.view(torch.uint8) if has_idx else None, index_weights_out if has_idx else None,
            float(weight_scale), bool(interleave), _num_sms(q_pe.get_device()),
        )


def qpack(attn, positions: torch.Tensor, q_nope: torch.Tensor, q_pe: torch.Tensor, index_q: torch.Tensor | None,
          index_weights: torch.Tensor | None, has_indexer: bool, softmax_scale: float, head_scale: float):
    """(index_q_fp8, index_weights_out, mqa_q) for prefill rows, bit for bit the stock W_UK bmm (cuBLAS, BF16 out)
    + fused_q (FP8 query pack, q_pe RoPE, indexer query); None when the shapes do not fit (caller: stock)."""
    from vllm.platforms import current_platform

    w = attn.W_UK_T
    t = q_nope.shape[0]
    qs = attn._q_scale
    if (
        t == 0
        or q_nope.dim() != 3
        or q_nope.dtype != torch.bfloat16
        or q_nope.stride(-1) != 1
        or q_nope.stride(0) % 8
        or q_nope.stride(1) % 8
        or q_nope.data_ptr() % 16
        or q_pe.shape[-1] != 64
        or q_pe.stride(-1) != 1
        or q_pe.stride(0) % 8
        or q_pe.stride(1) % 8
        or q_pe.data_ptr() % 16
        or w.dtype != torch.bfloat16
        or w.dim() != 3
        or w.shape[0] != q_nope.shape[1]
        or w.shape[1] != q_nope.shape[2]
        or w.shape[2] != 512
        or w.stride(-1) != 1
        or w.stride(0) % 8
        or w.stride(1) % 8
        or w.data_ptr() % 16
        or qs.dtype != torch.float32
        or qs.numel() != 1
        or positions.dtype != torch.int64
        or attn.rotary_emb.cos_sin_cache.shape[-1] != 64
        or (has_indexer and (index_q is None or index_weights is None or index_q.shape[-1] != 128
                             or index_q.shape[1] % 2 or index_q.stride(-1) != 1 or index_q.stride(0) % 8
                             or index_q.stride(1) % 8 or index_q.data_ptr() % 16 or index_weights.stride(-1) != 1))
    ):
        return None
    from . import glm53_ukq_prefill

    fp8 = current_platform.fp8_dtype()
    mqa = torch.empty((t, q_nope.shape[1], 576), dtype=fp8, device=q_nope.device)
    glm53_ukq_prefill.run_gemm(q_nope, w, mqa, qs)
    if has_indexer:
        index_q_fp8 = torch.empty(index_q.shape, dtype=fp8, device=q_nope.device)
        index_weights_out = torch.empty(index_weights.shape, dtype=torch.float32, device=q_nope.device)
        rope_pack(positions, q_pe, attn.rotary_emb.cos_sin_cache, qs, mqa, index_q,
                  attn.indexer_rope_emb.cos_sin_cache, index_weights, index_q_fp8, index_weights_out,
                  float(softmax_scale * head_scale), bool(attn._index_rope_interleave))
    else:
        index_q_fp8 = index_weights_out = None
        rope_pack(positions, q_pe, attn.rotary_emb.cos_sin_cache, qs, mqa)
    _stats["qpack"] += 1
    _stats["qpack_rows"] += t
    _log_once("qpack", "pglue qpack: W_UK GEMM + FP8 pack + rope pack (%d calls, %d rows so far; this call %d rows)",
              _stats["qpack"], _stats["qpack_rows"], t)
    return index_q_fp8, index_weights_out, mqa


# ----------------------------------------------------------------------------------- N2: norm + NVFP4 MoE input
def moe_fp4_gscale(mlp) -> torch.Tensor | None:
    """The routed experts' NVFP4 input global scale when their prepare quantizes the MoE input with the non-swizzled
    scaled_fp4_quant (no-EP/DP prepare, NVFP4 W4A4, input not deferred to the experts); else None. Cached per MLP once
    the MoE kernel exists. `mlp.experts` is a MoERunner here (its quant method is `_quant_method`, also reachable as
    `routed_experts.quant_method`); a FusedMoE layer elsewhere (`quant_method`)."""
    cached = getattr(mlp, "_pglue_fp4_gscale", False)
    if cached is not False:
        return cached
    ex = getattr(mlp, "experts", None)
    qm = None
    for cand in (getattr(ex, "_quant_method", None), getattr(ex, "quant_method", None),
                 getattr(getattr(ex, "routed_experts", None), "quant_method", None)):
        if cand is not None and getattr(cand, "moe_kernel", None) is not None:
            qm = cand
            break
    if qm is None:
        if ex is None or not hasattr(ex, "routed_experts") and not hasattr(ex, "quant_method"):
            _set_cache(mlp, None, "no routed experts")
        return None  # MoE kernel not built yet: ask again next call
    why = ""
    gs = None
    try:
        mk = qm.moe_kernel
        pf = mk.prepare_finalize
        fe = mk.fused_experts
        qc = getattr(fe, "quant_config", None)
        if type(pf).__name__ not in ("MoEPrepareAndFinalizeNoDPEPModular", "MoEPrepareAndFinalizeNoDPEPMonolithic"):
            why = "prepare %s" % type(pf).__name__
        elif qc is None or qc.quant_dtype != "nvfp4" or not getattr(qc, "use_nvfp4_w4a4", False):
            why = "quant %s" % (None if qc is None else qc.quant_dtype)
        elif qc.is_scale_swizzled:
            why = "swizzled input scales"
        elif getattr(fe, "expects_unquantized_inputs", True):
            why = "input quant deferred to the experts"
        elif not (isinstance(qc.a1_gscale, torch.Tensor) and qc.a1_gscale.dtype == torch.float32
                  and qc.a1_gscale.numel() >= 1):
            why = "a1_gscale %s" % type(qc.a1_gscale).__name__
        else:
            gs = qc.a1_gscale
    except Exception as e:  # noqa: BLE001 - any surprise: stock path
        why = "error %s" % e
        gs = None
    _set_cache(mlp, gs, why)
    return gs


def _set_cache(mlp, gs, why: str) -> None:
    try:
        mlp._pglue_fp4_gscale = gs
    except Exception:  # noqa: BLE001
        pass
    if gs is None:
        logger.info("pglue normq: %s keeps the stock norm + quant (%s)", type(mlp).__name__, why)


def _fp4_key(a: torch.Tensor, gscale: torch.Tensor) -> tuple:
    return (a.data_ptr(), tuple(a.shape), tuple(a.stride()), gscale.data_ptr())


def add_rms_norm_fp4(x: torch.Tensor, residual: torch.Tensor, norm, gscale: torch.Tensor):
    """residual <- x + residual; x <- rmsnorm(residual) * w (bit for bit the C++ fused_add_rms_norm), and the NVFP4
    quant of x (bit for bit scaled_fp4_quant(x, gscale, is_sf_swizzled_layout=False)) left for the MoE prepare.
    Returns (x, residual), or None (caller: stock)."""
    from vllm.model_executor.layers.fused_moe import utils as moe_utils

    slot = getattr(moe_utils, "PGLUE_FP4", None)
    w = norm.weight.data
    if (
        slot is None
        or getattr(norm, "variance_size_override", None) is not None
        or getattr(norm, "has_weight", True) is False
        or x.dim() != 2
        or x.shape != residual.shape
        or w.dim() != 1
        or w.shape[0] != x.shape[1]
        or x.shape[1] % 16
        or not w.is_contiguous()
        or not _fits(x, residual, w)
    ):
        return None
    import tvm_ffi

    t, h = x.shape
    fp4 = torch.empty((t, h // 2), dtype=torch.uint8, device=x.device)
    sf = torch.empty((t, h // 16), dtype=torch.uint8, device=x.device)
    with tvm_ffi.use_torch_stream(torch.cuda.current_stream(x.device)):
        _module().pglue_add_rms_norm_fp4(x, residual, w, float(norm.variance_epsilon), gscale.view(-1)[:1], fp4, sf)
    slot[0] = (_fp4_key(x, gscale), (fp4, sf.view(torch.float8_e4m3fn)))
    _stats["normq"] += 1
    _stats["normq_rows"] += t
    _log_once("normq", "pglue normq: post-attention norm writes the NVFP4 MoE input (%d calls, %d rows so far)",
              _stats["normq"], _stats["normq_rows"])
    return x, residual


def take_fp4(a: torch.Tensor, a_scale: torch.Tensor):
    """Called by fused_moe/utils.py _nvfp4_quantize (non-swizzled) when a normq result is pending: the pending result
    if it was made for exactly this tensor and global scale, else None. Either way the slot is cleared."""
    from vllm.model_executor.layers.fused_moe import utils as moe_utils

    st = moe_utils.PGLUE_FP4[0]
    moe_utils.PGLUE_FP4[0] = None
    if st is None or a_scale is None or st[0] != _fp4_key(a, a_scale):
        return None
    if _normq_off[0]:
        return None
    _stats["normq_taken"] += 1
    n = _stats["normq_taken"]
    if n in _VERIFY_TAKES or os.environ.get("VLLM_GLM53_PGLUE_VERIFY", "") == "1":
        # In-server check on served activations (takes 1, 2, 200, 201, 2000, 2001 of each worker; every take with
        # VLLM_GLM53_PGLUE_VERIFY=1): the stock quant of the same rows, compared byte for byte. A mismatch turns
        # normq off for the life of the process and returns the stock result.
        from vllm import _custom_ops as ops

        ref_q, ref_sf = ops.scaled_fp4_quant(a, a_scale, is_sf_swizzled_layout=False)
        q, sf = st[1]
        same = bool(torch.equal(ref_q, q) and torch.equal(ref_sf.view(torch.uint8), sf.view(torch.uint8)))
        if not same:
            _normq_off[0] = True
            logger.error("pglue normq VERIFY MISMATCH at take %d (%d rows): fused NVFP4 input differs from "
                         "scaled_fp4_quant; normq off for this process", n, a.shape[0])
            return ref_q, ref_sf
        logger.info("pglue normq verify: take %d (%d rows) identical to scaled_fp4_quant", n, a.shape[0])
    return st[1]


_VERIFY_TAKES = frozenset((1, 2, 200, 201, 2000, 2001))
_normq_off = [False]


def note_union(rows: int) -> None:
    _stats["union"] += 1
    _stats["union_rows"] += rows
    _log_once("union", "pglue union: U1 union-list builder (%d calls, %d rows so far)", _stats["union"],
              _stats["union_rows"])
