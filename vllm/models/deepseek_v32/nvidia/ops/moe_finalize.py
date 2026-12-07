# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoE finalize for the EP one-sided path, as a post-GEMM2 hook (fuse L5a,
`VLLM_GLM53_FINALIZE=0|1|ab|verify`).

With the one-sided all-to-all, the TRTLLM-Gen experts finalize into the combine
buffer: one output row per receive slot (ep_size x max_tokens_per_rank rows),
the top-k weighted sum of the slot's local-expert GEMM2 rows. Most slots are
padding (no token was sent; every expert id is -1), and the stock
`finalizeKernelVecLoad` still writes a zero row for each of them: 768 rows per
MoE layer at DEP16 K3 L12, of which ~40% are real; 448 at DP8xTP4 EP32 L8, ~22%.
Neither combine (Lamport or fence) ever reads a padding slot: both read only the
rows of tokens a source actually sent (`recv_source_mask` / `recv_counters`).

This hook runs the GEMMs unfinalized (`do_finalize=False`) and finalizes only
real slots, in the stock arithmetic: FP32 accumulation over the top-k slots in
slot order (acc += w_k * x_k), one bf16 rounding at the end. `FMA=1` contracts
each step into one FMA (as nvcc does by default), `FMA=0` rounds the product
first; `verify` runs the stock finalize too and logs mismatches of both forms
(the exact one becomes the default).
"""

import functools
import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_FEATURE = "finalize"
_VERIFY_MAX_ROWS = 4096  # decode-sized calls only (prefill rows would double big buffers)


@triton.jit
def _moe_finalize_kernel(
    rows_ptr,
    w_ptr,
    idx_ptr,
    out_ptr,
    rows_stride,
    out_stride,
    TOPK: tl.constexpr,
    CHUNK: tl.constexpr,
    USE_FMA: tl.constexpr,
    KSPLIT: tl.constexpr,
):
    # KSPLIT == 1: the stock finalizeKernelVecLoad order (slots 0..TOPK-1 in turn).
    # KSPLIT > 1: the stock finalizeKernelSmallBatch order (group g sums slots
    # g, g + KSPLIT, ...; the groups are then added in order).
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    ks = tl.arange(0, TOPK)
    # Routing outputs exist before GEMM2 runs (the stock kernel reads them
    # before its grid-dependency wait too).
    idx = tl.load(idx_ptr + t * TOPK + ks)
    w = tl.load(w_ptr + t * TOPK + ks).to(tl.float32)
    nvalid = tl.sum((idx >= 0).to(tl.int32), axis=0)
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    if nvalid > 0:
        offs = c * CHUNK + tl.arange(0, CHUNK)
        total = tl.zeros([CHUNK], dtype=tl.float32)
        for g in tl.static_range(KSPLIT):
            acc = tl.zeros([CHUNK], dtype=tl.float32)
            for j in tl.static_range(TOPK // KSPLIT):
                k = g + j * KSPLIT
                ik = tl.sum(tl.where(ks == k, idx, 0), axis=0)
                wk = tl.sum(tl.where(ks == k, w, 0.0), axis=0)
                if ik >= 0:
                    x = tl.load(rows_ptr + ik.to(tl.int64) * rows_stride + offs).to(
                        tl.float32
                    )
                    if USE_FMA:
                        acc = tl.fma(x, wk, acc)
                    else:
                        acc = tl.extra.cuda.libdevice.add_rn(
                            acc, tl.extra.cuda.libdevice.mul_rn(x, wk)
                        )
            if g == 0:
                total = acc
            else:
                total = tl.extra.cuda.libdevice.add_rn(total, acc)
        tl.store(out_ptr + t * out_stride + offs, total.to(out_ptr.dtype.element_ty))


def finalize_into(unfinalized, output: torch.Tensor, use_fma: bool = True) -> bool:
    """Weighted top-k reduction of `unfinalized` (UnfinalizedMoEOutput) into
    `output` [T, H]; padding slots (all ids -1) are left untouched. Returns False
    when the layout does not fit (the caller must then finalize another way)."""
    rows = unfinalized.gemm2_permuted
    w = unfinalized.expert_weights
    idx = unfinalized.expanded_idx_to_permuted_idx
    t, topk = idx.shape
    h = output.shape[-1]
    chunk = 1024
    if (
        unfinalized.route_major
        or output.dim() != 2
        or output.shape[0] != t
        or rows.shape[-1] != h
        or h % chunk != 0
        or topk not in (1, 2, 4, 8, 16)
        or w.shape != idx.shape
        or rows.stride(-1) != 1
        or output.stride(-1) != 1
        or not idx.is_contiguous()
        or not w.is_contiguous()
        or rows.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
    ):
        return False
    if t == 0:
        return True
    # The stock launcher picks finalizeKernelSmallBatch when its grid
    # (ceil(H / 256) x tokens) is under 1184 blocks and topK > 4: the top-k slots
    # are then split over kSplit groups (the fewest, a power of two, with <= 4
    # slots each) whose partial sums are added at the end.
    ksplit = 1
    if -(-h // 256) * min(8192, t) < 1184 and 4 < topk <= 64 and h % 8 == 0:
        while ksplit * 4 < topk:
            ksplit *= 2
    _moe_finalize_kernel[(t, h // chunk)](
        rows,
        w,
        idx,
        output,
        rows.stride(0),
        output.stride(0),
        TOPK=topk,
        CHUNK=chunk,
        USE_FMA=use_fma,
        KSPLIT=ksplit,
        num_warps=4,
        launch_pdl=True,
    )
    return True


def _stock_finalize(unfinalized, output: torch.Tensor) -> None:
    """Fallback when the hook cannot take the layout (PyTorch, stock arithmetic)."""
    rows = unfinalized.gemm2_permuted
    w = unfinalized.expert_weights.float()
    idx = unfinalized.expanded_idx_to_permuted_idx
    acc = torch.zeros(output.shape, dtype=torch.float32, device=output.device)
    for k in range(idx.shape[1]):
        ik = idx[:, k]
        valid = ik >= 0
        x = rows[ik.clamp(min=0).long()].float()
        acc = torch.where(valid[:, None], acc + w[:, k : k + 1] * x, acc)
    output.copy_(acc.to(output.dtype))


@functools.cache
def mode() -> str:
    """``auto`` (default): on for every DP/EP decode deployment, i.e. at TP > 1
    or with expert parallelism (MID DP8xTP4: L8 -0.244 / L3 -0.225 ms; HT DEP16
    TP 1 (htprice): L7 -0.15 / L12 -0.21 ms; bit-exact in both); ``0``, ``1``,
    ``ab`` (lock-step A/B), ``verify``."""
    raw = os.environ.get("VLLM_GLM53_FINALIZE", "auto").strip().lower() or "auto"
    if raw == "auto":
        try:
            from vllm.distributed import (
                get_ep_group,
                get_tensor_model_parallel_world_size,
            )

            tp = get_tensor_model_parallel_world_size()
            try:
                ep = get_ep_group().world_size
            except Exception:  # noqa: BLE001 - no EP group
                ep = 1
            raw = "1" if tp > 1 or ep > 1 else "0"
        except Exception:  # noqa: BLE001 - no TP group yet
            raw = "0"
    if raw not in ("0", "1", "ab", "verify"):
        logger.warning("VLLM_GLM53_FINALIZE=%s not understood; off", raw)
        return "0"
    if raw == "ab":
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_FEATURE, target_graphs=True)
        except (ImportError, TypeError):
            logger.warning("VLLM_GLM53_FINALIZE=ab needs lockstep_ab; on")
            return "1"
    if raw != "0":
        logger.info(
            "GLM-5.3 MoE finalize hook: %s (fma=%s)",
            raw,
            os.environ.get("VLLM_GLM53_FINALIZE_FMA", "1"),
        )
    return raw


def _use_fma() -> bool:
    return os.environ.get("VLLM_GLM53_FINALIZE_FMA", "1") == "1"


def active() -> bool:
    m = mode()
    if m == "1":
        return True
    if m != "ab":
        return False
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is None or lab.current_arm() == 1


def hook(unfinalized, output: torch.Tensor) -> None:
    if not finalize_into(unfinalized, output, _use_fma()):
        _stock_finalize(unfinalized, output)


def _experts_of(layer, allow_bf16: bool = False):
    mlp = getattr(layer, "mlp", None)
    runner = getattr(mlp, "experts", None)
    routed = getattr(runner, "routed_experts", None)
    qm = getattr(routed, "quant_method", None)
    kernel = getattr(qm, "moe_kernel", None)
    experts = getattr(kernel, "fused_experts", None)
    if experts is None or not hasattr(experts, "post_gemm2_hook"):
        return None
    from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
        TrtLlmNvFp4ExpertsModular,
    )

    if isinstance(experts, TrtLlmNvFp4ExpertsModular):
        return experts
    if allow_bf16:
        # kdraft D6a: the BF16 MTP draft MoE (FlashInfer's BF16 routed MoE defers
        # its finalize to the hook the same way; same finalize kernel family).
        from vllm.model_executor.layers.fused_moe.experts.trtllm_bf16_moe import (
            TrtLlmBf16ExpertsModular,
        )

        if isinstance(experts, TrtLlmBf16ExpertsModular):
            return experts
    return None


class _Verifier:
    """`verify`: run the stock finalize into `output`, our kernel into scratch, compare."""

    def __init__(self) -> None:
        self.calls = 0
        self.stats = {True: [0, 0, 0.0], False: [0, 0, 0.0]}  # rows checked, rows equal, max |d|

    def wrap(self, experts) -> None:
        orig = experts._invoke_kernel
        verifier = self

        def _invoke_kernel(output, hidden_states, *args, **kwargs):
            res = orig(output, hidden_states, *args, **kwargs)
            if (
                output is None
                or torch.cuda.is_current_stream_capturing()
                or output.shape[0] > _VERIFY_MAX_ROWS
            ):
                return res
            # Re-run unfinalized: same inputs, same deterministic GEMMs.
            experts.post_gemm2_hook = verifier._capture
            try:
                verifier._ref = output.clone()
                orig(output.clone(), hidden_states, *args, **kwargs)
            finally:
                experts.post_gemm2_hook = None
            return res

        experts._invoke_kernel = _invoke_kernel

    def _capture(self, unfinalized, output) -> None:
        ref = self._ref
        idx = unfinalized.expanded_idx_to_permuted_idx
        real = (idx >= 0).any(dim=1)
        for fma in (True, False):
            out = ref.clone()
            assert finalize_into(unfinalized, out, fma)
            a = out[real].view(torch.int16)
            b = ref[real].view(torch.int16)
            st = self.stats[fma]
            st[0] += int(real.sum())
            st[1] += int((a == b).all(dim=1).sum())
            if real.any():
                st[2] = max(st[2], float((out[real].float() - ref[real].float()).abs().max()))
        self.calls += 1
        if self.calls % 200 == 0:
            logger.info(
                "[fuse-finalize-verify] calls=%d fma: rows %d equal %d max|d| %.3g | "
                "mul+add: rows %d equal %d max|d| %.3g",
                self.calls,
                *self.stats[True],
                *self.stats[False],
            )


_verifier: _Verifier | None = None


def install(layers, enable: bool) -> None:
    """Point the target MoE layers' experts at the hook (or back to stock)."""
    global _verifier
    if mode() == "verify":
        if _verifier is None:
            _verifier = _Verifier()
            for layer in layers:
                experts = _experts_of(layer)
                if experts is not None:
                    _verifier.wrap(experts)
        return
    target = hook if enable else None
    for layer in layers:
        experts = _experts_of(layer)
        if experts is not None and experts.post_gemm2_hook is not target:
            experts.post_gemm2_hook = target
