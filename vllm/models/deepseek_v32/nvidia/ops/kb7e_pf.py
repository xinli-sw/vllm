# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""kb7e (B7 step e1h): paced side-stream L2 prefetch of the CuTe FC1's first-wave weight tiles during the EP dispatch.

At HT decode (DEP16, kwsfc clc+mmaj FC1) FC1 starts only after the dispatch and the early routing complete, and then
streams 226.5 MB of NVFP4 weights from HBM at ~5.7 TB/s; during the ~14 us before it, HBM carries only the shared
expert's gate_up (~2.5 TB/s). This launches, together with each vendored (htd3) dispatch, a small kernel on a side
stream that prefetches into L2 the weight + scale tiles of FC1's first m-tiles for every local expert (FC1's first wave
reads them first under the m-major unit order), at a paced rate, and stops issuing after a time budget. FC1 then reads
those tiles from L2. Nothing the GEMM reads changes (a cache hint): exact by construction (Q1).

Why this shape (kb7e pfbench on GB300): one SM issues bulk prefetches at <= ~266 GB/s, so the early
routing CTA alone (issuing at routing time) moves ~1.3 MB in its ~5 us; paced prefetch at <= 2 TB/s from 16 CTAs
adds only +1..+3% to L2-hit poll latency on top of a gate_up-like TMA stream (unpaced bursts +14%, p90 +46%).

VLLM_KB7E_PF (default 0 = off):
  <m_tiles>[:<TB/s>[:<ctas>[:<budget_us>[:<m_first>]]]]    on; defaults 3 : 2.0 : 16 : 11 : 0
  ab[:<same fields>]                                        lock-step A/B: arm 0 off, arm 1 on (FULL graphs per arm)
One m-tile of the 16 local experts = 16 x (393,216 + 49,152) B = 7.08 MB at GLM-5.3 HT (H 6144, 2I 4096).
VLLM_KB7E_PF_CLK: SM cycles per ns for the pacing (default 1.95).

Engages only on steps the vendored dispatch carries (VLLM_HTD3_A2A on), on layers with the CuTe swap-AB weights, in
FULL CUDA-graph forwards or eager ones (a PIECEWISE capture would end a segment with the fork unjoined). The side
kernel's event joins the main stream at the next dispatch / the end of the target forward (moex_tail.join_pending).
"""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_ENV = "VLLM_KB7E_PF"
_FEATURE = "kb7epf"
_CSRC = Path(__file__).parent / "csrc" / "kb7e_pf.cu"
_CHUNK = 16384
_DEFAULTS = (3, 2.0, 16, 11.0, 0)  # m_tiles, TB/s, ctas, budget_us, m_first
_SIDE: dict[int, torch.cuda.Stream] = {}
_LOGGED: set = set()


@functools.cache
def _module():
    """JIT-build csrc/kb7e_pf.cu with FlashInfer's toolchain (module name carries the source's hash)."""
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    digest = hashlib.sha256(_CSRC.read_bytes()).hexdigest()[:10]
    spec = gen_jit_spec(
        f"kb7e_pf_{digest}",
        [_CSRC],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list(),
        extra_include_paths=[str(jit_env.FLASHINFER_CSRC_DIR), str(_CSRC.parent)],
    )
    return spec.build_and_load()


def parse(raw: str) -> dict | None:
    """VLLM_KB7E_PF value -> config (None = off)."""
    raw = (raw or "0").strip().lower() or "0"
    if raw in ("0", "off", "false"):
        return None
    parts = raw.split(":")
    ab = parts[0] == "ab"
    if ab or parts[0] in ("1", "on", "true"):
        parts = parts[1:]
    vals = list(_DEFAULTS)
    for i, p in enumerate(parts[: len(_DEFAULTS)]):
        if p.strip() != "":
            vals[i] = float(p)
    m_tiles, tbps, ctas, budget_us, m_first = int(vals[0]), float(vals[1]), int(vals[2]), float(vals[3]), int(vals[4])
    if m_tiles <= 0 or ctas <= 0 or ctas > 1024 or tbps < 0 or budget_us < 0 or m_first < 0:
        raise ValueError(f"{_ENV}={raw!r}: bad field")
    clk = float(os.environ.get("VLLM_KB7E_PF_CLK", "1.95") or 1.95)
    cyc = int(_CHUNK / (tbps * 1e3 / ctas) * clk) if tbps > 0 else 0  # (bytes / (bytes per ns)) * cycles per ns
    return dict(ab=ab, m_tiles=m_tiles, tbps=tbps, ctas=ctas, budget_ns=int(budget_us * 1000), m_first=m_first,
                cyc=cyc, chunk=_CHUNK)


@functools.cache
def _cfg() -> dict | None:
    try:
        cfg = parse(os.environ.get(_ENV, "0"))
    except ValueError as e:
        logger.warning("%s; off", e)
        return None
    if cfg is None:
        return None
    if cfg["ab"]:
        try:
            from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

            lab = get_lockstep_ab()
            if lab is None:
                raise ImportError
            lab.register(_FEATURE, target_graphs=True)
        except (ImportError, TypeError):
            logger.warning("%s=ab needs the lock-step A/B controller; on", _ENV)
            cfg["ab"] = False
    _module()  # build now, never inside a CUDA-graph capture
    logger.info(
        "kb7e FC1 L2 prefetch (B7 e1h): %s, m-tiles [%d, %d) of every local expert, %.1f TB/s paced over %d CTAs "
        "(%d cycles per %d B chunk), issue budget %.1f us",
        "ab (arm 1 on)" if cfg["ab"] else "on", cfg["m_first"], cfg["m_first"] + cfg["m_tiles"], cfg["tbps"],
        cfg["ctas"], cfg["cyc"], cfg["chunk"], cfg["budget_ns"] / 1000.0,
    )
    return cfg


def _on(cfg: dict) -> bool:
    if not cfg["ab"]:
        return True
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    lab = get_lockstep_ab()
    return lab is None or lab.current_arm() == 1


def _side(device: torch.device) -> torch.cuda.Stream:
    s = _SIDE.get(device.index)
    if s is None:
        s = torch.cuda.Stream(device=device)
        _SIDE[device.index] = s
    return s


def _weights_of(layer, kernel):
    """(w1 [E, 2I, H/2] u8, w1_sf [E, 2I, H/16] u8 view of the swizzled scales) of the layer's CuTe FC1, or None."""
    cw = None
    mlp = getattr(layer, "mlp", None)
    runner = getattr(mlp, "experts", None)
    routed = getattr(runner, "routed_experts", None)
    cw = getattr(routed, "_glm53_cute_swapab", None)
    if cw is None:
        cw = getattr(getattr(kernel, "fused_experts", None), "_glm53_cute", None)
    if not isinstance(cw, dict) or "w1" not in cw or "w1_sf_store" not in cw:
        return None
    w1, sf = cw["w1"], cw["w1_sf_store"]
    if w1.dim() != 3 or sf.dim() != 3 or w1.dtype != torch.uint8 or sf.element_size() != 1:
        return None
    if not (w1.is_contiguous() and sf.is_contiguous()) or w1.shape[1] % 128 or sf.shape[:2] != w1.shape[:2]:
        return None
    sf_u8 = sf.view(torch.uint8)
    if (128 * w1.shape[2]) % _CHUNK or (128 * sf_u8.shape[2]) % _CHUNK:
        return None
    return w1, sf_u8


def attach(layer, kernel, pf) -> None:
    """From htd3_a2a.install (every forward; cheap after the first): hang the layer's FC1 weights on its
    prepare/finalize, which is what the dispatch hook sees."""
    cfg = _cfg()
    if cfg is None or hasattr(pf, "_kb7e_w"):
        return
    w = _weights_of(layer, kernel)
    if w is not None and cfg["m_first"] + cfg["m_tiles"] > w[0].shape[1] // 128:
        logger.warning("kb7e: m-tiles [%d, %d) exceed the layer's %d; off for it", cfg["m_first"],
                       cfg["m_first"] + cfg["m_tiles"], w[0].shape[1] // 128)
        w = None
    pf._kb7e_w = w


def _graph_ok() -> bool:
    """FULL-graph forwards, or no capture at all (a PIECEWISE capture would end its segment with the fork unjoined)."""
    if not torch.cuda.is_current_stream_capturing():
        return True
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    return is_forward_context_available() and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL


def launch(pf, tokens_per_rank: int) -> bool:
    """From htd3_a2a.dispatch, right before the dispatch kernel: fork the current stream to the side stream, launch the
    paced prefetch there, and leave its event for moex_tail.join_pending. Returns True if launched."""
    cfg = _cfg()
    if cfg is None or not _on(cfg):
        return False
    w = getattr(pf, "_kb7e_w", None)
    if w is None:
        return False
    capturing = torch.cuda.is_current_stream_capturing()
    if not _graph_ok():
        key = ("skip", tokens_per_rank)
        if key not in _LOGGED:
            _LOGGED.add(key)
            logger.info("kb7e: prefetch not engaged in a PIECEWISE capture (%d tokens per rank)", tokens_per_rank)
        return False
    import tvm_ffi

    from . import moex_tail

    w1, sf = w
    main = torch.cuda.current_stream(w1.device)
    side = _side(w1.device)
    fork = torch.cuda.Event()
    fork.record(main)
    side.wait_event(fork)
    with tvm_ffi.use_torch_stream(torch.cuda.stream(side)):
        _module().kb7e_pf(w1, sf, cfg["m_first"], cfg["m_tiles"], cfg["ctas"], cfg["chunk"], cfg["cyc"],
                          cfg["budget_ns"])
    done = torch.cuda.Event()
    done.record(side)
    moex_tail._PENDING_EV.append(done)
    key = ("on", tokens_per_rank, capturing)
    if key not in _LOGGED:
        _LOGGED.add(key)
        mb = cfg["m_tiles"] * w1.shape[0] * 128 * (w1.shape[2] + sf.shape[2]) / 1e6
        logger.info("kb7e: FC1 L2 prefetch engaged (%.1f MB, %d m-tiles x %d experts; %d tokens per rank; %s)", mb,
                    cfg["m_tiles"], w1.shape[0], tokens_per_rank, "capture" if capturing else "run")
    return True
