# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 long-context DSA indexer for prefill (runtime-compiled; see jit.py).

Hooks at the fused_mqa_topk prefill call site of sparse_attn_indexer. VLLM_GLM53_INDEXER (read per call, so
a same-server A/B can flip it through /collective_rpc pkern_setenv):
  0 / unset   stock torch.ops._C.fused_mqa_topk_prefill
  1 / legacy  this package's runtime-compiled copy of the stock kernel (bit-identical schedule)
  hybrid      split-K (SAMPLE / SCAN / select / RESCAN) for chunks under VLLM_GLM53_IX_SPLIT_BLOCKS 8-row blocks
              (default 1024), else SCAN_FUSED + exact select + RESCAN (stock block claims, per-row slabs)
  fused / split  one of the two for every chunk
  fisel       pidx5: FlashInfer 0.7.4's selective prefill top-k (fisel.py: K1 sampled thresholds, K2 FP8 MMA scan and
              filter, K3 exact select, K4 exact recovery; CuTe DSL JIT). Exact top-2048 of FP32 logits up to ties at the
              k-th score; calls outside its range (and boots without FlashInfer 0.7.4) take fusedb. Booting with it
              allocates its workspace and compiles its classes at load (gpu_worker.pidx_fiselwarm).
  The hybrid / fused / split selections are exact top-2048 sets of stock's 24-bit score codes with ties broken by
  the lowest key (deterministic; stock takes ties in atomic order); workspaces are allocated once per device.
  VLLM_IX_DUMP_DIR=<dir> capture the call's inputs and the selection (tensors to .pt files) for offline checks;
                         VLLM_IX_DUMP_LAYERS (comma list of layer ids, default all), VLLM_IX_DUMP_MIN_KEYS
                         (longest row's keys, default 100000) or VLLM_IX_DUMP_WINDOWS (lo:hi,... key windows),
                         VLLM_IX_DUMP_MULTI=1 (also multi-request chunks), VLLM_IX_DUMP_MAX (files per process).
"""

from __future__ import annotations

import os
import re

import torch

_DUMPED = 0


def enabled() -> bool:
    return os.environ.get("VLLM_GLM53_INDEXER", "0") not in ("", "0", "stock")


def _layer_id(name: str) -> int:
    m = re.search(r"layers\.(\d+)\.", name or "")
    return int(m.group(1)) if m else -1


def maybe_dump(layer_name, q, k, k_scale, weights, starts, ends, out, max_seqlen_k) -> None:
    """Save one fused-path call's inputs and output when VLLM_IX_DUMP_DIR is set (eager region only)."""
    global _DUMPED
    d = os.environ.get("VLLM_IX_DUMP_DIR")
    if not d or torch.cuda.is_current_stream_capturing():
        return
    if _DUMPED >= int(os.environ.get("VLLM_IX_DUMP_MAX", "8")):
        return
    windows = os.environ.get("VLLM_IX_DUMP_WINDOWS", "")
    in_window = max_seqlen_k >= int(os.environ.get("VLLM_IX_DUMP_MIN_KEYS", "100000"))
    if windows:
        in_window = any(int(w.split(":")[0]) <= max_seqlen_k < int(w.split(":")[1]) for w in windows.split(","))
    multi = int(os.environ.get("VLLM_IX_DUMP_MULTI", "0")) > 0 and bool((starts != starts[0]).any().item())
    if not (in_window or multi):
        return
    lid = _layer_id(layer_name)
    layers = os.environ.get("VLLM_IX_DUMP_LAYERS", "")
    if layers and str(lid) not in layers.split(","):
        return
    os.makedirs(d, exist_ok=True)
    _DUMPED += 1
    torch.cuda.synchronize()
    path = os.path.join(d, f"ix_l{lid}_pid{os.getpid()}_n{_DUMPED}_r{q.shape[0]}_k{k.shape[0]}.pt")
    torch.save(
        dict(layer=lid, q=q.cpu(), k=k.cpu(), k_scale=k_scale.cpu(), weights=weights.cpu(), starts=starts.cpu(),
             ends=ends.cpu(), out=out.cpu(), max_seqlen_k=int(max_seqlen_k)),
        path,
    )


_WS: dict = {}


def _fused_ws(device: torch.device, rows: int, cap: int = 0) -> dict:
    from .jit import _sm_count, fused_workspaces

    key = ("fused", device, cap)
    g = -(-rows // 8) * 8
    ws = _WS.get(key)
    if ws is None or ws["vals"].shape[0] < g:
        dev = device.index if device.index is not None else torch.cuda.current_device()
        ws = fused_workspaces(device, max(g, int(os.environ.get("VLLM_GLM53_IX_MAX_ROWS", "16384"))), _sm_count(dev),
                              cap=cap)
        _WS[key] = ws
    return ws


def _split_ws(device: torch.device) -> dict:
    from .jit import _sm_count, split_workspaces

    key = ("split", device)
    ws = _WS.get(key)
    if ws is None:
        dev = device.index if device.index is not None else torch.cuda.current_device()
        ws = split_workspaces(device, 8192, 8192, _sm_count(dev))
        _WS[key] = ws
    return ws


def mode() -> str:
    m = os.environ.get("VLLM_GLM53_INDEXER", "0")
    return {"": "stock", "0": "stock", "1": "legacy"}.get(m, m)


def _legacy_kwargs() -> dict:
    """pidx: per-call build defines and gate settings of the legacy (stock-copy) path, read from the environment so a
    same-server A/B can switch them (/collective_rpc pkern_setenv): VLLM_GLM53_IX_DEFINES (comma list, added to the
    stock cap), VLLM_GLM53_IX_GATE_TARGET / _RANK, VLLM_GLM53_IX_INTERVAL (scan tiles per candidate handoff:
    16/32/64/128; 0 = stock's rule)."""
    from .jit import LEGACY_DEFINES

    extra = tuple(x for x in os.environ.get("VLLM_GLM53_IX_DEFINES", "").split(",") if x)
    return dict(defines=LEGACY_DEFINES + extra,
                gate_target=int(os.environ.get("VLLM_GLM53_IX_GATE_TARGET", "0") or 0),
                gate_rank=int(os.environ.get("VLLM_GLM53_IX_GATE_RANK", "0") or 0),
                interval=int(os.environ.get("VLLM_GLM53_IX_INTERVAL", "0") or 0))


def _layer_selected(layer_name) -> bool:
    """VLLM_GLM53_IX_LAYERS (comma list of layer ids): only those layers take this package's kernel."""
    sel = os.environ.get("VLLM_GLM53_IX_LAYERS", "")
    return not sel or str(_layer_id(layer_name)) in sel.split(",")


def _fusedb(q, k, k_scale_f32, weights, starts, ends, out) -> None:
    """pidx: stock schedule with candidates to per-row slabs (stock's 16384 cap) and a separate exact select pass,
    plus VLLM_GLM53_IX_DEFINES (e.g. IX_BLOCK_SAMPLES)."""
    from .jit import ix_fused

    kw = _legacy_kwargs()
    ix_fused(q, k, k_scale_f32, weights, starts, ends, out, _fused_ws(q.device, q.shape[0], cap=16384),
             defines=kw["defines"], interval=kw["interval"])


_TIMING: dict = {}


def _timing_enabled() -> bool:
    return os.environ.get("VLLM_GLM53_IX_TIMING", "0") == "1" and not torch.cuda.is_current_stream_capturing()


def _timing_record(m: str, ev0, ev1, starts, ends, rows: int) -> None:
    """pidx5 diagnostic (VLLM_GLM53_IX_TIMING=1): per-mode in-situ indexer call time, rows and (row, key) pairs.
    Events are read lazily (no sync on the serving path); pairs accumulate on the device and are read by
    timing_report()."""
    st = _TIMING.setdefault(m, dict(calls=0, rows=0, ms=0.0, pend=[], pairs=None))
    if st["pairs"] is None:
        st["pairs"] = torch.zeros((), dtype=torch.int64, device=starts.device)
    st["pairs"] += (ends.long() - starts.long()).clamp_(min=0).sum()
    st["calls"] += 1
    st["rows"] += rows
    st["pend"].append((ev0, ev1))
    keep = []
    for a, b in st["pend"]:
        if b.query():
            st["ms"] += a.elapsed_time(b)
        else:
            keep.append((a, b))
    st["pend"] = keep


def timing_report(reset: bool = True) -> dict:
    """Per mode: calls, rows, GPU ms of the indexer calls, pairs (syncs once)."""
    torch.cuda.synchronize()
    res = {}
    for m, st in _TIMING.items():
        for a, b in st["pend"]:
            st["ms"] += a.elapsed_time(b)
        st["pend"] = []
        pairs = int(st["pairs"].item()) if st["pairs"] is not None else 0
        res[m] = dict(calls=st["calls"], rows=st["rows"], ms=round(st["ms"], 3), pairs=pairs,
                      ns_per_kpair=round(st["ms"] * 1e9 / max(pairs, 1), 4))
    if reset:
        _TIMING.clear()
    return res


def prefill(layer_name, q, k, k_scale_f32, weights, starts, ends, out, max_seqlen_k, stock_fn) -> None:
    """The fused prefill indexer call: this package's kernel per VLLM_GLM53_INDEXER, else stock; optional capture."""
    if _timing_enabled():
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        _prefill(layer_name, q, k, k_scale_f32, weights, starts, ends, out, max_seqlen_k, stock_fn)
        ev1.record()
        _timing_record(mode(), ev0, ev1, starts, ends, q.shape[0])
        return
    _prefill(layer_name, q, k, k_scale_f32, weights, starts, ends, out, max_seqlen_k, stock_fn)


def _prefill(layer_name, q, k, k_scale_f32, weights, starts, ends, out, max_seqlen_k, stock_fn) -> None:
    m = mode()
    if (m == "stock" or out.shape[1] != 2048 or not _layer_selected(layer_name)
            or not (out.is_contiguous() and q.is_contiguous() and weights.is_contiguous())):
        stock_fn()
    elif m == "legacy":
        from .jit import ix_prefill_auto

        ix_prefill_auto(q, k, k_scale_f32, weights, starts, ends, out, **_legacy_kwargs())
    elif m == "fusedb":
        _fusedb(q, k, k_scale_f32, weights, starts, ends, out)
    elif m == "fisel":
        from . import fisel

        if not fisel.prefill(q, k, k_scale_f32, weights, starts, ends, out):
            _fusedb(q, k, k_scale_f32, weights, starts, ends, out)
    else:
        from .jit import ix_fused, ix_split

        rows = q.shape[0]
        blocks = -(-rows // 8)
        split = m == "split" or (m == "hybrid" and blocks < int(os.environ.get("VLLM_GLM53_IX_SPLIT_BLOCKS", "1024")))
        if split:
            ix_split(q, k, k_scale_f32, weights, starts, ends, out, _split_ws(q.device))
        else:
            ix_fused(q, k, k_scale_f32, weights, starts, ends, out, _fused_ws(q.device, rows))
    maybe_dump(layer_name, q, k, k_scale_f32, weights, starts, ends, out, max_seqlen_k)
