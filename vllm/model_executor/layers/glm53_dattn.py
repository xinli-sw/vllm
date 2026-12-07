# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 decode attention switches (dattn): the DSA indexer's decode top-k backend
and the FLASHINFER_MLA_SPARSE kernel, with an in-server lock-step A/B.

`VLLM_GLM53_DATTN`:
  on (default)   the dattn choices below
  off            stock behaviour
  ab             lock-step A/B (`vllm/v1/worker/gpu/lockstep_ab.py`): arm 0 stock,
                 arm 1 the dattn choices; the target model's FULL graphs are captured
                 per arm (the indexer and the sparse MLA sit inside them)

The dattn choices:
  `VLLM_GLM53_DATTN_TOPK` (default `gvr2_ladder` since v3.7.x; `flashinfer_gvr2`
      before): decode top-k backend of the indexer (any
      `kernel_config.sparse_indexer_topk_backend` value; "keep" leaves the
      configured one). gvr2 selects the exact top-k of the FP32 logits, like the
      stock cooperative / persistent kernels. `gvr2_ladder` (GLM-5.3 gvrfix) is
      gvr2 with a cooperative retry ladder in its SPLIT form (<= 32 rows), which
      removes the slow mode described below (the unsplit path at 14-34 rows at
      MID). Kill switch: `flashinfer_gvr2` (= v3.7).
  `VLLM_GLM53_DATTN_TOPK_MIN_ROWS` (default `auto`): use that backend only from this
      many decode rows per step (the configured one below it). gvr2 runs a split
      configuration at <= 32 rows (148 // rows CTAs per row, no retry ladder at
      k = 2048) whose sample threshold can overshoot on locally correlated rows; one
      CTA then narrows the whole row (66-120 us instead of ~13). `auto` = 14 when the
      attention tensor-parallel size is > 1 (MID TP4 groups: in-server lock-step A/Bs
      with natural prompts won at 21 and 28 rows, p50 -0.23 / -0.13 ms/step, -0.58 on a
      long-context mix; dattn3), else 33 (TP1 / DEP: the HT DEP16 K3 L8 DecodeBench
      A/B showed the slow mode, p90 +0.3..+0.8 ms/step). An integer overrides.
  `VLLM_GLM53_DATTN_MLA` (default `auto` since v3.3; `trtllm` = stock): sparse-MLA
      kernel. `auto` = FlashInfer prims_ts below 64 query heads per rank (MID TP4:
      16 heads) and trtllm-gen at >= 64 (HT TP1), where nothing is planned for
      prims_ts, so HT and the prefill trays keep v3.2's path; `prims_ts`; `trtllm`.
      dattn4: at 16 heads
      prims_ts beats trtllm-gen in the served layout (in-server MID L8 A/B) and by
      6 us/call on scattered KV blocks; at 64 heads trtllm-gen wins on scattered
      blocks (27.4 vs 32.7 us at 50 rows) and loses only on contiguous ones, so the
      old `auto` (prims_ts at >= 64 heads) held for fresh, contiguous caches only.

Both switches keep the arithmetic of the selection exact (top-k of the same FP32
logits) and change the attention output only by its reduction order.
"""

import contextlib
import os
from collections.abc import Iterator

from vllm.logger import init_logger

logger = init_logger(__name__)

_FEATURE = "dattn"
_PRIMS_TS_MAX_HEADS = 64  # auto: prims_ts below this many query heads per rank
_registered = False
_forced = False


def mode() -> str:
    return os.environ.get("VLLM_GLM53_DATTN", "on").strip().lower()


def enabled() -> bool:
    return mode() in ("on", "ab")


def register_ab() -> None:
    """Register the lock-step A/B feature (model construction, before capture)."""
    global _registered
    if _registered or mode() != "ab":
        return
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    if ab is None:
        logger.warning("VLLM_GLM53_DATTN=ab: no lock-step A/B instance; running arm 1")
        return
    try:
        ab.register(_FEATURE, target_graphs=True)
    except TypeError:
        logger.warning(
            "VLLM_GLM53_DATTN=ab needs lockstep_ab with per-arm target graphs; "
            "A/B not registered, running arm 1"
        )
        return
    _registered = True
    logger.info("GLM-5.3 dattn: in-server lock-step A/B registered (feature %s)", _FEATURE)


@contextlib.contextmanager
def forced_active() -> Iterator[None]:
    """Treat the dattn choices as active (construction-time setup of both arms)."""
    global _forced
    saved, _forced = _forced, True
    try:
        yield
    finally:
        _forced = saved


def active() -> bool:
    """Whether the current forward runs the dattn choices."""
    m = mode()
    if _forced and m in ("on", "ab"):
        return True
    if m == "on":
        return True
    if m != "ab":
        return False
    if not _registered:
        return True
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


def decode_topk_backend(configured: str) -> str:
    """The indexer's decode top-k backend for this forward."""
    if not active():
        return configured
    choice = os.environ.get("VLLM_GLM53_DATTN_TOPK", "gvr2_ladder").strip().lower()
    return configured if choice == "keep" else choice


_auto_min_rows: int | None = None


def _resolve_auto_min_rows() -> int:
    """14 rows with attention TP > 1 (measured MID band), else 33; cached once the
    TP group exists."""
    global _auto_min_rows
    if _auto_min_rows is not None:
        return _auto_min_rows
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        tp = get_tensor_model_parallel_world_size()
    except Exception:  # noqa: BLE001 - TP group not initialized yet: stay conservative
        return 33
    _auto_min_rows = 14 if tp > 1 else 33
    logger.info_once(
        "GLM-5.3 dattn: decode top-k backend from %d rows per step (TP %d)",
        _auto_min_rows,
        tp,
    )
    return _auto_min_rows


def topk_min_rows() -> int:
    value = os.environ.get("VLLM_GLM53_DATTN_TOPK_MIN_ROWS", "auto").strip().lower()
    if value in ("", "auto"):
        return _resolve_auto_min_rows()
    try:
        return int(value)
    except ValueError:
        return 33


def rows_topk_backend(chosen: str, configured: str, num_rows: int) -> str:
    """`chosen` (this forward's decode top-k backend), or the configured one when
    the step has fewer decode rows than VLLM_GLM53_DATTN_TOPK_MIN_ROWS."""
    if chosen != configured and num_rows < topk_min_rows():
        return configured
    return chosen


def mla_policy() -> str:
    return os.environ.get("VLLM_GLM53_DATTN_MLA", "auto").strip().lower()


def may_use_prims_ts(num_heads: int | None = None) -> bool:
    """Whether some forward may run prims_ts (plan it at startup). `num_heads` is
    the layer's query heads per rank: under `auto` a layer of >= 64 heads never runs
    prims_ts (`use_prims_ts`), so it plans nothing."""
    if not enabled():
        return False
    policy = mla_policy()
    if policy == "trtllm":
        return False
    if policy == "prims_ts" or num_heads is None:
        return True
    return num_heads < _PRIMS_TS_MAX_HEADS


def use_prims_ts(num_heads: int) -> bool:
    """Whether this forward's sparse MLA runs FlashInfer prims_ts."""
    if not active():
        return False
    policy = mla_policy()
    if policy == "prims_ts":
        return True
    if policy == "trtllm":
        return False
    return num_heads < _PRIMS_TS_MAX_HEADS


# ---------------------------------------------------------------------------
# prims_ts schedule override (ksmla A1)
#
# FlashInfer's sparse-MLA policy plans 16-head D576 native-FP8 decode at 19-31 rows
# (MID L3-L4: 21 / 28 rows) with its small-grid fallback: Swap-AB M16, split 4, four
# gather issuers and V reloaded from L2. The same split with eight issuers and the
# K tile retained through PV (12 stages, the schedule FlashInfer itself picks from
# 38 rows) is 22-28% faster per call on captured natural top-k sets (21 rows:
# 18.2-18.7 -> 12.9-15.1 us; 28 rows: 18.5-19.3 -> 13.1-15.0 us, contiguous and
# served-scatter KV layouts) and bit-identical: the split partition, tile order and
# reduction are unchanged; only the loader and stage resources differ.
# `VLLM_GLM53_SMLA_SCHED`: `auto` (default) applies it, `off` keeps FlashInfer's plan.
# ---------------------------------------------------------------------------

_A1_FALLBACK = dict(
    family="swap",
    tile_size_q=16,
    split_kv=4,
    scheduler="nonpersistent",
    reduction="gmem_separate",
    head_dim_ctas=1,
    gather_issue_warps=4,
    balanced_registers=True,
    reuse_kv=False,
    reuse_kv_stages=0,
    paired_correction=False,
    single_kv_stream=False,
    defer_max_update=False,
    uniform_offset_cache=False,
    kv_pipeline_stages=0,
    kv_tile_size=128,
    page_pipeline_stages=0,
    whole_kv_tile=False,
)
_a1_rows: list[int] = []


def smla_sched_enabled() -> bool:
    return os.environ.get("VLLM_GLM53_SMLA_SCHED", "auto").strip().lower() not in (
        "off",
        "0",
        "stock",
    )


def _a1_profile(profile, *, heads, dtype, rope_dim, kv_cache_format, capacity, rows):
    """The A1 schedule for FlashInfer's 16-head D576 small-grid fallback, else `profile`."""
    import dataclasses

    if (
        heads > 16
        or dtype != "fp8"
        or rope_dim != 64
        or kv_cache_format != "native"
        or capacity // 128 < 3 * 4  # a steady-state loop per split (>= 3 tiles)
    ):
        return profile
    try:
        fields = dataclasses.asdict(profile)
    except TypeError:
        return profile
    if fields != _A1_FALLBACK:
        return profile
    _a1_rows.append(rows)
    return dataclasses.replace(
        profile, gather_issue_warps=8, reuse_kv=True, reuse_kv_stages=12
    )


@contextlib.contextmanager
def prims_ts_schedule(enabled: bool) -> Iterator[None]:
    """Plan prims_ts under the A1 schedule override (startup only: planning is serial)."""
    if not enabled:
        yield
        return
    try:
        import flashinfer.attention.prims_ts.mla_decode as md
    except ImportError:
        yield
        return
    orig = md.select_sparse_mla_profile

    def select(**kw):
        profile = orig(**kw)
        return _a1_profile(
            profile,
            heads=kw.get("heads"),
            dtype=kw.get("dtype"),
            rope_dim=kw.get("rope_dim", 0),
            kv_cache_format=kw.get("kv_cache_format", "native"),
            capacity=kw.get("capacity", 0),
            rows=kw.get("rows"),
        )

    md.select_sparse_mla_profile = select
    try:
        yield
    finally:
        md.select_sparse_mla_profile = orig
        if _a1_rows:
            # info_once caches on its (hashable) arguments.
            logger.info_once(
                "GLM-5.3 dattn: prims_ts schedule A1 (split 4, 8 issuers, retained KV) "
                "for planned row capacities %s",
                str(sorted(set(_a1_rows))),
            )
