# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 kmla2: decode sparse-MLA CuTe DSL kernel for FLASHINFER_MLA_SPARSE decode calls.

`VLLM_GLM53_KMLA`:
  off (default)  stock (trtllm-gen, or prims_ts where dattn picks it)
  on             the kmla kernel on every engaged decode call
  ab             lock-step A/B (`vllm/v1/worker/gpu/lockstep_ab.py`): arm 0 stock, arm 1 kmla; the
                 target model's FULL graphs are captured per arm

Engagement: pure-decode calls with a head count in `VLLM_GLM53_KMLA_HEADS` (default 64 = HT TP1), FP8
query and KV (576-byte rows: 512 latent + 64 rope), top-k capacity 2048, no LSE (no DCP), no HiSparse
group, rows <= the workspace capacity (max_num_seqs x (1 + speculative tokens), or the largest CUDA-graph
capture size). Anything else keeps the stock kernel.

Kernel (`vllm/models/deepseek_v32/nvidia/ops/glm53_kmla/kmla_smla6.py`, kmla3 v6 = kmla2 v3 with rolled tile loops):
one CTA per (row, KV split), the splits of a row form a cluster; LSU gather of the top-k rows, swap-AB QK / PV on
tcgen05 (FP8, FP32 accumulate), lazy-max softmax with FP8 P biased by 2^8 (as trtllm-gen), split merge through an
FP32 L2 workspace, BF16 out. Same datatypes as trtllm-gen; the max / split grouping differs (Q2 class). v3
(`kmla_smla3.py`, kept for reference, unused) had unbiased P (wrong on real logits) and 293 KB of unrolled
code that missed the instruction cache in situ.
`VLLM_GLM53_KMLA_PDL` (default 0; 1 = on; ab = lock-step A/B with VLLM_GLM53_KMLA=on: arm 0 no PDL, arm 1 PDL, target
FULL graphs per arm): launch with programmatic dependent launch (the prologue before griddepcontrol.wait: mbarrier
init, TMEM alloc, softmax state init, cluster arrive; stock keeps a ~1.7 us overlap with its predecessor in situ). Off by default: a kmla CTA takes a
whole SM (210 KB SMEM, all 512 TMEM columns, 384 threads x 168 registers), so an early PDL launch parks CTAs on SMs
the preceding kernel still needs (first in-situ A/B, PDL on: +0.16 ms/step at HT L16).
`VLLM_GLM53_KMLA_SPLITS`: force the KV splits per row (default: the largest of 4 / 2 / 1 whose rows x splits CTAs fit
the SMs in one wave; HT 64 rows -> 2, 16-32 rows -> 4; MID 21-28 rows -> 4, 112 rows -> 1).
"""

import contextlib
import math
import os
from collections.abc import Iterator

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_FEATURE = "kmla"
_FEATURE_PDL = "kmla_pdl"
_TOPK = 2048
_registered = False
_pdl_registered = False
_forced = False
_runners: dict = {}
_retired: list = []  # replaced runners, kept alive (their modules may back captured graphs)
_logged: set = set()


def mode() -> str:
    return os.environ.get("VLLM_GLM53_KMLA", "off").strip().lower()


def enabled() -> bool:
    return mode() in ("on", "ab")


def heads_set() -> set[int]:
    raw = os.environ.get("VLLM_GLM53_KMLA_HEADS", "64").strip()
    return {int(x) for x in raw.split(",") if x.strip()}


_SM_COUNT: dict = {}


def _kernel_flags() -> set:
    """kmla3 v6 served form: b8 = P biased by 2^8 in E4M3 (trtllm-gen's numerics; v3's unbiased P lost small weights); cheap events (moved-head mask, P x alpha, O rescale of moved 8-head chunks); ilv = interleaved splits
    (tile t of split s = global tile t * S + s of the score-ordered top-k list); seed = split 0 publishes its tile-0
    max - 3 (log2) to the cluster peers over DSMEM as their starting max (fewer lazy-max events at stock precision).
    VLLM_GLM53_KMLA_FLAGS replaces the set (debug)."""
    raw = os.environ.get("VLLM_GLM53_KMLA_FLAGS", "").strip()
    if raw:
        return {x for x in raw.split(",") if x}
    return {"b8", "cheap", "ilv", "seed"}


def _sms(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SM_COUNT:
        _SM_COUNT[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _SM_COUNT[idx]


def splits_for(rows: int, sms: int) -> int:
    raw = os.environ.get("VLLM_GLM53_KMLA_SPLITS", "").strip()
    if raw:
        return int(raw)
    for s in (4, 2):
        if rows * s <= sms:
            return s
    return 1


def _split_set(max_rows: int, sms: int) -> list[int]:
    raw = os.environ.get("VLLM_GLM53_KMLA_SPLITS", "").strip()
    if raw:
        return [int(raw)]
    return sorted({splits_for(r, sms) for r in range(1, max_rows + 1)})


def pdl_mode() -> str:
    return os.environ.get("VLLM_GLM53_KMLA_PDL", "0").strip().lower()


def _pdl_variants() -> list[bool]:
    p = pdl_mode()
    return [False, True] if p == "ab" else [p == "1"]


def use_pdl() -> bool:
    """Whether this forward's kmla calls use the PDL-launched kernel."""
    p = pdl_mode()
    if p == "1":
        return True
    if p != "ab":
        return False
    if not _pdl_registered:
        return True
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


def _register_pdl_ab() -> None:
    global _pdl_registered
    if _pdl_registered or mode() != "on" or pdl_mode() != "ab":
        return
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    if ab is None:
        logger.warning("VLLM_GLM53_KMLA_PDL=ab: no lock-step A/B instance; running PDL")
        return
    ab.register(_FEATURE_PDL, target_graphs=True)
    _pdl_registered = True
    logger.info("GLM-5.3 kmla4: in-server lock-step A/B registered (feature %s: arm 0 no PDL, arm 1 PDL)",
                _FEATURE_PDL)


def register_ab() -> None:
    """Register the lock-step A/B feature (model construction, before capture)."""
    global _registered
    _register_pdl_ab()
    if _registered or mode() != "ab":
        return
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    if ab is None:
        logger.warning("VLLM_GLM53_KMLA=ab: no lock-step A/B instance; running arm 1")
        return
    try:
        ab.register(_FEATURE, target_graphs=True)
    except TypeError:
        logger.warning("VLLM_GLM53_KMLA=ab needs lockstep_ab with per-arm target graphs; running arm 1")
        return
    _registered = True
    logger.info("GLM-5.3 kmla2: in-server lock-step A/B registered (feature %s)", _FEATURE)


@contextlib.contextmanager
def forced_active() -> Iterator[None]:
    global _forced
    saved, _forced = _forced, True
    try:
        yield
    finally:
        _forced = saved


def active() -> bool:
    """Whether the current forward runs the kmla kernel."""
    m = mode()
    if m == "on" or (_forced and m == "ab"):
        return True
    if m != "ab":
        return False
    if not _registered:
        return True
    from vllm.v1.worker.gpu.lockstep_ab import get_lockstep_ab

    ab = get_lockstep_ab()
    return ab is None or ab.current_arm() == 1


def max_rows_from_config(vllm_config) -> int:
    """Decode rows per call: max_num_seqs x (1 + speculative tokens) (uniform decode; larger calls keep stock)."""
    rows = vllm_config.scheduler_config.max_num_seqs
    spec = getattr(vllm_config, "speculative_config", None)
    k = getattr(spec, "num_speculative_tokens", 0) or 0
    return max(rows * (1 + k), 1)


class _Runner:
    """One compiled kernel per (device, heads, splits); dynamic row count; shared FP32 workspace."""

    def __init__(self, heads: int, splits: int, device: torch.device, max_rows: int, stamps: bool = False,
                 pdl: bool = False) -> None:
        from vllm.models.deepseek_v32.nvidia.ops.glm53_kmla import kmla_smla6 as K

        self.heads, self.splits, self.max_rows, self.pdl = heads, splits, max_rows, pdl
        self.kern = K.KmlaDecode(heads, splits, stamps=stamps, use_pdl=pdl, flags=_kernel_flags())
        dpc = 512 // splits
        n_ws = max(1, max_rows * splits * max(splits - 1, 1) * dpc * heads)
        self.ws = torch.zeros(n_ws, dtype=torch.float32, device=device)
        # kmla3 debug: [2S + rows x S][256] int64 (clock64 timelines of rows 0-1 CTAs, globaltimer of every CTA)
        self.stamps = torch.zeros(2 * splits + max_rows * splits if stamps else 1, 256, dtype=torch.int64,
                                  device=device)
        self.compiled = None

    def _tensors(self, kv_u8, q_u8, idx, out):
        from cutlass.cute.runtime import from_dlpack

        return (
            from_dlpack(kv_u8, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(q_u8, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(idx, assumed_align=16).mark_layout_dynamic(leading_dim=1),
            from_dlpack(out, assumed_align=16).mark_layout_dynamic(leading_dim=2),
            from_dlpack(self.ws, assumed_align=16),
        )

    def run(self, q: torch.Tensor, kv_rows: torch.Tensor, idx: torch.Tensor, out: torch.Tensor,
            scale_log2: float, out_scale: float) -> None:
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import from_dlpack

        rows = q.shape[0]
        q_u8 = q.view(torch.uint8).reshape(rows * self.heads, 576)
        kv_u8 = kv_rows.view(torch.uint8)
        kv_t, q_t, idx_t, out_t, ws_t = self._tensors(kv_u8, q_u8, idx, out)
        st_t = from_dlpack(self.stamps, assumed_align=16)
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if self.compiled is None:
            self.compiled = cute.compile(self.kern, kv_t, q_t, idx_t, out_t, ws_t, cutlass.Float32(scale_log2),
                                         cutlass.Float32(out_scale), st_t, stream)
        self.compiled(kv_t, q_t, idx_t, out_t, ws_t, cutlass.Float32(scale_log2), cutlass.Float32(out_scale), st_t,
                      stream)


def prepare(heads: int, max_rows: int) -> None:
    """Compile the kernel, allocate its workspace and launch it once (eagerly) at model construction, so no
    JIT compile, module load or allocation happens inside CUDA-graph capture."""
    if heads not in heads_set() or max_rows < 1:
        return
    device = torch.device("cuda", torch.cuda.current_device())
    sms = _sms(device)
    for splits, pdl in [(s, p) for s in _split_set(max_rows, sms) for p in _pdl_variants()]:
        key = (device.index, heads, splits) + (("pdl",) if pdl else ())
        if key in _runners:
            continue
        # workspace rows for this split: the rows that select it (all rows when forced)
        rows_s = [r for r in range(1, max_rows + 1) if splits_for(r, sms) == splits]
        runner = _Runner(heads, splits, device, max(rows_s) if rows_s else max_rows, pdl=pdl)
        q = torch.zeros((1, heads, 576), dtype=torch.float8_e4m3fn, device=device)
        kv = torch.zeros((64, 576), dtype=torch.float8_e4m3fn, device=device)
        idx = torch.zeros((1, _TOPK), dtype=torch.int32, device=device)
        out = torch.empty((1, heads, 512), dtype=torch.bfloat16, device=device)
        runner.run(q, kv, idx, out, 1.0, 1.0)
        torch.cuda.synchronize(device)
        _runners[key] = runner
        if _stamp_layer() is not None and not pdl:
            sr = _Runner(heads, splits, device, max(rows_s) if rows_s else max_rows, stamps=True)
            sr.run(q, kv, idx, out, 1.0, 1.0)
            torch.cuda.synchronize(device)
            _runners[key + ("stamps",)] = sr
            _start_stamp_thread()
        logger.info("GLM-5.3 kmla2: decode sparse MLA kernel compiled (heads %d, splits %d, workspace rows %d, "
                    "%d SMs, PDL %s)", heads, splits, runner.max_rows, sms, pdl)


def _why_not(impl, q: torch.Tensor, kv_cache: torch.Tensor, topk_indices: torch.Tensor, max_rows: int):
    if q.dtype != torch.float8_e4m3fn:
        return "query dtype %s" % q.dtype
    if q.dim() != 3 or q.shape[2] != 576:
        return "query shape %s" % (tuple(q.shape),)
    if q.shape[1] not in heads_set():
        return "heads %d" % q.shape[1]
    if impl.kv_lora_rank != 512 or impl.qk_rope_head_dim != 64:
        return "latent/rope %d/%d" % (impl.kv_lora_rank, impl.qk_rope_head_dim)
    if kv_cache.element_size() != 1:
        return "kv dtype %s" % kv_cache.dtype
    if topk_indices.dtype != torch.int32 or topk_indices.shape[1] != _TOPK or topk_indices.stride(1) != 1:
        return "top-k %s %s" % (topk_indices.dtype, tuple(topk_indices.shape))
    if topk_indices.stride(0) < _TOPK or topk_indices.stride(0) % 4 != 0:
        return "top-k row stride %d" % topk_indices.stride(0)
    if q.shape[0] > max_rows or q.shape[0] < 1:
        return "rows %d > %d" % (q.shape[0], max_rows)
    if impl.need_to_return_lse_for_decode:
        return "LSE requested"
    return None


_last_ws: list = [None]


def last_workspace() -> torch.Tensor | None:
    """kproj2: the split workspace of the most recent kmla call of this forward (None if the stock kernel ran). It is
    dead once that call has completed: every call rewrites the slots it reads."""
    return _last_ws[0]


def try_forward(impl, q: torch.Tensor, kv_cache: torch.Tensor, topk_indices: torch.Tensor,
                layer, block_size: int):
    """Run the kmla kernel for a pure-decode call when it applies; None keeps the stock kernel."""
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    _last_ws[0] = None
    max_rows = getattr(impl, "kmla_max_rows", 0)
    why = _why_not(impl, q, kv_cache, topk_indices, max_rows)
    if why is not None:
        key = ("skip", why.split(" ")[0])
        if key not in _logged:
            _logged.add(key)
            logger.info("GLM-5.3 kmla2: stock sparse MLA kept for a decode call (%s)", why)
        return None
    if not q.is_contiguous():
        q = q.contiguous()
    heads = q.shape[1]
    splits = splits_for(q.shape[0], _sms(q.device))
    impl._prepare_mqa_kernel(layer, q.device)
    rows_view, _ = flat_kv_row_view(kv_cache.view(torch.uint8), block_size)
    pdl = use_pdl()
    key = (q.device.index, heads, splits) + (("pdl",) if pdl else ())
    if not pdl and _stamp_layer() is not None and _layer_index(layer) == _stamp_layer() and key + ("stamps",) in _runners:
        key = key + ("stamps",)
    runner = _runners.get(key)
    if runner is None or q.shape[0] > runner.max_rows:
        if torch.cuda.is_current_stream_capturing():
            key2 = ("nocap", heads, splits)
            if key2 not in _logged:
                _logged.add(key2)
                logger.warning("GLM-5.3 kmla2: no prepared kernel for %d rows (splits %d) during graph capture; "
                               "stock kept", q.shape[0], splits)
            return None
        runner = _Runner(heads, splits, q.device, max(max_rows, q.shape[0]), pdl=pdl)
        if key in _runners:
            # a runner owns its compiled module: dropping it would unload code that captured CUDA graphs still launch
            _retired.append(_runners[key])
        _runners[key] = runner
    out = q.new_empty((q.shape[0], heads, impl.kv_lora_rank), dtype=torch.bfloat16)
    runner.run(q, rows_view, topk_indices, out, float(impl.bmm1_scale) * math.log2(math.e),
               float(impl.bmm2_scale))
    if runner.splits > 1:
        _last_ws[0] = runner.ws
    if ("on", heads, splits, pdl) not in _logged:
        _logged.add(("on", heads, splits, pdl))
        logger.info("GLM-5.3 kmla2: decode sparse MLA kernel active (heads %d, splits %d, rows <= %d, "
                    "first call %d rows, PDL %s)", heads, splits, max_rows, q.shape[0], pdl)
    return out, None


# ---------------------------------------------------------------------------------------------------------------
# kmla3 debug: dump the exact inputs of selected decode calls (eager servers; no-op inside CUDA-graph capture)
#   VLLM_GLM53_KMLA_DUMP=<dir>          enable; files <dir>/dp<rank>_<layer>_r<rows>_n<call>.pt
#   VLLM_GLM53_KMLA_DUMP_RANKS=0        data-parallel ranks that dump
#   VLLM_GLM53_KMLA_DUMP_ROWS=64,16     decode row counts that count as a call
#   VLLM_GLM53_KMLA_DUMP_AT=100,400     the n-th counted call of each (layer, rows) is saved
#   VLLM_GLM53_KMLA_DUMP_MIN_VALID=2048 every row must have at least this many valid top-k entries
# A file holds q (FP8 [rows, heads, 576]), the physical top-k rows (topk), the same rows remapped into the saved
# unique KV rows (idx, -1 kept), kv (uint8 [unique, 576]), seq_lens (valid counts), bmm1 / bmm2 scales.
# ---------------------------------------------------------------------------------------------------------------
_dump: dict = {}


def dump_enabled() -> bool:
    return bool(os.environ.get("VLLM_GLM53_KMLA_DUMP", "").strip())


def _dump_cfg() -> dict:
    cfg = _dump.get("cfg")
    if cfg is None:
        env = os.environ

        def ints(name, default):
            return {int(x) for x in env.get(name, default).split(",") if x.strip()}

        cfg = dict(dir=env.get("VLLM_GLM53_KMLA_DUMP", "").strip(), ranks=ints("VLLM_GLM53_KMLA_DUMP_RANKS", "0"),
                   rows=ints("VLLM_GLM53_KMLA_DUMP_ROWS", "64,16"), at=ints("VLLM_GLM53_KMLA_DUMP_AT", "100,400"),
                   min_valid=int(env.get("VLLM_GLM53_KMLA_DUMP_MIN_VALID", "2048")))
        _dump["cfg"] = cfg
        _dump["n"] = {}
    return cfg


def maybe_dump(impl, q: torch.Tensor, kv_cache: torch.Tensor, topk_indices: torch.Tensor, seq_lens, layer,
               block_size: int) -> None:
    if torch.cuda.is_current_stream_capturing():
        return
    cfg = _dump_cfg()
    dp = int(getattr(impl, "kmla_dp_rank", 0) or 0)
    if dp not in cfg["ranks"] or q.dim() != 3 or q.shape[0] not in cfg["rows"]:
        return
    if seq_lens is not None and seq_lens.numel() and int(seq_lens.min().item()) < cfg["min_valid"]:
        return
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view

    rows = q.shape[0]
    name = str(getattr(layer, "layer_name", "layer%d" % id(layer)))
    key = (name, rows)
    n = _dump["n"].get(key, 0) + 1
    _dump["n"][key] = n
    if n not in cfg["at"]:
        return
    impl._prepare_mqa_kernel(layer, q.device)
    rows_view, stride_rows = flat_kv_row_view(kv_cache.view(torch.uint8), block_size)
    flat = topk_indices.reshape(-1)
    valid = flat >= 0
    uniq, inv = torch.unique(flat[valid].long(), return_inverse=True)
    remap = torch.full_like(flat, -1)
    remap[valid] = inv.to(remap.dtype)
    rec = dict(layer=name, rows=rows, call=n, dp=dp, heads=int(q.shape[1]), block_size=block_size,
               stride_rows=int(stride_rows), q=q.contiguous().cpu(), topk=topk_indices.cpu(),
               idx=remap.view(topk_indices.shape).cpu(), kv=rows_view[uniq].cpu(),
               seq_lens=None if seq_lens is None else seq_lens.cpu(), bmm1_scale=float(impl.bmm1_scale),
               bmm2_scale=float(impl.bmm2_scale), q_dtype=str(q.dtype), kv_dtype=str(kv_cache.dtype))
    os.makedirs(cfg["dir"], exist_ok=True)
    path = os.path.join(cfg["dir"], "dp%d_%s_r%d_n%d.pt" % (dp, name.replace(".", "_"), rows, n))
    torch.save(rec, path)
    logger.info("GLM-5.3 kmla dump: %s (%d rows, %d unique KV rows)", path, rows, uniq.numel())


# ---------------------------------------------------------------------------------------------------------------
# kmla3 debug: in-situ kernel stamps for ONE layer (VLLM_GLM53_KMLA_STAMPS=<layer index>): that layer's calls run a
# stamps build of the kernel; a side thread copies every stamps buffer to <VLLM_GLM53_KMLA_STAMPS_DIR> every 15 s
# (files dp<rank>_s<splits>_<n>.pt, at most 40 per buffer) after VLLM_GLM53_KMLA_STAMPS_DELAY s (default 900: past
# graph capture). Timing of the stamped layer is perturbed slightly.
# ---------------------------------------------------------------------------------------------------------------
_stamp_state: dict = {}


def _stamp_layer():
    raw = os.environ.get("VLLM_GLM53_KMLA_STAMPS", "").strip()
    return int(raw) if raw else None


def _layer_index(layer) -> int:
    name = str(getattr(layer, "layer_name", ""))
    parts = name.split(".")
    for i, p in enumerate(parts[:-1]):
        if p == "layers" and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return -1


def _start_stamp_thread() -> None:
    if _stamp_state.get("thread") is not None:
        return
    import threading
    import time

    out_dir = os.environ.get("VLLM_GLM53_KMLA_STAMPS_DIR", "/tmp/kmla_stamps")
    rank = os.environ.get("VLLM_DP_RANK", "") or str(torch.cuda.current_device())
    device = torch.device("cuda", torch.cuda.current_device())

    def loop():
        torch.cuda.set_device(device)
        stream = torch.cuda.Stream(device=device)
        # never copy while the engine captures CUDA graphs (global capture mode rejects other threads' work and
        # invalidates the capture): wait past startup first
        time.sleep(float(os.environ.get("VLLM_GLM53_KMLA_STAMPS_DELAY", "900")))
        n = 0
        while n < 40:
            time.sleep(15.0)
            try:
                for key, r in list(_runners.items()):
                    if len(key) < 4 or key[3] != "stamps" or key[0] != device.index:
                        continue
                    host = torch.empty(r.stamps.shape, dtype=r.stamps.dtype, pin_memory=True)
                    with torch.cuda.stream(stream):
                        host.copy_(r.stamps, non_blocking=True)
                    stream.synchronize()
                    os.makedirs(out_dir, exist_ok=True)
                    torch.save(dict(stamps=host.clone(), splits=r.splits, heads=r.heads, rows=r.max_rows,
                                    layer=_stamp_layer(), t=time.time()),
                               os.path.join(out_dir, "dp%s_s%d_%02d.pt" % (rank, r.splits, n)))
                n += 1
            except Exception as e:  # noqa: BLE001
                logger.warning("GLM-5.3 kmla stamps snapshot failed: %s", e)
                n += 1

    t = threading.Thread(target=loop, name="kmla-stamps", daemon=True)
    t.start()
    _stamp_state["thread"] = t
    logger.info("GLM-5.3 kmla3 stamps: layer %d, snapshots to %s", _stamp_layer(), out_dir)
