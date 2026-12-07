# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime (nvcc) build and ctypes binding of the GLM-5.3 long-context indexer
kernel (csrc/ in this package): fused FP8 MQA logits + top-2048 for prefill.

The kernel ships as CUDA source in the patch and is compiled on first use with
the container's nvcc against the DeepGEMM / CUTLASS headers vendored in
vllm/third_party/deep_gemm, so it applies to the stock nightly without
rebuilding vLLM's extensions. Builds are cached by a hash of the sources, the
flags, the target arch and the nvcc version (`VLLM_IX_CACHE_DIR`, default
under VLLM_CACHE_ROOT).
"""

from __future__ import annotations

import ctypes
import fcntl
import functools
import hashlib
import os
import shutil
import subprocess
import time
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_CSRC = _HERE / "csrc"


def _deep_gemm_include() -> Path:
    import vllm

    p = Path(vllm.__file__).resolve().parent / "third_party" / "deep_gemm" / "include"
    if not (p / "deep_gemm").is_dir():
        raise RuntimeError(f"vendored DeepGEMM headers not found at {p}")
    return p


def _nvcc() -> str:
    cand = [os.environ.get("VLLM_IX_NVCC", "")]
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
    cand += [os.path.join(home, "bin", "nvcc"), shutil.which("nvcc") or ""]
    for c in cand:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise RuntimeError("nvcc not found (set VLLM_IX_NVCC or CUDA_HOME)")


def _cache_dir() -> Path:
    d = os.environ.get("VLLM_IX_CACHE_DIR")
    if not d:
        root = os.environ.get("VLLM_CACHE_ROOT") or os.path.expanduser("~/.cache/vllm")
        d = os.path.join(root, "glm53_indexer")
    p = Path(d)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _arch(device: int) -> str:
    major, minor = torch.cuda.get_device_capability(device)
    return f"{major}{minor}a"


def _sources() -> list[Path]:
    return sorted(p for p in _CSRC.iterdir() if p.suffix in (".cu", ".cuh", ".h", ".inc"))


def _flags(arch: str, defines: tuple[str, ...]) -> list[str]:
    return [
        "-O3",
        "-std=c++17",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-DNDEBUG",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
        "-Xcompiler=-fPIC",
        "-shared",
        # pidx: link the shared CUDA runtime (one runtime with torch's; the static one crashed kineto, pkern 08:07)
        "-cudart=shared",
        *[f"-D{d}" for d in defines],
    ]


@functools.cache
def _nvcc_version(nvcc: str) -> str:
    return subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout


def build(device: int = 0, defines: tuple[str, ...] = (), verbose: bool = False) -> Path:
    """Compile (or reuse) the kernel library for `device`'s arch; returns its path."""
    nvcc = _nvcc()
    arch = _arch(device)
    inc = _deep_gemm_include()
    flags = _flags(arch, defines)
    h = hashlib.sha256()
    for src in _sources():
        h.update(src.name.encode())
        h.update(src.read_bytes())
    h.update(" ".join(flags).encode())
    h.update(_nvcc_version(nvcc).encode())
    tag = h.hexdigest()[:16]
    out = _cache_dir() / f"ix_{arch}_{tag}.so"
    if out.exists():
        return out
    lock = _cache_dir() / f"ix_{arch}_{tag}.lock"
    with open(lock, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if out.exists():
            return out
        tmp = out.with_suffix(f".tmp{os.getpid()}.so")
        cmd = [nvcc, *flags, f"-I{_CSRC}", f"-I{inc}", str(_CSRC / "ix_host.cu"), "-o", str(tmp)]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"glm53 indexer nvcc build failed:\n{' '.join(cmd)}\n{r.stderr[-8000:]}")
        os.replace(tmp, out)
        if verbose:
            print(f"glm53 indexer: built {out.name} in {time.time() - t0:.1f} s")
    return out


@functools.cache
def _lib(device: int, defines: tuple[str, ...] = ()) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(build(device, defines)))
    f = lib.ix_prefill_launch
    vp = ctypes.c_void_p
    f.argtypes = [vp] * 14 + [ctypes.c_longlong] * 3 + [ctypes.c_int, ctypes.c_int, vp] + [ctypes.c_int] * 4
    f.restype = ctypes.c_int
    g = lib.ix_split_launch
    g.argtypes = [vp] * 17 + [ctypes.c_longlong] * 4 + [ctypes.c_int, ctypes.c_int, vp] + [ctypes.c_int] * 4
    g.restype = ctypes.c_int
    h = lib.ix_fused_launch
    h.argtypes = [vp] * 14 + [ctypes.c_longlong] * 2 + [ctypes.c_int, ctypes.c_int, vp, ctypes.c_int, ctypes.c_int]
    h.restype = ctypes.c_int
    return lib


@functools.cache
def _sm_count(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def ix_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    out: torch.Tensor,
    workspaces: list[torch.Tensor],
    *,
    grid_cap: int = 0,
    interval: int = 0,
    gate_target: int = 0,
    gate_rank: int = 0,
    defines: tuple[str, ...] = (),
) -> None:
    """Drop-in for torch.ops._C.fused_mqa_topk_prefill (top-2048)."""
    assert out.shape[1] == 2048 and q.shape[1:] == (32, 128)
    dev = q.device.index if q.device.index is not None else torch.cuda.current_device()
    counter, values, indices, retained, retained_idx, counts, defer = workspaces
    stream = torch.cuda.current_stream(q.device).cuda_stream
    rc = _lib(dev, defines).ix_prefill_launch(
        q.data_ptr(), k.data_ptr(), scales.data_ptr(), weights.data_ptr(), starts.data_ptr(),
        ends.data_ptr(), out.data_ptr(), counter.data_ptr(), values.data_ptr(), indices.data_ptr(),
        retained.data_ptr(), retained_idx.data_ptr(), counts.data_ptr(), defer.data_ptr(),
        q.shape[0], k.shape[0], values.shape[0], dev, _sm_count(dev), stream,
        grid_cap, interval, gate_target, gate_rank,
    )
    if rc != 0:
        raise RuntimeError(f"ix_prefill_launch failed: {rc}")


# The serving copy of stock: stock's candidate cap (16384 per row; this package's default IX_CAP is 8192).
LEGACY_DEFINES = ("IX_CAP=16384",)


def ix_prefill_auto(q, k, scales, weights, starts, ends, out, **kw) -> None:
    """ix_prefill with fresh stock-sized workspaces (the serving entry point)."""
    from vllm.model_executor.kernels.attention.dsa.fused_mqa_topk import get_fused_mqa_topk_workspaces

    kw.setdefault("defines", LEGACY_DEFINES)
    ix_prefill(q, k, scales, weights, starts, ends, out, get_fused_mqa_topk_workspaces(q.device, q.shape[0]), **kw)


def read_stats(device: int = 0, defines: tuple[str, ...] = ("IX_STATS",), reset: bool = True) -> list[int]:
    """Device counters of an IX_STATS build (see persistent_epoch.inc)."""
    lib = _lib(device, defines)
    buf = (ctypes.c_ulonglong * 64)()
    rc = lib.ix_read_stats(buf, 64, int(reset))
    if rc != 0:
        raise RuntimeError(f"ix_read_stats failed: {rc}")
    return list(buf)


CANDIDATES_PER_ROW = 8192  # csrc/constants.h kCandidatesPerRow (this copy)


def split_workspaces(device: torch.device, rows: int, group_rows: int, sm_count: int, cap: int = 0) -> dict:
    """Workspaces of one ix_split call (group_rows a multiple of 8)."""
    cap = cap or CANDIDATES_PER_ROW
    g = min(group_rows, -(-rows // 8) * 8)
    nb = -(-g // 8)
    target = 6 * sm_count
    max_units = nb + 2 * target + 64
    e = functools.partial(torch.empty, device=device)
    return dict(
        counter=torch.zeros(2, dtype=torch.int32, device=device),
        vals=e((g, cap), dtype=torch.uint16),
        idxs=e((g, cap), dtype=torch.int32),
        retained=e((8 * 2 * sm_count, 4096), dtype=torch.float32),
        retained_idx=e((8 * 2 * sm_count, 4096), dtype=torch.int32),
        counts=e(g, dtype=torch.int32),
        gates=e(g, dtype=torch.float32),
        units=e(3 * max_units + 1, dtype=torch.int32),
        tiles=e(nb, dtype=torch.int32),
        flags=e(2 * nb + 1, dtype=torch.int32),
        group_rows=g,
        max_units=max_units,
    )


def ix_split(
    q: torch.Tensor,
    k: torch.Tensor,
    scales: torch.Tensor,
    weights: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    out: torch.Tensor,
    ws: dict | None = None,
    *,
    group_rows: int = 8192,
    unit_tiles: int = 0,
    target_units: int = 0,
    interval: int = 0,
    phases: int = 15,
    defines: tuple[str, ...] = (),
) -> None:
    """Split-K indexer (same contract as ix_prefill / fused_mqa_topk_prefill, top-2048)."""
    assert out.shape[1] == 2048 and q.shape[1:] == (32, 128)
    dev = q.device.index if q.device.index is not None else torch.cuda.current_device()
    sms = _sm_count(dev)
    if ws is None:
        ws = split_workspaces(q.device, q.shape[0], group_rows, sms)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    rc = _lib(dev, defines).ix_split_launch(
        q.data_ptr(), k.data_ptr(), scales.data_ptr(), weights.data_ptr(), starts.data_ptr(), ends.data_ptr(),
        out.data_ptr(), ws["counter"].data_ptr(), ws["vals"].data_ptr(), ws["idxs"].data_ptr(),
        ws["retained"].data_ptr(), ws["retained_idx"].data_ptr(), ws["counts"].data_ptr(), ws["gates"].data_ptr(),
        ws["units"].data_ptr(), ws["tiles"].data_ptr(), ws["flags"].data_ptr(),
        q.shape[0], k.shape[0], ws["group_rows"], ws["max_units"], dev, sms, stream,
        unit_tiles, target_units, interval, phases,
    )
    if rc != 0:
        raise RuntimeError(f"ix_split_launch failed: {rc}")


def fused_workspaces(device: torch.device, rows: int, sm_count: int, cap: int = 0) -> dict:
    """Workspaces of one ix_fused call: per-row candidate slabs for every row of the call."""
    cap = cap or CANDIDATES_PER_ROW
    g = -(-rows // 8) * 8
    nb = g // 8
    e = functools.partial(torch.empty, device=device)
    return dict(
        counter=torch.zeros(2, dtype=torch.int32, device=device),
        vals=e((g, cap), dtype=torch.uint16),
        idxs=e((g, cap), dtype=torch.int32),
        retained=e((8 * 2 * sm_count, 4096), dtype=torch.float32),
        retained_idx=e((8 * 2 * sm_count, 4096), dtype=torch.int32),
        counts=e(g, dtype=torch.int32),
        flags=e(2 * nb + 1, dtype=torch.int32),
    )


def ix_fused(q, k, scales, weights, starts, ends, out, ws=None, *, interval: int = 0, phases: int = 7,
             defines: tuple[str, ...] = ()) -> None:
    """Stock schedule + in-kernel gate, candidates to per-row slabs, separate exact select (top-2048)."""
    assert out.shape[1] == 2048 and q.shape[1:] == (32, 128)
    dev = q.device.index if q.device.index is not None else torch.cuda.current_device()
    sms = _sm_count(dev)
    if ws is None:
        ws = fused_workspaces(q.device, q.shape[0], sms)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    rc = _lib(dev, defines).ix_fused_launch(
        q.data_ptr(), k.data_ptr(), scales.data_ptr(), weights.data_ptr(), starts.data_ptr(), ends.data_ptr(),
        out.data_ptr(), ws["counter"].data_ptr(), ws["vals"].data_ptr(), ws["idxs"].data_ptr(),
        ws["retained"].data_ptr(), ws["retained_idx"].data_ptr(), ws["counts"].data_ptr(), ws["flags"].data_ptr(),
        q.shape[0], k.shape[0], dev, sms, stream, interval, phases,
    )
    if rc != 0:
        raise RuntimeError(f"ix_fused_launch failed: {rc}")
