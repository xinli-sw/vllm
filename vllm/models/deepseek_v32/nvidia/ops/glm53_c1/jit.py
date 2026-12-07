# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVRTC compilation of the GLM-5.3 c1 decode kernels (runtime-compiled CUDA, no vLLM extension).

The kernels under ``csrc/<topology>/`` are generated CUDA C++ for the GLM-5.3 c1 decode. Each generated
source is compiled with plain NVRTC::

    --gpu-architecture=<arch> -std=c++17 -default-device -I<dir> [-I<dir>/cccl] ... <options> --no-cache

where the include directories are the CUDA, ``nvidia/cu*`` wheel and Triton header roots found on the
build machine (``cuda_include_dirs``). Each record also carries generator metadata; a record whose
metadata asks for anything beyond a plain NVRTC compile is refused (no served GLM-5.3 c1 kernel
needs one). Each record keeps its NVRTC options
(``recipe.nvrtc_options``) and the SHA-256 of its cubin (``recipe.cubin_sha256``), so this module
compiles every kernel with exactly those options and checks the digest: with the recorded NVRTC
(13.5, the vLLM nightly's toolkit) the cubin must be the recorded one byte for byte.

NVRTC library: as at record time, the CUDA toolkit's ``libnvrtc.so.13`` is loaded by absolute path before
``cuda.bindings.nvrtc`` binds (``VLLM_GLM53_C1_NVRTC_LIB`` first), so the toolkit NVRTC is used and
not a wheel copy.

Environment:

- ``VLLM_GLM53_C1_CACHE``: compiled-cubin cache directory (default ``$VLLM_CACHE_ROOT/glm53_c1``).
  A cached cubin is used only if it hashes to the recorded SHA-256 (or, with drift allowed, to the
  digest recorded next to it for the same NVRTC and options).
- ``VLLM_GLM53_C1_ALLOW_DIGEST_DRIFT=1``: accept a cubin that differs from the recorded one when the running
  NVRTC is the recorded one (headers or options drifted). Off by default: such a cubin is a new kernel.
- ``VLLM_GLM53_C1_NVRTC_LIB``: the NVRTC library to load.

This module imports only the standard library at import time; ``cuda.bindings`` is imported on use.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import json
import logging
import os
import sys
from glob import glob
from pathlib import Path
from typing import Any

LOG = logging.getLogger(__name__)

NVRTC_LIBRARY_VARIABLE = "VLLM_GLM53_C1_NVRTC_LIB"
ALLOW_DRIFT_VARIABLE = "VLLM_GLM53_C1_ALLOW_DIGEST_DRIFT"
CACHE_VARIABLE = "VLLM_GLM53_C1_CACHE"

_NVRTC_CANDIDATES = (
    "/usr/local/cuda/lib64/libnvrtc.so.13",
    "/usr/local/cuda-13.5/lib64/libnvrtc.so.13",
    "/usr/local/cuda-13.4/lib64/libnvrtc.so.13",
    "/usr/local/cuda-13.2/lib64/libnvrtc.so.13",
)

_STATE: dict[str, Any] = {}


class DigestMismatch(RuntimeError):
    """A compiled cubin is not the recorded one although the running NVRTC is the recorded version."""


def preload_toolkit_nvrtc() -> str | None:
    """Load the toolkit NVRTC by absolute path (once); return its path, or None if none was found."""

    if "nvrtc_path" in _STATE:
        return _STATE["nvrtc_path"]
    explicit = os.environ.get(NVRTC_LIBRARY_VARIABLE)
    candidates = [explicit] if explicit else []
    candidates.extend(_NVRTC_CANDIDATES)
    path = None
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            ctypes.CDLL(candidate, mode=os.RTLD_GLOBAL)
            path = candidate
            break
    _STATE["nvrtc_path"] = path
    return path


def _nvrtc() -> Any:
    preload_toolkit_nvrtc()
    from cuda.bindings import nvrtc

    return nvrtc


def _check(err: Any, msg: str) -> None:
    if int(err) != 0:
        raise RuntimeError(f"{msg}: nvrtcResult={int(err)}")


def nvrtc_version() -> tuple[int, int]:
    """Return the (major, minor) version of the NVRTC in use."""

    err, major, minor = _nvrtc().nvrtcVersion()
    _check(err, "nvrtcVersion failed")
    return int(major), int(minor)


def loaded_nvrtc_libraries() -> list[str]:
    """Return the NVRTC shared objects mapped into this process (diagnostics; Linux only)."""

    try:
        with open("/proc/self/maps", encoding="utf-8") as maps:
            paths = {line.split()[-1] for line in maps if "libnvrtc" in line and "/" in line}
    except OSError:
        return []
    return sorted(paths)


def cuda_include_dirs() -> list[str]:
    """The CUDA header roots the kernel generator searches (same order)."""

    candidates: list[str] = []
    explicit = os.environ.get("VLLM_GLM53_C1_CUDA_INCLUDE_DIRS")
    if explicit:
        candidates.extend(d for d in explicit.split(os.pathsep) if d)
    for variable in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(variable)
        if root:
            candidates.append(os.path.join(root, "include"))
    from shutil import which

    nvcc = which("nvcc")
    if nvcc:
        candidates.append(os.path.join(os.path.dirname(os.path.dirname(nvcc)), "include"))
    candidates.append("/usr/local/cuda/include")
    for entry in sys.path:
        if not entry:
            continue
        candidates.extend(sorted(glob(os.path.join(entry, "nvidia", "cu*", "include"))))
        candidates.append(os.path.join(entry, "nvidia", "cuda_runtime", "include"))
        candidates.append(os.path.join(entry, "triton", "backends", "nvidia", "include"))
    seen: set[str] = set()
    resolved: list[str] = []
    for directory in candidates:
        directory = os.path.realpath(directory)
        if directory in seen:
            continue
        seen.add(directory)
        markers = ("cuda_bf16.h", "cuda.h", "cuda_runtime.h", os.path.join("crt", "host_config.h"))
        if any(os.path.isfile(os.path.join(directory, marker)) for marker in markers):
            resolved.append(directory)
    return resolved


def build_options(arch: str, options: list[str], include_dirs: list[str]) -> list[str]:
    """The kernel generator's NVRTC option list for the given header roots."""

    opts = [f"--gpu-architecture={arch}", "-std=c++17", "-default-device"]
    seen: set[str] = set()
    for directory in include_dirs:
        for candidate in (directory, os.path.join(directory, "cccl")):
            if candidate in seen:
                continue
            if candidate != directory and not os.path.exists(os.path.join(candidate, "cuda", "std")):
                continue
            seen.add(candidate)
            opts.append(f"-I{candidate}")
    opts.extend(options)
    if not any(option in ("--no-cache", "-no-cache") for option in opts):
        opts.append("--no-cache")
    return opts


def compile_options(recipe: dict) -> tuple[list[str], str]:
    """Return the NVRTC options for ``recipe`` and where they came from.

    The recorded options are used as they are when every include directory they name exists (the
    container they were recorded in); otherwise they are rebuilt with the generator's rules from this machine's
    header roots, and the digest check decides whether the result is still the recorded cubin.
    """

    recorded = list(recipe["nvrtc_options"])
    includes = [option[2:] for option in recorded if option.startswith("-I")]
    if all(os.path.isdir(directory) for directory in includes):
        return recorded, "recorded"
    rebuilt = build_options(recipe["nvrtc_target"], list(recipe.get("options") or []), cuda_include_dirs())
    return rebuilt, "rebuilt"


def _program_log(nvrtc: Any, program: Any) -> str:
    err, size = nvrtc.nvrtcGetProgramLogSize(program)
    if int(err) != 0 or size <= 1:
        return ""
    buffer = b"\x00" * size
    nvrtc.nvrtcGetProgramLog(program, buffer)
    return buffer.decode(errors="replace").rstrip("\x00")


def nvrtc_cubin(source: str, name: str, options: list[str]) -> bytes:
    """Compile ``source`` (program name ``name``) to a cubin with NVRTC."""

    nvrtc = _nvrtc()
    err, program = nvrtc.nvrtcCreateProgram(source.encode(), name.encode(), 0, [], [])
    _check(err, "nvrtcCreateProgram failed")
    try:
        encoded = [option.encode() for option in options]
        (err,) = nvrtc.nvrtcCompileProgram(program, len(encoded), encoded)
        if int(err) != 0:
            raise RuntimeError(f"NVRTC compilation of {name} failed:\n{_program_log(nvrtc, program)}")
        err, size = nvrtc.nvrtcGetCUBINSize(program)
        _check(err, "nvrtcGetCUBINSize failed")
        cubin = b"\x00" * size
        (err,) = nvrtc.nvrtcGetCUBIN(program, cubin)
        _check(err, "nvrtcGetCUBIN failed")
        return cubin
    finally:
        nvrtc.nvrtcDestroyProgram(program)


def read_source(path: Path) -> str:
    """The kernel source as the records are read (UTF-8 text)."""

    return path.read_text(encoding="utf-8")


def compile_kernel(entry: dict, source: str) -> tuple[bytes, dict]:
    """Compile one kernel record; return its cubin and a report (digest, options origin, NVRTC)."""

    recipe = entry["recipe"]
    for flag in ("max_registers_per_thread", "uniform_mbarrier_lto"):
        if recipe.get(flag):
            raise NotImplementedError(f"{entry['name']}: recipe option {flag} is not supported")
    if recipe.get("qmul4_markers"):
        raise NotImplementedError(f"{entry['name']}: unsupported generator metadata in the recipe")
    options, origin = compile_options(recipe)
    cubin = nvrtc_cubin(source, recipe.get("name", "kernel.cu"), options)
    digest = hashlib.sha256(cubin).hexdigest()
    runtime = "%d.%d" % nvrtc_version()
    report = {
        "key": entry["key"],
        "sha256": digest,
        "bytes": len(cubin),
        "recorded_sha256": recipe["cubin_sha256"],
        "equal": digest == recipe["cubin_sha256"],
        "options": origin,
        "nvrtc": runtime,
    }
    if not report["equal"]:
        if runtime == recipe["nvrtc_version"] and os.environ.get(ALLOW_DRIFT_VARIABLE) != "1":
            raise DigestMismatch(
                f"{entry['name']} ({entry['key']}): NVRTC {runtime} cubin {digest[:16]} != the recorded "
                f"{recipe['cubin_sha256'][:16]} with the same NVRTC (options {origin}); set "
                f"{ALLOW_DRIFT_VARIABLE}=1 to accept"
            )
        LOG.warning(
            "%s: NVRTC %s (recorded %s, options %s) cubin differs from the recorded one",
            entry["name"], runtime, recipe["nvrtc_version"], origin,
        )
    return cubin, report


def default_cache_dir() -> Path:
    explicit = os.environ.get(CACHE_VARIABLE)
    if explicit:
        return Path(explicit)
    base = os.environ.get("VLLM_CACHE_ROOT") or os.path.join(os.path.expanduser("~"), ".cache", "vllm")
    return Path(base) / "glm53_c1"


def cached_cubin(entry: dict, source_path: Path, topology: str, cache_dir: Path | None = None) -> bytes:
    """Return the kernel's cubin from the cache, compiling it (once per node, under a lock) if needed.

    The cache file is keyed by the record and its recorded digest; its content is re-hashed on every read,
    so a cubin that is not the recorded one is never taken from the cache unless drift is allowed, in which case
    the drifted cubin is keyed by its own NVRTC version and options as well.
    """

    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    directory = cache_dir / "cubins" / topology
    directory.mkdir(parents=True, exist_ok=True)
    recipe = entry["recipe"]
    path = directory / f"{entry['key']}-{recipe['cubin_sha256'][:16]}.cubin"

    def valid(image: bytes) -> bool:
        return hashlib.sha256(image).hexdigest() == recipe["cubin_sha256"]

    if path.is_file() and valid(path.read_bytes()):
        return path.read_bytes()
    drift_path = None
    with open(directory / f".{entry['key']}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file() and valid(path.read_bytes()):
            return path.read_bytes()
        source = read_source(source_path)
        if hashlib.sha256(source.encode("utf-8")).hexdigest() != entry["source_sha256"]:
            raise RuntimeError(f"{source_path}: source differs from the record ({entry['key']})")
        if os.environ.get(ALLOW_DRIFT_VARIABLE) == "1":
            options, _ = compile_options(recipe)
            ident = hashlib.sha256(json.dumps([nvrtc_version(), options]).encode()).hexdigest()[:16]
            drift_path = directory / f"{entry['key']}-drift-{ident}.cubin"
            if drift_path.is_file():
                return drift_path.read_bytes()
        cubin, report = compile_kernel(entry, source)
        target = path if report["equal"] else drift_path
        if target is None:  # unreachable: compile_kernel raised
            raise DigestMismatch(entry["key"])
        temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        temporary.write_bytes(cubin)
        temporary.replace(target)
        return cubin
