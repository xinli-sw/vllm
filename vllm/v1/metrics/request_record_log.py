# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional engine-side per-request timing log (diagnostics, glm53/pcap).

With `VLLM_REQUEST_RECORD_LOG_DIR` set, the scheduler stamps each request's
life on the engine (wall clock, epoch seconds) and appends one JSON line per
finished request to `<dir>/req_<host>_dp<rank>_<pid>.jsonl`:

- `rid` request id, `arr` frontend arrival, `enq` added to the scheduler;
- `adm` admitted (first schedule, or start of an async KV-connector load),
  `ld0` / `ld1` async load started / reported finished to the scheduler;
- `s0` first step that computes tokens for it, `sl` last such step (both at
  schedule time), `fin` finished (the scheduler processed its last output);
- `np` prompt tokens, `loc` / `ext` local (GPU prefix cache) / external
  (connector) hit tokens at admission, `pre` preemptions, `yld` SUF-capped
  chunks, `suf` SUF uncached estimate at enqueue;
- `st`: one [t - enq (s), its tokens, step tokens, step requests] per step.

It also appends one line per scheduler step that has waiting work to
`<dir>/sched_<host>_dp<rank>_<pid>.jsonl`: `t`, `b0` / `b1` token budget before /
after the running requests, `nr` running, `nw` waiting (all queues), `yb` / `ya`
SUF yield blocked before / after the step, `yk` a running prefill yielded, `adm`
admitted to running, `ld` async loads started, `sk` skips by reason (`blk` load
in flight, `dfr` connector lookup deferred, `zero`, `o` other), `brk` why the
waiting scan stopped (`budget`, `slots`, `ykey`, `alloc`, `alloc_ld`, `ldlim`,
`empty`, `input`), `kvu` KV usage.

Off by default; never raises into the scheduler.
"""

import json
import os
import socket
import time
from typing import Any, TextIO

_DIR = os.environ.get("VLLM_REQUEST_RECORD_LOG_DIR") or None
_files: dict[int, TextIO] = {}
_sfiles: dict[int, TextIO] = {}


def enabled() -> bool:
    return _DIR is not None


def _rec(request: Any) -> dict:
    rec = getattr(request, "_pcap_rec", None)
    if rec is None:
        rec = {}
        try:
            request._pcap_rec = rec
        except Exception:  # noqa: BLE001
            pass
    return rec


def stamp(request: Any, key: str, value: Any = None, overwrite: bool = False) -> None:
    try:
        rec = _rec(request)
        if overwrite or key not in rec:
            rec[key] = round(time.time(), 4) if value is None else value
    except Exception:  # noqa: BLE001 - diagnostics must never fail a step
        pass


def bump(request: Any, key: str, n: int = 1) -> None:
    try:
        rec = _rec(request)
        rec[key] = rec.get(key, 0) + n
    except Exception:  # noqa: BLE001
        pass


def step(request: Any, now: float, n: int, total: int, nreq: int) -> None:
    try:
        rec = _rec(request)
        if "s0" not in rec:
            rec["s0"] = round(now, 4)
        rec["sl"] = round(now, 4)
        enq = rec.get("enq", now)
        rec.setdefault("st", []).append([round(now - enq, 4), n, total, nreq])
    except Exception:  # noqa: BLE001
        pass


def write(dp_rank: int, request: Any) -> None:
    if _DIR is None:
        return
    try:
        rec = _rec(request)
        if rec.get("_done"):
            return
        rec["_done"] = True
        out = {k: v for k, v in rec.items() if not k.startswith("_")}
        out["rid"] = request.request_id
        out["arr"] = round(getattr(request, "arrival_time", 0.0) or 0.0, 4)
        out["fin"] = round(time.time(), 4)
        out["np"] = getattr(request, "num_prompt_tokens", None)
        out["pre"] = getattr(request, "num_preemptions", 0)
        suf = getattr(request, "suf_est", None)
        if suf is not None:
            out["suf"] = suf
        f = _files.get(dp_rank)
        if f is None:
            os.makedirs(_DIR, exist_ok=True)
            host = socket.gethostname().split(".")[0]
            path = os.path.join(_DIR, f"req_{host}_dp{dp_rank}_{os.getpid()}.jsonl")
            f = _files[dp_rank] = open(path, "a", buffering=1)  # noqa: SIM115
        f.write(json.dumps(out, separators=(",", ":")) + "\n")
    except Exception:  # noqa: BLE001
        pass


def log_step(dp_rank: int, rec: dict) -> None:
    if _DIR is None:
        return
    try:
        f = _sfiles.get(dp_rank)
        if f is None:
            os.makedirs(_DIR, exist_ok=True)
            host = socket.gethostname().split(".")[0]
            path = os.path.join(_DIR, f"sched_{host}_dp{dp_rank}_{os.getpid()}.jsonl")
            f = _sfiles[dp_rank] = open(path, "a", buffering=1)  # noqa: SIM115
        rec["t"] = round(time.time(), 4)
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    except Exception:  # noqa: BLE001
        pass
