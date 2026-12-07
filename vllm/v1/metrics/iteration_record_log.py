# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional engine-side log of GPU-timed iteration records (diagnostics).

The iteration records (`--enable-logging-iteration-details`) are printed by the
Python frontend's stat logger, so frontends that do not run it (e.g. the Rust
frontend) lose them. With `VLLM_ITERATION_RECORD_LOG_DIR` set, each engine core
also appends its records as JSON lines to
`<dir>/iter_<host>_dp<rank>_<pid>.jsonl`:
`{"t": epoch s, "e": dp rank, "i": iteration index, "ctx": context requests,
"ctxt": context tokens, "gen": generation requests, "gent": generation tokens,
"ms": elapsed ms, "d": dummy}`. Off by default.
"""

import json
import os
import socket
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING, TextIO

if TYPE_CHECKING:
    from vllm.v1.metrics.stats import SchedulerIterationDetails

_DIR = os.environ.get("VLLM_ITERATION_RECORD_LOG_DIR") or None
_files: dict[int, TextIO] = {}


def enabled() -> bool:
    return _DIR is not None


def log_iteration_records(
    dp_rank: int, records: "Iterable[SchedulerIterationDetails] | None"
) -> None:
    if _DIR is None or not records:
        return
    try:
        f = _files.get(dp_rank)
        if f is None:
            os.makedirs(_DIR, exist_ok=True)
            host = socket.gethostname().split(".")[0]
            path = os.path.join(_DIR, f"iter_{host}_dp{dp_rank}_{os.getpid()}.jsonl")
            f = _files[dp_rank] = open(path, "a", buffering=1)  # noqa: SIM115
        now = round(time.time(), 4)
        for r in records:
            f.write(
                json.dumps(
                    {
                        "t": now,
                        "e": dp_rank,
                        "i": r.iteration_index,
                        "ctx": r.num_ctx_requests,
                        "ctxt": r.num_ctx_tokens,
                        "gen": r.num_generation_requests,
                        "gent": r.num_generation_tokens,
                        "ms": None if r.elapsed_ms is None else round(r.elapsed_ms, 3),
                        "d": r.is_dummy,
                    }
                )
                + "\n"
            )
    except Exception:  # noqa: BLE001 - diagnostics must never fail a step
        pass
