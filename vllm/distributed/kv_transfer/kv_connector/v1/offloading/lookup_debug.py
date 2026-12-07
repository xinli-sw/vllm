# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exclusive-tier lookup debug: why did a prefix lookup stop where it did?

Opt-in with ``VLLM_KVTIER_LOOKUP_LOG=<path prefix>`` (the exclusive tier only).
It keeps a bounded per-key history of tier events (GPU eviction, demotion copy,
demotion of a chunk the host still held, host eviction, promotion, dropped
demotion) and, for every completed lookup, writes one JSON line to
``<path prefix>.<pid>.jsonl``:

- the GPU prefix hit ``g`` and the external (host tier) hit ``h`` in tokens;
- when the walk stopped before the end of the request's keyed prefix, the
  class of the key it stopped at (``cls``), the age of each event in that key's
  history, and a scan of the rest of the prefix: how many keys are still
  resident on the GPU (``rg``) or on the host (``rh``) or nowhere (``rn``).

A lookup that stops at a key while later keys of the same prefix are still
resident is a recoverable miss: the tier or the GPU cache holds most of the
prefix but the walk cannot reach it. The 30 s exclusive-tier log line also gets
a summary of the classes.
"""

import json
import os
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Iterable, Sequence
from typing import Any

GEV, DEM, TOUCH, HEV, PROM, DROP, GINS, GREM_ALLOC, GREM_OTHER = range(9)
_EVENT_NAMES = (
    "gev",
    "dem",
    "touch",
    "hev",
    "prom",
    "drop",
    # GPU prefix-cache side: hash inserted, hash removed inside / outside the
    # allocator (get_new_blocks) the exclusive tier records evictions from.
    "gins",
    "grem_alloc",
    "grem_other",
)


class LookupDebug:
    def __init__(self, path_prefix: str, cap: int = 3_000_000):
        self.cap = cap
        self.hist: OrderedDict[bytes, list[float]] = OrderedDict()
        self.counts: Counter[str] = Counter()
        self.path = f"{path_prefix}.{os.getpid()}.jsonl"
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self._f = open(self.path, "a", buffering=1 << 16)  # noqa: SIM115
        self._last_flush = time.monotonic()

    # --- event history ---

    def note(self, keys: Iterable[bytes], event: int, now: float) -> None:
        hist = self.hist
        for key in keys:
            entry = hist.get(key)
            if entry is None:
                entry = [0.0] * len(_EVENT_NAMES)
                hist[key] = entry
                if len(hist) > self.cap:
                    hist.popitem(last=False)
            else:
                hist.move_to_end(key)
            entry[event] = now

    def _history(self, key: bytes, now: float) -> dict[str, float]:
        entry = self.hist.get(key)
        if entry is None:
            return {}
        return {
            name: round(now - t, 3)
            for name, t in zip(_EVENT_NAMES, entry)
            if t > 0.0
        }

    def _classify(self, key: bytes, on_gpu: bool, host_state: int) -> str:
        if on_gpu:
            return "gpu_island"
        if host_state == 1:
            return "host_pending"
        if host_state == 2:
            return "host_ready"
        entry = self.hist.get(key)
        if entry is None:
            return "never_seen"
        gev, dem, touch, hev, prom, drop, gins, grem_alloc, grem_other = entry
        last_in = max(dem, touch)
        if grem_other > 0.0 and grem_other >= gins and grem_other > last_in:
            return "gpu_removed_outside_alloc"
        if grem_alloc > 0.0 and grem_alloc >= gins and gev < grem_alloc - 1.0:
            return "evicted_this_step"
        if hev > 0.0 and hev >= last_in:
            return "host_evicted"
        if drop > 0.0 and drop >= last_in:
            return "dropped"
        if gev > 0.0 and last_in == 0.0:
            return "gpu_evicted_not_demoted"
        return "lost_other"

    # --- lookups ---

    def lookup(
        self,
        req_id: str,
        num_tokens: int,
        keys: Sequence[bytes],
        tokens_per_chunk: int,
        gpu_tokens: int,
        ext_tokens: int,
        on_gpu: Callable[[bytes], bool],
        host_state: Callable[[bytes], int],
        extra: dict[str, Any],
    ) -> None:
        now = time.time()
        counts = self.counts
        usable = min(len(keys), max(num_tokens - 1, 0) // tokens_per_chunk)
        hit_end = (gpu_tokens + ext_tokens) // tokens_per_chunk
        counts["lookups"] += 1
        counts["prefix_tokens"] += usable * tokens_per_chunk
        counts["hit_tokens"] += gpu_tokens + ext_tokens
        rec: dict[str, Any] = {
            "t": round(now, 3),
            "req": req_id,
            "n": num_tokens,
            "g": gpu_tokens,
            "h": ext_tokens,
            "u": usable * tokens_per_chunk,
        }
        rec.update(extra)
        if hit_end >= usable:
            counts["full"] += 1
            self._write(rec)
            return
        g_idx = gpu_tokens // tokens_per_chunk
        if g_idx < usable:
            # Was the first block the GPU walk missed on the host?
            rec["g_on_host"] = host_state(keys[g_idx])
        stop = keys[hit_end]
        stop_gpu = on_gpu(stop)
        stop_host = host_state(stop)
        cls = self._classify(stop, stop_gpu, stop_host)
        rest_gpu = rest_host = rest_none = 0
        first_gpu = first_host = -1
        for i in range(hit_end, min(usable, hit_end + 65536)):
            key = keys[i]
            if on_gpu(key):
                rest_gpu += 1
                if first_gpu < 0:
                    first_gpu = i
            elif host_state(key):
                rest_host += 1
                if first_host < 0:
                    first_host = i
            else:
                rest_none += 1
        recoverable = rest_gpu + rest_host > 0
        counts["cls_" + cls] += 1
        if recoverable:
            counts["recoverable"] += 1
            counts["recoverable_tokens"] += (rest_gpu + rest_host) * tokens_per_chunk
            counts["recoverable_" + cls] += 1
        counts["missed_tokens"] += (usable - hit_end) * tokens_per_chunk
        rec.update(
            stop=hit_end,
            cls=cls,
            hist=self._history(stop, now),
            rg=rest_gpu,
            rh=rest_host,
            rn=rest_none,
            fg=first_gpu,
            fh=first_host,
        )
        self._write(rec)

    def _write(self, rec: dict[str, Any]) -> None:
        self._f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        now = time.monotonic()
        if now - self._last_flush > 5.0:
            self._f.flush()
            self._last_flush = now

    def take_summary(self) -> str:
        counts, self.counts = self.counts, Counter()
        self._f.flush()
        lookups = counts.pop("lookups", 0)
        prefix = counts.pop("prefix_tokens", 0)
        hit = counts.pop("hit_tokens", 0)
        parts = [
            f"lookups {lookups}",
            f"prefix hit {hit / prefix:.3f}" if prefix else "prefix hit -",
        ]
        parts += [f"{k} {v}" for k, v in sorted(counts.items())]
        return ", ".join(parts)
