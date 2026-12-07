# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Slot-aware redirect of DP-rank-pinned requests (opt-in).

An external router can pin a request to one data-parallel rank
(``data_parallel_rank``: an ``X-data-parallel-rank`` header, or a Dynamo KV
router dispatch through its vLLM handler). In P/D decode deployments that pin
every turn of a session to one rank, a pinned request waits in its rank's queue
whenever that rank already holds ``max_num_seqs`` requests, even while other
ranks have free slots. With ``VLLM_DP_SOFT_RANK=1`` the DP load balancer sends
such a request to the least-occupied rank with a free slot in the same pool.

Occupancy of a rank = running + waiting from the DP coordinator's latest
snapshot (the engines publish ``Scheduler.get_request_counts()``, whose waiting
count covers every waiting queue, including requests whose KV load is in flight
or done) plus this client's own sends to the rank since that snapshot.
Decisions use queue state only (counts and KV usage), never request lengths.

Environment (all optional; the policy is off unless enabled):
  VLLM_DP_SOFT_RANK=1            enable.
  VLLM_DP_SOFT_RANK_CTRL=<file>  control file, re-read at most once a second:
                                 "1" = on, anything else = off (in-server A/B).
                                 Overrides VLLM_DP_SOFT_RANK while it exists.
  VLLM_DP_SOFT_RANK_POOL=<n>     redirect only within consecutive groups of n
                                 managed ranks (0 = all managed ranks). Use the
                                 per-node rank count to match a deployment
                                 whose workers manage one node each.
  VLLM_DP_SOFT_RANK_SLOTS=<n>    slots per rank (default: max_num_active_seqs,
                                 else max_num_seqs).
  VLLM_DP_SOFT_RANK_KV_MAX=<f>   skip targets whose KV usage is above f
                                 (default 0.92).
  VLLM_DP_SOFT_RANK_MARGIN=<m>   redirect only when the pinned rank's
                                 occupancy is >= slots + m (default 0). A
                                 margin of 1 moves only requests that would
                                 queue behind another waiting one: about half
                                 the redirects (and full-prompt pulls).
  VLLM_DP_SOFT_RANK_LOG_DIR=<d>  write one JSON line per redirect to
                                 <d>/soft_rank_<pid>.jsonl.
"""

import json
import math
import os
import time

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV_ON = "VLLM_DP_SOFT_RANK"
ENV_CTRL = "VLLM_DP_SOFT_RANK_CTRL"
ENV_POOL = "VLLM_DP_SOFT_RANK_POOL"
ENV_SLOTS = "VLLM_DP_SOFT_RANK_SLOTS"
ENV_KV_MAX = "VLLM_DP_SOFT_RANK_KV_MAX"
ENV_LOG_DIR = "VLLM_DP_SOFT_RANK_LOG_DIR"
ENV_MARGIN = "VLLM_DP_SOFT_RANK_MARGIN"

_SUMMARY_INTERVAL_S = 60.0
# The coordinator publishes every 100 ms while counts change and every 5 s
# otherwise. Without a snapshot this recent (no coordinator stats in this
# deployment), occupancy is unknown and requests stay on their pinned rank.
_SNAPSHOT_MAX_AGE_S = 6.0


def soft_rank_configured() -> bool:
    """True when the policy may be on in this deployment (flag or control
    file)."""
    return os.environ.get(ENV_ON, "0") == "1" or bool(os.environ.get(ENV_CTRL))


class SoftRankPolicy:
    """Per-client redirect state. ``counts`` rows are the coordinator's
    ``[waiting, running, kv_cache_usage]`` for the client's managed engines."""

    def __init__(self, num_engines: int, slots: int, client_index: int = 0):
        self.default_on = os.environ.get(ENV_ON, "0") == "1"
        self.ctrl = os.environ.get(ENV_CTRL) or None
        self.pool = max(0, int(os.environ.get(ENV_POOL, "0") or 0))
        env_slots = int(os.environ.get(ENV_SLOTS, "0") or 0)
        self.slots = env_slots if env_slots > 0 else max(1, int(slots))
        self.kv_max = float(os.environ.get(ENV_KV_MAX, "0.92"))
        self.margin = max(0, int(os.environ.get(ENV_MARGIN, "0") or 0))
        self.client_index = client_index
        # This client's sends per managed engine since the last snapshot.
        self.sent = [0] * num_engines
        self._ctrl_state: tuple[float, bool] = (-math.inf, self.default_on)
        self._last_snapshot = -math.inf
        self._on_prev: bool | None = None
        # Counters since the last summary line, and in total.
        self._win = [0, 0, 0, 0]  # pinned, full, moved, full with no free target
        self._tot = [0, 0, 0, 0]
        self._last_summary = time.monotonic()
        self._log = None
        log_dir = os.environ.get(ENV_LOG_DIR)
        if log_dir:
            try:
                os.makedirs(log_dir, exist_ok=True)
                path = os.path.join(log_dir, f"soft_rank_{os.getpid()}.jsonl")
                self._log = open(path, "a", buffering=1 << 16)  # noqa: SIM115
            except OSError as e:
                logger.warning("DP soft rank: cannot open log in %s: %s", log_dir, e)
        logger.info(
            "DP soft rank configured: default %s, ctrl %s, pool %d, slots %d, "
            "kv max %.2f, margin %d, engines %d, client %d",
            "on" if self.default_on else "off",
            self.ctrl,
            self.pool,
            self.slots,
            self.kv_max,
            self.margin,
            num_engines,
            client_index,
        )

    def enabled(self) -> bool:
        if self.ctrl is None:
            return self.default_on
        now = time.monotonic()
        checked, state = self._ctrl_state
        if now - checked >= 1.0:
            try:
                with open(self.ctrl) as f:
                    state = f.read().strip() == "1"
            except OSError:
                state = self.default_on
            self._ctrl_state = (now, state)
        return state

    def on_snapshot(self, num_engines: int) -> None:
        """A fresh coordinator snapshot covers every send made before it."""
        self._last_snapshot = time.monotonic()
        if len(self.sent) != num_engines:
            self.sent = [0] * num_engines
        else:
            for i in range(num_engines):
                self.sent[i] = 0

    def choose(self, idx: int, counts, request_id: str = "") -> int:
        """Engine index for a request pinned to managed engine ``idx``."""
        on = self.enabled()
        if on != self._on_prev:
            logger.info(
                "DP soft rank now %s (client %d)", "ON" if on else "off",
                self.client_index,
            )
            self._on_prev = on
        n = len(counts)
        if len(self.sent) != n:
            self.sent = [0] * n
        target = idx
        self._win[0] += 1
        fresh = time.monotonic() - self._last_snapshot <= _SNAPSHOT_MAX_AGE_S
        if on and fresh and 0 <= idx < n:
            sent = self.sent

            def occ(i: int) -> float:
                return counts[i][0] + counts[i][1] + sent[i]

            own = occ(idx)
            if own >= self.slots + self.margin:
                self._win[1] += 1
                if self.pool > 0:
                    lo = (idx // self.pool) * self.pool
                    hi = min(lo + self.pool, n)
                else:
                    lo, hi = 0, n
                best = -1
                best_occ = math.inf
                best_kv = math.inf
                for j in range(lo, hi):
                    if j == idx:
                        continue
                    o = occ(j)
                    kv = counts[j][2]
                    if o >= self.slots or kv > self.kv_max:
                        continue
                    if o < best_occ or (o == best_occ and kv < best_kv):
                        best, best_occ, best_kv = j, o, kv
                if best < 0:
                    self._win[3] += 1
                else:
                    target = best
                    self._win[2] += 1
                    if self._log is not None:
                        self._log.write(
                            json.dumps(
                                {
                                    "t": time.time(),
                                    "rid": request_id,
                                    "from": idx,
                                    "to": best,
                                    "occ_from": own,
                                    "occ_to": best_occ,
                                    "kv_to": round(float(best_kv), 4),
                                }
                            )
                            + "\n"
                        )
        if 0 <= target < n:
            self.sent[target] += 1
        self._maybe_summarize(on)
        return target

    def _maybe_summarize(self, on: bool) -> None:
        now = time.monotonic()
        if now - self._last_summary < _SUMMARY_INTERVAL_S:
            return
        for k in range(4):
            self._tot[k] += self._win[k]
        logger.info(
            "DP soft rank %s (client %d, last %.0f s): pinned %d, full %d, "
            "redirected %d, full with no free rank %d; total pinned %d, "
            "redirected %d",
            "ON" if on else "off",
            self.client_index,
            now - self._last_summary,
            *self._win,
            self._tot[0],
            self._tot[2],
        )
        self._win = [0, 0, 0, 0]
        self._last_summary = now
        if self._log is not None:
            self._log.flush()
