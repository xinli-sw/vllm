# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In-server two-arm A/B for features that must switch on the same step on
every DP rank (features that add or change collectives).

DP ranks of an MoE model run every forward step in lock step: each rank runs
its own batch or a dummy batch, and every forward passes the DP sync in
`dispatch_cg_and_sync_dp`. Counting those forwards from a common point after
startup gives the same step index on every rank, so an arm derived from the
index flips on all ranks on the same step. A step's work (forward, verify,
drafting) uses the arm chosen at its forward.

The model runner calls `on_step` after the DP sync of every forward and
`start_serving` once warmup and CUDA-graph capture are done. CUDA graphs that
contain an A/B feature are captured once per arm under `force_arm`.

Each step's GPU period (from its forward's start event to the next one) is
recorded with its arm, token count and CUDA-graph mode. Every
`VLLM_LOCKSTEP_AB_REPORT` steps the runner logs per-arm statistics on DP rank
0 and, with `VLLM_LOCKSTEP_AB_LOG_DIR`, appends per-rank JSONL.

Env:
  VLLM_LOCKSTEP_AB_PERIOD   steps per arm before switching (default 200)
  VLLM_LOCKSTEP_AB_SKIP     steps after each switch left out of the stats (4)
  VLLM_LOCKSTEP_AB_REPORT   steps between reports (default 2000)
  VLLM_LOCKSTEP_AB_LOG_DIR  directory for ab_dp<rank>.jsonl (optional)
  VLLM_LOCKSTEP_AB_FIXED    pin the arm (0 or 1) while still recording times
  VLLM_LOCKSTEP_AB_TIMING   1 = record and report step times even with no A/B feature (arm 0),
                            e.g. to compare two servers that differ in a startup-only setting
  VLLM_LOCKSTEP_AB_AA       1 = register a no-op feature: arms alternate with identical code (A/A,
                            the in-server noise floor; drafter graphs are still captured per arm)
  VLLM_LOCKSTEP_AB_ARM_FILE (dev) a file holding 0 or 1: the arm is re-read from it on every step that is
                            not a FULL-graph step (a request's prefill), so a client that writes it between
                            serial requests runs whole requests per arm (same-server bitwise comparisons)

A feature may also pick the target model's FULL-graph arm itself, per step and per DP
rank (`set_graph_policy`; e.g. glm53_ksplit `auto`, a host-side choice from the TP
group's own batch): both arms' FULL graphs are captured as for an A/B feature, and the
feature re-selects them (`reselect_graphs`) once it has decided, before the replay.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name, "")
    return int(value) if value.strip() else default


class LockstepAB:
    def __init__(self, dp_rank: int) -> None:
        self.dp_rank = dp_rank
        self.features: list[str] = []
        self.period = max(1, _env_int("VLLM_LOCKSTEP_AB_PERIOD", 200))
        self.skip = max(0, _env_int("VLLM_LOCKSTEP_AB_SKIP", 4))
        self.report_steps = max(2, _env_int("VLLM_LOCKSTEP_AB_REPORT", 2000))
        fixed = os.environ.get("VLLM_LOCKSTEP_AB_FIXED", "").strip()
        self.fixed_arm: int | None = int(fixed) if fixed else None
        self.log_dir = os.environ.get("VLLM_LOCKSTEP_AB_LOG_DIR") or None
        self.arm_file = os.environ.get("VLLM_LOCKSTEP_AB_ARM_FILE") or None
        self.timing_only = os.environ.get("VLLM_LOCKSTEP_AB_TIMING", "") == "1"
        if os.environ.get("VLLM_LOCKSTEP_AB_AA", "") == "1":
            # A/A: arms alternate with identical code; =target also captures the
            # target model's FULL graphs per arm (validates that mechanism).
            self.register(
                "aa", target_graphs=os.environ.get("VLLM_LOCKSTEP_AB_AA_TARGET") == "1"
            )
        # Arm used before serving starts (warmup, profiling): the new path, so
        # its kernels and communicators are exercised at startup.
        self.arm = 1
        self._forced: int | None = None
        self.serving = False
        self.step = -1
        # (step, arm, num_tokens, cg_mode, start event)
        self._pending: list[tuple[int, int, int, int, torch.cuda.Event]] = []
        self._totals: dict[tuple[int, int, int], list[float]] = defaultdict(list)
        self._t_start = 0.0

    @property
    def enabled(self) -> bool:
        return bool(self.features)

    # Features inside the target model's forward set this (via
    # `register(..., target_graphs=True)`) so its FULL graphs are captured per arm.
    target_graphs_per_arm: bool = False

    def capture_per_arm(self, manager, capture_fn) -> None:
        """Run `capture_fn` (a CudaGraphManager capture) once per arm, keeping
        each arm's FULL graphs; PIECEWISE graphs are captured once, with arm 0."""
        from vllm.config.compilation import CUDAGraphMode

        saved = manager._capture_descs
        graphs_by_arm: dict[int, dict] = {}
        try:
            for arm in (0, 1):
                manager.graphs = {}
                manager._capture_descs = (
                    saved
                    if arm == 0
                    else {m: d for m, d in saved.items() if m == CUDAGraphMode.FULL}
                )
                with self.force_arm(arm):
                    capture_fn()
                graphs_by_arm[arm] = manager.graphs
        finally:
            manager._capture_descs = saved
        manager.ab_graphs_by_arm = graphs_by_arm
        self.select_graphs(manager)

    # Per-step FULL-graph arm chosen by a feature (`set_graph_policy`), or None.
    graph_arm_fn = None
    _graph_manager = None

    def select_graphs(self, manager) -> None:
        self._graph_manager = manager
        graphs_by_arm = getattr(manager, "ab_graphs_by_arm", None)
        if graphs_by_arm is not None:
            arm = self.current_arm()
            if self.graph_arm_fn is not None and self._forced is None:
                arm = self.graph_arm_fn()
            manager.graphs = graphs_by_arm[arm]

    def set_graph_policy(self, fn) -> None:
        """`fn() -> 0 | 1`: the target model's FULL-graph arm of the current step
        (model construction, before capture). Captures both arms' FULL graphs."""
        self.graph_arm_fn = fn
        self.target_graphs_per_arm = True

    def reselect_graphs(self) -> None:
        """After the policy decided this step (attention metadata build), before
        the replay. A no-op while an arm is forced (capture)."""
        if self._forced is None and self._graph_manager is not None:
            self.select_graphs(self._graph_manager)

    def register(self, feature: str, target_graphs: bool = False) -> None:
        if feature not in self.features:
            self.features.append(feature)
        if target_graphs:
            self.target_graphs_per_arm = True

    def current_arm(self) -> int:
        return self._forced if self._forced is not None else self.arm

    @contextmanager
    def force_arm(self, arm: int) -> Iterator[None]:
        """Pin the arm, e.g. while capturing one arm's CUDA graphs."""
        prev = self._forced
        self._forced = arm
        try:
            yield
        finally:
            self._forced = prev

    @property
    def recording(self) -> bool:
        return self.enabled or self.timing_only

    def start_serving(self) -> None:
        if not self.recording or self.serving:
            return
        if not self.enabled:
            # Timing only: no feature to switch, report everything as arm 0.
            self.arm = 0
            self.fixed_arm = 0
        self.serving = True
        self.step = -1
        self._t_start = time.time()
        if self.dp_rank == 0:
            logger.info(
                "[lockstep-ab] serving: features=%s period=%d skip=%d report=%d "
                "fixed=%s",
                ",".join(self.features) or "timing",
                self.period,
                self.skip,
                self.report_steps,
                self.fixed_arm,
            )

    def on_step(self, num_tokens: int, cg_mode: int) -> None:
        """Call once per forward, after the DP sync, on every DP rank."""
        if not self.recording or not self.serving or self._forced is not None:
            return
        self.step += 1
        if self.arm_file is not None:
            if cg_mode != 2:  # CUDAGraphMode.FULL: keep the arm through a request's decode steps
                try:
                    with open(self.arm_file) as f:
                        arm = int(f.read().strip() or "0")
                except (OSError, ValueError):
                    arm = self.arm
                if arm != self.arm:
                    logger.info("[lockstep-ab] arm file: arm %d -> %d at step %d", self.arm, arm, self.step)
                self.arm = arm
        elif self.fixed_arm is not None:
            self.arm = self.fixed_arm
        else:
            self.arm = (self.step // self.period) % 2
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self._pending.append((self.step, self.arm, num_tokens, cg_mode, event))
        if len(self._pending) > self.report_steps:
            self._flush()

    def _flush(self) -> None:
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        pending = self._pending
        with gpu_sync_allowed():
            pending[-1][4].synchronize()
        batch: dict[tuple[int, int, int], list[float]] = defaultdict(list)
        for cur, nxt in zip(pending[:-1], pending[1:]):
            step, arm, num_tokens, cg_mode, ev = cur
            if self.fixed_arm is None and step % self.period < self.skip:
                continue
            batch[(arm, num_tokens, cg_mode)].append(ev.elapsed_time(nxt[4]))
        # The last step's period ends at the next report's first event.
        self._pending = pending[-1:]
        for key, values in batch.items():
            self._totals[key].extend(values)
        self._report(batch)

    def _summary(
        self, data: dict[tuple[int, int, int], list[float]]
    ) -> list[dict[str, float | int]]:
        rows = []
        for (arm, num_tokens, cg_mode), values in sorted(data.items()):
            v = np.asarray(values)
            rows.append(
                dict(
                    arm=arm,
                    num_tokens=num_tokens,
                    cg_mode=cg_mode,
                    n=int(v.size),
                    mean=float(v.mean()),
                    p10=float(np.percentile(v, 10)),
                    p50=float(np.percentile(v, 50)),
                    p90=float(np.percentile(v, 90)),
                )
            )
        return rows

    def _report(self, batch: dict[tuple[int, int, int], list[float]]) -> None:
        cumulative = self._summary(self._totals)
        if self.log_dir:
            try:
                os.makedirs(self.log_dir, exist_ok=True)
                path = os.path.join(self.log_dir, f"ab_dp{self.dp_rank}.jsonl")
                with open(path, "a") as f:
                    f.write(
                        json.dumps(
                            dict(
                                time=time.time(),
                                step=self.step,
                                features=self.features,
                                period=self.period,
                                batch=self._summary(batch),
                                cumulative=cumulative,
                            )
                        )
                        + "\n"
                    )
            except OSError as e:
                logger.warning("[lockstep-ab] cannot write log: %s", e)
        if self.dp_rank != 0:
            return
        # One line per (num_tokens, cg_mode) seen in both arms, by step count.
        by_shape: dict[tuple[int, int], dict[int, dict]] = defaultdict(dict)
        for row in cumulative:
            by_shape[(row["num_tokens"], row["cg_mode"])][row["arm"]] = row
        shapes = sorted(
            by_shape.items(),
            key=lambda kv: -sum(r["n"] for r in kv[1].values()),
        )
        for (num_tokens, cg_mode), arms in shapes[:3]:
            parts = [
                f"arm{arm} n={r['n']} p50={r['p50']:.3f} mean={r['mean']:.3f} "
                f"p90={r['p90']:.3f}"
                for arm, r in sorted(arms.items())
            ]
            delta = ""
            if 0 in arms and 1 in arms:
                d = arms[1]["p50"] - arms[0]["p50"]
                delta = f" | p50 delta arm1-arm0 {d:+.3f} ms ({d / arms[0]['p50']:+.2%})"
            logger.info(
                "[lockstep-ab] %s step=%d tokens=%d cg=%d | %s%s",
                ",".join(self.features) or "timing",
                self.step,
                num_tokens,
                cg_mode,
                " | ".join(parts),
                delta,
            )


# The model runner's instance, for code without a runner reference (drafters).
_INSTANCE: LockstepAB | None = None


def set_lockstep_ab(instance: LockstepAB) -> None:
    global _INSTANCE
    _INSTANCE = instance


def get_lockstep_ab() -> LockstepAB | None:
    return _INSTANCE
