# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lend staging: schedules one worker's lend jobs through its host staging rows.

A lend job moves remote (lent) chunks in two hops through staging rows of the
worker's pinned host region (see cpu/lend.py): a load READs lender rows into
staging rows, then copies them to the GPU; a store copies GPU blocks into
staging rows, then WRITEs them to the lender. A row is held through both hops.

The pool is small next to the restore bursts it has to carry (24 GiB per worker
on the officials, jobs of up to ~1.5M tokens), and a job that found too few free
rows used to fail at once: a failed load recomputed its whole prefix, a failed
store dropped its chunks. Here no job fails for want of rows:

- A job's remote chunks move in pieces of at most ``piece_rows`` rows. A piece
  takes its rows when it starts and returns them when its second hop is done,
  so a job never needs more rows than the pool holds and a waiting job holds no
  rows (no partial allocation that could block others).
- Loads wait in one FIFO queue and start piece by piece as rows free up. Only a
  stuck pipeline fails them: when no piece of any job has started or finished a
  hop for ``load_wait_s`` (e.g. a dead lender), the queued loads fail and the
  scheduler's ``kv_load_failure_policy`` recomputes them. A long queue that
  moves is never cut short: restoring through it is still ~30x faster than
  recomputing.
- Stores (exclusive-tier demotions) must copy their GPU blocks before the step's
  kernels reuse them, so they cannot queue, and any wait for rows delays that
  step (on the host or on the device alike). They take rows ahead of queued
  loads (loads leave ``store_reserve_rows``, half the pool by default, free for
  them) and, when still short, the worker thread waits up to ``store_wait_s``
  while in-flight pieces free rows (polling every 0.2 ms), streaming the store
  through the rows piece by piece; past the bound the store is dropped (a later
  miss).
- A transfer still running after ``rdma_timeout_s`` fails its job, and its
  staging rows are quarantined (never reused): a late DMA could still land in
  them.

- A *prefetch* (glm53/prestore) is a load's NIXL hop alone: lender rows ->
  staging rows, started one engine step before the load runs, so that the load
  can copy them to the GPU inside the step that computes its request (a
  same-step load, stream-ordered). Its rows are held from the READ until the
  caller frees them (once the consuming copy is done) or releases the prefetch.
  Prefetches take rows like loads (the store reserve stays free) and start
  ahead of queued loads.

The class is device-agnostic: the worker supplies the copy hop
(``issue_copy``), the NIXL hop (``issue_rdma``) and their completions
(``poll_copies``, ``poll_rdma``). Everything runs on the worker's thread.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vllm.logger import init_logger

logger = init_logger(__name__)

# Phases of a piece.
_COPY = 0  # copy hop (GPU <-> staging rows or local chunks) in flight
_RDMA = 1  # NIXL hop (staging rows <-> lender rows) in flight
_STAGED = 2  # prefetch piece: READ done, rows hold the data until freed


@dataclass
class LendStagingConfig:
    """``kv_connector_extra_config["lend"]`` keys (all optional)."""

    # Largest piece of a job's remote chunks moved at once (rows).
    piece_rows: int = 2048
    # A piece smaller than this starts only if it is the job's last one.
    min_piece_rows: int = 256
    # Rows loads leave free for stores; None = half of the pool.
    store_reserve_rows: int | None = None
    # Queued loads fail (and recompute) once no piece anywhere has moved for
    # this long.
    load_wait_s: float = 30.0
    # A store that cannot get rows for this long is dropped (a later miss).
    store_wait_s: float = 2.0
    # A NIXL transfer running longer than this fails its job.
    rdma_timeout_s: float = 120.0
    # Seconds between the INFO summary lines (0: off).
    log_interval_s: float = 30.0

    @classmethod
    def from_lend_config(cls, raw: Any) -> LendStagingConfig:
        cfg = cls()
        if not isinstance(raw, dict):
            return cfg
        for name, cast in (
            ("piece_rows", int),
            ("min_piece_rows", int),
            ("store_reserve_rows", int),
            ("load_wait_s", float),
            ("store_wait_s", float),
            ("rdma_timeout_s", float),
            ("log_interval_s", float),
        ):
            if raw.get(name) is not None:
                setattr(cfg, name, cast(raw[name]))
        return cfg


@dataclass(eq=False)
class _Job:
    job_id: int
    store: bool
    ctx: Any
    ids: np.ndarray  # chunk ids of the job (local ids, and remote ids >= base)
    remote_pos: np.ndarray  # positions (into ids) of the remote chunks
    t0: float
    next_remote: int = 0  # remote_pos[:next_remote] have started
    live: int = 0  # pieces in flight
    ok: bool = True
    abandoned: bool = False  # no further piece will start
    nbytes: int = 0
    t_progress: float = 0.0  # last time a piece started (or t0)
    t_first: float | None = None  # first remote piece started
    pids: list[int] = field(default_factory=list)
    # Prefetch (READ hop only): pieces whose READ is done hold their rows here
    # until free_prefetch / release_prefetch.
    prefetch: bool = False
    staged: list = field(default_factory=list)
    # A released prefetch frees each in-flight piece's rows when its READ ends.
    released: bool = False

    @property
    def remaining(self) -> int:
        return len(self.remote_pos) - self.next_remote


@dataclass(eq=False)
class _Piece:
    pid: int
    job: _Job
    positions: np.ndarray
    rows: np.ndarray | None  # staging rows (0-based), None for local chunks
    phase: int


class LendStaging:
    """Staging rows, FIFO load queue and per-piece two-hop state machine."""

    def __init__(
        self,
        num_rows: int,
        staging_chunk_base: int,
        config: LendStagingConfig,
        issue_copy: Callable[[int, Any, np.ndarray, np.ndarray], bool],
        issue_rdma: Callable[[int, bool, np.ndarray, np.ndarray], None],
        poll_copies: Callable[[], Iterable[tuple[int, bool, int]]],
        poll_rdma: Callable[[float], Iterable[tuple[int, bool, bool]]],
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        name: str = "lend",
    ):
        """issue_copy(pid, ctx, positions, chunk_ids) starts the copy hop of the
        job positions between the GPU and the given chunk ids (local chunks, or
        staging rows as chunk ids base + row); False means it did not start.
        issue_rdma(pid, is_store, staging_rows, remote_rows) starts the NIXL hop.
        poll_copies() yields (pid, ok, bytes) of finished copies of pieces;
        poll_rdma(timeout_s) yields (pid, ok, timed_out) of finished NIXL hops."""
        assert num_rows > 0
        self.num_rows = num_rows
        self.base = staging_chunk_base
        self.cfg = config
        reserve = (
            num_rows // 2
            if config.store_reserve_rows is None
            else config.store_reserve_rows
        )
        self.reserve = max(0, min(reserve, num_rows - 1))
        self.piece_rows = max(1, min(config.piece_rows, num_rows - self.reserve))
        self.min_piece_rows = max(1, min(config.min_piece_rows, self.piece_rows))
        self._issue_copy = issue_copy
        self._issue_rdma = issue_rdma
        self._poll_copies = poll_copies
        self._poll_rdma = poll_rdma
        self._clock = clock
        self._sleep = sleep
        self._name = name
        # Free staging rows, taken from the end.
        self.free: list[int] = list(range(num_rows - 1, -1, -1))
        self.quarantined = 0
        self.jobs: dict[int, _Job] = {}
        self.pieces: dict[int, _Piece] = {}
        self.queue: deque[_Job] = deque()
        # Prefetches (own id space), and their FIFO queue, admitted before loads.
        self.prefetches: dict[int, _Job] = {}
        self.pf_queue: deque[_Job] = deque()
        self._pf_waits: list[float] = []
        self._pf_consume_waits: list[float] = []
        # (job_id, success, bytes, seconds) of finished jobs, in finish order.
        self.results: list[tuple[int, bool, int, float]] = []
        self._next_pid = -1
        # Last time a piece started or finished a hop (any job).
        self._t_moved = clock()
        self._stats: dict[str, float] = {}
        self._load_waits: list[float] = []
        self._log_t = clock()
        self._reset_stats()

    # ------------------------------------------------------------------
    # Jobs
    # ------------------------------------------------------------------

    def submit_load(self, job_id: int, ctx: Any, ids: np.ndarray, remote: np.ndarray):
        """A load (lender -> GPU). Its local chunks copy now; its remote chunks
        join the FIFO queue and start piece by piece as rows free up."""
        job = self._new_job(job_id, False, ctx, ids, remote)
        self._start_local(job, np.flatnonzero(~remote))
        self._stats["loads"] += 1
        self._stats["load_rows"] += len(job.remote_pos)
        if job.remaining and not job.abandoned:
            self.queue.append(job)
            self._admit_loads()
        self._maybe_finish(job)

    def submit_store(self, job_id: int, ctx: Any, ids: np.ndarray, remote: np.ndarray):
        """A store (GPU -> lender). Every copy hop starts before this returns
        (the GPU blocks may be reused right after); when rows are short the host
        waits up to store_wait_s, else the store is dropped."""
        job = self._new_job(job_id, True, ctx, ids, remote)
        self._start_local(job, np.flatnonzero(~remote))
        self._stats["stores"] += 1
        self._stats["store_rows"] += len(job.remote_pos)
        if not self._admit_store(job):
            t_wait = self._clock()
            deadline = t_wait + self.cfg.store_wait_s
            self._stats["store_waits"] += 1
            while True:
                if not job.ok:
                    break
                if self._clock() >= deadline:
                    logger.warning(
                        "lend: job %d needs %d staging rows, %d free; failing it "
                        "(store, after %.0f ms)",
                        job_id,
                        job.remaining,
                        len(self.free),
                        (self._clock() - t_wait) * 1e3,
                    )
                    self._stats["store_drops"] += 1
                    self._fail(job)
                    break
                self._sleep(0.0002)
                self._progress(admit_loads=False)
                if self._admit_store(job):
                    break
            waited = self._clock() - t_wait
            self._stats["store_wait_s"] += waited
            self._stats["store_wait_max_s"] = max(
                self._stats["store_wait_max_s"], waited
            )
        self._maybe_finish(job)

    def progress(self) -> None:
        """Advance every job (call once per engine step, or more often)."""
        self._progress(admit_loads=True)
        self._maybe_log()

    # ------------------------------------------------------------------
    # Prefetch (glm53/prestore): the READ hop of a load, one step early
    # ------------------------------------------------------------------

    def submit_prefetch(self, pf_id: int, remote_ids: np.ndarray) -> None:
        """READ the remote chunks remote_ids (chunk ids >= base) into staging
        rows and hold them. Queued ahead of loads; never fails for want of
        rows (it waits); a failed or timed-out READ fails the prefetch, which
        consume_prefetch then reports."""
        assert pf_id not in self.prefetches, f"lend: prefetch {pf_id} exists"
        ids = np.asarray(remote_ids, dtype=np.int64)
        assert (ids >= self.base).all(), "lend: a prefetch takes remote chunks"
        now = self._clock()
        job = _Job(
            job_id=pf_id,
            store=False,
            ctx=None,
            ids=ids,
            remote_pos=np.arange(len(ids), dtype=np.int64),
            t0=now,
            t_progress=now,
            prefetch=True,
        )
        self.prefetches[pf_id] = job
        self._stats["prefetches"] += 1
        self._stats["prefetch_rows"] += len(ids)
        if job.remaining:
            self.pf_queue.append(job)
            self._admit_loads()

    def prefetch_ready(self, pf_id: int) -> bool:
        """Whether every READ of the prefetch has ended (staged or failed)."""
        job = self.prefetches.get(pf_id)
        return job is None or (job.remaining == 0 and job.live == 0) or not job.ok

    def consume_prefetch(
        self, pf_id: int, timeout_s: float
    ) -> dict[int, int] | None:
        """Wait (driving progress) until every READ of the prefetch is done,
        then return {remote chunk id: staging chunk id (base + row)}. The rows
        stay held until free_prefetch(). None if the prefetch is unknown,
        failed, or still not staged after timeout_s (it is then released)."""
        job = self.prefetches.get(pf_id)
        if job is None:
            return None
        t_wait = self._clock()
        deadline = t_wait + timeout_s
        while job.ok and (job.remaining > 0 or job.live > 0):
            if self._clock() > deadline:
                logger.error(
                    "lend: prefetch %d (%d rows) not staged after %.1f s "
                    "(%d rows free, %d prefetches queued)",
                    pf_id,
                    len(job.ids),
                    self._clock() - t_wait,
                    len(self.free),
                    len(self.pf_queue),
                )
                self.release_prefetch(pf_id)
                return None
            self._progress(admit_loads=True)
            if job.ok and (job.remaining > 0 or job.live > 0):
                self._sleep(0.0002)
        waited = self._clock() - t_wait
        self._pf_consume_waits.append(waited)
        if not job.ok:
            self._stats["prefetches_failed"] += 1
            self.release_prefetch(pf_id)
            return None
        out: dict[int, int] = {}
        for piece in job.staged:
            assert piece.rows is not None
            for chunk_id, row in zip(
                job.ids[piece.positions].tolist(), piece.rows.tolist()
            ):
                out[chunk_id] = self.base + row
        assert len(out) == len(job.ids), "lend: prefetch staged a partial set"
        return out

    def free_prefetch(self, pf_id: int) -> None:
        """Return a consumed prefetch's rows (its copy to the GPU is done)."""
        job = self.prefetches.pop(pf_id, None)
        if job is None:
            return
        assert job.live == 0, "lend: freeing a prefetch with READs in flight"
        for piece in job.staged:
            if piece.rows is not None:
                self.free.extend(piece.rows.tolist())
        job.staged.clear()
        self._stats["prefetches_done"] += 1

    def release_prefetch(self, pf_id: int) -> None:
        """Drop an unconsumed prefetch: queued pieces never start, staged rows
        are freed now, in-flight READs free theirs when they end."""
        job = self.prefetches.get(pf_id)
        if job is None:
            return
        job.released = True
        job.abandoned = True
        if job in self.pf_queue:
            self.pf_queue = deque(j for j in self.pf_queue if j is not job)
        for piece in job.staged:
            if piece.rows is not None:
                self.free.extend(piece.rows.tolist())
        job.staged.clear()
        if job.live == 0:
            del self.prefetches[pf_id]
        self._stats["prefetches_released"] += 1

    def take_results(self) -> list[tuple[int, bool, int, float]]:
        out, self.results = self.results, []
        return out

    def has_job(self, job_id: int) -> bool:
        return job_id in self.jobs

    def copy_pids(self, job_id: int) -> list[int]:
        """Piece ids of the job's copy hops started so far."""
        job = self.jobs.get(job_id)
        return list(job.pids) if job is not None else []

    def blocks_caller(self, job_id: int) -> bool:
        """Whether wait(job_id) must keep waiting: a store until each of its
        copy hops is done (its data is then on the host), a load until done."""
        job = self.jobs.get(job_id)
        if job is None:
            return False
        if not job.store:
            return True
        if job.remaining and not job.abandoned:
            return True
        pieces = self.pieces
        return any(p in pieces and pieces[p].phase == _COPY for p in job.pids)

    def wait(self, job_ids: Iterable[int], timeout_s: float = 120.0) -> bool:
        """Drive progress until no job of job_ids blocks the caller; False on
        timeout."""
        ids = [j for j in job_ids if j in self.jobs]
        deadline = self._clock() + timeout_s
        while any(self.blocks_caller(j) for j in ids):
            if self._clock() > deadline:
                return False
            self._progress(admit_loads=True)
            if any(self.blocks_caller(j) for j in ids):
                self._sleep(0.0005)
        return True

    @property
    def num_free(self) -> int:
        return len(self.free)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _new_job(
        self, job_id: int, store: bool, ctx: Any, ids: np.ndarray, remote: np.ndarray
    ) -> _Job:
        assert job_id not in self.jobs, f"lend: job {job_id} already in flight"
        now = self._clock()
        job = _Job(
            job_id=job_id,
            store=store,
            ctx=ctx,
            ids=np.asarray(ids, dtype=np.int64),
            remote_pos=np.flatnonzero(remote),
            t0=now,
            t_progress=now,
        )
        self.jobs[job_id] = job
        return job

    @staticmethod
    def _fail(job: _Job) -> None:
        """The job will report failure: no further piece of it starts."""
        job.ok = False
        job.abandoned = True

    def _new_pid(self) -> int:
        pid = self._next_pid
        self._next_pid -= 1
        return pid

    def _start_local(self, job: _Job, positions: np.ndarray) -> None:
        if len(positions) == 0:
            return
        pid = self._new_pid()
        piece = _Piece(pid, job, positions, None, _COPY)
        self.pieces[pid] = piece
        job.live += 1
        job.pids.append(pid)
        if not self._copy(piece, job.ids[positions]):
            self._fail(job)
            self._end_piece(piece, release=True)

    def _take_rows(self, k: int) -> np.ndarray:
        rows = np.asarray(self.free[-k:], dtype=np.int64)
        del self.free[-k:]
        self._stats["free_min"] = min(self._stats["free_min"], len(self.free))
        return rows

    def _start_remote(self, job: _Job, k: int) -> None:
        """Start the next k remote chunks of job as one piece."""
        positions = job.remote_pos[job.next_remote : job.next_remote + k]
        job.next_remote += k
        now = self._clock()
        if job.t_first is None:
            job.t_first = now
            if job.prefetch:
                self._pf_waits.append(now - job.t0)
            elif not job.store:
                self._load_waits.append(now - job.t0)
        job.t_progress = now
        self._t_moved = now
        rows = self._take_rows(k)
        pid = self._new_pid()
        piece = _Piece(pid, job, positions, rows, _COPY if job.store else _RDMA)
        self.pieces[pid] = piece
        job.live += 1
        job.pids.append(pid)
        if job.store:
            if not self._copy(piece, rows + self.base):
                self._fail(job)
                self._end_piece(piece, release=True)
        else:
            self._rdma(piece)

    def _copy(self, piece: _Piece, chunk_ids: np.ndarray) -> bool:
        try:
            return bool(
                self._issue_copy(piece.pid, piece.job.ctx, piece.positions, chunk_ids)
            )
        except Exception:
            logger.exception("lend: copy hop of job %d failed", piece.job.job_id)
            return False

    def _rdma(self, piece: _Piece) -> None:
        job = piece.job
        assert piece.rows is not None
        remote_rows = job.ids[piece.positions] - self.base
        piece.phase = _RDMA
        try:
            self._issue_rdma(piece.pid, job.store, piece.rows, remote_rows)
        except Exception:
            # The transport reports submit errors through poll; anything that
            # escapes it started nothing.
            logger.exception("lend: NIXL hop of job %d failed", job.job_id)
            self._fail(job)
            self._end_piece(piece, release=True)

    def _admit_store(self, job: _Job) -> bool:
        """Start pieces of a store while rows are free (stores may use the
        reserve). True once every piece has started (or the job failed)."""
        while job.remaining > 0:
            if job.abandoned:
                return True
            want = min(job.remaining, self.piece_rows)
            avail = len(self.free)
            if avail < min(want, self.min_piece_rows):
                return False
            self._start_remote(job, min(want, avail))
        return True

    def _admit_loads(self) -> None:
        """Start prefetch, then load pieces in FIFO order while rows (beyond the
        reserve) are free. A piece takes min(free, piece_rows) rows, at least
        min_piece_rows unless it is the job's last."""
        for queue in (self.pf_queue, self.queue):
            while queue:
                job = queue[0]
                if job.abandoned or job.remaining == 0:
                    queue.popleft()
                    self._maybe_finish(job)
                    continue
                want = min(job.remaining, self.piece_rows)
                avail = len(self.free) - self.reserve
                if avail < min(want, self.min_piece_rows):
                    return
                self._start_remote(job, min(want, avail))
                if job.remaining == 0:
                    queue.popleft()
                    self._maybe_finish(job)

    def _expire_loads(self, now: float) -> None:
        if not self.queue:
            return
        stalled = now - self._t_moved
        if stalled <= self.cfg.load_wait_s:
            return
        expired = False
        for job in self.queue:
            if job.abandoned or now - job.t_progress <= self.cfg.load_wait_s:
                continue
            logger.warning(
                "lend: job %d needs %d staging rows, %d free; failing it "
                "(load; no lend transfer has moved for %.1f s)",
                job.job_id,
                job.remaining,
                len(self.free),
                stalled,
            )
            self._stats["load_timeouts"] += 1
            self._fail(job)
            expired = True
        if expired:
            kept = deque()
            for job in self.queue:
                if job.abandoned:
                    self._maybe_finish(job)
                else:
                    kept.append(job)
            self.queue = kept

    def _progress(self, admit_loads: bool) -> None:
        for pid, ok, nbytes in self._poll_copies():
            self._on_copy(pid, ok, nbytes)
        for pid, ok, timed_out in self._poll_rdma(self.cfg.rdma_timeout_s):
            self._on_rdma(pid, ok, timed_out)
        self._expire_loads(self._clock())
        if admit_loads:
            self._admit_loads()

    def _on_copy(self, pid: int, ok: bool, nbytes: int) -> None:
        piece = self.pieces.get(pid)
        if piece is None:
            return
        self._t_moved = self._clock()
        job = piece.job
        if ok:
            job.nbytes += nbytes
        else:
            self._fail(job)
        if piece.rows is None or not job.store:
            # A local copy, or a load piece's last hop.
            self._end_piece(piece, release=True)
        elif ok and job.ok:
            self._rdma(piece)
        else:
            # Nothing reads these rows any more: the store is not kept.
            self._end_piece(piece, release=True)

    def _on_rdma(self, pid: int, ok: bool, timed_out: bool) -> None:
        piece = self.pieces.get(pid)
        if piece is None:
            return
        job = piece.job
        if not timed_out:
            self._t_moved = self._clock()
        if timed_out:
            self._stats["rdma_timeouts"] += 1
            self._fail(job)
            assert piece.rows is not None
            self.quarantined += len(piece.rows)
            logger.error(
                "lend: NIXL %s of job %d (%d rows) timed out; quarantining its "
                "staging rows (%d quarantined in all)",
                "WRITE" if job.store else "READ",
                job.job_id,
                len(piece.rows),
                self.quarantined,
            )
            self._end_piece(piece, release=False)
            if job.prefetch and job.released and job.live == 0:
                self.prefetches.pop(job.job_id, None)
            return
        if not ok:
            self._fail(job)
        if job.prefetch:
            # The READ hop is the whole prefetch: hold the rows (staged) until
            # the consuming copy is done, unless the prefetch failed or was
            # released meanwhile.
            if job.ok and not job.released:
                del self.pieces[piece.pid]
                piece.phase = _STAGED
                job.staged.append(piece)
                job.live -= 1
            else:
                self._end_piece(piece, release=True)
            if job.released and job.live == 0:
                self.prefetches.pop(job.job_id, None)
            return
        if job.store or not job.ok:
            self._end_piece(piece, release=True)
            return
        piece.phase = _COPY
        assert piece.rows is not None
        if not self._copy(piece, piece.rows + self.base):
            self._fail(job)
            self._end_piece(piece, release=True)

    def _end_piece(self, piece: _Piece, release: bool) -> None:
        del self.pieces[piece.pid]
        if release and piece.rows is not None:
            self.free.extend(piece.rows.tolist())
        job = piece.job
        job.live -= 1
        self._maybe_finish(job)

    def _maybe_finish(self, job: _Job) -> None:
        if job.live > 0 or self.jobs.get(job.job_id) is not job:
            return
        if job.remaining > 0 and not job.abandoned:
            return
        del self.jobs[job.job_id]
        now = self._clock()
        self.results.append((job.job_id, job.ok, job.nbytes, now - job.t0))
        kind = "store" if job.store else "load"
        if job.ok:
            self._stats[kind + "s_done"] += 1
        else:
            self._stats[kind + "s_failed"] += 1

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def _reset_stats(self) -> None:
        for k in (
            "loads",
            "load_rows",
            "loads_done",
            "loads_failed",
            "load_timeouts",
            "stores",
            "store_rows",
            "stores_done",
            "stores_failed",
            "store_waits",
            "store_wait_s",
            "store_wait_max_s",
            "store_drops",
            "rdma_timeouts",
            "prefetches",
            "prefetch_rows",
            "prefetches_done",
            "prefetches_failed",
            "prefetches_released",
        ):
            self._stats[k] = 0
        self._stats["free_min"] = len(self.free)
        self._load_waits = []
        self._pf_waits = []
        self._pf_consume_waits = []

    def stats(self) -> dict[str, float]:
        out = dict(self._stats)
        waits = sorted(self._load_waits)
        out["load_wait_p50_s"] = waits[len(waits) // 2] if waits else 0.0
        out["load_wait_max_s"] = waits[-1] if waits else 0.0
        pf = sorted(self._pf_waits)
        out["pf_wait_p50_s"] = pf[len(pf) // 2] if pf else 0.0
        out["pf_wait_max_s"] = pf[-1] if pf else 0.0
        cw = sorted(self._pf_consume_waits)
        out["pf_consume_n"] = len(cw)
        out["pf_consume_late"] = sum(1 for w in cw if w > 0.001)
        out["pf_consume_max_s"] = cw[-1] if cw else 0.0
        out["pf_held"] = len(self.prefetches)
        out["queued"] = len(self.queue)
        out["free"] = len(self.free)
        out["quarantined"] = self.quarantined
        return out

    def _maybe_log(self) -> None:
        interval = self.cfg.log_interval_s
        if interval <= 0:
            return
        now = self._clock()
        if now - self._log_t < interval:
            return
        s = self.stats()
        if s["loads"] or s["stores"] or s["queued"] or self.jobs or s["prefetches"]:
            oldest = (now - self.queue[0].t0) if self.queue else 0.0
            logger.info(
                "%s staging (%.0f s): loads %d (%d rows) done %d failed %d "
                "(timeouts %d), wait to start p50 %.0f ms max %.0f ms, queued %d "
                "(oldest %.1f s); stores %d (%d rows) done %d failed %d, host "
                "waits %d (%.0f ms total, max %.0f ms), dropped %d; rows free min "
                "%d now %d of %d, quarantined %d, NIXL timeouts %d",
                self._name,
                now - self._log_t,
                s["loads"],
                s["load_rows"],
                s["loads_done"],
                s["loads_failed"],
                s["load_timeouts"],
                s["load_wait_p50_s"] * 1e3,
                s["load_wait_max_s"] * 1e3,
                s["queued"],
                oldest,
                s["stores"],
                s["store_rows"],
                s["stores_done"],
                s["stores_failed"],
                s["store_waits"],
                s["store_wait_s"] * 1e3,
                s["store_wait_max_s"] * 1e3,
                s["store_drops"],
                s["free_min"],
                s["free"],
                self.num_rows,
                self.quarantined,
                s["rdma_timeouts"],
            )
            if s["prefetches"] or s["pf_held"]:
                logger.info(
                    "%s prefetch (%.0f s): %d (%d rows), consumed %d (%d waited, max "
                    "%.0f ms), released %d, failed %d; wait to start p50 %.0f ms max "
                    "%.0f ms; held now %d",
                    self._name,
                    now - self._log_t,
                    s["prefetches"],
                    s["prefetch_rows"],
                    s["prefetches_done"],
                    s["pf_consume_late"],
                    s["pf_consume_max_s"] * 1e3,
                    s["prefetches_released"],
                    s["prefetches_failed"],
                    s["pf_wait_p50_s"] * 1e3,
                    s["pf_wait_max_s"] * 1e3,
                    s["pf_held"],
                )
        self._log_t = now
        self._reset_stats()
