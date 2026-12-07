# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LendStaging (lend's staging-row scheduler) against a content-tracking fake of
the copy engine and NIXL: no job fails for want of rows, no row is used by two
transfers at once, every job reports once, and nothing hangs."""

import random

import numpy as np
import pytest

from vllm.v1.kv_offload.base import DevicePointers
from vllm.v1.kv_offload.cpu.lend_staging import LendStaging, LendStagingConfig
from vllm.v1.kv_offload.pointer_utils import slice_device_pointers

BASE = 10**7  # chunk id of staging row 0 (= number of local chunks)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


class FakeEngine:
    """Copy engine + NIXL with random latencies, optional failures and hangs.

    Content model: gpu[b], local[c], staging[r] and lender[r] hold values. A hop
    reads its source and writes its destination when it completes, so a row
    reused while a hop is in flight shows up as wrong content."""

    def __init__(
        self,
        clock: FakeClock,
        rng: random.Random,
        num_rows: int,
        p_fail: float = 0.0,
        p_hang: float = 0.0,
        max_latency: float = 0.05,
    ):
        self.clock = clock
        self.rng = rng
        self.p_fail = p_fail
        self.p_hang = p_hang
        self.max_latency = max_latency
        self.copies: dict[int, tuple] = {}
        self.rdmas: dict[int, tuple] = {}
        self.gpu: dict[int, int] = {}
        self.local: dict[int, int] = {}
        self.lender: dict[int, int] = {}
        self.staging = [None] * num_rows
        # staging row -> pid of the hop using it (detects overlaps at issue)
        self.row_busy: dict[int, int] = {}
        self.copies_issued = 0
        self.rdmas_issued = 0

    # -- callbacks -------------------------------------------------------
    def issue_copy(self, pid, ctx, positions, chunk_ids) -> bool:
        is_store, gpu_blocks = ctx
        blocks = [gpu_blocks[p] for p in positions]
        for c in chunk_ids:
            if c >= BASE:
                r = int(c) - BASE
                assert self.row_busy.get(r) in (None, pid), (
                    f"row {r} in use by {self.row_busy.get(r)} and {pid}"
                )
                self.row_busy[r] = pid
        done = self.clock() + self.rng.uniform(0, self.max_latency / 5)
        ok = self.rng.random() >= self.p_fail
        self.copies[pid] = (done, ok, is_store, blocks, list(map(int, chunk_ids)))
        self.copies_issued += 1
        return True

    def issue_rdma(self, pid, is_store, rows, remote_rows) -> None:
        for r in rows:
            assert self.row_busy.get(int(r)) in (None, pid)
            self.row_busy[int(r)] = pid
        hang = self.rng.random() < self.p_hang
        done = float("inf") if hang else self.clock() + self.rng.uniform(
            0, self.max_latency
        )
        ok = self.rng.random() >= self.p_fail
        self.rdmas[pid] = (
            done,
            ok,
            is_store,
            list(map(int, rows)),
            list(map(int, remote_rows)),
            self.clock(),
        )
        self.rdmas_issued += 1

    def poll_copies(self):
        out = []
        now = self.clock()
        for pid, (done, ok, is_store, blocks, chunks) in list(self.copies.items()):
            if done > now:
                continue
            del self.copies[pid]
            if ok:
                for b, c in zip(blocks, chunks):
                    if is_store:
                        val = self.gpu.get(b)
                        if c >= BASE:
                            self.staging[c - BASE] = val
                        else:
                            self.local[c] = val
                    else:
                        val = (
                            self.staging[c - BASE] if c >= BASE else self.local.get(c)
                        )
                        self.gpu[b] = val
            for c in chunks:
                if c >= BASE and self.row_busy.get(c - BASE) == pid:
                    del self.row_busy[c - BASE]
            out.append((pid, ok, 100 * len(blocks)))
        return out

    def poll_rdma(self, timeout_s):
        out = []
        now = self.clock()
        for pid, (done, ok, is_store, rows, rrows, t0) in list(self.rdmas.items()):
            timed_out = done > now and now - t0 > timeout_s
            if done > now and not timed_out:
                continue
            del self.rdmas[pid]
            if timed_out:
                # Rows stay busy (a late DMA could land): never released.
                out.append((pid, False, True))
                continue
            if ok:
                for r, rr in zip(rows, rrows):
                    if is_store:
                        self.lender[rr] = self.staging[r]
                    else:
                        self.staging[r] = self.lender.get(rr)
            for r in rows:
                if self.row_busy.get(r) == pid:
                    del self.row_busy[r]
            out.append((pid, ok, False))
        return out


def make(num_rows=64, cfg=None, seed=0, **engine_kw):
    clock = FakeClock()
    rng = random.Random(seed)
    eng = FakeEngine(clock, rng, num_rows, **engine_kw)
    st = LendStaging(
        num_rows=num_rows,
        staging_chunk_base=BASE,
        config=cfg or LendStagingConfig(log_interval_s=0),
        issue_copy=eng.issue_copy,
        issue_rdma=eng.issue_rdma,
        poll_copies=eng.poll_copies,
        poll_rdma=eng.poll_rdma,
        clock=clock,
        sleep=clock.sleep,
    )
    return st, eng, clock


def check_rows(st: LendStaging) -> None:
    """Every staging row is free, held by exactly one live piece, or
    quarantined."""
    held = [int(r) for p in st.pieces.values() if p.rows is not None for r in p.rows]
    # glm53/prestore: staged prefetch pieces hold their rows outside st.pieces.
    held += [
        int(r)
        for job in st.prefetches.values()
        for p in job.staged
        if p.rows is not None
        for r in p.rows
    ]
    free = list(st.free)
    assert len(set(free)) == len(free)
    assert not set(free) & set(held)
    assert len(set(held)) == len(held)
    assert len(free) + len(held) + st.quarantined == st.num_rows


def run_until_idle(st, clock, step=0.01, max_steps=100000):
    for _ in range(max_steps):
        if not st.jobs:
            return
        clock.t += step
        st.progress()
        check_rows(st)
    raise AssertionError(f"hang: {len(st.jobs)} jobs left")


def remote_ids(n, start=0):
    return np.arange(BASE + start, BASE + start + n, dtype=np.int64)


def test_slice_device_pointers_multi_group():
    # 2 groups: 3 blocks x 2 refs, then 4 blocks x 1 ref.
    ptrs = np.array([10, 11, 12, 20, 21, 22, 30, 31, 32, 33], dtype=np.uint64)
    dp = DevicePointers(
        ptrs=ptrs,
        sizes=ptrs * 2,
        group_block_counts=(3, 4),
        group_data_ref_counts=(2, 1),
        block_indices=(5, 7),
    )
    out = slice_device_pointers(dp, np.array([1, 2, 4, 6]))
    assert out.group_block_counts == (2, 2)
    assert out.group_data_ref_counts == (2, 1)
    assert out.ptrs.tolist() == [11, 12, 21, 22, 31, 33]
    assert out.sizes.tolist() == [22, 24, 42, 44, 62, 66]
    out = slice_device_pointers(dp, np.array([3]))
    assert out.group_block_counts == (0, 1)
    assert out.ptrs.tolist() == [30]


def test_load_larger_than_pool_completes():
    """A load needing 10x the pool's rows waits and streams instead of failing
    (it used to fail at submit with 'needs N staging rows, M free')."""
    st, eng, clock = make(num_rows=64)
    n = 640
    ids = remote_ids(n)
    for i in range(n):
        eng.lender[i] = ("v", i)
    st.submit_load(7, (False, list(range(n))), ids, ids >= BASE)
    run_until_idle(st, clock)
    assert st.take_results() == [(7, True, 100 * n, pytest.approx(clock.t, abs=1))]
    assert all(eng.gpu[b] == ("v", b) for b in range(n))
    assert len(st.free) == 64


def test_loads_start_in_fifo_order_and_leave_the_reserve():
    st, eng, clock = make(
        num_rows=64, cfg=LendStagingConfig(log_interval_s=0, piece_rows=16)
    )
    assert st.reserve == 32
    for j in range(4):
        ids = remote_ids(40, start=40 * j)
        st.submit_load(j, (False, list(range(40 * j, 40 * j + 40))), ids, ids >= BASE)
    # Only half of the pool may be taken by loads.
    assert len(st.free) >= st.reserve
    first_start = {}
    for _ in range(10000):
        if not st.jobs:
            break
        clock.t += 0.01
        st.progress()
        check_rows(st)
        assert len(st.free) >= st.reserve
        for j, job in st.jobs.items():
            if job.t_first is not None:
                first_start.setdefault(j, job.t_first)
    order = sorted(first_start, key=first_start.get)
    assert order == [0, 1, 2, 3]
    assert sorted(r[0] for r in st.take_results()) == [0, 1, 2, 3]


def test_store_streams_through_a_busy_pool():
    """A store larger than the free rows waits on the host while in-flight
    pieces free rows, and every copy hop has started when it returns."""
    st, eng, clock = make(num_rows=32)
    # Fill the load share with a slow load.
    ids = remote_ids(16)
    st.submit_load(1, (False, list(range(16))), ids, ids >= BASE)
    n = 100  # > the whole pool
    for b in range(100, 100 + n):
        eng.gpu[b] = ("g", b)
    ids = remote_ids(n, start=500)
    t0 = clock.t
    st.submit_store(2, (True, list(range(100, 100 + n))), ids, ids >= BASE)
    job = st.jobs.get(2)
    assert job is None or job.remaining == 0  # every piece started
    assert clock.t - t0 < LendStagingConfig().store_wait_s
    run_until_idle(st, clock)
    res = dict((r[0], r[1]) for r in st.take_results())
    assert res == {1: True, 2: True}
    assert all(eng.lender[500 + i] == ("g", 100 + i) for i in range(n))


def test_store_dropped_after_its_bound():
    """With every row stuck behind a hung transfer, a store gives up after
    store_wait_s (the only remaining drop), and the hung READ times out with its
    rows quarantined."""
    cfg = LendStagingConfig(
        log_interval_s=0, store_wait_s=0.5, rdma_timeout_s=5, store_reserve_rows=0
    )
    st, eng, clock = make(num_rows=8, cfg=cfg, p_hang=1.0)
    ids = remote_ids(8)
    st.submit_load(1, (False, list(range(8))), ids, ids >= BASE)  # takes all rows
    eng.p_hang = 0.0
    ids = remote_ids(8, start=100)
    st.submit_store(2, (True, list(range(10, 18))), ids, ids >= BASE)
    assert 0.5 <= clock.t < 0.6
    run_until_idle(st, clock)
    res = dict((r[0], r[1]) for r in st.take_results())
    assert res == {1: False, 2: False}
    assert st.quarantined == 8
    assert len(st.free) == 0


def test_load_fails_when_no_piece_can_start():
    cfg = LendStagingConfig(log_interval_s=0, load_wait_s=1.0, rdma_timeout_s=100)
    st, eng, clock = make(num_rows=8, cfg=cfg, p_hang=1.0)
    ids = remote_ids(4)
    st.submit_load(1, (False, [0, 1, 2, 3]), ids, ids >= BASE)  # hangs
    ids = remote_ids(4, start=50)
    st.submit_load(2, (False, [4, 5, 6, 7]), ids, ids >= BASE)  # cannot start
    for _ in range(300):
        clock.t += 0.01
        st.progress()
    assert st.take_results() == [(2, False, 0, pytest.approx(1.0, abs=0.05))]
    assert 1 in st.jobs


def test_local_part_copies_at_submit():
    st, eng, clock = make(num_rows=8)
    ids = np.array([3, BASE + 1, 4, BASE + 2], dtype=np.int64)
    eng.local.update({3: "a", 4: "b"})
    eng.lender.update({1: "c", 2: "d"})
    st.submit_load(5, (False, [10, 11, 12, 13]), ids, ids >= BASE)
    assert eng.copies_issued == 1 and eng.rdmas_issued == 1
    run_until_idle(st, clock)
    assert [eng.gpu[b] for b in (10, 11, 12, 13)] == ["a", "c", "b", "d"]


@pytest.mark.parametrize("seed", range(20))
def test_fuzz_mixed_jobs(seed):
    """Random loads and stores of 1..3x the pool, with local parts, random
    latencies, transport errors and hangs: rows are conserved and never shared,
    every job reports exactly once with the right content, nothing hangs, and
    without injected faults nothing fails."""
    rng = random.Random(1000 + seed)
    num_rows = rng.choice([8, 64, 85, 512])
    faults = seed % 2 == 1
    cfg = LendStagingConfig(
        log_interval_s=0,
        piece_rows=rng.choice([4, 16, 2048]),
        min_piece_rows=rng.choice([1, 8, 256]),
        store_wait_s=5.0 if not faults else 0.2,
        load_wait_s=60.0 if not faults else 2.0,
        rdma_timeout_s=1.0,
    )
    st, eng, clock = make(
        num_rows=num_rows,
        cfg=cfg,
        seed=seed,
        p_fail=0.03 if faults else 0.0,
        p_hang=0.01 if faults else 0.0,
    )
    next_block = 0
    next_remote = 0
    next_local = 0
    expect: dict[int, tuple] = {}
    submitted = 0
    for step in range(300):
        clock.t += rng.uniform(0.0, 0.02)
        for _ in range(rng.randint(0, 3)):
            job_id = submitted
            submitted += 1
            n = rng.randint(1, 3 * num_rows)
            remote = np.array([rng.random() < 0.8 for _ in range(n)])
            remote[0] = True
            ids = np.where(
                remote,
                BASE + np.arange(next_remote, next_remote + n),
                np.arange(next_local, next_local + n),
            ).astype(np.int64)
            next_remote += n
            next_local += n
            blocks = list(range(next_block, next_block + n))
            next_block += n
            if rng.random() < 0.5:
                for b in blocks:
                    eng.gpu[b] = ("s", job_id, b)
                expect[job_id] = ("store", ids, blocks)
                st.submit_store(job_id, (True, blocks), ids, remote)
            else:
                for c, rem in zip(ids, remote):
                    if rem:
                        eng.lender[int(c) - BASE] = ("l", job_id, int(c))
                    else:
                        eng.local[int(c)] = ("l", job_id, int(c))
                expect[job_id] = ("load", ids, blocks)
                st.submit_load(job_id, (False, blocks), ids, remote)
            check_rows(st)
        st.progress()
        check_rows(st)
    run_until_idle(st, clock, step=0.05)
    results = st.take_results()
    seen = [r[0] for r in results]
    assert sorted(seen) == list(range(submitted)), "each job reports exactly once"
    for job_id, ok, _nbytes, _secs in results:
        kind, ids, blocks = expect[job_id]
        if not faults:
            assert ok, f"job {job_id} ({kind}) failed without injected faults"
        if not ok:
            continue
        for c, b in zip(ids, blocks):
            if kind == "load":
                assert eng.gpu[b] == ("l", job_id, int(c))
            elif c >= BASE:
                assert eng.lender[int(c) - BASE] == ("s", job_id, b)
            else:
                assert eng.local[int(c)] == ("s", job_id, b)
    check_rows(st)
    assert len(st.free) + st.quarantined == num_rows
    assert not st.pieces and not st.queue


def test_wait_store_returns_once_copied_and_load_once_done():
    """wait() (jobs_to_flush, sync loads): a store is released once its copy
    hops are done (its WRITEs may still run), a load only when finished."""
    st, eng, clock = make(num_rows=16)
    ids = remote_ids(8)
    for b in range(8):
        eng.gpu[b] = ("g", b)
    st.submit_store(1, (True, list(range(8))), ids, ids >= BASE)
    ids2 = remote_ids(8, start=100)
    st.submit_load(2, (False, list(range(50, 58))), ids2, ids2 >= BASE)
    assert st.wait([1], timeout_s=5.0)
    job = st.jobs.get(1)
    assert job is None or all(
        st.pieces[p].phase != 0 for p in job.pids if p in st.pieces
    )
    assert st.wait([2], timeout_s=5.0)
    assert 2 not in st.jobs
    run_until_idle(st, clock)
    assert sorted(r[0] for r in st.take_results()) == [1, 2]


def test_wait_times_out_on_a_stuck_load():
    cfg = LendStagingConfig(log_interval_s=0, rdma_timeout_s=100, load_wait_s=100)
    st, eng, clock = make(num_rows=8, cfg=cfg, p_hang=1.0)
    ids = remote_ids(2)
    st.submit_load(1, (False, [0, 1]), ids, ids >= BASE)
    assert not st.wait([1], timeout_s=1.0)
    assert 1 in st.jobs


# ---------------------------------------------------------------------------
# glm53/prestore: prefetches (the READ hop of a load, one engine step early)
# ---------------------------------------------------------------------------


def _pf_settle(st, clock, pf_id, step=0.01, max_steps=10000):
    for _ in range(max_steps):
        if st.prefetch_ready(pf_id):
            return
        clock.t += step
        st.progress()
        check_rows(st)
    raise AssertionError("prefetch never settled")


def test_prefetch_stages_rows_until_freed():
    st, eng, clock = make(num_rows=64)
    n = 20
    for i in range(n):
        eng.lender[i] = ("v", i)
    ids = remote_ids(n)
    st.submit_prefetch(5, ids)
    _pf_settle(st, clock, 5)
    staged = st.consume_prefetch(5, timeout_s=1.0)
    assert staged is not None and sorted(staged) == ids.tolist()
    # The rows hold the lender's content and stay held until freed.
    for c, sc in staged.items():
        assert eng.staging[sc - BASE] == ("v", c - BASE)
    assert len(st.free) == 64 - n
    check_rows(st)
    st.free_prefetch(5)
    assert len(st.free) == 64 and not st.prefetches
    check_rows(st)
    assert not st.take_results()  # prefetches never report as jobs


def test_consume_drives_progress_until_staged():
    st, eng, clock = make(num_rows=64, max_latency=0.5)
    ids = remote_ids(10)
    for i in range(10):
        eng.lender[i] = ("w", i)
    st.submit_prefetch(1, ids)
    t0 = clock.t
    staged = st.consume_prefetch(1, timeout_s=5.0)
    assert staged is not None
    assert clock.t - t0 <= 0.5 + 1e-3
    assert all(eng.staging[sc - BASE] == ("w", c - BASE) for c, sc in staged.items())
    st.free_prefetch(1)
    check_rows(st)


def test_prefetch_starts_ahead_of_queued_loads():
    st, eng, clock = make(
        num_rows=64, cfg=LendStagingConfig(log_interval_s=0, piece_rows=16)
    )
    # Two loads queue up behind the load share (32 rows), then a prefetch.
    for j in range(2):
        ids = remote_ids(40, start=40 * j)
        st.submit_load(j, (False, list(range(40 * j, 40 * j + 40))), ids, ids >= BASE)
    st.submit_prefetch(9, remote_ids(16, start=1000))
    pf_first = None
    load1_first = None
    for _ in range(10000):
        if not st.jobs and st.prefetch_ready(9):
            break
        clock.t += 0.01
        st.progress()
        check_rows(st)
        job = st.prefetches.get(9)
        if pf_first is None and job is not None and job.t_first is not None:
            pf_first = job.t_first
        j1 = st.jobs.get(1)
        if load1_first is None and j1 is not None and j1.t_first is not None:
            load1_first = j1.t_first
    assert pf_first is not None and load1_first is not None
    assert pf_first <= load1_first
    assert st.consume_prefetch(9, timeout_s=1.0) is not None
    st.free_prefetch(9)
    check_rows(st)


def test_release_frees_staged_and_inflight_rows():
    st, eng, clock = make(num_rows=32, max_latency=1.0)
    st.submit_prefetch(3, remote_ids(8))
    clock.t += 0.001
    st.progress()
    st.release_prefetch(3)  # READ most likely still in flight
    for _ in range(1000):
        if not st.prefetches:
            break
        clock.t += 0.01
        st.progress()
        check_rows(st)
    assert not st.prefetches and len(st.free) == 32
    # A staged one releases at once.
    st.submit_prefetch(4, remote_ids(8))
    _pf_settle(st, clock, 4)
    st.release_prefetch(4)
    assert not st.prefetches and len(st.free) == 32
    check_rows(st)


def test_failed_prefetch_consumes_none_and_frees_rows():
    st, eng, clock = make(num_rows=32, p_fail=1.0)
    st.submit_prefetch(2, remote_ids(8))
    assert st.consume_prefetch(2, timeout_s=1.0) is None
    for _ in range(100):
        clock.t += 0.01
        st.progress()
    assert not st.prefetches and len(st.free) == 32
    check_rows(st)


def test_hung_prefetch_times_out_and_quarantines():
    cfg = LendStagingConfig(log_interval_s=0, rdma_timeout_s=3.0)
    st, eng, clock = make(num_rows=32, cfg=cfg, p_hang=1.0)
    st.submit_prefetch(2, remote_ids(8))
    assert st.consume_prefetch(2, timeout_s=1.0) is None
    for _ in range(1000):
        if not st.prefetches:
            break
        clock.t += 0.01
        st.progress()
        check_rows(st)
    assert not st.prefetches
    assert st.quarantined == 8 and len(st.free) == 24


@pytest.mark.parametrize("seed", range(40))
def test_fuzz_prefetch_with_loads_and_stores(seed):
    """Loads, stores and prefetches (consumed or released) share a small pool:
    rows are conserved and never shared, consumed rows hold the lender's data,
    every job reports once, nothing hangs."""
    rng = random.Random(1000 + seed)
    num_rows = rng.choice([16, 48, 128])
    cfg = LendStagingConfig(
        log_interval_s=0,
        piece_rows=rng.choice([4, 16, 64]),
        min_piece_rows=rng.choice([1, 4, 8]),
    )
    st, eng, clock = make(num_rows=num_rows, cfg=cfg, seed=seed)
    for i in range(5000):
        eng.lender[i] = ("L", i)
    next_job = 0
    next_pf = 0
    live_pf: list[int] = []
    expect: set[int] = set()
    for _ in range(300):
        r = rng.random()
        if r < 0.25:
            n = rng.randint(1, 3 * num_rows)
            ids = remote_ids(n, start=rng.randint(0, 4000))
            st.submit_load(next_job, (False, list(range(n))), ids, ids >= BASE)
            expect.add(next_job)
            next_job += 1
        elif r < 0.4:
            n = rng.randint(1, 2 * num_rows)
            ids = remote_ids(n, start=6000 + rng.randint(0, 3000))
            st.submit_store(next_job, (True, list(range(n))), ids, ids >= BASE)
            expect.add(next_job)
            next_job += 1
        elif r < 0.6:
            # The scheduler keeps outstanding prefetch rows within 3/4 of the
            # load share (VLLM_PRESTORE_PREFETCH_ROWS default).
            cap = max(1, (num_rows - st.reserve) * 3 // 4)
            held = sum(len(st.prefetches[p].ids) for p in live_pf)
            n = rng.randint(1, cap)
            if held + n <= cap:
                st.submit_prefetch(next_pf, remote_ids(n, start=rng.randint(0, 4000)))
                live_pf.append(next_pf)
                next_pf += 1
        elif r < 0.75 and live_pf:
            pf = live_pf.pop(rng.randrange(len(live_pf)))
            job = st.prefetches[pf]
            ids = job.ids.tolist()
            staged = st.consume_prefetch(pf, timeout_s=60.0)
            assert staged is not None
            for c in ids:
                assert eng.staging[staged[c] - BASE] == ("L", c - BASE)
            st.free_prefetch(pf)
        elif r < 0.85 and live_pf:
            st.release_prefetch(live_pf.pop(rng.randrange(len(live_pf))))
        clock.t += rng.uniform(0, 0.02)
        st.progress()
        check_rows(st)
    for pf in live_pf:
        st.release_prefetch(pf)
    for _ in range(100000):
        if not st.jobs and not st.prefetches:
            break
        clock.t += 0.01
        st.progress()
        check_rows(st)
    assert not st.jobs and not st.prefetches
    assert sorted(r[0] for r in st.take_results()) == sorted(expect)
    assert len(st.free) == num_rows
