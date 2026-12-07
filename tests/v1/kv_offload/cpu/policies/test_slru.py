# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""glm53/kvevict: segmented LRU for the (exclusive) CPU offloading tier."""

import random
from collections import OrderedDict

import pytest

from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadKey,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.manager import (
    CPUOffloadingManager,
    ExclusiveCPUOffloadingManager,
)
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus
from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory
from vllm.v1.kv_offload.cpu.policies.slru import SLRUCachePolicy

_CTX = ReqContext(req_id="")


def to_key(i: int) -> OffloadKey:
    return make_offload_key(str(i).encode(), 0)


def ready(policy: SLRUCachePolicy, key: OffloadKey, chunk_id: int) -> None:
    chunk = ChunkStatus(chunk_id)
    chunk.ref_cnt = 0
    policy.insert(key, chunk, _CTX)


def victims(policy: SLRUCachePolicy, n: int) -> list[OffloadKey]:
    out = policy.evict(n, set())
    assert out is not None
    return [key for key, _ in out]


def test_factory_registers_slru():
    assert CachePolicyFactory.get_cache_policy_cls("slru") is SLRUCachePolicy


def test_probation_is_evicted_before_older_protected():
    policy = SLRUCachePolicy(cache_capacity=10, protected_fraction=0.8)
    policy.set_segment_hint({to_key(1), to_key(2)})
    ready(policy, to_key(1), 0)
    ready(policy, to_key(2), 1)
    policy.set_segment_hint(set())
    ready(policy, to_key(3), 2)
    ready(policy, to_key(4), 3)
    policy.set_segment_hint(None)
    # Probation (3, 4) goes first, LRU first, then protected (1, 2).
    assert victims(policy, 3) == [to_key(3), to_key(4), to_key(1)]


def test_protected_overflow_moves_to_probation_mru():
    policy = SLRUCachePolicy(cache_capacity=4, protected_fraction=0.5)
    policy.set_segment_hint(set())
    ready(policy, to_key(10), 0)  # probation
    policy.set_segment_hint({to_key(1), to_key(2), to_key(3)})
    for i in (1, 2, 3):
        ready(policy, to_key(i), i)
    policy.set_segment_hint(None)
    # Capacity 2 protected: key 1 overflowed to the probation MRU end, after 10.
    assert policy.take_counters()["overflow"] == 1
    assert victims(policy, 4) == [to_key(10), to_key(1), to_key(2), to_key(3)]


def test_touch_uses_hint_and_deprioritize_goes_cold_first():
    policy = SLRUCachePolicy(cache_capacity=10, protected_fraction=0.8)
    policy.set_segment_hint(set())
    for i in (1, 2, 3):
        ready(policy, to_key(i), i)
    # 1 is demoted again by a continuing request: protected MRU.
    policy.set_segment_hint({to_key(1)})
    policy.touch([to_key(1)])
    policy.set_segment_hint(None)
    # 3 was promoted to the GPU: its copy is reclaimed first.
    policy.deprioritize([to_key(3)])
    assert victims(policy, 3) == [to_key(3), to_key(2), to_key(1)]


def test_pinned_chunks_are_skipped_and_failure_is_atomic():
    policy = SLRUCachePolicy(cache_capacity=4, protected_fraction=0.8)
    policy.set_segment_hint(set())
    for i in (1, 2, 3):
        ready(policy, to_key(i), i)
    policy.set_segment_hint(None)
    policy.mark_non_evictable(to_key(1))  # pinned by a load
    assert policy.evict(3, set()) is None
    assert victims(policy, 1) == [to_key(2)]
    policy.mark_evictable(to_key(1))
    # 1 keeps its rank: it is older than 3.
    assert victims(policy, 2) == [to_key(1), to_key(3)]


def test_write_through_request_classification():
    """Write-through tier: a request that reused chunks moves all its keys to
    protected; one that reused none leaves them in probation."""
    manager = CPUOffloadingManager(num_chunks=6, cache_policy="slru")
    policy = manager._policy
    assert isinstance(policy, SLRUCachePolicy)
    a = ReqContext(req_id="a")
    old = [to_key(i) for i in (1, 2)]
    manager.prepare_store(old, a, trigger=StoreTrigger.ON_COMPUTE)
    manager.complete_store(old, a, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(a)
    b = ReqContext(req_id="b")  # new context
    new = [to_key(i) for i in (5, 6)]
    manager.prepare_store(new, b, trigger=StoreTrigger.ON_COMPUTE)
    manager.complete_store(new, b, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(b)
    c = ReqContext(req_id="c")  # continues a's context and grows it
    grown = old + [to_key(3)]
    manager.prepare_store(grown, c, trigger=StoreTrigger.ON_COMPUTE)
    manager.complete_store(grown, c, trigger=StoreTrigger.ON_COMPUTE)
    manager.on_request_finished(c)
    # b (probation) goes first although c's keys are older or newer.
    assert victims(policy, 2) == [to_key(6), to_key(5)]
    assert policy.take_counters()["protected"] == 3


def test_exclusive_demote_places_by_protected_keys_and_loads_go_cold():
    manager = ExclusiveCPUOffloadingManager(num_chunks=4, cache_policy="slru")
    policy = manager._policy
    assert isinstance(policy, SLRUCachePolicy)
    ctx = ReqContext(req_id="__kvtier_demote__")
    keys = [to_key(i) for i in (1, 2, 3, 4)]
    out = manager.demote(keys, ctx, protected_keys={to_key(1), to_key(2)})
    assert out is not None and out.keys_to_store == keys
    manager.complete_store(keys, ctx, trigger=StoreTrigger.ON_COMPUTE)
    # A new demotion needs 2 chunks: probation 3, 4 go, protected 1, 2 stay.
    more = [to_key(5), to_key(6)]
    out = manager.demote(more, ctx, protected_keys=set())
    assert out is not None and sorted(out.evicted_keys) == sorted(
        [to_key(3), to_key(4)]
    )
    manager.complete_store(more, ctx, trigger=StoreTrigger.ON_COMPUTE)
    assert manager.lookup(to_key(1), ctx) is LookupResult.HIT
    # Promote 1 to the GPU: its host copy is reclaimed before probation.
    manager.prepare_load([to_key(1)], ctx)
    manager.complete_load([to_key(1)], ctx)
    out = manager.demote([to_key(7)], ctx, protected_keys=set())
    assert out is not None and out.evicted_keys == [to_key(1)]


class _RefSLRU:
    """Reference model (OrderedDicts; ht8's evict_blk.py semantics + cold)."""

    def __init__(self, cap: int, f: float):
        self.cap, self.pcap = cap, int(f * cap)
        self.cold: OrderedDict = OrderedDict()
        self.prob: OrderedDict = OrderedDict()
        self.prot: OrderedDict = OrderedDict()

    def remove(self, k):
        for d in (self.cold, self.prob, self.prot):
            d.pop(k, None)

    def place(self, k, prot):
        self.remove(k)
        (self.prot if prot else self.prob)[k] = None
        while len(self.prot) > self.pcap:
            kk, _ = self.prot.popitem(last=False)
            self.prob[kk] = None

    def deprioritize(self, k):
        self.remove(k)
        self.cold[k] = None
        self.cold.move_to_end(k, last=False)

    def evict(self, n):
        out = []
        for d in (self.cold, self.prob, self.prot):
            while d and len(out) < n:
                out.append(d.popitem(last=False)[0])
        return out


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("fraction", [0.5, 0.8, 1.0])
def test_slru_matches_reference_model(seed: int, fraction: float):
    rng = random.Random(seed)
    cap = 64
    policy = SLRUCachePolicy(cache_capacity=cap, protected_fraction=fraction)
    ref = _RefSLRU(cap, fraction)
    resident: set[int] = set()
    next_id = 0
    for _ in range(3000):
        op = rng.random()
        if op < 0.55:
            # A demotion batch of fresh or resident keys, one class per key.
            batch = [rng.randrange(200) for _ in range(rng.randint(1, 6))]
            batch = list(dict.fromkeys(batch))
            prot = {i for i in batch if rng.random() < 0.6}
            hint = {to_key(i) for i in prot}
            policy.set_segment_hint(hint)
            touched = [i for i in batch if i in resident]
            if touched:
                policy.touch([to_key(i) for i in touched])
                for i in touched:
                    ref.place(i, i in prot)
            for i in batch:
                if i in resident:
                    continue
                if len(resident) >= cap:
                    got = victims(policy, 1)
                    exp = ref.evict(1)
                    assert got == [to_key(i) for i in exp]
                    resident.discard(exp[0])
                ready(policy, to_key(i), next_id)
                next_id += 1
                ref.place(i, i in prot)
                resident.add(i)
            policy.set_segment_hint(None)
        elif op < 0.75 and resident:
            i = rng.choice(sorted(resident))
            policy.deprioritize([to_key(i)])
            ref.deprioritize(i)
        elif resident:
            n = rng.randint(1, min(4, len(resident)))
            got = victims(policy, n)
            exp = ref.evict(n)
            assert got == [to_key(i) for i in exp]
            resident.difference_update(exp)
    # Drain: the full eviction order agrees.
    got = victims(policy, len(resident))
    assert got == [to_key(i) for i in ref.evict(len(resident))]
