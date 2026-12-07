# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests of the DP soft-rank redirect policy (vllm/v1/engine/dp_soft_rank.py)."""

import json

import pytest

from vllm.v1.engine import dp_soft_rank as sr


def _policy(monkeypatch, n=8, slots=4, **env):
    for k in (sr.ENV_ON, sr.ENV_CTRL, sr.ENV_POOL, sr.ENV_SLOTS, sr.ENV_KV_MAX, sr.ENV_LOG_DIR, sr.ENV_MARGIN):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    p = sr.SoftRankPolicy(n, slots, 0)
    p.on_snapshot(n)  # as if the coordinator had just published
    return p


def test_off_by_default(monkeypatch):
    for k in (sr.ENV_ON, sr.ENV_CTRL):
        monkeypatch.delenv(k, raising=False)
    assert not sr.soft_rank_configured()
    p = _policy(monkeypatch)
    counts = [[0, 4, 0.1]] + [[0, 0, 0.1]] * 7
    assert p.choose(0, counts) == 0


def test_redirect_only_when_full(monkeypatch):
    p = _policy(monkeypatch, VLLM_DP_SOFT_RANK=1)
    counts = [[0, 3, 0.1], [0, 1, 0.1]] + [[0, 2, 0.1]] * 6
    assert p.choose(0, counts) == 0  # 3 < 4 slots: stays
    assert p.choose(0, counts) == 1  # 3 + 1 sent = 4: full -> least occupied (rank 1)


def test_waiting_counts_and_no_free_target(monkeypatch):
    p = _policy(monkeypatch, VLLM_DP_SOFT_RANK=1)
    counts = [[2, 4, 0.1]] + [[0, 4, 0.1]] * 7
    assert p.choose(0, counts) == 0  # every rank full: stays pinned
    counts[5] = [0, 3, 0.2]
    assert p.choose(0, counts) == 5


def test_pool_limits_targets(monkeypatch):
    p = _policy(monkeypatch, VLLM_DP_SOFT_RANK=1, VLLM_DP_SOFT_RANK_POOL=4)
    counts = [[0, 4, 0.1]] * 4 + [[0, 0, 0.1]] * 4
    assert p.choose(1, counts) == 1  # ranks 0-3 all full; 4-7 are another pool
    counts[2] = [0, 2, 0.1]
    assert p.choose(1, counts) == 2
    assert p.choose(4, [[0, 0, 0.1]] * 4 + [[0, 4, 0.1], [0, 3, 0.1], [0, 1, 0.1], [0, 4, 0.1]]) == 6


def test_kv_guard_and_tie_break(monkeypatch):
    p = _policy(monkeypatch, VLLM_DP_SOFT_RANK=1)
    counts = [[0, 4, 0.1], [0, 1, 0.95], [0, 1, 0.5], [0, 1, 0.3]] + [[0, 4, 0.1]] * 4
    assert p.choose(0, counts) == 3  # rank 1 over the KV guard; 3 beats 2 on KV usage


def test_sent_resets_on_snapshot(monkeypatch):
    p = _policy(monkeypatch, VLLM_DP_SOFT_RANK=1, VLLM_DP_SOFT_RANK_SLOTS=2)
    counts = [[0, 1, 0.1], [0, 0, 0.1]]
    assert p.choose(0, counts) == 0  # occ 1 < 2
    assert p.choose(0, counts) == 1  # occ 1 + 1 sent = 2: full
    p.on_snapshot(2)
    assert p.choose(0, counts) == 0


def test_ctrl_file_toggles(monkeypatch, tmp_path):
    ctrl = tmp_path / "ctrl"
    ctrl.write_text("0")
    p = _policy(monkeypatch, VLLM_DP_SOFT_RANK_CTRL=ctrl)
    assert sr.soft_rank_configured()
    counts = [[0, 4, 0.1], [0, 0, 0.1]]
    assert p.choose(0, counts) == 0
    ctrl.write_text("1")
    p._ctrl_state = (float("-inf"), False)  # skip the 1 s re-read interval
    assert p.choose(0, counts) == 1


def test_no_redirect_without_a_recent_snapshot(monkeypatch):
    p = _policy(monkeypatch, VLLM_DP_SOFT_RANK=1)
    p._last_snapshot = float("-inf")  # no coordinator stats
    assert p.choose(0, [[0, 4, 0.1]] + [[0, 0, 0.1]] * 7) == 0


def test_margin(monkeypatch):
    p = _policy(monkeypatch, VLLM_DP_SOFT_RANK=1, VLLM_DP_SOFT_RANK_MARGIN=1)
    counts = [[0, 4, 0.1]] + [[0, 0, 0.1]] * 7
    assert p.choose(0, counts) == 0  # full, but nobody waiting yet: stays
    counts[0] = [1, 4, 0.1]
    assert p.choose(0, counts) != 0  # one already waiting: moves


def test_redirect_log(monkeypatch, tmp_path):
    p = _policy(monkeypatch, VLLM_DP_SOFT_RANK=1, VLLM_DP_SOFT_RANK_LOG_DIR=tmp_path)
    assert p.choose(0, [[0, 4, 0.1], [0, 1, 0.2]], "req-1") == 1
    p._log.flush()
    lines = [json.loads(x) for f in tmp_path.iterdir() for x in f.read_text().splitlines()]
    assert lines and lines[0]["rid"] == "req-1" and lines[0]["from"] == 0 and lines[0]["to"] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
