# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lend config parsing: inline peers and the peers_file form."""

import json
import threading
import time

import pytest

from vllm.v1.kv_offload.cpu.lend import LendPeer, parse_lend_config

PEERS = [
    {"addr": "10.0.0.1:7950", "offset": 0, "bytes": 2**30},
    {"addr": "10.0.0.2:7950", "offset": 2**30, "bytes": 2**30},
]
EXPECTED = [
    LendPeer("10.0.0.1:7950", 0, 2**30),
    LendPeer("10.0.0.2:7950", 2**30, 2**30),
]


def test_empty():
    assert parse_lend_config(None) == []
    assert parse_lend_config({}) == []


def test_inline_peers():
    assert parse_lend_config({"peers": PEERS, "staging_bytes": 1}) == EXPECTED
    assert parse_lend_config(PEERS) == EXPECTED


@pytest.mark.parametrize("as_object", [False, True])
def test_peers_file(tmp_path, as_object):
    path = tmp_path / "peers.json"
    path.write_text(json.dumps({"peers": PEERS} if as_object else PEERS))
    cfg = {"peers_file": str(path), "staging_bytes": 1}
    assert parse_lend_config(cfg) == EXPECTED


def test_peers_file_awaited(tmp_path):
    path = tmp_path / "peers.json"

    def write_later():
        time.sleep(1.5)
        tmp = tmp_path / "peers.json.tmp"
        tmp.write_text(json.dumps(PEERS))
        tmp.rename(path)

    t = threading.Thread(target=write_later)
    t.start()
    try:
        assert parse_lend_config({"peers_file": str(path)}) == EXPECTED
    finally:
        t.join()


def test_peers_file_timeout(tmp_path):
    cfg = {"peers_file": str(tmp_path / "missing.json"), "peers_file_timeout_s": 0}
    with pytest.raises(FileNotFoundError):
        parse_lend_config(cfg)


def test_peers_and_peers_file_conflict(tmp_path):
    path = tmp_path / "peers.json"
    path.write_text(json.dumps(PEERS))
    with pytest.raises(ValueError):
        parse_lend_config({"peers": PEERS, "peers_file": str(path)})
