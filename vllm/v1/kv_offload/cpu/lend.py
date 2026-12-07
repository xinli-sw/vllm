# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lend: host DRAM of other servers as extra chunks of a CPU offload tier.

A *lender* (``python -m vllm.v1.kv_offload.cpu.lend serve``) runs on a server of
the deployment that has DRAM to spare, e.g. a decode tray: it maps ``--bytes``
of anonymous memory, registers it with NIXL (UCX) and serves its agent metadata
on a TCP port. It is passive memory: it never moves data itself.

A *borrower* is a CPU offload tier (``kv_connector_extra_config`` ``"lend"``)
whose chunk ids past its local region map to rows in the lenders' memory. Each
worker of the borrower moves its own slot of a chunk between its GPU KV blocks
and the lender's memory in two hops: the copy engine between the GPU blocks and
staging rows of its own pinned host region (the same copies as the local tier),
and NIXL READ/WRITE between those staging rows and the lender (DRAM to DRAM). The
lend agent never registers GPU memory: a second NIXL agent registering the GPU KV
next to a NixlConnector corrupted the P->D KV pulls on some boots. The scheduler-side manager just sees more chunks under
one exclusive LRU.

Layout in a lender: the borrower is given ``[offset, offset + bytes)`` of the
lender's memory; worker ``w`` of ``world_size`` owns the contiguous slice
``[w * part, (w + 1) * part)`` of it (``part = rows * row_bytes``), where a row
holds one chunk's pages for that worker, tensor after tensor, exactly as in the
worker's local region. Several borrowers share a lender with disjoint offsets.

Every byte a lender maps counts toward its server's host-memory allowance (and
lives in the process that the server's memory limit covers).
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import socket
import struct
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vllm.logger import init_logger

logger = init_logger(__name__)

_HDR = struct.Struct("!I")


def _nixl_api():
    from nixl._api import nixl_agent, nixl_agent_config  # type: ignore

    return nixl_agent, nixl_agent_config


def _send_msg(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(_HDR.pack(len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("lend: peer closed the connection")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(sock: socket.socket) -> bytes:
    (n,) = _HDR.unpack(_recv_exact(sock, _HDR.size))
    return _recv_exact(sock, n)


# ---------------------------------------------------------------------------
# Lender
# ---------------------------------------------------------------------------


class LendServer:
    """Owns the lent memory and answers metadata requests."""

    def __init__(self, num_bytes: int, host: str, port: int, name: str | None = None):
        page = mmap.PAGESIZE
        self.num_bytes = (num_bytes + page - 1) // page * page
        self.name = name or f"lend-{socket.gethostname()}-{port}-{uuid.uuid4().hex[:6]}"
        self.buf = mmap.mmap(
            -1,
            self.num_bytes,
            flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
        self.buf.madvise(mmap.MADV_DONTFORK)
        t0 = time.monotonic()
        try:
            self.buf.madvise(getattr(mmap, "MADV_POPULATE_WRITE", 23), 0, self.num_bytes)
        except OSError:
            arr = np.frombuffer(self.buf, dtype=np.uint8)
            arr[:: mmap.PAGESIZE] = 0
        self.base = np.frombuffer(self.buf, dtype=np.uint8).ctypes.data
        nixl_agent, nixl_agent_config = _nixl_api()
        self.agent = nixl_agent(self.name, nixl_agent_config(backends=["UCX"]))
        self.reg = self.agent.register_memory(
            [(self.base, self.num_bytes, 0, "")], mem_type="DRAM"
        )
        self.metadata = self.agent.get_agent_metadata()
        logger.info(
            "lend: %s lends %.2f GiB at 0x%x (populate+register %.1f s)",
            self.name,
            self.num_bytes / 2**30,
            self.base,
            time.monotonic() - t0,
        )
        self.sock = socket.create_server((host, port), reuse_port=False)
        self.port = self.sock.getsockname()[1]

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "base": self.base, "bytes": self.num_bytes}

    def serve_forever(self) -> None:
        header = json.dumps(self.info()).encode()
        while True:
            conn, _ = self.sock.accept()
            try:
                _send_msg(conn, header)
                _send_msg(conn, self.metadata)
            except OSError:
                pass
            finally:
                conn.close()


def fetch_lender(addr: str, timeout_s: float = 600.0) -> tuple[dict[str, Any], bytes]:
    """Get (info, agent metadata) of the lender at host:port, retrying."""
    host, port = addr.rsplit(":", 1)
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with socket.create_connection((host, int(port)), timeout=30) as s:
                info = json.loads(_recv_msg(s))
                md = _recv_msg(s)
                return info, md
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(2.0)


# ---------------------------------------------------------------------------
# Borrower (worker side)
# ---------------------------------------------------------------------------


@dataclass
class LendPeer:
    addr: str
    offset: int
    num_bytes: int


def _load_peers_file(path: str, timeout_s: float) -> Any:
    """The peers list (or ``{"peers": [...]}``) in the JSON file ``path``, awaited up
    to ``timeout_s`` seconds. Write the file atomically (temp file + rename)."""
    deadline = time.monotonic() + timeout_s
    while not os.path.exists(path):
        if time.monotonic() > deadline:
            raise FileNotFoundError(
                f"lend: peers_file {path} did not appear within {timeout_s:.0f} s"
            )
        time.sleep(1.0)
    with open(path) as f:
        return json.load(f)


def parse_lend_config(raw: Any) -> list[LendPeer]:
    """``{"peers": [{"addr": "h:p", "offset": O, "bytes": N}, ...]}``, or
    ``{"peers_file": "/path.json"}`` naming a JSON file that holds that list (or
    that object).

    The file form is for launchers that learn the lenders' addresses and this
    server's slice only at startup (for example a recipe setup script that
    writes the file before the engine starts), while the connector config stays
    a static string. Every process that parses the config reads the same file;
    it is awaited for ``peers_file_timeout_s`` seconds (default 600)."""
    if not raw:
        return []
    if isinstance(raw, dict) and raw.get("peers_file"):
        if raw.get("peers"):
            raise ValueError("lend: set either peers or peers_file, not both")
        path = str(raw["peers_file"])
        raw = _load_peers_file(path, float(raw.get("peers_file_timeout_s", 600)))
        logger.info(
            "lend: %d peer(s) from %s",
            len(raw.get("peers", []) if isinstance(raw, dict) else raw),
            path,
        )
    peers = raw.get("peers", []) if isinstance(raw, dict) else raw
    out = []
    for p in peers:
        out.append(LendPeer(str(p["addr"]), int(p.get("offset", 0)), int(p["bytes"])))
    return out


def remote_rows_per_peer(peer: LendPeer, world_size: int, row_bytes: int) -> int:
    return peer.num_bytes // (world_size * row_bytes)


@dataclass
class _RemoteJob:
    handles: list[Any] = field(default_factory=list)
    failed: bool = False
    num_bytes: int = 0
    start: float = field(default_factory=time.monotonic)


class RemoteChunkTransport:
    """Moves one worker's slot of remote chunks between staging rows of its
    pinned host region and the lenders' memory (NIXL WRITE for stores, READ for
    loads). Both sides are DRAM; GPU memory is never registered here."""

    def __init__(
        self,
        peers: list[LendPeer],
        rank: int,
        world_size: int,
        row_bytes: int,
        used_bytes: int,
        staging_base: int,
        num_staging_rows: int,
        name_prefix: str,
    ):
        nixl_agent, nixl_agent_config = _nixl_api()
        self.rank = rank
        self.row_bytes = row_bytes
        self.used_bytes = used_bytes
        self.staging_base = staging_base
        self.num_staging_rows = num_staging_rows
        self.agent = nixl_agent(
            f"{name_prefix}-w{rank}-{uuid.uuid4().hex[:6]}",
            nixl_agent_config(backends=["UCX"]),
        )
        self.staging_reg = self.agent.register_memory(
            [(staging_base, num_staging_rows * row_bytes, 0, "")], mem_type="DRAM"
        )
        # Per peer: (nixl name, base address of this worker's partition, rows).
        self.peers: list[tuple[str, int, int]] = []
        self.num_rows = 0
        for peer in peers:
            info, md = fetch_lender(peer.addr)
            rows = remote_rows_per_peer(peer, world_size, row_bytes)
            if peer.offset + world_size * rows * row_bytes > info["bytes"]:
                raise ValueError(
                    f"lend: {peer.addr} lends {info['bytes']} bytes, the borrower "
                    f"asks for [{peer.offset}, {peer.offset + peer.num_bytes})"
                )
            nixl_name = self.agent.add_remote_agent(md)
            part_base = info["base"] + peer.offset + rank * rows * row_bytes
            self.peers.append((nixl_name, part_base, rows))
            self.num_rows += rows
        self._row_peer = np.zeros(self.num_rows, dtype=np.int32)
        self._row_addr = np.zeros(self.num_rows, dtype=np.uint64)
        r = 0
        for p_idx, (_, part_base, rows) in enumerate(self.peers):
            self._row_peer[r : r + rows] = p_idx
            self._row_addr[r : r + rows] = part_base + np.arange(rows, dtype=np.uint64) * np.uint64(row_bytes)
            r += rows
        self.jobs: dict[int, _RemoteJob] = {}
        self._lock = threading.Lock()
        logger.info(
            "lend: worker %d borrows %d remote chunks (%.2f GiB for its slot) from %d "
            "lender(s); %d host staging rows (%.2f GiB), no GPU registration",
            rank,
            self.num_rows,
            self.num_rows * row_bytes / 2**30,
            len(self.peers),
            num_staging_rows,
            num_staging_rows * row_bytes / 2**30,
        )

    def submit(
        self,
        job_id: int,
        is_store: bool,
        staging_rows: np.ndarray,
        remote_rows: np.ndarray,
    ) -> None:
        """Row staging_rows[i] of the host region <-> remote row remote_rows[i]
        (used_bytes each; WRITE = staging -> lender, READ = lender -> staging)."""
        job = _RemoteJob(num_bytes=int(len(remote_rows)) * self.used_bytes)
        laddr = np.uint64(self.staging_base) + np.asarray(staging_rows, dtype=np.uint64) * np.uint64(
            self.row_bytes
        )
        remote_rows = np.asarray(remote_rows, dtype=np.int64)
        raddr = self._row_addr[remote_rows]
        rpeer = self._row_peer[remote_rows]
        op = "WRITE" if is_store else "READ"
        n = self.used_bytes
        try:
            for p_idx in np.unique(rpeer):
                sel = rpeer == p_idx
                local = self.agent.get_xfer_descs(
                    [(int(a), n, 0) for a in laddr[sel].tolist()], mem_type="DRAM"
                )
                remote = self.agent.get_xfer_descs(
                    [(int(a), n, 0) for a in raddr[sel].tolist()], mem_type="DRAM"
                )
                handle = self.agent.initialize_xfer(
                    op, local, remote, self.peers[int(p_idx)][0]
                )
                job.handles.append(handle)
                if self.agent.transfer(handle) == "ERR":
                    job.failed = True
        except Exception:
            logger.exception("lend: %s job %d submit failed", op, job_id)
            job.failed = True
        with self._lock:
            self.jobs[job_id] = job

    def poll(
        self, timeout_s: float | None = None
    ) -> list[tuple[int, bool, int, float, bool]]:
        """(job_id, success, bytes, seconds, timed_out) of the jobs that
        finished. A job still running after timeout_s is reported failed and
        timed out; its transfers may still be in flight, so the caller must not
        reuse its staging rows."""
        done = []
        now = time.monotonic()
        with self._lock:
            for job_id, job in list(self.jobs.items()):
                pending = False
                for h in job.handles:
                    try:
                        state = self.agent.check_xfer_state(h)
                    except Exception:
                        state = "ERR"
                    if state == "ERR":
                        job.failed = True
                    elif state != "DONE":
                        pending = True
                timed_out = (
                    pending and timeout_s is not None and now - job.start > timeout_s
                )
                if pending and not timed_out:
                    continue
                for h in job.handles:
                    try:
                        self.agent.release_xfer_handle(h)
                    except Exception:
                        pass
                del self.jobs[job_id]
                if timed_out:
                    logger.error(
                        "lend: job %d timed out after %.0f s", job_id, now - job.start
                    )
                done.append(
                    (
                        job_id,
                        not job.failed and not timed_out,
                        job.num_bytes,
                        now - job.start,
                        timed_out,
                    )
                )
        return done


def parse_bytes(text: str) -> int:
    """'600GiB', '600G', '1.5T', '644245094400' -> bytes (binary units)."""
    import re

    m = re.fullmatch(r"\s*([0-9.]+)\s*([KMGT]?)(I?B?)\s*", text.upper())
    if not m:
        raise ValueError(f"cannot parse a byte size from {text!r}")
    scale = {"": 1, "K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40}[m.group(2)]
    return int(float(m.group(1)) * scale)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="lend host memory")
    s.add_argument("--bytes", required=True, help="bytes to lend, e.g. 600GiB")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=0)
    s.add_argument("--name", default=None)
    s.add_argument("--ready-file", default=None)
    a = ap.parse_args()
    num_bytes = parse_bytes(a.bytes)
    srv = LendServer(num_bytes, a.host, a.port, a.name)
    line = json.dumps(dict(srv.info(), host=socket.gethostname(), port=srv.port))
    print("LEND_READY " + line, flush=True)
    if a.ready_file:
        tmp = a.ready_file + ".tmp"
        with open(tmp, "w") as f:
            f.write(line + "\n")
        os.replace(tmp, a.ready_file)
    srv.serve_forever()


if __name__ == "__main__":
    main()
