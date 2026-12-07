# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Peer-memory mailboxes for the c1 stages: one symmetric buffer over the TP group (torch symmetric memory, as vLLM's
own custom all-reduce and DP vocab-parallel head use it; CUDA IPC in a tray, fabric handles across trays). Each stage
instance takes a 128-byte-aligned slice; a kernel gets every rank's address of its slice."""

import torch
import torch.distributed as dist


def _round(n: int, a: int = 128) -> int:
    return (n + a - 1) // a * a


class PeerMailboxes:
    def __init__(self, cpu_group, device: torch.device, slices: list[tuple[str, int]]):
        import torch.distributed._symmetric_memory as symm_mem

        self.rank = dist.get_rank(group=cpu_group)
        self.world_size = dist.get_world_size(group=cpu_group)
        self.offsets: dict[str, int] = {}
        self.sizes: dict[str, int] = {}
        total = 0
        for name, nbytes in slices:
            self.offsets[name] = total
            self.sizes[name] = nbytes
            total += _round(nbytes)
        self.total = max(total, 128)
        self.buffer = symm_mem.empty(self.total, dtype=torch.uint8, device=device)
        self.buffer.zero_()
        self.handle = symm_mem.rendezvous(self.buffer, cpu_group.group_name)
        self.peer_bases = [
            self.handle.get_buffer(r, (self.total,), torch.uint8, storage_offset=0).data_ptr()
            for r in range(self.world_size)
        ]
        torch.cuda.synchronize(device)
        dist.barrier(group=cpu_group)

    def peers(self, name: str) -> list[int]:
        """Every rank's address of slice ``name`` (index = TP rank)."""

        off = self.offsets[name]
        return [base + off for base in self.peer_bases]

    def arena(self):
        """This rank's view of the buffer as the preparers' peer-memory arena (the preparers' arena-form entries)."""

        from ..ops.glm53_c1 import PeerArena

        names = tuple(self.offsets)
        return PeerArena(
            rank=self.rank, world_size=self.world_size, local_address=self.peer_bases[self.rank],
            peer_addresses=tuple(self.peer_bases), slice_ids=names,
            slice_offsets=tuple(self.offsets[n] for n in names), slice_sizes=tuple(self.sizes[n] for n in names),
            slice_alignments=tuple(128 for _ in names), bytes_per_rank=self.total)
