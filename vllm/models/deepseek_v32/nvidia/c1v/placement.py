# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Die placement of the TP8x2 shared-layer attention workers (ported).

GB300 is two dies; every 4 KiB granule of memory is homed on one die's L2. The eight-head shared-layer worker builds
of the TP8x2 c1 decode (``mla_worker_q4_h8_fp8`` / ``mla_worker_q4_h8_ids_fp8``: ``die_place`` + ``role_param``)
read their *logical* CTA from a role table and keep their polled handoff words in a pool of 4 KiB granules
addressed through a granule map. Both tables are the worker's ``handoff`` tensor:

    handoff[b]                    logical CTA | (die bit << 16) of the CTA with blockIdx.x == b (b < DIE_GRID)
    handoff[DIE_GRID + 2 g .. +1] little-endian device address of granule g of the mapped word space

(``glm53_c1.mla_worker_layout.die_place_layout``). The role table also goes into the launch as a by-value parameter
(the preparer reads it from the device at prepare time, so it is filled before the capture). Placement changes no
value the kernel computes: the same logical CTAs do the same work, so every mode is bitwise the same.

Modes (``VLLM_GLM53_C1V_DIE_PLACE``):

- ``identity`` (default here, the bitwise reference): logical CTA = ``blockIdx.x``, every CTA reads copy 0, plain
  consecutive granules; no probe. The placer falls back to it on any probe failure.
- ``homes`` (the default; the lever, ~-2.9 us per shared layer in the kernel fixture): ``c1v/homes.py`` probes the
  die of every ``blockIdx`` of a one-CTA-per-SM grid and the home die of candidate granules; logical CTAs 0-63 go to
  die A (q-LoRA consumers, absorbed query, value-B, tokens 0-1), 64-131 to die B; each granule is homed on its
  pollers' die.

One allocation per layer instance: the tables, then the pool from the first 4 KiB boundary past them; ``handoff`` is
a view of its first words, so the handoff state keeps the pool alive.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MODES = ("identity", "homes")
DIE_PLACE_ENV = "VLLM_GLM53_C1V_DIE_PLACE"
# Logical CTAs per die group (eight heads, four tokens).
GROUP_A = tuple(range(0, 64))
GROUP_B = tuple(range(64, 128)) + tuple(range(128, 132))
# Pool granules probed per homed placement.
POOL_GRANULES = 160


def die_place_mode() -> str:
    mode = os.environ.get(DIE_PLACE_ENV, "identity") or "identity"
    if mode not in MODES:
        raise ValueError(f"{DIE_PLACE_ENV} must be one of {MODES}, got {mode!r}")
    return mode


class WorkerDiePlacement:
    """Role table, granule map and granule pool of one ``die_place`` worker instance."""

    def __init__(self, device: torch.device, *, q_tokens: int = 4, heads: int = 8, mode: str = "identity",
                 probe=None) -> None:
        from ..glm53_c1.mla_worker_layout import DIE_GRANULE_WORDS, DIE_GRID, die_place_layout

        if mode not in MODES:
            raise ValueError(f"die placement mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.layout = die_place_layout(q_tokens, heads)
        self._q_tokens, self._heads = q_tokens, heads
        self._device = torch.device(device)
        self.grid, self.granule_words = DIE_GRID, DIE_GRANULE_WORDS
        if mode == "identity":
            self.block_dies = [0] * DIE_GRID
            self.die_a = 0
        else:
            if probe is None:
                raise ValueError("the homes placement needs a HomeProbe")
            self.block_dies = probe.grid_dies(DIE_GRID)
            counts = [self.block_dies.count(0), self.block_dies.count(1)]
            self.die_a = self._choose_die_a(counts)
        self.roles = self._assign_roles()
        die_bits = [int(die != self.die_a) for die in self.block_dies]
        self.entries = [role | (bit << 16) for role, bit in zip(self.roles, die_bits)]
        self.misplaced = sum(
            int(bits != (0 if role in GROUP_A else 1))
            for role, bits in zip(self.roles, die_bits) if role in GROUP_A or role in GROUP_B)
        self._die_of_cta = {role: die for role, die in zip(self.roles, self.block_dies)}
        granules = self.layout["granules"]
        homed = mode == "homes"
        pool_granules = POOL_GRANULES if homed else granules
        table_words = self.layout["handoff_words"]
        # One zeroed allocation (a zero word never carries a launch tag): the tables, then the pool.
        self._pool = torch.zeros(table_words + (pool_granules + 1) * DIE_GRANULE_WORDS, dtype=torch.int32,
                                 device=self._device)
        self.handoff = self._pool[:table_words]
        skip = table_words + (-(self._pool.data_ptr() + 4 * table_words) % (4 * DIE_GRANULE_WORDS)) // 4
        base = self._pool.data_ptr() + 4 * skip
        self._first = skip
        addresses = [base + 4 * DIE_GRANULE_WORDS * k for k in range(pool_granules)]
        if homed:
            homes = probe.home_dies(addresses)
            free = {0: [k for k, h in enumerate(homes) if h == 0], 1: [k for k, h in enumerate(homes) if h == 1]}
            self.slots = []
            for die in self.granule_dies():
                if not free[die]:
                    raise RuntimeError(f"die placement: pool has too few granules homed on die {die}")
                self.slots.append(free[die].pop(0))
        else:
            self.slots = list(range(granules))
        self.addresses = [addresses[slot] for slot in self.slots]
        self.fill(self.handoff)

    @staticmethod
    def _choose_die_a(counts: list[int]) -> int:
        """Group A's die: fewest CTAs on the wrong die, then the smaller die."""

        def spill(a: int) -> int:
            return max(0, len(GROUP_A) - counts[a]) + max(0, len(GROUP_B) - counts[1 - a])

        return min((0, 1), key=lambda a: (spill(a), counts[a]))

    def _assign_roles(self) -> list[int]:
        """The logical CTA of every ``blockIdx``."""

        grid = self.grid
        if self.mode == "identity":
            return list(range(grid))
        blocks = {die: [b for b in range(grid) if self.block_dies[b] == die] for die in (0, 1)}
        wanted = {self.die_a: list(GROUP_A), 1 - self.die_a: list(GROUP_B)}
        idle = [cta for cta in range(grid) if cta not in GROUP_A and cta not in GROUP_B]
        roles = [-1] * grid
        spilled: list[int] = []
        for die in (0, 1):
            own = wanted[die]
            slots = blocks[die]
            spilled += own[len(slots):]
            for block, cta in zip(slots, own):
                roles[block] = cta
        rest = spilled + idle
        for block in range(grid):
            if roles[block] < 0:
                roles[block] = rest.pop(0)
        if sorted(roles) != list(range(grid)):
            raise AssertionError("die placement: the role table is not a permutation")
        return roles

    def consumers(self, word: int):
        """The logical CTAs that poll mapped word ``word``, or the die bit of a replicated copy."""

        from ..glm53_c1.mla_worker_layout import region_offsets

        offsets = region_offsets(self._q_tokens, self._heads)
        h, layout = self._heads, self.layout

        def ctas(first: int, count: int) -> tuple[int, ...]:
            return tuple(range(first, first + count))

        if word >= layout["partial_flags"]:
            return ctas(32 * ((word - layout["partial_flags"]) // 1024), 16)
        if word >= layout["replica"]:
            return 1
        if word >= offsets["kvb_value"]:
            return 0
        if word >= offsets["attention_o"]:
            return ctas(8 * (((word - offsets["attention_o"]) % (h * 512)) // 512), 8)
        if word >= offsets["q_nope"]:
            return ctas(32 * ((word - offsets["q_nope"]) // (h * 512)), 32)
        if word >= offsets["rotated_q"]:
            return ctas(32 * ((word - offsets["rotated_q"]) // (h * 64)), 32)
        if word >= offsets["q_down"]:
            return ctas(8 * (((word - offsets["q_down"]) % (h * 192)) // 192), 8)
        if word >= offsets["kva"]:
            return (128 + (word - offsets["kva"]) // 512,)
        return 0

    def granule_dies(self) -> list[int]:
        """The home die of every granule of the mapped word space: its pollers' majority die."""

        dies = []
        for granule in range(self.layout["granules"]):
            votes = [0, 0]
            for word in range(granule * self.granule_words, (granule + 1) * self.granule_words, 32):
                polled = self.consumers(word)
                if isinstance(polled, int):
                    votes[self.die_a if polled == 0 else 1 - self.die_a] += 1
                    continue
                for cta in polled:
                    votes[self._die_of_cta[cta]] += 1
            dies.append(0 if votes[0] >= votes[1] else 1)
        return dies

    def fill(self, handoff: torch.Tensor) -> None:
        if handoff.dtype != torch.int32 or handoff.numel() != self.layout["handoff_words"]:
            raise ValueError("die placement: handoff must be int32 of die_place_layout()['handoff_words'] words")
        import struct

        from ..ops.glm53_c1.prepare import register_host_words

        words = list(self.entries)
        for address in self.addresses:
            words += [address & 0xFFFFFFFF, address >> 32]
        handoff.copy_(torch.tensor(words, dtype=torch.int64).to(torch.int32).to(handoff.device))
        # The preparer reads the role table at prepare time, which runs inside vLLM's stream capture: give it the
        # host copy of the same words (no context sync while capturing).
        register_host_words(handoff.data_ptr(), struct.pack(f"<{len(words)}I", *(w & 0xFFFFFFFF for w in words)))

    def summary(self) -> str:
        counts = (self.block_dies.count(0), self.block_dies.count(1))
        return (f"die_place mode={self.mode} dies={counts[0]}/{counts[1]} die_a={self.die_a} "
                f"misplaced={self.misplaced} granules={len(self.slots)}")


class WorkerDiePlacer:
    """Every shared-layer worker's placement on one rank, sharing one probe; any probe or placement failure falls back
    to ``identity`` (bitwise the same results) with one warning."""

    def __init__(self, device: torch.device, mode: str | None = None) -> None:
        self._device = torch.device(device)
        self.mode = mode or die_place_mode()
        self.fallback: str | None = None
        self.misplaced: list[int] = []
        self._probe = None
        self.placements: list[WorkerDiePlacement] = []
        if self.mode != "identity":
            try:
                from ..glm53_c1.mla_worker_layout import DIE_GRID
                from .homes import HomeProbe

                self._probe = HomeProbe(self._device)
                dies = self._probe.sm_dies()
                grid = self._probe.grid_dies(DIE_GRID)
                logger.info("GLM-5.3 c1v attention: die placement %s on %s: probe ok, SM dies %d/%d, %d-CTA grid "
                            "dies %d/%d", self.mode, self._device, dies.count(0), dies.count(1), DIE_GRID,
                            grid.count(0), grid.count(1))
            except Exception as error:  # noqa: BLE001 - placement is an optimization only
                self._fall_back(error)

    def _fall_back(self, error: BaseException) -> None:
        self.fallback = f"{type(error).__name__}: {error}"
        logger.warning("GLM-5.3 c1v attention: die placement %s unavailable (%s); using identity", self.mode,
                       self.fallback)

    def handoff(self, q_tokens: int = 4, heads: int = 8) -> torch.Tensor:
        placement = None
        if self.fallback is None and self.mode != "identity":
            try:
                placement = WorkerDiePlacement(self._device, q_tokens=q_tokens, heads=heads, mode=self.mode,
                                               probe=self._probe)
            except Exception as error:  # noqa: BLE001 - placement is an optimization only
                self._fall_back(error)
        if placement is None:
            placement = WorkerDiePlacement(self._device, q_tokens=q_tokens, heads=heads, mode="identity")
        self.placements.append(placement)
        self.misplaced.append(placement.misplaced if placement.mode != "identity" else -1)
        return placement.handoff

    def summary(self) -> dict:
        placed = [m for m in self.misplaced if m >= 0]
        effective = self.mode if self.fallback is None else ("partial" if placed else "identity")
        return {"effective": effective, "layers": len(self.misplaced),
                "max_misplaced": max(placed) if placed else None, "fallback": self.fallback}
