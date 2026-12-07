# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How the GLM-5.3 c1 decode spreads the model over its tensor-parallel ranks (TP4 or TP8).

The two served forms: ``TP8`` (NVFP4, with routed experts out of the weight cache) and ``TP4`` (NVFP4, with the
batched lanes on). Field values are the served ones; the gate harness compares their repr.

One process serves one TP size. The c1 worker calls :func:`select` with its tensor-parallel size before it imports
any other module of this package; those modules read :data:`TOPOLOGY` (and the shapes derived from it) at import.
Reading ``TOPOLOGY`` before :func:`select` raises.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

#: Attention heads of every GLM-5.3 attention layer.
ATTENTION_HEADS = 64
#: Vocabulary rows of the LM head.
VOCAB = 154880
#: Intermediate rows of the dense FFN layers 0-2.
DENSE_INTERMEDIATE = 12288
#: Intermediate rows of each routed expert and of the shared expert.
EXPERT_INTERMEDIATE = 2048


@dataclass(frozen=True)
class Glm53Topology:
    """How one GLM-5.3 deployment spreads the model over its tensor-parallel ranks.

    Parameters
    ----------
    example : str
        The record's name (``b200-tp8``, ``gb300-tp4``); it enters the weight
        cache's directory digest at TP4.
    world : int
        Tensor-parallel ranks; every weight shard and peer exchange follows it.
    code_warm_default : bool
        Whether the MTP code warm-up runs by default (not served: kept for the record's identity).
    cache_routed_experts : bool
        Whether the weight cache packs each rank's routed-expert pages. Served: never (the decode reads vLLM's
        routed experts in place).
    every_rank_attention : bool
        Whether every attention node runs on every rank over ``rank_heads`` heads (TP4: the shared and full target
        layers, the MTP catch-up and the proposals), so the symmetric packs also cover the MTP layer 78. At TP8
        rank 0 selects and the other ranks attend.
    batched_lanes : bool
        Whether the cycle has batched (lanes > 1) builds (not served: one request slot).
    default_shards : int
        The sharded selection D(k) the decode runs with the symmetric heads: D(3) at TP8, D(2) at TP4.
    unported_levers : frozenset[str]
        TP8 cycle levers this topology's cycle has no builds of.
    opt_in_levers : frozenset[str]
        TP8 default-on bitwise levers that are opt-in here.
    """

    example: str
    world: int
    code_warm_default: bool = True
    cache_routed_experts: bool = True
    every_rank_attention: bool = False
    batched_lanes: bool = True
    default_shards: int = 3
    unported_levers: frozenset[str] = frozenset()
    opt_in_levers: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        """Reject a rank count that does not split the heads, rows and vocabulary evenly."""

        for total in (ATTENTION_HEADS, VOCAB, DENSE_INTERMEDIATE, EXPERT_INTERMEDIATE):
            if self.world < 1 or total % self.world:
                raise ValueError(f"{self.world} ranks do not split {total} evenly")

    @property
    def peers(self) -> int:
        """Return the other ranks each rank exchanges with (``world - 1``)."""

        return self.world - 1

    @property
    def rank_heads(self) -> int:
        """Return the attention heads per rank when every rank attends (the symmetric split)."""

        return ATTENTION_HEADS // self.world

    @property
    def vocab_shard(self) -> int:
        """Return the LM-head vocabulary rows each rank owns."""

        return VOCAB // self.world

    @property
    def dense_shard(self) -> int:
        """Return the dense-FFN intermediate rows each rank owns."""

        return DENSE_INTERMEDIATE // self.world

    @property
    def expert_shard(self) -> int:
        """Return each expert's intermediate rows a rank owns (vLLM's TP split)."""

        return EXPERT_INTERMEDIATE // self.world

    @property
    def record_set(self) -> str:
        """Return the c1 kernel record set of this world size (``tp4``; ``tp8x2``: eight ranks on two trays).

        It names the kernels' topology in ``ops/glm53_c1`` and the weight cache's per-topology directory level.
        """

        return {4: "tp4", 8: "tp8x2"}[self.world]


#: Eight ranks (two GB300 trays): the TP8 record with the routed experts out of the weight cache.
TP8 = Glm53Topology(example="b200-tp8", world=8, cache_routed_experts=False)
#: The FP8 TP4 record (``b300-tp4``), which the NVFP4 TP4 record below overlays.
_TP4_FP8 = Glm53Topology(
    example="b300-tp4",
    world=4,
    code_warm_default=False,
    cache_routed_experts=False,
    every_rank_attention=True,
    batched_lanes=False,
    default_shards=2,
    unported_levers=frozenset(
        {
            "absorbed_query",
            "die_place",
            "qk_split",
            "role_param",
            "self_merge",
            "shared_mailbox",
            "moe_prefetch",
            "seam",
            "htds",
            "moe_head_prefetch",
            "catchup_only_row",
            "batched_attention",
        }
    ),
    opt_in_levers=frozenset({"fused_emit", "push_regs", "probe_fast_start"}),
)
#: Four GB300 ranks: the NVFP4 TP4 record (``gb300-tp4``).
TP4 = replace(
    _TP4_FP8,
    example="gb300-tp4",
    batched_lanes=True,
    unported_levers=_TP4_FP8.unported_levers - {"batched_attention", "absorbed_query"},
    opt_in_levers=_TP4_FP8.opt_in_levers | {"absorbed_query"},
)
#: The served topologies by tensor-parallel size.
TOPOLOGIES = {4: TP4, 8: TP8}

_SELECTED: Glm53Topology | None = None


def select(world: int) -> Glm53Topology:
    """Select this process's topology by tensor-parallel size (idempotent; a different size raises).

    Parameters
    ----------
    world : int
        vLLM's tensor-parallel size (4 or 8).
    """

    global _SELECTED
    if world not in TOPOLOGIES:
        raise ValueError(f"the GLM-5.3 c1 decode serves TP4 or TP8, not TP{world}")
    chosen = TOPOLOGIES[world]
    if _SELECTED is not None and _SELECTED != chosen:
        raise RuntimeError(f"this process already serves TP{_SELECTED.world}; cannot switch to TP{world}")
    _SELECTED = chosen
    return chosen


def selected() -> Glm53Topology | None:
    """Return the selected topology, or ``None`` before :func:`select`."""

    return _SELECTED


def __getattr__(name: str) -> Glm53Topology:
    """``TOPOLOGY``: the selected topology (module-level ``__getattr__``, PEP 562)."""

    if name == "TOPOLOGY":
        if _SELECTED is None:
            raise RuntimeError(
                "glm53_c1.topology.TOPOLOGY read before glm53_c1.topology.select(tp): select the TP size first"
            )
        return _SELECTED
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
