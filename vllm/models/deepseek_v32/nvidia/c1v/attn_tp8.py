# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""S2 at TP8x2 (two GB300 trays, eight ranks): the roles, weights, state and peer-memory slices of the served
TP8 cycle (``glm53_c1``: ``binding.load_weights`` / ``load_mtp_weights``, ``state.install_shared_mailbox``)
at the served point (``glm53_c1.served.FEATURES[8]``):
symmetric heads (8 per rank, heads ``8 r .. 8 r + 7``), sharded selection D(3), the absorbed query, d8 mode 3
(every rank attends in the full layers), the shared exchange mailbox and the die-placed shared workers.

| layer kind | ranks 0-2 (selector shards) | ranks 3-5 | ranks 6-7 |
|---|---|---|---|
| full (21) | ``mla_selector_q4_shard3`` (shard = rank; exchange-free; writes the layer's ``selected_ids`` and the step's index keys), then ``mla_worker_q4_h8_fp8_full`` (``probe``, ``pushed``, ``skip_front``, ``fast_start``) on the selector's ``final`` | ``mla_worker_q4_h8_push_fp8_full`` (replicated refinement; pushes selector rank ``r - 3``'s absorbed query, appended rows and refined IDs) | ``mla_worker_q4_h8_fp8_full`` (replicated refinement, no push) |
| shared (57) | ``mla_worker_q4_h8_ids_fp8`` over the source full layer's ``selected_ids`` on this rank | ``mla_worker_q4_h8_fp8`` over the source full layer's selection slice | same |

Weights (``load_mtp_weights``, mode 3): shared layers: the rank's ``sym_attention`` pack with ``absorb_weight`` from
its ``absq_sym_attention`` pages; full layers: the rank's ``full8_attention`` pack with ``absorb_weight`` from its
``absq_full8_attention`` pages, followed on ranks 3-5 by selector rank ``r - 3``'s; selector ranks also take rank 0's
``attention`` pack for the selector.

Slices (``build_mtp_cycle``): one output slice for every shared layer (``shared_mailbox`` builds; each shared layer's
index among the model's shared layers is written into its worker ``flags``), and per full layer an output slice of
``PUSH_SLICE_BYTES`` (the mailbox, the MoE list, the latent staging and the pushed operands) followed by its selection
slice of ``shard_selection_bytes(3)`` (the workers' mailbox, then the hop region).

State (``mtp_state``): selector ranks: per full layer the selector's ticket / flags / ``select_state`` (nominal seeds),
the consumer's ticket / flags / handoff, and ``selected_ids`` ``[4, 2048]`` int32 filled with -1; other ranks: the
full-layer worker's ticket / flags / handoff; every rank: per shared layer the worker's ticket / flags and the die
placement's handoff tables (``c1v/placement.py``).
"""

from __future__ import annotations

import torch

SHARDS = 3
# Role -> entry of the served record; the selector's record also matches kShardRank = rank.
ENTRIES = {
    "selector": "glm53_c1.mla_selector_q4_shard3",
    "full": "glm53_c1.mla_worker_q4_h8_fp8_full",
    "push": "glm53_c1.mla_worker_q4_h8_push_fp8_full",
    "full8": "glm53_c1.mla_worker_q4_h8_fp8_full",
    "worker": "glm53_c1.mla_worker_q4_h8_fp8",
    "worker_ids": "glm53_c1.mla_worker_q4_h8_ids_fp8",
}
# Build arguments that tell two records of one entry apart (None: absent or false).
ARGS = {
    "full": {"probe": True, "pushed": True, "skip_front": True},
    "full8": {"probe": None, "pushed": None, "replicated_refine": True},
}
SHARED_ROWS_SLICE = "attn.shared.rows"


def roles(rank: int, shards: int = SHARDS) -> tuple[str, tuple[str, ...]]:
    """(shared-layer role, full-layer roles in launch order) of TP rank ``rank``."""

    if rank < shards:
        return "worker_ids", ("selector", "full")
    if rank < 2 * shards:
        return "worker", ("push",)
    return "worker", ("full8",)


def components(rank: int, layer: int, shared: bool, shards: int = SHARDS) -> list[tuple[str, int]]:
    """(component, owner rank) of every weight-cache file ``rank`` reads for ``layer``."""

    from ..glm53_c1 import weights as W

    if shared:
        return [("sym_attention", rank), (W.ABSORBED_SYM_COMPONENT, rank)]
    out = [(W.FULL8_COMPONENT, rank), (W.ABSORBED_FULL8_COMPONENT, rank)]
    if rank < shards:
        out.insert(0, ("attention", 0))
    elif rank < 2 * shards:
        out.append((W.ABSORBED_FULL8_COMPONENT, rank - shards))
    return out


def node_files(rank: int, node_ranks: list[int], layers: list[int], shards: int = SHARDS) -> dict[int, dict]:
    """The files this rank builds into its node's cache: every file a rank of this node (``node_ranks``, the TP ranks
    on this host) reads, split over the node's ranks by owner (``glm53_c1.served.node_share``'s rule):
    ``{layer: {component: [owners]}}``."""

    from ..glm53_c1.model import GLM53

    needed: set[tuple[int, str, int]] = set()
    for r in node_ranks:
        for layer in layers:
            for comp, owner in components(r, layer, GLM53.is_shared(layer), shards):
                needed.add((layer, comp, owner))
    mine = node_ranks.index(rank)
    out: dict[int, dict[str, list[int]]] = {}
    for layer, comp, owner in sorted(needed):
        if owner % len(node_ranks) == mine:
            out.setdefault(layer, {}).setdefault(comp, []).append(owner)
    return out


def load_layer(cache, rank: int, layer: int, shared: bool, dev, worker_names, selector_names,
               shards: int = SHARDS) -> dict[str, dict[str, torch.Tensor]]:
    """This rank's attention weights of ``layer``: ``{"worker": {...}}`` (+ ``"selector"`` on selector ranks)."""

    from ..glm53_c1 import weights as W
    from ..glm53_c1.model import GLM53

    if shared:
        pack = W.load_layer(cache, "sym_attention", rank, layer, dev, model=GLM53)
        absq = W.load_layer(cache, W.ABSORBED_SYM_COMPONENT, rank, layer, dev, model=GLM53)
        worker = {n: pack[n] for n in worker_names}
        worker["absorb_weight"] = absq["absorb_weight"]
        return {"worker": worker}
    pack = W.load_layer(cache, W.FULL8_COMPONENT, rank, layer, dev, model=GLM53)
    pages = W.load_layer(cache, W.ABSORBED_FULL8_COMPONENT, rank, layer, dev, model=GLM53)
    worker = {n: pack[n] for n in worker_names}
    worker["absorb_weight"] = pages["absorb_weight"]
    out: dict[str, dict[str, torch.Tensor]] = {"worker": worker}
    if rank < shards:
        sel = W.load_layer(cache, "attention", 0, layer, dev, model=GLM53)
        out["selector"] = {n: sel[n] for n in selector_names}
    elif rank < 2 * shards:
        # The push build's absorb pages: this rank's tiles, then selector rank (rank - k)'s.
        served = W.load_layer(cache, W.ABSORBED_FULL8_COMPONENT, rank - shards, layer, dev, model=GLM53)
        worker["absorb_weight"] = torch.cat((worker["absorb_weight"], served["absorb_weight"]))
    return out


def shared_layer_index() -> dict[int, int]:
    """Each shared target layer's index among the layers that share the exchange mailbox
    (``shared_mailbox_layers``), which its worker reads from ``flags`` (``install_shared_mailbox``)."""

    from ..glm53_c1.state import shared_mailbox_layers

    return {layer: index for index, layer in enumerate(shared_mailbox_layers())}


def install_shared_mailbox(flags: torch.Tensor, layer: int) -> None:
    from ..glm53_c1.mla_worker_layout import MOE_PREFETCH_OFFSET, MOE_PREFETCH_WORDS, SHARED_MAILBOX_INDEX_WORD

    if flags.numel() != MOE_PREFETCH_OFFSET + MOE_PREFETCH_WORDS:
        raise RuntimeError(f"GLM-5.3 c1v attention: worker flags hold {flags.numel()} words, expected "
                           f"{MOE_PREFETCH_OFFSET + MOE_PREFETCH_WORDS}")
    flags[MOE_PREFETCH_OFFSET + SHARED_MAILBOX_INDEX_WORD] = shared_layer_index()[layer]


def mailbox_slices(groups: list[list[int]]) -> list[tuple[str, int]]:
    """The index-key completion's slices, the shared layers' one output slice, then per full layer its output slice
    directly followed by its selection slice (the reservation order and sizes the kernels were built with)."""

    from ..glm53_c1.mla_selector_layout import shard_selection_bytes
    from ..glm53_c1.mla_worker_layout import MOE_LIST_BYTES, PUSH_SLICE_BYTES, mailbox_bytes
    from .keys import IndexKeyCompletion

    out: list[tuple[str, int]] = list(IndexKeyCompletion.slices())
    if any(len(g) > 1 for g in groups):
        out.append((SHARED_ROWS_SLICE, mailbox_bytes(4) + MOE_LIST_BYTES))
    for group in groups:
        full = group[0]
        out += [(f"attn.{full}.rows", PUSH_SLICE_BYTES), (f"attn.{full}.sel", shard_selection_bytes(SHARDS))]
    return out
