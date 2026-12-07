# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The one configuration the GLM-5.3 c1 decode serves, and the server-side weight-cache build.

The cycle's ~80 environment switches resolve into one feature set; the served build uses exactly one
point per topology. This module states that point (:data:`FEATURES`) and the functions that turn it into the
weight-cache components the cycle reads and the per-node build
(:func:`build_weight_cache`: each node writes every rank's
missing files, its local ranks taking equal shares; no routed experts; the TP group barriers before any rank loads).

The served component lists equal the served build's logged weight-cache lines (TP4: ``attention, ffn, sym_attention,
full8_attention, absq_full8_attention``; TP8: ``attention, ffn, sym_attention, shard3_attention, absq_sym_attention,
catchup3_attention, full8_attention, absq_full8_attention``).
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger

from .topology import TOPOLOGY

logger = init_logger(__name__)

if TYPE_CHECKING:
    from .experts import RoutedExpertBuffers


@dataclass(frozen=True)
class ServedFeatures:
    """The cycle features resolved at the served options (cf. ``Glm53Runtime._features`` subset that the model
    state depends on)."""

    #: Symmetric heads (the default with the MTP cycle: on).
    symmetric_heads: bool
    #: Sharded selection D(k) (``topology.default_shards``: D(2) at TP4, D(3) at TP8).
    shards: int
    #: Absorbed query pages of the shared layers (TP8 default on; TP4 opt-in, off).
    absorbed_query: bool
    #: The sharded MTP catch-up (TP8: on; TP4: the every-rank layout has its own catch-up form).
    catchup_sharded: bool
    #: The d8 full-layer form (mode 3 = every rank attends: the D(3) default at TP8; TP4 always every-rank).
    d8_probe: int


#: The served features per tensor-parallel size.
FEATURES = {
    # TP4: the every-rank layout; its catch-up always takes the full layers' every-rank attention
    # (``catchup_sharded_enabled`` is ``shards != 1`` there) and its loaders never read the d8 mode.
    4: ServedFeatures(symmetric_heads=True, shards=2, absorbed_query=False, catchup_sharded=True, d8_probe=0),
    8: ServedFeatures(symmetric_heads=True, shards=3, absorbed_query=True, catchup_sharded=True, d8_probe=3),
}
#: This process's served features.
SERVED = FEATURES[TOPOLOGY.world]


def cache_components(
    symmetric_heads: bool,
    shards: int,
    absorbed_query: bool = False,
    catchup_sharded: bool = False,
    d8_probe: int = 0,
) -> list[str]:
    """Return the optional weight-cache components the layout reads.

    The ``attention`` and ``ffn`` components, the head and the MTP projection are always read.
    """

    from .weights import ABSORBED_FULL8_COMPONENT, ABSORBED_SYM_COMPONENT, FULL8_COMPONENT

    needed: list[str] = []
    if symmetric_heads:
        needed.append("sym_attention")
    if TOPOLOGY.every_rank_attention:
        if shards != 1 or d8_probe == 3 or catchup_sharded:
            needed += [FULL8_COMPONENT, ABSORBED_FULL8_COMPONENT]
        if absorbed_query:
            needed.append(ABSORBED_SYM_COMPONENT)
    else:
        if shards != 1:
            needed.append(f"shard{shards}_attention")
        if absorbed_query:
            needed.append(ABSORBED_SYM_COMPONENT)
        if catchup_sharded:
            needed.append(f"catchup{shards}_attention")
        if d8_probe == 3:
            needed += [FULL8_COMPONENT, ABSORBED_FULL8_COMPONENT]
    return needed


def served_components() -> tuple[str, ...]:
    """Return every weight-cache component the served cycle reads, in the served build order."""

    features = SERVED
    return (
        "attention",
        "ffn",
        *cache_components(
            features.symmetric_heads,
            features.shards,
            absorbed_query=features.absorbed_query,
            catchup_sharded=features.catchup_sharded,
            d8_probe=features.d8_probe,
        ),
    )


def node_share(rank: int, world: int, nodes: int) -> tuple[int, ...]:
    """Return the ranks whose weight-cache files TP rank ``rank`` writes on its node.

    A rank also loads other ranks' files (every rank's MTP projection, selector rank ``r - k``'s absorbed pages,
    rank 0's layer-78 selector pack), so each node builds every rank's files, its local ranks taking equal shares.
    """

    local = max(world // max(nodes, 1), 1)
    return tuple(other for other in range(world) if other % local == rank % local)


def build_weight_cache(
    cache: Path, checkpoint: Path, ranks: tuple[int, ...], device: torch.device, *, log: bool = True
) -> int:
    """Build the missing weight-cache files of ``ranks`` from the checkpoint.

    Every layer's served components (:func:`served_components`), the head and MTP projection files of ``ranks``, and
    the shared embedding when no local rank wrote it yet (atomic writes), packed on ``device``. No routed expert is
    packed: the cycle reads vLLM's in place. Existing files are kept, so a complete cache costs only the existence
    checks. Returns the number of files written. The caller barriers its TP group before any rank loads.

    Parameters
    ----------
    cache : Path
        The weight cache base directory (node-local).
    checkpoint : Path
        The served checkpoint directory (``nvidia/GLM-5.3-NVFP4`` at the pinned revision).
    ranks : tuple[int, ...]
        The ranks whose files this call writes (:func:`node_share`).
    device : torch.device
        The GPU that packs.
    """

    from .model import GLM53
    from .weights import LAYERS, MTP_LAYER, build_head, build_layer, build_mtp
    from .checkpoint import CheckpointReader

    started = time.monotonic()
    components = served_components()
    reader = CheckpointReader(Path(checkpoint), memoize=True, device=device)
    written = 0
    for layer in (*range(LAYERS), MTP_LAYER):
        written += len(build_layer(reader, Path(cache), layer, model=GLM53, components=components, ranks=ranks))
    written += len(build_head(reader, Path(cache), model=GLM53, ranks=ranks))
    written += len(build_mtp(reader, Path(cache), model=GLM53, ranks=ranks))
    torch.cuda.empty_cache()
    if log:
        logger.info("glm53_c1_weight_cache %s", json.dumps({
            "ranks": list(ranks), "files_written": written, "seconds": round(time.monotonic() - started, 1),
            "components": list(components), "routed_experts": bool(TOPOLOGY.cache_routed_experts),
        }))
    return written


#: Target decoder layers of the cycle (cf. ``Glm53Runtime.layers``: all 78).
CYCLE_LAYERS = tuple(range(78))


def cycle_weights(
    cache: Path, rank: int, routed_experts: Mapping[int, RoutedExpertBuffers] | None
) -> dict[str, torch.Tensor]:
    """Return this rank's cycle weights under the kernels' extern names (the ``load_mtp_weights`` call).

    Loads onto the current CUDA device from the weight cache (:func:`build_weight_cache`), with the routed experts
    bound from vLLM's tensors (:func:`.experts.materialize_experts` per layer 3-78). The served arguments: the model's
    BF16 draft heads (``fp8_draft_heads`` off), the symmetric heads, D(2) / D(3) and, at TP8, d8 mode 3.

    Parameters
    ----------
    cache : Path
        The weight cache base directory.
    rank : int
        TP rank.
    routed_experts : Mapping[int, RoutedExpertBuffers] or None
        Every MoE layer's in-place expert views (layers 3-77 NVFP4, 78 BF16).
    """

    from .binding import load_mtp_weights
    from .model import GLM53

    features = SERVED
    return load_mtp_weights(
        rank,
        CYCLE_LAYERS,
        Path(cache),
        model=GLM53,
        fp8_draft_heads=False,
        symmetric_heads=features.symmetric_heads,
        shards=features.shards,
        d8_probe=features.d8_probe,
        routed_experts=routed_experts,
    )


def fill_htds(rank: int, cache: Path, embedding: torch.Tensor, tensors: Mapping[str, torch.Tensor],
              kernel_cache: Path | None = None) -> dict[str, float | int]:
    """Fill HTDS-core's draft-head inputs in place (TP8 only; ``binding.load_htds_weights`` after bind).

    ``mtp.htds.hnorm``, ``mtp.htds.pages`` and the FP32 token table ``mtp.htds.table`` (built on this GPU by the
    preprocess kernel, :mod:`.htds`). ``embedding`` is the bound ``embedding`` weight.
    """

    from .binding import load_htds_weights
    from .model import GLM53

    if TOPOLOGY.world != 8:
        raise ValueError("HTDS is a TP8 lever (unported at TP4)")
    return load_htds_weights(rank, Path(cache), embedding, tensors, kernel_cache, model=GLM53)


#: The state externs whose initial contents R2 computes (the plan marks them ``{"computed": name}``; every other state
#: extern's initial bytes are plan data). TP8's HTDS inputs are filled by :func:`fill_htds`.
COMPUTED_STATE = ("rope_table",)


def init_state(name: str, tensor: torch.Tensor) -> None:
    """Fill one computed state extern in place, as the cycle's state initializer does.

    ``rope_table``: the model's FP32 ``[capacity, 64]`` interleaved RoPE table (``ModelSpec.rope_table``), computed on
    the tensor's device as vLLM computes its rotary cache.

    Parameters
    ----------
    name : str
        The extern (:data:`COMPUTED_STATE`).
    tensor : torch.Tensor
        The allocated extern, overwritten.
    """

    from .model import GLM53

    if name == "rope_table":
        tensor.copy_(GLM53.rope_table(int(tensor.shape[0]), device=tensor.device))
        return
    raise KeyError(f"R2 computes {COMPUTED_STATE} (and the HTDS inputs via fill_htds), not {name!r}")


# --- the model facts the host reads ---

#: Tokens and rows one cycle advances and writes (``Glm53HostModel.tokens_per_cycle`` / ``rows_per_cycle``), drafts.
TOKENS_PER_CYCLE = 4
ROWS_PER_CYCLE = 6
DRAFTS = 3
#: The selector scans keys in 128-key tiles (two host blocks); the cycle's capacity is a multiple of 128.
POSITION_GRANULARITY = 128
#: The drafter's BF16 MTP-layer experts load under vLLM's Triton MoE (dense checkpoint rows).
DRAFT_MOE_BACKENDS = {"flashinfer_cutlass": "triton"}
#: The vLLM NVFP4 MoE backend whose experts the in-place builds read.
SHARED_MOE_BACKENDS = ("flashinfer_cutlass",)


def mla_layers() -> tuple[int, ...]:
    """Return target layers 0-77 and the MTP layer 78 (the layers with MLA caches)."""

    return (*range(78), 78)


def index_layers() -> frozenset[int]:
    """Return the full target layers and the MTP layer (the layers with DSA index keys)."""

    from .model import GLM53

    return frozenset(layer for layer in mla_layers() if not GLM53.is_shared(layer))


def expert_layers() -> frozenset[int]:
    """Return the MoE layers (after the dense ones) and the MTP layer."""

    from .binding import DENSE_LAYERS

    return frozenset((*range(DENSE_LAYERS, 78), 78))


def cycle_capacity(max_positions: int, lookahead: int) -> int:
    """Return the cycle's context capacity for vLLM's ``max_model_len``.

    The cycle overshoots by ``TOKENS_PER_CYCLE * (lookahead + 1) + ROWS_PER_CYCLE`` rows; the selector bounds the
    whole at ``MAX_CONTEXT`` keys (every rank refuses here, before any collective).

    Parameters
    ----------
    max_positions : int
        vLLM's ``max_model_len``.
    lookahead : int
        Cycles the host keeps in flight beyond the confirmed one.
    """

    from .mla_selector_layout import MAX_CONTEXT

    margin = TOKENS_PER_CYCLE * (lookahead + 1) + ROWS_PER_CYCLE
    if -(-(max_positions + margin) // 128) * 128 > MAX_CONTEXT:
        limit = (MAX_CONTEXT - margin) // 128 * 128
        raise ValueError(
            f"max_model_len {max_positions} + {margin} cycle rows exceeds the MLA selector's "
            f"{MAX_CONTEXT} keys; use --max-model-len {limit} or less"
        )
    return -(-(max_positions + margin) // 128) * 128
