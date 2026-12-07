# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The c1 cycle's weights under the kernels' extern names (:func:`load_weights`, :func:`load_mtp_weights`).

A preamble states the served values of the environment switches the loaders consult.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path

import torch

from . import s1_pages
from .experts import RoutedExpertBuffers
from .model import GLM53, ModelSpec
from .pages import fp8_draft_head, pack_eh_shard
from .served import SERVED
from .topology import TOPOLOGY

# ---------------------------------------------------------------------------------------------------------------
# The served values of the environment switches the loaders consult (the served build set none of them;
# TP8x2 set only CODE_WARM=0, which no loader reads). Each stub returns the default at the served point.
# ---------------------------------------------------------------------------------------------------------------


def absorbed_query_enabled(symmetric_heads: bool) -> bool:
    """``absorbed_query_enabled`` at the served point (``GLM53_ABSORBED_Q`` unset)."""

    return symmetric_heads and SERVED.absorbed_query


def catchup_sharded_enabled(shards: int, requested: bool | None = None) -> bool:
    """``catchup_sharded_enabled`` at the served point (``GLM53_CATCHUP_SHARDED`` unset)."""

    if requested is not None:
        return bool(requested)
    return shards != 1 and SERVED.catchup_sharded


def d8_probe_mode(shards: int, symmetric_heads: bool, **_: object) -> int:
    """``d8_probe_mode`` at the served point (``GLM53_D8_PROBE`` unset)."""

    return SERVED.d8_probe if (shards, symmetric_heads) == (SERVED.shards, SERVED.symmetric_heads) else 0


def reject_unported(**options: object) -> None:
    """Raise if a TP8-only option is enabled on a topology that has no build of it."""

    enabled = sorted(name for name, value in options.items() if value and name in TOPOLOGY.unported_levers)
    if enabled:
        raise ValueError(f"the TP{WORLD} cycle has no {', '.join(enabled)} build (a TP8 lever)")


def s1_enabled(symmetric_heads: bool = True) -> bool:
    """Whether S1 is on: the shared layers' K-split input projection is off (``GLM53_S1`` unset)."""

    return False


class fp8_draft:  # noqa: N801 - stands for the FP8 draft MoE module at the served point
    """The FP8 draft MoE is off at four and eight ranks (``FP8_DRAFT_DEFAULT``): layer 78 stays BF16."""

    @staticmethod
    def fp8_draft_moe_enabled() -> bool:
        return False

    @staticmethod
    def cast_draft_moe_inputs(*args: object, **kwargs: object) -> None:
        raise NotImplementedError("the served c1 decode runs layer 78's MoE in BF16 (no FP8 draft MoE)")


# --- no-MTP weights, FP8 ---


LAYERS = 78


DENSE_LAYERS = 3


WORLD = TOPOLOGY.world


# Operator input names, in schema order, that the caller binds per layer.
WORKER_INPUTS = (
    "gamma_x",
    "input_weight",
    "gamma_q",
    "query_weight",
    "absorb_weight",
    "gamma_kv",
    "kv_cache",
    "pe_cache",
    "kvb_weight",
    "o_weight",
    "full_epoch",
    "flags",
    "handoff",
)


SELECTOR_INPUTS = (
    "gamma_x",
    "qaki_weight",
    "wis_weight",
    "key_gamma",
    "key_bias",
    "gamma_q",
    "wqb_weight",
    "index_key_cache",
    "full_epoch",
    "flags",
    "select_state",
)


# Rank 0's inputs on a layer without an indexer (the exchange-only selector).
SHARED_SELECTOR_INPUTS = ("full_epoch", "flags")


MOE_INPUTS = (
    "gamma",
    "router_weight",
    "correction_bias",
    "routed_up",
    "routed_down",
    "shared_up",
    "shared_down",
    "full_epoch",
    "flags",
)


def attention_inputs(rank: int, shared: bool = False) -> tuple[str, ...]:
    """Per-layer attention tensor names bound by the caller for ``rank``.

    Parameters
    ----------
    rank : int
        Physical rank.
    shared : bool
        Whether the layer has no indexer (a GLM-5.3 IndexCache shared layer),
        which leaves rank 0 only its launch state.
    """

    if rank == 0:
        return SHARED_SELECTOR_INPUTS if shared else SELECTOR_INPUTS
    return WORKER_INPUTS


# The routed experts' inputs of a MoE layer (the only ones an expert layout changes).
ROUTED_INPUTS = frozenset(("routed_up", "routed_down"))


def load_ffn(
    cache: Path,
    rank: int,
    layer: int,
    device: torch.device,
    model: ModelSpec,
    routed_experts: Mapping[int, RoutedExpertBuffers] | None,
) -> dict[str, torch.Tensor]:
    """Load one layer's cached feed-forward weights, a MoE layer's routed experts from ``routed_experts``.

    Parameters
    ----------
    cache : Path
        Base of the weight cache.
    rank, layer : int
        Physical rank and decoder layer (a MoE layer or the MTP layer).
    device : torch.device
        Destination device.
    model : ModelSpec
        Model whose revision keys the cache.
    routed_experts : Mapping[int, RoutedExpertBuffers] or None
        The colocated routed experts per MoE layer
        (``expert_layout_fp8.py``): the layer's
        ``routed_up``/``routed_down`` are its buffers and the cache's packed
        pages are not read. None: everything from the cache.

    Returns
    -------
    dict[str, torch.Tensor]
        The layer's FFN tensors by input name.
    """

    from .weights import load_layer

    if routed_experts is None or layer < DENSE_LAYERS:
        return load_layer(cache, "ffn", rank, layer, device, model=model)
    if layer not in routed_experts:
        raise ValueError(f"no colocated routed experts for MoE layer {layer}")
    loaded = load_layer(cache, "ffn", rank, layer, device, model=model, skip=ROUTED_INPUTS)
    loaded.update(routed_experts[layer].kernel_inputs())
    return loaded


def load_weights(
    rank: int,
    layers: tuple[int, ...],
    cache: Path,
    *,
    model: ModelSpec = GLM53,
    symmetric_heads: bool = False,
    shards: int = 1,
    absorbed_query: bool = False,
    routed_experts: Mapping[int, RoutedExpertBuffers] | None = None,
) -> dict[str, torch.Tensor]:
    """Load this rank's cached weights under the step graph's names.

    Parameters
    ----------
    rank : int
        Physical TP rank; weights load onto the current device (``cuda:rank`` on one host).
    layers : tuple[int, ...]
        Decoder layers of the step graph.
    cache : Path
        Base of the read-once weight cache (``weights``).
    model : ModelSpec
        Model whose revision keys the cache and whose layer kinds apply.
    symmetric_heads : bool
        Symmetric heads: every rank, rank 0 included, loads the
        shared layers' symmetric (eight-head at TP8) worker weights from the ``sym_attention``
        cache component instead of its default attention inputs.
    shards : int
        Sharded selection D(k): in the full layers, ranks
        ``0 .. k-1`` load rank 0's selector weights and the other ranks their
        wider worker pack (the ``shard<k>_attention`` cache component), or,
        with ``TOPOLOGY.every_rank_attention`` (TP4), their own symmetric pack
        of the every-rank attention (``full8_attention``). 1: unsharded.
    absorbed_query : bool
        Absorbed query (needs ``symmetric_heads``): the
        shared layers' ``absorb_weight`` is their absorbed query page set
        from the ``absq_sym_attention`` cache component instead of
        ``sym_attention``'s absorbed-query pages.
    routed_experts : Mapping[int, RoutedExpertBuffers] or None
        Colocated routed experts of every MoE layer of ``layers``
        (:func:`load_ffn`); None (default): the cache's packed pages. Only the
        MTP cycle registers colocated MoE builds (its
        ``expert_layout``); this step graph's operators read packed pages.

    Returns
    -------
    dict[str, torch.Tensor]
        Weight tensors named as the step graph's externs.
    """

    if absorbed_query and not symmetric_heads:
        raise ValueError("the absorbed query pages are the symmetric heads' shared layers'")
    # The caller's current device (cuda:rank on one host; rank % ranks-per-node when the TP
    # group spans NVL72 trays, as in the gb300-tp16 loaders).
    device = torch.device("cuda", torch.cuda.current_device())
    # The weight cache needs safetensors, which the graph's other users do not.
    from .weights import ABSORBED_SYM_COMPONENT, FULL8_COMPONENT, load_head, load_layer

    head = load_head(cache, rank, device, model=model)
    tensors = {
        "embedding": head["embedding"],
        "norm_weight": head["norm_weight"],
        "lm_head": head["lm_head"],
    }
    for layer in layers:
        shared = model.is_shared(layer)
        symmetric = symmetric_heads and shared
        # Whose cache file this rank loads: rank 0's selector pack on every
        # selector rank of a sharded full layer.
        attention_rank = rank
        if symmetric:
            attention = ("sym_attention", WORKER_INPUTS)
        elif shards != 1 and not shared and rank < shards:
            attention = ("attention", attention_inputs(0, shared))
            attention_rank = 0
        elif shards != 1 and not shared:
            # TP4's every-rank attention has no wider worker packs: the worker ranks load their symmetric pack.
            pack = FULL8_COMPONENT if TOPOLOGY.every_rank_attention else f"shard{shards}_attention"
            attention = (pack, WORKER_INPUTS)
        else:
            attention = ("attention", attention_inputs(rank, shared))
        for component, names in (attention, ("ffn", ffn_inputs(layer))):
            if rank == 0 and component == "attention" and shared:
                continue  # the exchange-only selector has no weights
            if component == "ffn":
                loaded = load_ffn(cache, rank, layer, device, model, routed_experts)
            else:
                loaded = load_layer(cache, component, attention_rank, layer, device, model=model)
            for name in names:
                if name in loaded:
                    key = "ffn" if component == "ffn" else "attention"
                    tensors[f"layers.{layer}.{key}.{name}"] = loaded[name]
        if symmetric and absorbed_query:
            pages = load_layer(cache, ABSORBED_SYM_COMPONENT, rank, layer, device, model=model)
            tensors[f"layers.{layer}.attention.absorb_weight"] = pages["absorb_weight"]
    return tensors


# --- no-MTP weights, NVFP4 ---


#: The dense layers' feed-forward inputs, in operator order (FP8 W8A8: ``act_inv_scales``).
DENSE_INPUTS = ("gamma", "dense_up", "dense_down", "act_inv_scales", "full_epoch", "flags")


#: The NVFP4 MoE layers' feed-forward inputs, in operator order (``expert_scales`` after the shared pages).
MOE_INPUTS_NVFP4 = (*MOE_INPUTS[:-2], "expert_scales", *MOE_INPUTS[-2:])  # noqa: F821 (FP8 source)


def ffn_inputs(layer: int) -> tuple[str, ...]:
    """Per-layer feed-forward tensor names bound by the caller for target layer ``layer``.

    Parameters
    ----------
    layer : int
        Target decoder layer (0-77): the W8A8 dense inputs below ``DENSE_LAYERS``, the
        NVFP4 MoE inputs above.
    """

    return DENSE_INPUTS if layer < DENSE_LAYERS else MOE_INPUTS_NVFP4  # noqa: F821


# --- MTP weights, FP8 ---


MTP_LAYER = LAYERS  # model.layers.78


#: Externs of the FP8 draft heads: the E4M3 shard and its FP32 row scales.
DRAFT_HEAD = ("mtp.draft_head.weight", "mtp.draft_head.scales")


#: Whether every attention node runs on every rank over :data:`RANK_HEADS` heads (module docstring,
#: "Every-rank layout"; ``topology.TOPOLOGY.every_rank_attention``, the TP4 layout).
EVERY_RANK = TOPOLOGY.every_rank_attention


#: Attention heads every rank runs in the every-rank layout's nodes (64 heads over ``WORLD`` ranks; eight at TP8,
#: the symmetric heads' and d8 mode 3's split).
RANK_HEADS = TOPOLOGY.rank_heads


#: The every-rank layout's sharded selection D(k): one worker rank serves each selector rank (D(2) at TP4).
EVERY_RANK_SHARDS = WORLD // 2


#: The cycle builders' default ``symmetric_heads`` and ``shards``: TP8's unsharded rank-0 selection, or the
#: every-rank layout, which has no other form.
DEFAULT_SYMMETRIC_HEADS = EVERY_RANK


DEFAULT_SHARDS = EVERY_RANK_SHARDS if EVERY_RANK else 1


#: Weight inputs of the sharded catch-up's selector ranks above 0 (rank 0's selector pack of layer 78) and of its
#: workers (``mtp.catchup.attention.*``). In the every-rank layout the workers' push builds take only their query
#: pages followed by the served selector rank's absorbed query tiles (``mtp.catchup.attention.query_weight``).
CATCHUP_SELECTOR_WEIGHTS = SELECTOR_INPUTS[:7]


CATCHUP_WORKER_WEIGHTS = (
    ("query_weight",)
    if EVERY_RANK
    else tuple(name for name in WORKER_INPUTS if name not in ("kv_cache", "pe_cache", "full_epoch", "flags", "handoff"))
)


#: The every-rank layout's batched shared worker's ``absorb_weight`` (the ``absq_sym_attention`` pages), bound
#: beside the one-lane shared workers' ``sym_attention`` pages as ``layers.<L>.attention.<this name>``.
LANES_ABSORB_WEIGHT = "lanes_absorb_weight"


def check_every_rank_layout(symmetric_heads: bool, shards: int) -> None:
    """Reject a cycle layout the every-rank topology cannot run (module docstring, "Every-rank layout").

    Every rank attends over :data:`RANK_HEADS` heads in every attention node, so
    the shared layers need the symmetric heads and the full layers D(k)'s
    every-rank attention with one worker rank per selector rank
    (:data:`EVERY_RANK_SHARDS`). TP8 accepts every layout here.

    Parameters
    ----------
    symmetric_heads : bool
        The cycle's symmetric heads.
    shards : int
        The cycle's sharded selection D(k).
    """

    if EVERY_RANK and (not symmetric_heads or shards != EVERY_RANK_SHARDS):
        raise ValueError(
            f"the TP{WORLD} cycle runs the symmetric heads with D({EVERY_RANK_SHARDS}), not "
            f"symmetric_heads={symmetric_heads}, shards={shards}"
        )


#: HTDS-core's draft-head inputs, name -> (shape, dtype): the replicated
#: ``hnorm`` weight, this rank's 64 x 6 hidden-half ``eh_proj`` pages (bytes of
#: ``pages.pack_eh_shard``) and the FP32 token table
#: (``htds.py``, ``TABLE_ROWS`` rows).
HTDS_TENSORS: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
    "mtp.htds.hnorm": ((6144,), torch.float32),
    "mtp.htds.pages": ((64 * 6 * 24576,), torch.uint8),
    "mtp.htds.table": ((154881, 6144), torch.float32),
}


def load_htds_weights(
    rank: int,
    cache: Path,
    embedding: torch.Tensor,
    htds: Mapping[str, torch.Tensor],
    artifacts: Path,
    *,
    model: ModelSpec = GLM53,
) -> dict[str, float | int]:
    """Fill HTDS-core's draft-head inputs (:func:`allocate_htds_tensors`) in place.

    ``mtp.htds.hnorm`` gets the replicated ``hnorm`` weight (FP32);
    ``mtp.htds.pages`` this rank's 64 x 6 hidden-half ``eh_proj`` pages (rows
    ``3072 (rank % 2)`` .. of rank ``4 + rank // 2``'s ``mtp_preprocess``
    pack); ``mtp.htds.table`` the FP32 token table, built on this GPU by the
    preprocess itself (``htds.py``) from
    ``embedding``, ``enorm`` and the four embedding-half shards
    (deterministic; the same table on every rank). The temporaries are freed
    on return.

    Parameters
    ----------
    rank : int
        Physical TP rank.
    cache : Path
        Weight cache base (``weights``; the ``mtp`` component of
        every rank is read).
    embedding : torch.Tensor
        The rank's BF16 ``[154880, 6144]`` embedding table on its GPU.
    htds : Mapping[str, torch.Tensor]
        The tensors to fill, from :func:`allocate_htds_tensors`.
    artifacts : Path
        Kernel artifact cache for the table build.
    model : ModelSpec
        Model whose checkpoint revision keys the cache.

    Returns
    -------
    dict[str, float | int]
        ``seconds`` the load and build took and ``peak_extra_bytes``, the
        most device memory they held at once beyond what was allocated
        before (the temporaries; compare with ``token_table.BUILD_BYTES``).
    """

    from .weights import load_mtp

    from .htds import build_token_table

    device = embedding.device
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    own = load_mtp(cache, rank, device, model=model)
    htds["mtp.htds.hnorm"].copy_(own["hnorm"].float())
    enorm = own["enorm"].float().contiguous()
    del own
    hidden = load_mtp(cache, 4 + rank // 2, device, model=model)["eh_proj"]
    half = rank % 2
    htds["mtp.htds.pages"].copy_(pack_eh_shard(hidden)[64 * half : 64 * half + 64].reshape(-1))
    del hidden
    pages = [pack_eh_shard(load_mtp(cache, s, device, model=model)["eh_proj"]).reshape(-1) for s in range(4)]
    build_token_table(embedding, enorm, None, artifacts, eh_pages=pages, out=htds["mtp.htds.table"])
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    del pages, enorm
    # The freed temporaries go back to the driver: the capture reserve is for every allocator.
    torch.cuda.empty_cache()
    return {
        "seconds": round(time.perf_counter() - started, 3),
        "peak_extra_bytes": peak,
    }


def load_mtp_weights(
    rank: int,
    layers: tuple[int, ...],
    cache: Path,
    *,
    model: ModelSpec = GLM53,
    fp8_draft_heads: bool = False,
    symmetric_heads: bool = DEFAULT_SYMMETRIC_HEADS,
    shards: int = DEFAULT_SHARDS,
    absorbed_query: bool | None = None,
    catchup_sharded: bool | None = None,
    d8_probe: int | None = None,
    routed_experts: Mapping[int, RoutedExpertBuffers] | None = None,
) -> dict[str, torch.Tensor]:
    """Load this rank's cached target and predictor weights under the cycle's names.

    The every-rank layout (module docstring, TP4): the shared layers bind every
    rank's :data:`RANK_HEADS`-head pack (``sym_attention``). The full target
    layers bind, on selector ranks ``0 .. k-1``, rank 0's selector pack and the
    rank's own pack under ``<layer>.attention.probe.*`` (the consumer's), and on
    worker rank ``k + s`` its own pack (``full8_attention``) whose
    ``query_weight`` is followed by selector rank ``s``'s absorbed query tiles
    (``absq_full8_attention``), which the push build projects. Layer 78 binds
    every rank's pack as ``layers.78.attention.*`` (the proposals' anchored
    workers and the catch-up's consumer and push build); the catch-up's
    selectors take rank 0's selector pack of layer 78 under
    ``mtp.catchup.attention.*``, its push builds ``mtp.catchup.attention.
    query_weight`` (the pack's query pages, then the served rank's absorbed
    tiles; ``layers.78.attention.query_weight`` holds its own pages, a separate
    tensor).

    Parameters
    ----------
    rank : int
        Physical TP rank; weights load onto the current device (``cuda:rank`` on one host).
    layers : tuple[int, ...]
        Target decoder layers of the cycle graph.
    cache : Path
        Base of the read-once weight cache (``weights``), built
        with the MTP component (every-rank layout: and ``--symmetric-heads
        --full8``).
    model : ModelSpec
        Model whose revision keys the cache and whose layer kinds apply.
    fp8_draft_heads : bool
        Also quantize the loaded BF16 ``lm_head`` shard into the FP8 draft
        heads' ``mtp.draft_head.*`` tensors.
    symmetric_heads : bool
        Symmetric heads: shared target layers' attention weights
        are every rank's eight-head worker pack (``sym_attention`` component).
    shards : int
        Sharded selection D(k): the full target layers' roles
        (:func:`load_weights`). 1: unsharded.
    absorbed_query : bool or None
        Absorbed query (``absorbed``): bind the shared layers' absorbed
        query pages (``absq_sym_attention``); the every-rank layout binds them
        as ``layers.<L>.attention.lanes_absorb_weight`` (:data:`LANES_ABSORB_WEIGHT`,
        its batched shared worker's only) and keeps ``absorb_weight``. None (default):
        ``GLM53_ABSORBED_Q`` (:func:`absorbed_query_enabled`: on with
        the symmetric heads unless ``0``).
    catchup_sharded : bool or None
        Sharded catch-up attention (module docstring): ranks ``1 .. k-1``
        also load rank 0's layer-78 selector pack, ranks ``k .. 7`` their
        ``catchup<k>_attention`` wider worker pack, under
        ``mtp.catchup.attention.*``. None (default):
        :func:`catchup_sharded_enabled`.
    d8_probe : int or None
        The d8 study's full-layer form (:func:`d8_probe_mode`). Mode 3 (every
        rank attends) loads every rank's eight-head pack of each full target
        layer (``full8_attention`` with its ``absq_full8_attention`` pages):
        the worker ranks in place of their wider pack, the selector ranks
        under ``<layer>.attention.probe.*``; worker rank ``k + s``'s
        ``absorb_weight`` also holds selector rank ``s``'s pages after its own.
        None (default): :func:`d8_probe_mode` (mode 3 with D(3)). The
        every-rank layout always loads its own form (above) and ignores it.
    routed_experts : Mapping[int, RoutedExpertBuffers] or None
        The host-engine aggregate deployment's routed experts of every MoE
        layer of ``layers`` and of the MTP layer, in the host's layout
        (``expert_layout_fp8.py``: checkpoint rows colocated, or
        vLLM's FLASHINFER_TRTLLM experts): their buffers are bound as
        ``routed_up``/``routed_down`` and the cache's packed pages are never
        read. The operators must be registered with the buffers'
        ``layout``. None (default): the cache's packed pages.

    Returns
    -------
    dict[str, torch.Tensor]
        Weight tensors named as the cycle graph's externs.
    """

    # The cache readers need safetensors, which the CPU tests of mtp_state do not.
    from .weights import load_layer, load_mtp

    from .binding import load_ffn, load_weights

    check_every_rank_layout(symmetric_heads, shards)
    # The caller's current device (cuda:rank on one host; rank % ranks-per-node when the TP
    # group spans NVL72 trays, as in the gb300-tp16 loaders).
    device = torch.device("cuda", torch.cuda.current_device())
    if absorbed_query is None:
        absorbed_query = absorbed_query_enabled(symmetric_heads)
    reject_unported(absorbed_query=absorbed_query)
    tensors = load_weights(
        rank,
        layers,
        cache,
        model=model,
        symmetric_heads=symmetric_heads,
        shards=shards,
        # The every-rank layout's one-lane shared workers read sym_attention's pages; only its batched
        # shared worker reads the absorbed pages, under their own name (below).
        absorbed_query=absorbed_query and not EVERY_RANK,
        routed_experts=routed_experts,
    )
    if EVERY_RANK:
        _load_every_rank_weights(tensors, rank, layers, cache, device, model=model, shards=shards)
        if absorbed_query:
            from .weights import ABSORBED_SYM_COMPONENT

            for layer in layers:
                if model.is_shared(layer):
                    pages = load_layer(cache, ABSORBED_SYM_COMPONENT, rank, layer, device, model=model)
                    tensors[f"layers.{layer}.attention.{LANES_ABSORB_WEIGHT}"] = pages["absorb_weight"]
    else:
        if d8_probe is None:
            # Without the catch-up form (a four-row catch-up turns the default off), drivers pass the mode they
            # resolved for the whole cycle (cycle_d8_probe_mode).
            d8_probe = d8_probe_mode(shards, symmetric_heads, absorbed_query=absorbed_query)
        if d8_probe == 3:
            from .weights import ABSORBED_FULL8_COMPONENT, FULL8_COMPONENT

            if not (absorbed_query and shards != 1):
                raise ValueError("every-rank attention (d8 mode 3) needs the absorbed query and sharded selection")
            for layer in layers:
                if model.is_shared(layer):
                    continue
                pack = load_layer(cache, FULL8_COMPONENT, rank, layer, device, model=model)
                pages = load_layer(cache, ABSORBED_FULL8_COMPONENT, rank, layer, device, model=model)
                pack["absorb_weight"] = pages["absorb_weight"]
                if shards <= rank < 2 * shards:
                    # The push build's pack: this rank's query tiles, then selector rank (rank - k)'s.
                    served = load_layer(cache, ABSORBED_FULL8_COMPONENT, rank - shards, layer, device, model=model)
                    pack["absorb_weight"] = torch.cat((pages["absorb_weight"], served["absorb_weight"]))
                target = f"layers.{layer}.attention." + ("probe." if rank < shards else "")
                for name in WORKER_INPUTS:
                    if name in pack:
                        tensors[target + name] = pack[name]
    prefix = f"layers.{MTP_LAYER}"
    for component, names in (
        # The every-rank layout bound layer 78's attention pack above.
        *(() if EVERY_RANK else (("attention", attention_inputs(rank)),)),
        ("ffn", MOE_INPUTS),
    ):
        if component == "ffn":
            loaded = load_ffn(cache, rank, MTP_LAYER, device, model, routed_experts)
        else:
            loaded = load_layer(cache, component, rank, MTP_LAYER, device, model=model)
        for name in names:
            if name in loaded:
                tensors[f"{prefix}.{component}.{name}"] = loaded[name]
    if catchup_sharded_enabled(shards, catchup_sharded) and rank != 0 and not EVERY_RANK:
        # The sharded catch-up's roles (selector ranks: rank 0's selector pack).
        if rank < shards:
            source, component, names = 0, "attention", CATCHUP_SELECTOR_WEIGHTS
        else:
            source, component, names = rank, f"catchup{shards}_attention", CATCHUP_WORKER_WEIGHTS
        loaded = load_layer(cache, component, source, MTP_LAYER, device, model=model)
        for name in names:
            tensors[f"mtp.catchup.attention.{name}"] = loaded[name]
    projection = load_mtp(cache, rank, device, model=model)
    # Ranks 0 .. WORLD/2 - 1 normalize the embedding half, the others the hidden half.
    gamma = projection["enorm"] if rank < WORLD // 2 else projection["hnorm"]
    tensors["mtp.preprocess.gamma"] = gamma.float()
    tensors["mtp.preprocess.eh_weight"] = pack_eh_shard(projection["eh_proj"]).reshape(
        -1
    )
    tensors["mtp.shared_head_norm"] = projection["shared_head_norm"]
    if fp8_draft_heads:
        quantized = fp8_draft_head(tensors["lm_head"])
        tensors.update(zip(DRAFT_HEAD, quantized, strict=True))
    return tensors


def _load_every_rank_weights(
    tensors: dict[str, torch.Tensor],
    rank: int,
    layers: tuple[int, ...],
    cache: Path,
    device: torch.device,
    *,
    model: ModelSpec,
    shards: int,
) -> None:
    """Bind the every-rank layout's full-layer and layer-78 attention weights (:func:`load_mtp_weights`).

    ``tensors`` holds :func:`load_weights`'s target weights, with this
    rank's :data:`RANK_HEADS`-head pack of each full layer on the worker ranks;
    this adds the selector ranks' consumer packs (``<layer>.attention.probe.*``),
    the worker ranks' push query pages, layer 78's pack and the catch-up's
    ``mtp.catchup.attention.*`` inputs.
    """

    # The cache readers need safetensors, which the CPU tests of mtp_state do not.
    from .weights import ABSORBED_FULL8_COMPONENT, FULL8_COMPONENT, load_layer

    def served_query(layer: int, query: torch.Tensor) -> torch.Tensor:
        """Worker rank ``k + s``'s query pages followed by selector rank ``s``'s absorbed tiles."""

        served = load_layer(cache, ABSORBED_FULL8_COMPONENT, rank - shards, layer, device, model=model)
        return torch.cat((query, served["absorb_weight"]))

    for layer in layers:
        if model.is_shared(layer):
            continue
        prefix = f"layers.{layer}.attention."
        if rank < shards:
            # The selector rank's consumer: its own pack beside the selector pack.
            pack = load_layer(cache, FULL8_COMPONENT, rank, layer, device, model=model)
            for name in WORKER_INPUTS:
                if name in pack:
                    tensors[f"{prefix}probe.{name}"] = pack[name]
        else:
            # load_weights bound this rank's pack; the push build's query pages.
            tensors[f"{prefix}query_weight"] = served_query(layer, tensors[f"{prefix}query_weight"])
    prefix = f"layers.{MTP_LAYER}"
    pack = load_layer(cache, FULL8_COMPONENT, rank, MTP_LAYER, device, model=model)
    for name in WORKER_INPUTS:
        if name in pack:
            tensors[f"{prefix}.attention.{name}"] = pack[name]
    if rank < shards:
        selector = load_layer(cache, "attention", 0, MTP_LAYER, device, model=model)
        for name in CATCHUP_SELECTOR_WEIGHTS:
            tensors[f"mtp.catchup.attention.{name}"] = selector[name]
    else:
        query = pack["query_weight"]
        tensors["mtp.catchup.attention.query_weight"] = served_query(MTP_LAYER, query)
        # The anchored proposals read only this rank's query pages: their own tensor (the plan's binder rejects
        # independent externs that overlap, so not a view of the catch-up's pages).
        tensors[f"{prefix}.attention.query_weight"] = query


# --- MTP weights, NVFP4 ---


#: Suffix of a shared layer's S1 K-slice input pages beside its full ``input_weight`` (:func:`load_mtp_weights`).
S1_PAGES_SUFFIX = "_s1"


#: The FP8 module's weight loader, which :func:`load_mtp_weights` extends for S1.
_fp8_load_mtp_weights = load_mtp_weights  # noqa: F821 (FP8 source)


def load_mtp_weights(
    rank: int,
    layers: tuple[int, ...],
    cache: Path,
    *,
    model: ModelSpec = GLM53,  # noqa: F821 (FP8 source)
    symmetric_heads: bool = False,
    **kwargs: object,
) -> dict[str, torch.Tensor]:
    """The FP8 module's ``load_mtp_weights``; with S1, the shared layers also get this rank's K-slice input pages.

    With the FP8 draft MoE (``GLM53_FP8_DRAFT_MOE=1``) layer 78's shared expert, and
    its routed experts unless the host's ``routed_experts`` already hold their FP8 cast,
    are cast from the weight cache's BF16 pages to the FP8 one-token kernel's pages
    (the FP8 draft MoE); the BF16 pages are dropped.

    Parameters
    ----------
    rank : int
        Physical TP rank (the K slice ``768 rank ..`` of S1).
    layers : tuple[int, ...]
        Target decoder layers of the cycle graph.
    cache : Path
        Base of the weight cache.
    model : ModelSpec
        Model whose shared layers run the workers.
    symmetric_heads : bool
        Whether the cycle runs the symmetric heads.
    **kwargs : object
        The FP8 loader's other keywords, passed through unchanged (its signature types them).
    """

    tensors = _fp8_load_mtp_weights(rank, layers, cache, model=model, symmetric_heads=symmetric_heads, **kwargs)
    if fp8_draft.fp8_draft_moe_enabled():
        fp8_draft.cast_draft_moe_inputs(
            tensors, f"layers.{MTP_LAYER}.ffn", routed=kwargs.get("routed_experts") is None  # noqa: F821 (FP8 source)
        )
    if s1_enabled(symmetric_heads):
        for layer in layers:
            if model.is_shared(layer):
                # The S1 twins read this rank's K-slice pages; batched-lane workers keep reading the
                # full pages, so both stay (the K slice adds 1/8 of the full pages).
                name = f"layers.{layer}.attention.input_weight"
                tensors[name + S1_PAGES_SUFFIX] = s1_pages.pack_kslice_from_input_pages(tensors[name], rank)
    return tensors
