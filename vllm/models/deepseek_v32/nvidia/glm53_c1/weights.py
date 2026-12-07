# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent read-once cache of every rank's packed GLM-5.3 weights.

Loading the model straight from the checkpoint is wasteful: MoE down
projections are sharded by column, so every rank would read every expert
tensor, about 1.9 TB of reads for one TP8 load. ``build_*`` reads each
checkpoint tensor once (``checkpoint``), packs all eight ranks'
pages (``pages``), and stores one safetensors file per rank and
unit; ``load_*`` then reads only the calling rank's files (about 95 GB per
rank). ``served.build_weight_cache`` builds the cache at startup, and the
decode server's rank workers load it (``binding``).

Layout::

    <base>/glm53-c1-weights/<checkpoint revision>/
        attention-<digest>/rank<r>/layer<LL>.safetensors
        sym_attention-<digest>/...      (opt-in: symmetric eight-head packs; sixteen at TP4)
        shard<k>_attention-<digest>/... (opt-in: sharded selection D(k)'s packs; TP8 only)
        absq_sym_attention-<digest>/... (absorbed query pages)
        full8_attention-<digest>/...    (opt-in: every rank's symmetric packs of the full layers)
        absq_full8_attention-<digest>/... (their absorbed query pages)
        ffn-<digest>/rank<r>/layer<LL>.safetensors
        head-<digest>/embedding.safetensors, rank<r>.safetensors
        mtp-<digest>/rank<r>.safetensors

``digest`` covers the sources that define the cached bytes (``checkpoint.py``
and ``pages.py``) and, for any topology but TP8, the topology's name
(``topology.TOPOLOGY``: a TP4 and a TP8 cache never share a directory; the TP8
formula has no topology term), so any change to them selects fresh directories instead of
reusing stale pages. The ``absq_*`` components (the
re-quantized absorbed query pages, ``absorbed``) also cover
``absorbed.py``; the other components' digest does not, so the default
directories stay where they are. GLM-5.3's IndexCache "shared" layers have no indexer
weights, so rank 0 has no attention file for them. The MTP profile adds, only
when asked for, layer 78's attention and MoE files and the ``mtp`` component
(the preprocess and predictor-head weights); neither changes a target file.
Each file is written under a temporary name and atomically renamed, so an
existing file is always complete, and a build skips files that exist.

Loads can be served from host memory by an optional DRAM shard cache that
interposes ``safetensors.safe_open`` (:func:`_warmshard_active`). Such a cache
serves only host reads, so while it is active every file here is read
on the CPU, where a hit is a pinned tmpfs view, and then copied to its device;
without it safetensors loads straight to the device.

NVFP4 checkpoint
----------------

Persistent read-once cache of every rank's packed GLM-5.3 NVFP4 weights.

The FP8 definitions above (the section above explains why the cache exists, its
directory layout, atomic writes, and host-memory loads) build and load every
rank's packed pages. Here they use ``checkpoint``
(the NVFP4 checkpoint's names and dtypes), ``pages`` and
``absorbed`` (BF16 attention pages), and
``ffn_pages`` (the NVFP4 / BF16 / FP8 W8A8 feed-forward pages).
The cache directory is keyed by the checkpoint revision
(``glm53-c1-weights/e3b8f9f2.../``), so it never mixes with an FP8 cache.

What this module changes is the digest that names each component's directory.
The FP8 module hashes ``checkpoint.py`` and ``pages.py`` next to itself. Here
every source that defines a component's bytes may exist in more than one
source directory (:data:`SOURCE_DIRECTORIES`). The digest
therefore hashes both copies of each source, so an edit to either selects a
fresh directory. Each component hashes only its own sources:

=====================================  ==============================================
components                             sources (every copy)
=====================================  ==============================================
attention and its layouts (``sym_``,   ``checkpoint.py``, ``pages.py``
``shard<k>_``, ``catchup<k>_``,
``full8_``), ``head``, ``mtp``
``absq_*``                             ``checkpoint.py``, ``pages.py``, ``absorbed.py``
``ffn``                                ``checkpoint.py``, ``pages.py``, ``ffn_pages.py``, ``dense_pages.py``
=====================================  ==============================================

:func:`layout_digest` (the serving scripts' cache-completion marker) hashes the
union of the default components' sources.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

from .model import GLM53, TARGET_LAYERS, ModelSpec
from .topology import TOPOLOGY
from . import absorbed
from . import checkpoint
from .checkpoint import DENSE_LAYERS, MTP_LAYER, CheckpointReader

# --- FP8 checkpoint ---

HERE = Path(__file__).resolve().parent

SCHEMA = 1

LAYERS = TARGET_LAYERS

WORLD = TOPOLOGY.world

_SOURCES = ("checkpoint.py", "pages.py")

#: Extra sources of the absorbed-query components (``absq_*``).
_ABSORBED_SOURCES = ("absorbed.py",)

#: The absorbed-query component of the symmetric shared-layer packs.
ABSORBED_SYM_COMPONENT = "absq_sym_attention"

#: Every rank's symmetric pack (``TOPOLOGY.rank_heads`` heads) of the full target
#: layers (the MTP cycle's every-rank attention, ``GLM53_D8_PROBE=3``; opt-in
#: at TP8) and, with ``TOPOLOGY.every_rank_attention`` (TP4), of the MTP layer 78.
#: The name is TP8's, whose packs have eight heads.
FULL8_COMPONENT = "full8_attention"

#: The absorbed query pages of those packs.
ABSORBED_FULL8_COMPONENT = "absq_full8_attention"

def _component(base: Path, model: ModelSpec, component: str) -> Path:
    """Directory of one component of one checkpoint revision's cache."""

    return (
        base
        / "glm53-c1-weights"
        / model.revision
        / TOPOLOGY.record_set
        / f"{component}-{component_digest(component)}"
    )

def layer_path(
    base: Path, component: str, rank: int, layer: int, *, model: ModelSpec = GLM53
) -> Path:
    """Return the cache file of one rank's component of one layer.

    Parameters
    ----------
    base : Path
        Cache base directory.
    component : str
        ``"attention"``, ``"sym_attention"``, ``"shard<k>_attention"``,
        ``"absq_sym_attention"`` or ``"ffn"``.
    rank, layer : int
        Physical rank and decoder layer.
    model : ModelSpec
        Model whose checkpoint revision keys the cache.
    """

    return (
        _component(base, model, component)
        / f"rank{rank}"
        / f"layer{layer:02d}.safetensors"
    )

def rank_tensors(
    reader: CheckpointReader, component: str, layer: int, rank: int, model: ModelSpec
) -> dict[str, torch.Tensor]:
    """Pack one rank's component of one layer (empty for a shared layer's rank 0).

    ``sym_attention`` (opt-in) holds every rank's symmetric
    (``TOPOLOGY.rank_heads``-head) worker pack of the shared layers only (``checkpoint.symmetric_worker_shard``);
    it is empty for full layers. ``absq_sym_attention``
    holds only those packs' absorbed query pages (``absorb_weight``,
    ``absorbed``). ``shard<k>_attention`` (sharded selection
    D(k), opt-in) holds worker ranks ``k .. 7``'s wider packs of the full
    target layers only (``checkpoint.shard_worker_shard``), and
    ``catchup<k>_attention`` the same packs of the MTP layer 78 (the sharded
    MTP catch-up, ``catchup_sharded``). ``full8_attention``
    (opt-in) holds every rank's symmetric pack of the full target layers
    (the shared layers' split, heads ``rank_heads rank ..``), and of the MTP
    layer 78 with ``TOPOLOGY.every_rank_attention`` (TP4's catch-up and
    proposals), and ``absq_full8_attention`` their absorbed query pages
    (the MTP cycle's every-rank attention). TP4 builds no ``shard<k>`` or
    ``catchup<k>`` packs.

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    component : str
        ``"attention"``, ``"sym_attention"``, ``"shard<k>_attention"``,
        ``"catchup<k>_attention"``, ``"absq_sym_attention"``,
        ``"full8_attention"``, ``"absq_full8_attention"`` or ``"ffn"``.
    layer, rank : int
        Decoder layer and physical rank.
    model : ModelSpec
        Model whose layer kinds decide rank 0's attention inputs.
    """

    if component == "sym_attention":
        if not model.is_shared(layer):
            return {}
        return checkpoint.symmetric_worker_shard(reader, layer, rank).packed()
    if component in (FULL8_COMPONENT, ABSORBED_FULL8_COMPONENT):
        # Every-rank attention in the full target layers (and layer 78 with
        # every_rank_attention): the symmetric shared-layer split (heads
        # rank_heads rank ..) applied to them, or its absorbed query pages.
        if model.is_shared(layer) or (layer == MTP_LAYER and not TOPOLOGY.every_rank_attention):
            return {}
        shard = checkpoint.symmetric_worker_shard(reader, layer, rank)
        if component == FULL8_COMPONENT:
            return shard.packed()
        packed, _ = absorbed.absorbed_weights(
            shard.query, shard.query_scales, shard.absorbed, shard.absorbed_scales
        )
        return {"absorb_weight": packed}
    if component == ABSORBED_SYM_COMPONENT:
        # The shared layers' absorbed query pages, which
        # replace sym_attention's absorb_weight in the absorbed-query build.
        if not model.is_shared(layer):
            return {}
        shard = checkpoint.symmetric_worker_shard(reader, layer, rank)
        packed, _ = absorbed.absorbed_weights(
            shard.query, shard.query_scales, shard.absorbed, shard.absorbed_scales
        )
        return {"absorb_weight": packed}
    if component.startswith("catchup"):
        # The sharded MTP catch-up's worker packs of layer 78 on ranks k..7.
        shards = int(component.removeprefix("catchup").removesuffix("_attention"))
        if layer != MTP_LAYER or rank < shards:
            return {}
        return checkpoint.shard_worker_shard(reader, layer, rank, shards).packed()
    if component.startswith("shard"):
        # D(k)'s worker packs of the full target layers on ranks k..7.
        shards = int(component.removeprefix("shard").removesuffix("_attention"))
        if model.is_shared(layer) or layer == MTP_LAYER or rank < shards:
            return {}
        return checkpoint.shard_worker_shard(reader, layer, rank, shards).packed()
    if component == "attention":
        if rank == 0:
            if model.is_shared(layer):
                return {}
            return checkpoint.selector_attention(reader, layer)
        return checkpoint.worker_shard(reader, layer, rank).packed()
    if layer < DENSE_LAYERS:
        return checkpoint.dense_ffn(reader, layer, rank)[0]
    return checkpoint.moe_ffn(reader, layer, rank)[0]

def _save(
    path: Path, tensors: dict[str, torch.Tensor], metadata: dict[str, str]
) -> Path:
    """Write ``tensors`` to ``path`` through a temporary file and an atomic rename."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    save_file(
        {name: value.contiguous().cpu() for name, value in tensors.items()},
        str(temporary),
        metadata=metadata,
    )
    os.replace(temporary, path)
    return path

def build_layer(
    reader: CheckpointReader,
    base: Path,
    layer: int,
    *,
    model: ModelSpec = GLM53,
    components: tuple[str, ...] = ("attention", "ffn"),
    ranks: tuple[int, ...] | None = None,
) -> list[Path]:
    """Build every missing rank file of one layer, reading each tensor once.

    Parameters
    ----------
    reader : CheckpointReader
        A memoizing checkpoint reader.
    base : Path
        Cache base directory.
    layer : int
        Decoder layer.
    model : ModelSpec
        Model of the checkpoint.
    components : tuple[str, ...]
        Components to build; add ``"sym_attention"`` for the
        symmetric shared-layer packs.

    Returns
    -------
    list[Path]
        Files written by this call.
    """

    written = []
    metadata = {"revision": model.revision, "layer": str(layer)}
    for component in components:
        # vLLM embedding: ``ranks`` (default every rank) builds only those ranks' files (a node's own).
        for rank in range(WORLD) if ranks is None else ranks:
            path = layer_path(base, component, rank, layer, model=model)
            if path.exists():
                continue
            packed = rank_tensors(reader, component, layer, rank, model)
            if packed:
                written.append(_save(path, packed, metadata))
    reader.forget()
    return written

def build_head(
    reader: CheckpointReader, base: Path, *, model: ModelSpec = GLM53, ranks: tuple[int, ...] | None = None
) -> list[Path]:
    """Build the shared embedding and every rank's final norm and lm_head shard.

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    base : Path
        Cache base directory.
    model : ModelSpec
        Model of the checkpoint.
    """

    root = _component(base, model, "head")
    written = []
    metadata = {"revision": model.revision}
    if not (root / "embedding.safetensors").exists():
        written.append(
            _save(
                root / "embedding.safetensors", checkpoint.embedding(reader), metadata
            )
        )
    for rank in range(WORLD) if ranks is None else ranks:
        path = root / f"rank{rank}.safetensors"
        if not path.exists():
            written.append(_save(path, checkpoint.head(reader, rank), metadata))
    reader.forget()
    return written

def build_mtp(
    reader: CheckpointReader, base: Path, *, model: ModelSpec = GLM53, ranks: tuple[int, ...] | None = None
) -> list[Path]:
    """Build every rank's MTP preprocess and predictor-head file.

    Layer 78's attention and MoE files come from :func:`build_layer`.

    Parameters
    ----------
    reader : CheckpointReader
        A memoizing checkpoint reader (``eh_proj`` is read once).
    base : Path
        Cache base directory.
    model : ModelSpec
        Model of the checkpoint.

    Returns
    -------
    list[Path]
        Files written by this call.
    """

    root = _component(base, model, "mtp")
    written = []
    for rank in range(WORLD) if ranks is None else ranks:
        path = root / f"rank{rank}.safetensors"
        if not path.exists():
            tensors = checkpoint.mtp_projection(reader, rank)
            written.append(_save(path, tensors, {"revision": model.revision}))
    reader.forget()
    return written

def _warmshard_active() -> bool:
    """Return whether a host-memory shard cache has replaced ``safetensors.safe_open``."""

    import safetensors

    return getattr(safetensors.safe_open, "__module__", "") == "warmshard.shim"

def _load(
    path: Path, device: torch.device | str, skip: frozenset[str] = frozenset()
) -> dict[str, torch.Tensor]:
    """Load one cache file onto ``device``, through host memory while a shard cache is active.

    Parameters
    ----------
    path : Path
        One ``.safetensors`` cache file.
    device : torch.device or str
        Destination device.
    skip : frozenset[str]
        Tensor names left unread.
    """

    if skip:
        import safetensors

        target = "cpu" if _warmshard_active() else str(device)
        with safetensors.safe_open(str(path), framework="pt", device=target) as handle:
            kept = {name: handle.get_tensor(name) for name in handle.keys() if name not in skip}  # noqa: SIM118
        return {name: tensor.to(device, non_blocking=True) for name, tensor in kept.items()}
    if torch.device(device).type == "cpu" or not _warmshard_active():
        return load_file(str(path), device=str(device))
    # A shard-cache hit is a pinned tmpfs mapping that stays alive for the
    # process, so the asynchronous copies may outlive this call; a miss is a
    # pageable tensor, which ``to`` copies before it returns.
    return {
        name: tensor.to(device, non_blocking=True)
        for name, tensor in load_file(str(path), device="cpu").items()
    }

def load_layer(
    base: Path,
    component: str,
    rank: int,
    layer: int,
    device: torch.device,
    *,
    model: ModelSpec = GLM53,
    skip: frozenset[str] = frozenset(),
) -> dict[str, torch.Tensor]:
    """Load one rank's cached component of one layer onto ``device``.

    Parameters
    ----------
    base : Path
        Cache base directory.
    component : str
        ``"attention"``, ``"sym_attention"``, ``"shard<k>_attention"``,
        ``"absq_sym_attention"`` or ``"ffn"``.
    rank, layer : int
        Physical rank and decoder layer.
    device : torch.device
        Destination device.
    model : ModelSpec
        Model whose checkpoint revision keys the cache.
    skip : frozenset[str]
        Tensor names not to read (the colocated routed experts' packed pages).
    """

    path = layer_path(base, component, rank, layer, model=model)
    if not path.exists():
        option = " (with the MTP layer)" if layer == MTP_LAYER else ""
        raise FileNotFoundError(
            f"weight cache is missing {path}; build it with served.build_weight_cache{option}"
        )
    return _load(path, device, skip)

def load_head(
    base: Path, rank: int, device: torch.device, *, model: ModelSpec = GLM53
) -> dict[str, torch.Tensor]:
    """Load the shared embedding plus rank ``rank``'s norm and lm_head shard.

    Parameters
    ----------
    base : Path
        Cache base directory.
    rank : int
        Physical rank.
    device : torch.device
        Destination device.
    model : ModelSpec
        Model whose checkpoint revision keys the cache.
    """

    root = _component(base, model, "head")
    tensors = _load(root / "embedding.safetensors", device)
    tensors.update(_load(root / f"rank{rank}.safetensors", device))
    return tensors

def load_mtp(
    base: Path, rank: int, device: torch.device, *, model: ModelSpec = GLM53
) -> dict[str, torch.Tensor]:
    """Load rank ``rank``'s MTP preprocess and predictor-head weights.

    Parameters
    ----------
    base : Path
        Cache base directory.
    rank : int
        Physical rank.
    device : torch.device
        Destination device.
    model : ModelSpec
        Model whose checkpoint revision keys the cache.
    """

    path = _component(base, model, "mtp") / f"rank{rank}.safetensors"
    if not path.exists():
        raise FileNotFoundError(
            f"weight cache is missing {path}; build it with served.build_weight_cache (with the MTP layer)"
        )
    return _load(path, device)

# --- NVFP4 checkpoint ---

#: Directories holding the cache's sources.
SOURCE_DIRECTORIES = (HERE,)

#: Sources of the attention, head and MTP components.
ATTENTION_SOURCES = ("checkpoint.py", "pages.py")

#: Sources of the absorbed-query components (``absq_*``).
ABSORBED_SOURCES = (*ATTENTION_SOURCES, "absorbed.py")

#: Sources of the feed-forward component.
FFN_SOURCES = ("checkpoint.py", "pages.py", "ffn_pages.py", "dense_pages.py")

#: Marks the NVFP4 digests apart from any FP8 digest of the same bytes.
DIGEST_TAG = "glm53-nvfp4"

def _sources_digest(names: tuple[str, ...], kind: str) -> str:
    """Return the digest of every existing copy of ``names`` in :data:`SOURCE_DIRECTORIES`."""

    digest = hashlib.sha256(f"schema={SCHEMA};{DIGEST_TAG};{kind}".encode())  # noqa: F821 (FP8 module)
    for name in sorted(set(names)):
        for directory in SOURCE_DIRECTORIES:
            path = directory / name
            if path.is_file():
                digest.update(f"{directory.parent.name}/{name}".encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()[:16]

def component_sources(component: str) -> tuple[str, ...]:
    """Return the source file names whose bytes define one component.

    Parameters
    ----------
    component : str
        A cache component (``"attention"``, ``"sym_attention"``,
        ``"absq_sym_attention"``, ``"ffn"``, ``"head"``, ``"mtp"``, ...).
    """

    if component == "ffn":
        return FFN_SOURCES
    if component.startswith("absq_"):
        return ABSORBED_SOURCES
    return ATTENTION_SOURCES

def component_digest(component: str) -> str:
    """Return the digest naming one cache component's directory.

    Parameters
    ----------
    component : str
        A cache component (:func:`component_sources`).
    """

    # vLLM embedding: a TP8 ffn component without the routed experts never shares a directory with one that has them.
    routed = component == "ffn" and TOPOLOGY.world == 8 and not TOPOLOGY.cache_routed_experts  # noqa: F821
    return _sources_digest(component_sources(component), "component;routed=0" if routed else "component")

def layout_digest(extra: tuple[str, ...] = ()) -> str:
    """Return the digest of the default components' sources (and ``extra``).

    Parameters
    ----------
    extra : tuple[str, ...]
        Further source names; empty for the serving scripts' default marker.
    """

    return _sources_digest((*ATTENTION_SOURCES, *FFN_SOURCES, *extra), "layout")
