# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read each tensor-parallel rank's share of the pinned GLM-5.3 FP8 checkpoint.

The decode server runs one process per GPU, and every rank needs a different
slice of each weight: its attention heads, its rows of every expert, its
vocabulary shard. This module is the only place that knows checkpoint tensor
names and how the ranks (``topology.TOPOLOGY``) split them. It reads only what a rank needs,
through safetensors slices, and hands the logical FP8 matrices, their 128x128
block scales (``weight_scale_inv``), and the BF16 tensors to
``pages``, which owns every kernel layout.
``weights`` calls it once per layer to build the read-once weight
cache; the validation scripts call it directly.

Ownership at TP8 (rank ``r``, worker ``w = r`` for ``r >= 1``); at TP4 every
attention layout is the symmetric split (sixteen heads per rank), each rank
owns ``12288 / 4``, ``2048 / 4`` and ``154880 / 4`` rows of the dense, expert
and vocabulary weights, and the cache holds no routed experts
(``TOPOLOGY.cache_routed_experts``):

==================  =========================================================
weight              rank's share
==================  =========================================================
attention, rank 0   no heads; the DSA indexer front (Q-A and index-key rows,
                    ``indexer.wq_b``, ``weights_proj``, norms), on layers that
                    have an indexer (GLM-5.3's IndexCache "shared" layers have
                    none, so rank 0 reads nothing there)
attention, ranks    the ten heads ``10 (w - 1) .. 10 (w - 1) + 9`` (TileRT's
1-7                 PureMLA role; slots past head 63 are zero and contribute
                    exactly zero), plus the replicated Q-A/KV-A projection
symmetric shared    opt-in (symmetric heads): every rank, rank 0 included, the
layers              eight heads ``8 r .. 8 r + 7`` (:func:`symmetric_worker_shard`)
sharded full        opt-in (sharded selection D(k)): ranks ``k .. 7`` 12, 14 or 16
layers              heads each, ranks ``0 .. k-1`` select (:func:`shard_worker_shard`)
dense FFN (0-2)     intermediate rows ``[1536 r, 1536 r + 1536)`` of gate/up
                    and the matching down columns
MoE FFN (3-78)      rows ``[256 r, 256 r + 256)`` of the shared expert and of
                    each of the 256 routed experts, plus the replicated router
head                the padded vocabulary shard ``[19360 r, 19360 r + 19360)``
MTP layer 78        input columns ``[1536 r, 1536 r + 1536)`` of ``eh_proj``
                    (ranks 0-3 the embedding half, 4-7 the hidden half), and
                    the replicated ``enorm``, ``hnorm``, ``shared_head.norm``
==================  =========================================================

Every derived block scale comes from the checkpoint block that holds the
source rows, and the helpers reject any tile that would straddle two blocks.
The module favours transparency over speed; the cache pays its cost once.

NVFP4 checkpoint
----------------

Read each TP8 rank's share of the pinned GLM-5.3 NVFP4 checkpoint.

The decode server runs one process per GPU, and every rank needs its own slice
of each weight. The FP8 definitions are the only
place that knows checkpoint tensor names and how the eight ranks split them; the
FP8 section above has the ownership table (attention heads per rank, the
selector's indexer front on rank 0, 1536 dense-FFN rows and 256 expert rows per
rank, the vocabulary shard, the MTP layer's ``eh_proj`` columns). This section
keeps those definitions unchanged and replaces only the
readers whose tensors ``nvidia/GLM-5.3-NVFP4`` stores differently. The split
between ranks is the same.

What differs, per family
------------------------
==========================  ===============================================  =========================
family                      NVFP4 checkpoint                                 reader
==========================  ===============================================  =========================
attention, indexer front,   BF16, no ``weight_scale_inv``                    :func:`head_shard`,
MTP layer 78 attention                                                       :func:`selector_shard`
routed experts, layers      NVFP4: ``weight`` U8 (two E2M1 codes per byte,   :func:`routed_experts`
3-77                        element ``2i`` in the low nibble), E4M3
                            ``weight_scale`` per 16 inputs, FP32 scalar
                            ``weight_scale_2`` and ``input_scale`` for each
                            of gate, up and down
routed experts, layer 78    BF16 (ModelOpt left the MTP layer unquantized)   :func:`bf16_routed_experts`
shared experts              BF16                                             :func:`bf16_expert_shard`
dense FFN, layers 0-2       FP8 E4M3 with per-tensor FP32 ``weight_scale``   :func:`dense_shard`
                            and static ``input_scale`` (W8A8)
router, norms, embedding,   BF16 (FP32 correction bias), as in the FP8       FP8 code, unchanged
``lm_head``, ``eh_proj``    checkpoint
==========================  ===============================================  =========================

Reading and packing are separate. The readers return *logical* per-rank tensors
in checkpoint precision; nothing is dequantized or re-quantized. The kernel page
layouts belong to the kernels' owners:

- attention and selector pages: ``pages`` (BF16
  pages, chosen by the matrix dtype). A BF16 matrix has no block scales, so
  :class:`WorkerShard` (the FP8 dataclass, reused) carries all-ones scales of
  the FP8 scale shapes, which those packers accept and with which the FP8
  ``dequantize_*`` helpers return the BF16 values exactly;
- feed-forward pages: ``ffn_pages``, whose ``pack_moe`` and
  ``pack_dense`` turn :class:`MoeShard` and :class:`DenseShard` into the MoE and
  dense operators' inputs. :func:`dense_ffn` and :func:`moe_ffn` (the
  ``weights`` entry points) call them and raise
  :class:`PackerUnavailable` while that module is absent from the tree.

Routed-expert scale semantics follow stock vLLM's FlashInfer TRT-LLM-gen NVFP4
MoE: its per-layer activation scales are the maxima of ``input_scale`` over all
256 experts (gate and up for the first GEMM, down for the second), so
:class:`RoutedExperts` keeps every expert's values (``in13`` is the per-expert
maximum of gate and up) and the packer takes the maxima; every rank holds a slice
of every expert, so each rank sees all 256. ``ws2_gate``, ``ws2_up`` and
``ws2_down`` are the checkpoint's per-expert ``weight_scale_2``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import torch
from safetensors import safe_open
import importlib
from types import ModuleType

from .mla_selector_layout import shard_worker_heads
from .mla_worker_reference import WorkerWeights
from . import pages
from .topology import TOPOLOGY

# --- FP8 checkpoint ---

HEADS = 64

SYMMETRIC_HEADS = TOPOLOGY.rank_heads  # per rank in the symmetric layouts: 8 at TP8, 16 at TP4

QK_HEAD = pages.NOPE_DIM + pages.PE_DIM  # 256 Q-B rows per head

KV_B_STRIDE = pages.NOPE_DIM + pages.VALUE_DIM  # 448 kv_b_proj rows per head

EXPERTS = 256

DENSE_LAYERS = 3

MTP_LAYER = 78

class CheckpointReader:
    """Slice tensors out of one normalized safetensors checkpoint directory.

    With ``memoize=True`` every full tensor is read once and kept, so building
    all eight ranks' shards of a layer reads each checkpoint byte once. Call
    :meth:`forget` between layers to release that host memory.
    """

    def __init__(
        self, root: Path, *, memoize: bool = False, device: str | torch.device = "cpu"
    ) -> None:
        """Index the checkpoint's shards.

        Parameters
        ----------
        root : Path
            ``$CHECKPOINT_DIR/<org>/<model>/<revision>`` directory.
        memoize : bool
            Keep full tensors after the first read.
        device : str or torch.device
            Device that loaded tensors are moved to; packing then runs there.
        """

        index = json.loads((root / "model.safetensors.index.json").read_text())
        self.root: Path = root
        self._shards: dict[str, str] = dict(index["weight_map"])
        self._memoize: bool = memoize
        self._device: torch.device = torch.device(device)
        self._memo: dict[str, torch.Tensor] = {}

    def load(self, name: str, rows: slice | None = None) -> torch.Tensor:
        """Return one tensor, or a leading-dimension row slice of it, on the device.

        Parameters
        ----------
        name : str
            Checkpoint tensor name.
        rows : slice or None
            Rows of the first dimension to read; the whole tensor when omitted.
        """

        if self._memoize:
            full = self._memo.get(name)
            if full is None:
                full = self._read(name, None)
                self._memo[name] = full
            return full[rows] if rows is not None else full
        return self._read(name, rows)

    def forget(self) -> None:
        """Release memoized tensors."""

        self._memo.clear()

    def _read(self, name: str, rows: slice | None) -> torch.Tensor:
        """Read one tensor or row slice through safetensors."""

        shard = self._shards.get(name)
        if shard is None:
            raise KeyError(f"checkpoint has no tensor {name!r}")
        with safe_open(self.root / shard, framework="pt", device="cpu") as handle:
            view = handle.get_slice(name)
            tensor = view[rows] if rows is not None else view[:]
        return tensor.to(self._device)

def _head_rows(
    first_head: int, heads: int, rows_per_head: int, offset: int, count: int
) -> list[int]:
    """Global row indices of ``count`` rows at ``offset`` inside each head."""

    return [
        head * rows_per_head + offset + row
        for head in range(first_head, first_head + heads)
        for row in range(count)
    ]

def _gather_rows(
    reader: CheckpointReader, name: str, rows: list[int], width: int
) -> torch.Tensor:
    """Read selected rows, zero-filling indices past the tensor (padded heads)."""

    full = reader.load(name)
    output = torch.zeros((len(rows), width), dtype=full.dtype, device=full.device)
    valid = [index for index, row in enumerate(rows) if row < full.shape[0]]
    if valid:
        source = torch.tensor([rows[index] for index in valid], device=full.device)
        output[torch.tensor(valid, device=full.device)] = full[source]
    return output

def _row_block_scales(scales: torch.Tensor, rows: list[int], tile: int) -> torch.Tensor:
    """Scale rows for consecutive ``tile``-row groups of ``rows``.

    Every tile must lie inside one checkpoint row block; padded rows (past the
    scale tensor) take scale 1 because their weights are zero.
    """

    groups = []
    for first in range(0, len(rows), tile):
        members = rows[first : first + tile]
        blocks = {row // pages.BLOCK for row in members}
        if len(blocks) != 1:
            raise ValueError(
                f"row tile starting at {members[0]} straddles scale blocks"
            )
        block = blocks.pop()
        if block < scales.shape[0]:
            groups.append(scales[block].float())
        else:
            groups.append(torch.ones(scales.shape[1], device=scales.device))
    return torch.stack(groups)

def _f32(reader: CheckpointReader, name: str) -> torch.Tensor:
    """Load one normalization vector as FP32."""

    return reader.load(name).float().contiguous()

@dataclass(frozen=True)
class WorkerShard:
    """One worker rank's attention weights of one layer, in checkpoint precision.

    Each projection is its FP8 matrix with the block scales the kernel's
    trailers carry. :meth:`packed` gives the kernel's inputs and :meth:`logical`
    the FP32 weights of the PyTorch reference.
    """

    gamma_x: torch.Tensor
    qkva: torch.Tensor
    qkva_scales: torch.Tensor
    gamma_q: torch.Tensor
    query: torch.Tensor
    query_scales: torch.Tensor
    absorbed: torch.Tensor
    absorbed_scales: torch.Tensor
    gamma_kv: torch.Tensor
    value: torch.Tensor
    value_scales: torch.Tensor
    output: torch.Tensor
    output_scales: torch.Tensor

    def packed(self) -> dict[str, torch.Tensor]:
        """Return the MLA worker kernel's inputs, named as the graph binds them."""

        return {
            "gamma_x": self.gamma_x,
            "input_weight": pages.pack_input_projection(self.qkva, self.qkva_scales),
            "gamma_q": self.gamma_q,
            "query_weight": pages.pack_query_projection(self.query, self.query_scales),
            "absorb_weight": pages.pack_absorbed_query(
                self.absorbed, self.absorbed_scales
            ),
            "gamma_kv": self.gamma_kv,
            "kvb_weight": pages.pack_value_projection(self.value, self.value_scales),
            "o_weight": pages.pack_output_projection(self.output, self.output_scales),
        }

    def logical(self) -> WorkerWeights:
        """Return the dequantized FP32 weights of the worker reference."""

        return WorkerWeights(
            gamma_x=self.gamma_x,
            qkva=pages.dequantize_blocks(self.qkva, self.qkva_scales),
            gamma_q=self.gamma_q,
            query=pages.dequantize_query_projection(self.query, self.query_scales),
            absorbed=pages.dequantize_absorbed_query(
                self.absorbed, self.absorbed_scales
            ),
            gamma_kv=self.gamma_kv,
            value=pages.dequantize_value_projection(self.value, self.value_scales),
            output=pages.dequantize_blocks(self.output, self.output_scales),
        )

def worker_shard(reader: CheckpointReader, layer: int, worker: int) -> WorkerShard:
    """Read worker ``worker``'s ten head slots of decoder layer ``layer`` (default layout).

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    layer : int
        Decoder layer index.
    worker : int
        Physical rank 1..7; it owns heads ``10 (worker - 1) ..``.
    """

    if not 1 <= worker <= 7:
        raise ValueError("attention workers are physical ranks 1..7")
    heads = pages.WORKER_HEADS
    return head_shard(reader, layer, heads * (worker - 1), heads)

def symmetric_worker_shard(
    reader: CheckpointReader, layer: int, rank: int
) -> WorkerShard:
    """Read rank ``rank``'s ``SYMMETRIC_HEADS`` heads of a layer (the symmetric layout).

    GLM-5.3's IndexCache shared layers have no indexer, so there every rank,
    rank 0 included, runs the ``SYMMETRIC_HEADS``-head worker build over heads
    ``SYMMETRIC_HEADS rank ..`` (eight heads at TP8, sixteen at TP4); every-rank
    attention in the full layers uses the same split.

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    layer : int
        Decoder layer index (a shared layer; not checked here).
    rank : int
        Physical rank ``0 .. WORLD - 1``.
    """

    if not 0 <= rank < pages.WORLD:
        raise ValueError(f"symmetric attention ranks are 0..{pages.WORLD - 1}")
    return head_shard(reader, layer, SYMMETRIC_HEADS * rank, SYMMETRIC_HEADS)

def shard_worker_shard(
    reader: CheckpointReader, layer: int, rank: int, shards: int
) -> WorkerShard:
    """Read worker rank ``rank``'s heads of a full layer under sharded selection D(``shards``).

    D(k) makes ranks ``0 .. k-1`` selectors in the full target layers, so the
    64 heads spread over the ``8 - k`` remaining ranks,
    ``layout.shard_worker_heads(k)`` slots each (12 for k = 2, 14 for k = 3, 16 for k = 4).

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    layer : int
        Decoder layer index (a full layer; not checked here).
    rank : int
        Physical rank ``shards .. 7``.
    shards : int
        Selector ranks ``k``.
    """

    heads = shard_worker_heads(shards)
    if not shards <= rank < pages.WORLD:
        raise ValueError(
            f"D({shards}) attention workers are physical ranks {shards}..7"
        )
    return head_shard(reader, layer, heads * (rank - shards), heads)

def _ffn_shard(
    reader: CheckpointReader, prefix: str, rank: int, shard: int
) -> tuple[torch.Tensor, ...]:
    """One rank's gate/up rows and down columns of one SwiGLU projection set."""

    rows = slice(rank * shard, (rank + 1) * shard)
    blocks = slice(rank * shard // pages.BLOCK, (rank + 1) * shard // pages.BLOCK)
    return (
        reader.load(f"{prefix}.gate_proj.weight", rows),
        reader.load(f"{prefix}.gate_proj.weight_scale_inv", blocks).float(),
        reader.load(f"{prefix}.up_proj.weight", rows),
        reader.load(f"{prefix}.up_proj.weight_scale_inv", blocks).float(),
        reader.load(f"{prefix}.down_proj.weight")[:, rows].contiguous(),
        reader.load(f"{prefix}.down_proj.weight_scale_inv")[:, blocks]
        .float()
        .contiguous(),
    )

def embedding(reader: CheckpointReader) -> dict[str, torch.Tensor]:
    """Return the replicated BF16 token embedding.

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    """

    return {"embedding": reader.load("model.embed_tokens.weight")}

def head(reader: CheckpointReader, rank: int) -> dict[str, torch.Tensor]:
    """Return rank ``rank``'s final norm and padded ``lm_head`` shard.

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    rank : int
        Tensor-parallel rank in ``[0, WORLD)``.
    """

    return {
        "norm_weight": reader.load("model.norm.weight"),
        "lm_head": pages.lm_head_shard(reader.load("lm_head.weight"), rank),
    }

def eh_proj_shard(weight: torch.Tensor, rank: int) -> torch.Tensor:
    """Return rank ``rank``'s BF16 ``[6144, EH_SLICE]`` column shard of ``eh_proj``.

    Parameters
    ----------
    weight : torch.Tensor
        BF16 ``[6144, 12288]`` ``eh_proj.weight``; input columns 0-6143 multiply
        the normalized embedding and 6144-12287 the normalized hidden row.
    rank : int
        Tensor-parallel rank in ``[0, WORLD)``.
    """

    if (
        tuple(weight.shape) != (pages.HIDDEN, pages.EH_INPUT)
        or weight.dtype != torch.bfloat16
    ):
        raise ValueError("eh_proj.weight must be BF16 [6144, 12288]")
    return weight[:, pages.eh_columns(rank)].contiguous()

def mtp_projection(reader: CheckpointReader, rank: int) -> dict[str, torch.Tensor]:
    """Return rank ``rank``'s MTP preprocess and predictor-head weights.

    GLM-5.3's multi-token prediction (MTP) layer is ``model.layers.78``. Its
    attention and MoE blocks are ordinary decoder-layer blocks, read by
    :func:`worker_shard`, :func:`selector_attention`, and :func:`moe_ffn`. What
    is new is the preprocess in front of them, which turns the target's hidden
    row ``h`` and the next token's embedding ``e`` into the layer's input,
    ``eh_proj @ concat(RMSNorm(e) * enorm, RMSNorm(h) * hnorm)`` (12288 -> 6144),
    and the predictor's own final norm, ``shared_head.norm``, in front of the
    shared ``lm_head``. Each rank's ``eh_proj`` product covers all 6144 outputs
    and the preprocess kernel sums the eight partials.

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    rank : int
        Tensor-parallel rank in ``[0, WORLD)``.

    Returns
    -------
    dict[str, torch.Tensor]
        ``enorm`` and ``hnorm`` (FP32 ``[6144]``, which the preprocess kernel
        takes), ``shared_head_norm`` (BF16 ``[6144]``, like ``model.norm``), the
        same on every rank, and ``eh_proj`` (this rank's logical BF16
        ``[6144, EH_SLICE]`` shard; ``pages.pack_eh_shard`` packs it when the model
        is bound).
    """

    prefix = f"model.layers.{MTP_LAYER}"

    def vector(name: str) -> torch.Tensor:
        """Load one BF16 ``[6144]`` normalization weight of the MTP layer."""

        value = reader.load(f"{prefix}.{name}")
        if tuple(value.shape) != (pages.HIDDEN,) or value.dtype != torch.bfloat16:
            raise ValueError(f"{prefix}.{name} must be BF16 [6144]")
        return value.contiguous()

    return {
        "enorm": vector("enorm.weight").float(),
        "hnorm": vector("hnorm.weight").float(),
        "eh_proj": eh_proj_shard(reader.load(f"{prefix}.eh_proj.weight"), rank),
        "shared_head_norm": vector("shared_head.norm.weight"),
    }

# --- NVFP4 checkpoint ---

#: Elements of one NVFP4 scale group (``hf_quant_config.json`` ``group_size``).
NVFP4_GROUP = 16

#: Rows of the q-LoRA (Q-A) and KV-A projections, the input projection's two parts.
Q_A_ROWS = 2048

KV_A_ROWS = 576

#: Routed experts per MoE layer, as the router scores them (``n_routed_experts``).
ROUTER_EXPERTS = 256

class PackerUnavailable(RuntimeError):
    """A kernel page packer that this tree does not have yet (another direction's module)."""

def _read_tensor(self: CheckpointReader, name: str, rows: slice | None) -> torch.Tensor:  # noqa: F821
    """Read one tensor or row slice through a safetensors slice; 0-d scalars whole."""

    shard = self._shards.get(name)
    if shard is None:
        raise KeyError(f"checkpoint has no tensor {name!r}")
    with safe_open(self.root / shard, framework="pt", device="cpu") as handle:  # noqa: F821
        view = handle.get_slice(name)
        if not view.get_shape():
            tensor = handle.get_tensor(name)
        else:
            tensor = view[rows] if rows is not None else view[:]
    return tensor.to(self._device)

# The NVFP4 checkpoint stores its per-tensor scales as 0-d tensors, which a
# safetensors slice cannot index; only those are read with get_tensor. Every
# matrix keeps the FP8 reader's slice reads (rows only, or the whole tensor once
# when memoized).
CheckpointReader._read = _read_tensor  # noqa: F821

def _expect(
    tensor: torch.Tensor, dtype: torch.dtype, shape: tuple[int, ...], what: str
) -> torch.Tensor:
    """Return ``tensor`` after checking its checkpoint dtype and shape."""

    if tensor.dtype != dtype or tuple(tensor.shape) != shape:
        raise ValueError(
            f"{what}: expected {dtype} {list(shape)}, got {tensor.dtype} {list(tensor.shape)}"
        )
    return tensor

def _ones(shape: tuple[int, ...], like: torch.Tensor) -> torch.Tensor:
    """All-ones FP32 "block scales" of a BF16 matrix, on its device."""

    return torch.ones(shape, dtype=torch.float32, device=like.device)

def head_shard(
    reader: CheckpointReader,  # noqa: F821
    layer: int,
    first_head: int,
    heads: int,
) -> WorkerShard:  # noqa: F821
    """Read the BF16 attention weights of heads ``first_head .. first_head + heads - 1``.

    The FP8 module's ``worker_shard``, ``symmetric_worker_shard`` and
    ``shard_worker_shard`` call this function, so every attention layout reads
    BF16 through it. Head slots past the model's 64 heads are zero weights, as
    in the FP8 reader. Every ``*_scales`` field is all ones with the FP8 scale
    shape of the same matrix.

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    layer : int
        Decoder layer index.
    first_head : int
        First head of the slice.
    heads : int
        Head slots of the slice.
    """

    prefix = f"model.layers.{layer}"
    attention = f"{prefix}.self_attn"
    bf16 = torch.bfloat16
    qkva = torch.cat(
        (
            _expect(
                reader.load(f"{attention}.q_a_proj.weight"),
                bf16,
                (Q_A_ROWS, pages.HIDDEN),  # noqa: F821
                "q_a_proj",
            ),
            _expect(
                reader.load(f"{attention}.kv_a_proj_with_mqa.weight"),
                bf16,
                (KV_A_ROWS, pages.HIDDEN),  # noqa: F821
                "kv_a_proj_with_mqa",
            ),
        )
    )
    query_rows = _head_rows(first_head, heads, QK_HEAD, 0, QK_HEAD)  # noqa: F821
    query = _gather_rows(  # noqa: F821
        reader, f"{attention}.q_b_proj.weight", query_rows, pages.Q_LORA  # noqa: F821
    ).reshape(heads, QK_HEAD, pages.Q_LORA)  # noqa: F821
    kv_b = f"{attention}.kv_b_proj.weight"
    key_rows = _head_rows(first_head, heads, KV_B_STRIDE, 0, pages.NOPE_DIM)  # noqa: F821
    keys = _gather_rows(reader, kv_b, key_rows, pages.KV_LORA).reshape(  # noqa: F821
        heads, pages.NOPE_DIM, pages.KV_LORA  # noqa: F821
    )
    # W_kb^T per head: [head, latent 512, no-PE 192], an element transpose of BF16.
    absorbed = keys.transpose(1, 2).contiguous()
    value_rows = _head_rows(  # noqa: F821
        first_head, heads, KV_B_STRIDE, pages.NOPE_DIM, pages.VALUE_DIM  # noqa: F821
    )
    value = _gather_rows(reader, kv_b, value_rows, pages.KV_LORA)  # noqa: F821
    width = pages.VALUE_DIM * heads  # noqa: F821
    columns = slice(pages.VALUE_DIM * first_head, pages.VALUE_DIM * first_head + width)  # noqa: F821
    o_proj = _expect(
        reader.load(f"{attention}.o_proj.weight"),
        bf16,
        (pages.HIDDEN, HEADS * pages.VALUE_DIM),  # noqa: F821
        "o_proj",
    )
    output = torch.zeros((pages.HIDDEN, width), dtype=bf16, device=o_proj.device)  # noqa: F821
    live = o_proj[:, columns]
    output[:, : live.shape[1]] = live
    for name, matrix in (("q_b_proj", query), ("kv_b_proj", value)):
        _expect(matrix, bf16, tuple(matrix.shape), name)
    block = pages.BLOCK  # noqa: F821
    return WorkerShard(  # noqa: F821
        gamma_x=_f32(reader, f"{prefix}.input_layernorm.weight"),  # noqa: F821
        qkva=qkva,
        qkva_scales=_ones(
            (-(-Q_A_ROWS // block) - (-KV_A_ROWS // block), pages.HIDDEN // block), qkva  # noqa: F821
        ),
        gamma_q=_f32(reader, f"{attention}.q_a_layernorm.weight"),  # noqa: F821
        query=query,
        query_scales=_ones((len(query_rows) // block, pages.Q_LORA // block), query),  # noqa: F821
        absorbed=absorbed,
        absorbed_scales=_ones(
            (heads, pages.KV_LORA // block, pages.NOPE_DIM // 64), absorbed  # noqa: F821
        ),
        gamma_kv=_f32(reader, f"{attention}.kv_a_layernorm.weight"),  # noqa: F821
        value=value,
        value_scales=_ones((len(value_rows) // 32, pages.KV_LORA // block), value),  # noqa: F821
        output=output,
        output_scales=_ones((pages.HIDDEN // block, width // block), output),  # noqa: F821
    )

@dataclass(frozen=True)
class SelectorShard:
    """Rank 0's BF16 selector (DSA indexer front) weights of one layer, in checkpoint precision.

    ``qaki`` stacks ``q_a_proj`` (2048 rows) and ``indexer.wk`` (128 rows) over
    the hidden input, as the selector's first projection consumes them.
    """

    gamma_x: torch.Tensor
    qaki: torch.Tensor
    weights_proj: torch.Tensor
    key_gamma: torch.Tensor
    key_bias: torch.Tensor
    gamma_q: torch.Tensor
    wq_b: torch.Tensor

    def packed(self) -> dict[str, torch.Tensor]:
        """Return the selector kernel's inputs (BF16 pages of ``pages``)."""

        return {
            "gamma_x": self.gamma_x,
            "qaki_weight": pages.pack_qaki_projection(self.qaki, None),  # noqa: F821
            "wis_weight": pages.pack_wis_projection(self.weights_proj),  # noqa: F821
            "key_gamma": self.key_gamma,
            "key_bias": self.key_bias,
            "gamma_q": self.gamma_q,
            "wqb_weight": pages.pack_wqb_projection(self.wq_b, None),  # noqa: F821
        }

def selector_shard(reader: CheckpointReader, layer: int) -> SelectorShard:  # noqa: F821
    """Read rank 0's BF16 selector weights of decoder layer ``layer``.

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    layer : int
        Decoder layer index; it must have an indexer.
    """

    prefix = f"model.layers.{layer}"
    attention = f"{prefix}.self_attn"
    indexer = f"{attention}.indexer"
    bf16 = torch.bfloat16
    hidden = pages.HIDDEN  # noqa: F821
    qaki = torch.cat(
        (
            _expect(reader.load(f"{attention}.q_a_proj.weight"), bf16, (Q_A_ROWS, hidden), "q_a_proj"),
            _expect(reader.load(f"{indexer}.wk.weight"), bf16, (128, hidden), "indexer.wk"),
        )
    )
    return SelectorShard(
        gamma_x=_f32(reader, f"{prefix}.input_layernorm.weight"),  # noqa: F821
        qaki=qaki,
        weights_proj=_expect(
            reader.load(f"{indexer}.weights_proj.weight"), bf16, (32, hidden), "weights_proj"
        ),
        key_gamma=_f32(reader, f"{indexer}.k_norm.weight"),  # noqa: F821
        key_bias=_f32(reader, f"{indexer}.k_norm.bias"),  # noqa: F821
        gamma_q=_f32(reader, f"{attention}.q_a_layernorm.weight"),  # noqa: F821
        wq_b=_expect(
            reader.load(f"{indexer}.wq_b.weight"), bf16, (4096, pages.Q_LORA), "indexer.wq_b"  # noqa: F821
        ),
    )

def selector_attention(reader: CheckpointReader, layer: int) -> dict[str, torch.Tensor]:  # noqa: F821
    """Pack rank 0's selector inputs of decoder layer ``layer`` (the cache's entry point).

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    layer : int
        Decoder layer index; it must have an indexer.
    """

    return selector_shard(reader, layer).packed()

@dataclass(frozen=True)
class Bf16ExpertShard:
    """One rank's BF16 SwiGLU expert slice: ``gate``/``up`` ``[rows, 6144]``, ``down`` ``[6144, rows]``."""

    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor

@dataclass(frozen=True)
class RoutedExperts:
    """One rank's NVFP4 slices of a layer's 256 routed experts, in checkpoint bytes.

    The fields are those of the NVFP4 MoE reference's ``RankExperts``: ``w13`` U8 ``[256, 512, 3072]`` stacks
    expert ``e``'s 256 gate rows of this rank, then its 256 up rows, two E2M1
    codes per byte; ``s13`` E4M3 ``[256, 512, 384]`` their group-16 scales;
    ``w2`` U8 ``[256, 6144, 128]`` the rank's 256 down input columns and ``s2``
    E4M3 ``[256, 6144, 16]`` their scales; ``ws2_gate``, ``ws2_up``, ``ws2_down``
    FP32 ``[256]`` the ``weight_scale_2`` values; ``in13`` FP32 ``[256]`` the
    per-expert maximum of the gate and up ``input_scale``; ``in2`` FP32 ``[256]``
    the down ``input_scale``.
    """

    w13: torch.Tensor
    s13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor
    ws2_gate: torch.Tensor
    ws2_up: torch.Tensor
    ws2_down: torch.Tensor
    in13: torch.Tensor
    in2: torch.Tensor

@dataclass(frozen=True)
class Bf16RoutedExperts:
    """One rank's BF16 slices of the MTP layer's 256 routed experts, stacked.

    ``w13`` BF16 ``[256, 512, 6144]`` stacks expert ``e``'s 256 gate rows of this
    rank, then its 256 up rows; ``w2`` BF16 ``[256, 6144, 256]`` holds the
    matching down input columns.
    """

    w13: torch.Tensor
    w2: torch.Tensor

@dataclass(frozen=True)
class MoeShard:
    """One rank's MoE-layer weights (layers 3-78), in checkpoint precision.

    ``routed`` holds the NVFP4 experts of layers 3-77 and ``routed_bf16`` the
    stacked BF16 experts of the MTP layer 78; exactly one is set.
    """

    layer: int
    rank: int
    gamma: torch.Tensor
    router_weight: torch.Tensor
    correction_bias: torch.Tensor
    shared: Bf16ExpertShard
    routed: RoutedExperts | None
    routed_bf16: Bf16RoutedExperts | None

@dataclass(frozen=True)
class DenseShard:
    """One rank's FP8 W8A8 dense SwiGLU slice of layers 0-2, in checkpoint precision.

    ``gate`` and ``up`` are E4M3 ``[1536, 6144]`` (the rank's intermediate rows),
    ``down`` E4M3 ``[6144, 1536]`` (the matching input columns). Each projection
    has its own per-tensor FP32 ``*_scale`` (the checkpoint's ``weight_scale``)
    and static FP32 ``*_input_scale`` (W8A8 activation scale), as 0-d tensors.
    """

    gamma: torch.Tensor
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor
    gate_scale: torch.Tensor
    up_scale: torch.Tensor
    down_scale: torch.Tensor
    gate_input_scale: torch.Tensor
    up_input_scale: torch.Tensor
    down_input_scale: torch.Tensor

def bf16_expert_shard(
    reader: CheckpointReader, prefix: str, rank: int  # noqa: F821
) -> Bf16ExpertShard:
    """Read rank ``rank``'s rows of one BF16 expert (a shared expert or a layer-78 expert).

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    prefix : str
        The expert's tensor prefix, for example ``model.layers.3.mlp.shared_experts``.
    rank : int
        Tensor-parallel rank.
    """

    shard = TOPOLOGY.expert_shard  # noqa: F821 - this rank's rows of every expert (256 at TP8, 512 at TP4)
    rows = slice(rank * shard, (rank + 1) * shard)
    bf16 = torch.bfloat16
    hidden = pages.HIDDEN  # noqa: F821
    return Bf16ExpertShard(
        gate=_expect(reader.load(f"{prefix}.gate_proj.weight", rows), bf16, (shard, hidden), prefix),
        up=_expect(reader.load(f"{prefix}.up_proj.weight", rows), bf16, (shard, hidden), prefix),
        down=_expect(
            reader.load(f"{prefix}.down_proj.weight")[:, rows].contiguous(),
            bf16,
            (hidden, shard),
            prefix,
        ),
    )

def _scalar(reader: CheckpointReader, name: str) -> torch.Tensor:  # noqa: F821
    """Load one FP32 per-tensor scale (a 0-d checkpoint tensor)."""

    return _expect(reader.load(name), torch.float32, (), name)

def routed_experts(reader: CheckpointReader, layer: int, rank: int) -> RoutedExperts:  # noqa: F821
    """Read rank ``rank``'s NVFP4 slices of layer ``layer``'s 256 routed experts (3-77).

    Gate and up rows ``[256 rank, 256 rank + 256)`` keep whole rows of codes and
    scales; the down projection's input columns ``[256 rank, ...)`` are packed
    bytes ``[128 rank, 128 rank + 128)`` and scale groups ``[16 rank, 16 rank + 16)``.

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    layer : int
        MoE decoder layer index (3..77).
    rank : int
        Tensor-parallel rank.
    """

    shard = TOPOLOGY.expert_shard  # noqa: F821 - this rank's rows of every expert (256 at TP8, 512 at TP4)
    hidden = pages.HIDDEN  # noqa: F821
    rows = slice(rank * shard, (rank + 1) * shard)
    code_columns = slice(rank * shard // 2, (rank + 1) * shard // 2)
    scale_columns = slice(rank * shard // NVFP4_GROUP, (rank + 1) * shard // NVFP4_GROUP)
    u8, e4m3 = torch.uint8, torch.float8_e4m3fn
    w13, s13, w2, s2 = [], [], [], []
    ws2 = {"gate": [], "up": [], "down": []}
    inputs = {"gate": [], "up": [], "down": []}
    for expert in range(EXPERTS):  # noqa: F821
        prefix = f"model.layers.{layer}.mlp.experts.{expert}"
        codes, scales = [], []
        for projection in ("gate", "up"):
            name = f"{prefix}.{projection}_proj"
            codes.append(
                _expect(reader.load(f"{name}.weight", rows), u8, (shard, hidden // 2), name)
            )
            scales.append(
                _expect(
                    reader.load(f"{name}.weight_scale", rows),
                    e4m3,
                    (shard, hidden // NVFP4_GROUP),
                    name,
                )
            )
        w13.append(torch.cat(codes))
        s13.append(torch.cat(scales))
        down = f"{prefix}.down_proj"
        w2.append(
            _expect(
                reader.load(f"{down}.weight")[:, code_columns].contiguous(),
                u8,
                (hidden, shard // 2),
                down,
            )
        )
        s2.append(
            _expect(
                reader.load(f"{down}.weight_scale")[:, scale_columns].contiguous(),
                e4m3,
                (hidden, shard // NVFP4_GROUP),
                down,
            )
        )
        for projection in ("gate", "up", "down"):
            name = f"{prefix}.{projection}_proj"
            ws2[projection].append(_scalar(reader, f"{name}.weight_scale_2"))
            inputs[projection].append(_scalar(reader, f"{name}.input_scale"))
    return RoutedExperts(
        w13=torch.stack(w13),
        s13=torch.stack(s13),
        w2=torch.stack(w2),
        s2=torch.stack(s2),
        ws2_gate=torch.stack(ws2["gate"]),
        ws2_up=torch.stack(ws2["up"]),
        ws2_down=torch.stack(ws2["down"]),
        in13=torch.maximum(torch.stack(inputs["gate"]), torch.stack(inputs["up"])),
        in2=torch.stack(inputs["down"]),
    )

def bf16_routed_experts(
    reader: CheckpointReader, layer: int, rank: int  # noqa: F821
) -> Bf16RoutedExperts:
    """Read rank ``rank``'s BF16 slices of the MTP layer's 256 routed experts, stacked.

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    layer : int
        The MTP layer (78).
    rank : int
        Tensor-parallel rank.
    """

    experts = [
        bf16_expert_shard(reader, f"model.layers.{layer}.mlp.experts.{expert}", rank)
        for expert in range(EXPERTS)  # noqa: F821
    ]
    return Bf16RoutedExperts(
        w13=torch.stack([torch.cat((expert.gate, expert.up)) for expert in experts]),
        w2=torch.stack([expert.down for expert in experts]),
    )

def moe_shard(reader: CheckpointReader, layer: int, rank: int) -> MoeShard:  # noqa: F821
    """Read rank ``rank``'s MoE weights of layer ``layer`` (3..78).

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    layer : int
        MoE decoder layer index.
    rank : int
        Tensor-parallel rank.
    """

    if not DENSE_LAYERS <= layer <= MTP_LAYER:  # noqa: F821
        raise ValueError(f"layer {layer} has no MoE")
    prefix = f"model.layers.{layer}.mlp"
    mtp = layer == MTP_LAYER  # noqa: F821
    return MoeShard(
        layer=layer,
        rank=rank,
        gamma=_expect(
            reader.load(f"model.layers.{layer}.post_attention_layernorm.weight"),
            torch.bfloat16,
            (pages.HIDDEN,),  # noqa: F821
            "post_attention_layernorm",
        ),
        router_weight=_expect(
            reader.load(f"{prefix}.gate.weight"),
            torch.bfloat16,
            (ROUTER_EXPERTS, pages.HIDDEN),  # noqa: F821
            "router",
        ),
        correction_bias=_expect(
            reader.load(f"{prefix}.gate.e_score_correction_bias"),
            torch.float32,
            (ROUTER_EXPERTS,),
            "correction bias",
        ),
        shared=bf16_expert_shard(reader, f"{prefix}.shared_experts", rank),
        # Without cached routed experts (TP4) the decode reads vLLM's in place (and casts layer 78's at load).
        routed=routed_experts(reader, layer, rank) if not mtp and TOPOLOGY.cache_routed_experts else None,  # noqa: F821
        routed_bf16=bf16_routed_experts(reader, layer, rank) if mtp and TOPOLOGY.cache_routed_experts else None,  # noqa: F821
    )

def dense_shard(reader: CheckpointReader, layer: int, rank: int) -> DenseShard:  # noqa: F821
    """Read rank ``rank``'s FP8 W8A8 dense FFN slice of layer ``layer`` (0..2).

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    layer : int
        Dense decoder layer index.
    rank : int
        Tensor-parallel rank.
    """

    if not 0 <= layer < DENSE_LAYERS:  # noqa: F821
        raise ValueError(f"layer {layer} is not a dense layer")
    shard = pages.DENSE_SHARD  # noqa: F821
    hidden = pages.HIDDEN  # noqa: F821
    rows = slice(rank * shard, (rank + 1) * shard)
    prefix = f"model.layers.{layer}.mlp"
    e4m3 = torch.float8_e4m3fn

    def scales(projection: str) -> tuple[torch.Tensor, torch.Tensor]:
        """The projection's per-tensor weight scale and static input scale."""

        name = f"{prefix}.{projection}_proj"
        return _scalar(reader, f"{name}.weight_scale"), _scalar(reader, f"{name}.input_scale")

    (gate_scale, gate_input), (up_scale, up_input), (down_scale, down_input) = (
        scales("gate"),
        scales("up"),
        scales("down"),
    )
    return DenseShard(
        gamma=_expect(
            reader.load(f"model.layers.{layer}.post_attention_layernorm.weight"),
            torch.bfloat16,
            (hidden,),
            "post_attention_layernorm",
        ),
        gate=_expect(reader.load(f"{prefix}.gate_proj.weight", rows), e4m3, (shard, hidden), "gate_proj"),
        up=_expect(reader.load(f"{prefix}.up_proj.weight", rows), e4m3, (shard, hidden), "up_proj"),
        down=_expect(
            reader.load(f"{prefix}.down_proj.weight")[:, rows].contiguous(),
            e4m3,
            (hidden, shard),
            "down_proj",
        ),
        gate_scale=gate_scale,
        up_scale=up_scale,
        down_scale=down_scale,
        gate_input_scale=gate_input,
        up_input_scale=up_input,
        down_input_scale=down_input,
    )

def ffn_packers() -> ModuleType:
    """Return ``ffn_pages``, the feed-forward page packers.

    Raises
    ------
    PackerUnavailable
        The module is not in this tree yet (it belongs with the NVFP4 / BF16 /
        FP8 W8A8 feed-forward kernels).
    """

    try:
        return importlib.import_module(".ffn_pages", __package__)
    except ModuleNotFoundError as error:
        if error.name != f"{__package__}.ffn_pages":
            raise
        raise PackerUnavailable(
            "ffn_pages.py (pack_moe, pack_dense: the NVFP4 / BF16 / "
            "FP8 W8A8 feed-forward packers) is not in this tree yet"
        ) from error

def dense_ffn(
    reader: CheckpointReader, layer: int, rank: int  # noqa: F821
) -> tuple[dict[str, torch.Tensor], DenseShard]:
    """Pack rank ``rank``'s dense FFN inputs of layer ``layer`` (0..2).

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    layer : int
        Dense decoder layer index.
    rank : int
        Tensor-parallel rank.

    Returns
    -------
    tuple[dict[str, torch.Tensor], DenseShard]
        The dense operator's inputs (``ffn_pages.pack_dense``) and the logical shard.
    """

    shard = dense_shard(reader, layer, rank)
    return ffn_packers().pack_dense(shard), shard

def moe_ffn(
    reader: CheckpointReader, layer: int, rank: int  # noqa: F821
) -> tuple[dict[str, torch.Tensor], MoeShard]:
    """Pack rank ``rank``'s MoE inputs of layer ``layer`` (3..78).

    Parameters
    ----------
    reader : CheckpointReader
        Source checkpoint.
    layer : int
        MoE decoder layer index.
    rank : int
        Tensor-parallel rank.

    Returns
    -------
    tuple[dict[str, torch.Tensor], MoeShard]
        The MoE operator's inputs (``ffn_pages.pack_moe``) and the logical shard.
    """

    shard = moe_shard(reader, layer, rank)
    return ffn_packers().pack_moe(shard), shard
