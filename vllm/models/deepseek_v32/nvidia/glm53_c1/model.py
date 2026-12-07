# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint facts of the GLM-5.3 model the MTP decode serves.

The kernels were written for GLM-5.1-FP8, and GLM-5.3 reuses every
dimension they hard-code: hidden size, MLA and indexer head shapes, the top-2048
selection, 256 routed experts, three dense layers, 78 target layers, and one
MTP layer. Three facts differ from GLM-5.1, and this module records them:

- **RoPE base.** ``rope_theta`` is 8e6 (GLM-5.1: 1e6). It only changes the
  host-built RoPE table (:meth:`ModelSpec.rope_table`).
- **IndexCache** (arXiv 2603.12201). In GLM-5.3 only some target layers
  ("full") own a DSA indexer; the others ("shared") have no indexer weights and
  attend over the top-2048 keys that the most recent full layer selected for
  the same query row. :attr:`ModelSpec.indexer_kinds` lists the kind of every
  target layer, and :meth:`ModelSpec.selection_source` names the full layer a
  shared layer reuses. The MTP layer (78) always has its own indexer.
- **MTP index sharing** (``index_share_for_mtp_iteration``). With it, the MTP
  layer selects keys only in its first draft step (our four-row catch-up); the
  two one-row proposals reuse the selection of the catch-up row whose output
  became the first draft, row ``A``.

A :class:`ModelSpec` is a frozen record of those facts plus the pinned
checkpoint identity (repository and revision). The graph builders, weight
cache, and validation scripts take one (default :data:`GLM53`, the only
supported model). :func:`indexer_kinds_from_config` derives the
layer kinds from a checkpoint's ``config.json`` exactly as vLLM does, and
:func:`check_config` compares a checkpoint's ``config.json`` with a spec and
with every dimension the kernels assume, so a mismatched checkpoint fails
before any weight is packed.

NVFP4 checkpoint
----------------

Checkpoint facts of the GLM-5.3 NVFP4 model.

``nvidia/GLM-5.3-NVFP4`` is GLM-5.3 quantized by NVIDIA ModelOpt with the recipe
every NVIDIA FP4 InferenceX baseline serves (``nvidia/GLM-5.2-NVFP4``). The
architecture, RoPE base, IndexCache layer kinds, and MTP index sharing are those
of the FP8 definitions above, which this section
adopts. Two things differ:

- **Checkpoint identity:** :data:`GLM53` names the NVFP4 repository and revision.
  Every FP8 module that reads ``model.GLM53`` or calls ``resolve_model`` sees it.
- **Quantization check:** :func:`check_config` replaces the FP8 E4M3
  block-scale check with this checkpoint's ModelOpt mixed precision: NVFP4
  (group 16) routed experts in layers 3-77, FP8 dense MLPs in layers 0-2, the
  MTP layer 78 excluded (BF16), and an FP8 KV cache. Every other tensor is BF16.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, get_args
from dataclasses import replace

# --- FP8 checkpoint ---

if TYPE_CHECKING:
    import torch

#: Indexer kind of one target layer.
IndexerKind = Literal["full", "shared"]

INDEXER_KINDS: tuple[IndexerKind, ...] = get_args(IndexerKind)

TARGET_LAYERS = 78

MTP_LAYER = 78

#: Selector-rank counts k of the sharded index selection D(k)
#: (``mla_selector_layout``, which re-exports it). Defined here because the
#: prefill's continuation export validates the decode's D(k) offer against it, and the
#: prefill engine imports ``model`` and ``serving`` but not the decode's ``kernels``.
SHARD_COUNTS = (2, 3, 4)

# config.json values every kernel and packer hard-codes.
_FIXED_CONFIG: dict[str, object] = {
    "hidden_size": 6144,
    "num_attention_heads": 64,
    "q_lora_rank": 2048,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "v_head_dim": 256,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 2048,
    "n_routed_experts": 256,
    "num_experts_per_tok": 8,
    "n_shared_experts": 1,
    "moe_intermediate_size": 2048,
    "intermediate_size": 12288,
    "first_k_dense_replace": 3,
    "num_hidden_layers": TARGET_LAYERS,
    "num_nextn_predict_layers": 1,
    "vocab_size": 154_880,
    "routed_scaling_factor": 2.5,
    "rms_norm_eps": 1e-5,
    "scoring_func": "sigmoid",
    "topk_method": "noaux_tc",
    "norm_topk_prob": True,
    "rope_interleave": True,
    "indexer_rope_interleave": True,
}

@dataclass(frozen=True)
class ModelSpec:
    """Pinned checkpoint identity and the model facts that vary between GLM versions.

    Parameters
    ----------
    name : str
        Short name used on command lines (``glm-5.3``).
    repository : str
        Hugging Face repository of the pinned checkpoint.
    revision : str
        Immutable checkpoint revision; it also keys the weight cache.
    rope_theta : int
        RoPE base of every attention and indexer rotation.
    indexer_kinds : tuple[IndexerKind, ...]
        Kind of each of the 78 target layers; layer 0 must be ``full``.
    share_mtp_indices : bool
        Whether the MTP proposals reuse the catch-up's selection
        (``index_share_for_mtp_iteration``).
    mtp_gathered_catchup : bool
        Default of the MTP cycle's gathered catch-up on this
        model's serving and benchmark paths; callers may override it.
    mtp_fp8_draft_heads : bool
        Default of the MTP cycle's FP8 draft heads on those
        paths. Both options change only drafts.
    mtp_row_per_lane_heads : bool
        Default of the row-per-lane build of the cycle's heads
        (the LM head kernel) on those paths; bitwise the default build.
    """

    name: str
    repository: str
    revision: str
    rope_theta: int
    indexer_kinds: tuple[IndexerKind, ...]
    share_mtp_indices: bool
    mtp_gathered_catchup: bool = False
    mtp_fp8_draft_heads: bool = False
    mtp_row_per_lane_heads: bool = False

    def __post_init__(self) -> None:
        """Reject malformed layer kinds."""

        if len(self.indexer_kinds) != TARGET_LAYERS:
            raise ValueError(f"{self.name}: need {TARGET_LAYERS} indexer kinds")
        if any(kind not in INDEXER_KINDS for kind in self.indexer_kinds):
            raise ValueError(
                f"{self.name}: indexer kinds must be one of {INDEXER_KINDS}"
            )
        if self.indexer_kinds[0] != "full":
            raise ValueError(f"{self.name}: layer 0 must own an indexer")

    def is_shared(self, layer: int) -> bool:
        """Whether ``layer`` has no indexer and reuses an earlier layer's selection.

        Parameters
        ----------
        layer : int
            Target layer (0-77) or the MTP layer (78, never shared).
        """

        if layer == MTP_LAYER:
            return False
        return self.indexer_kinds[layer] == "shared"

    def selection_source(self, layer: int) -> int:
        """Return the full layer whose selected keys ``layer`` attends over.

        A full layer is its own source; a shared layer's is the most recent
        full layer before it.

        Parameters
        ----------
        layer : int
            Target layer (0-77) or the MTP layer (78).
        """

        source = layer
        while self.is_shared(source):
            source -= 1
        return source

    @property
    def shared_layers(self) -> tuple[int, ...]:
        """Target layers without an indexer."""

        return tuple(
            layer for layer, kind in enumerate(self.indexer_kinds) if kind == "shared"
        )

    def rope_table(
        self, capacity: int, device: torch.device | str = "cpu"
    ) -> torch.Tensor:
        """Return the FP32 ``[capacity, 64]`` interleaved RoPE table of this model.

        The model rotates the 64-wide RoPE part of every query and key with
        interleaved pairs: dimensions ``2i`` and ``2i + 1`` rotate by angle
        ``p * inv_i`` at position ``p``, with ``inv_i = 1 / theta^(2i / 64)``;
        the MLA and indexer rotations share the table. The decode prologue copies
        each step's rows into ``freq`` (``freq[2i] = cos``, ``freq[2i + 1] = sin``).

        The prompt's cached keys come from stock vLLM's prefill, so the table
        reproduces vLLM's ``RotaryEmbedding`` cache exactly
        (``vllm/model_executor/layers/rotary_embedding/base.py``): the same FP32
        inverse frequencies, the same FP32 angles (one product per entry), FP32
        ``cos`` and ``sin``, then the cast to the model's BF16. At long positions
        the order of these operations matters: a one-ulp difference in an inverse
        frequency moves the angle by up to 0.008 rad at position 720,895. The
        values are stored BF16-exact in FP32, interleaved instead of
        cosine-half-then-sine-half.

        Parameters
        ----------
        capacity : int
            Number of positions (the decode server's maximum context).
        device : torch.device or str
            Device on which the table is computed and stored. Serving computes it
            on the GPU, as vLLM computes its cache.
        """

        # The router imports this module without needing torch.
        import torch

        if capacity <= 0:
            raise ValueError("RoPE capacity must be positive")
        dim = 64
        # vLLM RotaryEmbedding._compute_inv_freq and _compute_cos_sin_cache.
        inverse = 1.0 / (
            self.rope_theta
            ** (torch.arange(0, dim, 2, dtype=torch.float, device=device) / dim)
        )
        positions = torch.arange(capacity, dtype=torch.float, device=device)
        angles = torch.einsum("i,j -> ij", positions, inverse)
        cosine = angles.cos().to(torch.bfloat16).float()
        sine = angles.sin().to(torch.bfloat16).float()
        return torch.stack((cosine, sine), dim=-1).reshape(capacity, dim).contiguous()

def indexer_kinds_from_config(config: Mapping[str, object]) -> tuple[IndexerKind, ...]:
    """Derive every target layer's indexer kind from a checkpoint ``config.json``.

    This is vLLM's rule (``DeepseekV2MLAAttention``): with ``index_topk_pattern``
    a layer is shared where the pattern holds ``"S"``; otherwise layer ``L`` is
    shared when ``max(L - index_skip_topk_offset + 1, 0) % index_topk_freq !=
    0`` (defaults 2 and 1, so every layer is full). When the config also lists
    ``indexer_types``, it must agree.

    Parameters
    ----------
    config : Mapping[str, object]
        The decoded ``config.json``.

    Returns
    -------
    tuple[IndexerKind, ...]
        One kind per target layer.
    """

    layers = config.get("num_hidden_layers", TARGET_LAYERS)
    frequency = config.get("index_topk_freq", 1)
    offset = config.get("index_skip_topk_offset", 2)
    pattern = config.get("index_topk_pattern")
    if not isinstance(layers, int) or not isinstance(frequency, int):
        raise TypeError("num_hidden_layers and index_topk_freq must be integers")
    if not isinstance(offset, int):
        raise TypeError("index_skip_topk_offset must be an integer")
    kinds: list[IndexerKind] = []
    for layer in range(layers):
        if pattern is None:
            shared = max(layer - offset + 1, 0) % frequency != 0
        elif isinstance(pattern, str | list) and layer < len(pattern):
            shared = pattern[layer] == "S"
        else:
            shared = False
        kinds.append("shared" if shared else "full")
    listed = config.get("indexer_types")
    if listed is not None and listed != kinds:
        raise ValueError("config indexer_types disagree with the index_topk rule")
    return tuple(kinds)

def check_config(spec: ModelSpec, config: Mapping[str, object]) -> list[str]:
    """Return every way a checkpoint ``config.json`` differs from ``spec`` or the kernels.

    Parameters
    ----------
    spec : ModelSpec
        The model the caller intends to build.
    config : Mapping[str, object]
        The checkpoint's decoded ``config.json``.

    Returns
    -------
    list[str]
        Human-readable problems; empty when the checkpoint matches.
    """

    problems = [
        f"{key} is {config.get(key)!r}, the kernels need {value!r}"
        for key, value in _FIXED_CONFIG.items()
        if config.get(key) != value
    ]
    rope = config.get("rope_parameters")
    if not isinstance(rope, Mapping) or rope.get("rope_type") != "default":
        problems.append("rope_parameters must describe the default RoPE")
    elif rope.get("rope_theta") != spec.rope_theta:
        problems.append(
            f"rope_theta is {rope.get('rope_theta')}, not {spec.rope_theta}"
        )
    quantization = config.get("quantization_config")
    if not isinstance(quantization, Mapping) or (
        quantization.get("fmt"),
        quantization.get("weight_block_size"),
    ) != ("e4m3", [128, 128]):
        problems.append("weights must be E4M3 with 128x128 block scales")
    try:
        if indexer_kinds_from_config(config) != spec.indexer_kinds:
            problems.append(f"indexer layer kinds differ from {spec.name}'s")
    except (TypeError, ValueError) as error:
        problems.append(str(error))
    if (
        bool(config.get("index_share_for_mtp_iteration", False))
        != spec.share_mtp_indices
    ):
        problems.append(f"index_share_for_mtp_iteration differs from {spec.name}'s")
    return problems

GLM53 = ModelSpec(
    name="glm-5.3",
    repository="zai-org/GLM-5.3",
    revision="aca966e4e02791568aa6a4ced368624b3d897f42",
    rope_theta=8_000_000,
    indexer_kinds=indexer_kinds_from_config(
        {"index_topk_freq": 4, "index_skip_topk_offset": 3}
    ),
    share_mtp_indices=True,
    mtp_gathered_catchup=True,
    mtp_fp8_draft_heads=False,
    mtp_row_per_lane_heads=True,
)

#: Every supported model by :attr:`ModelSpec.name`.
MODELS: dict[str, ModelSpec] = {GLM53.name: GLM53}

def model_identity(model: ModelSpec) -> str:
    """Return a model's checkpoint identity, ``repository@revision``.

    Parameters
    ----------
    model : ModelSpec
        The checkpoint.
    """

    return f"{model.repository}@{model.revision}"

def resolve_model(
    name: str | None = None, config: Mapping[str, object] | None = None
) -> ModelSpec:
    """Select the served model from a name, a checkpoint ``config.json``, or both.

    With a config, the model is the one spec the config matches
    (``model.check_config``); a name must then agree with it. Without
    either, the model is GLM-5.3.

    Parameters
    ----------
    name : str or None
        ``glm-5.3``.
    config : Mapping[str, object] or None
        The checkpoint's decoded ``config.json``.
    """

    if name is not None and name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    if config is None:
        return MODELS[name] if name is not None else GLM53
    matches = [spec for spec in MODELS.values() if not check_config(spec, config)]
    if len(matches) != 1:
        raise ValueError(
            f"the checkpoint config matches {[spec.name for spec in matches]}, "
            "not exactly one supported model"
        )
    if name is not None and matches[0].name != name:
        raise ValueError(f"the checkpoint is {matches[0].name}, not {name}")
    return matches[0]

# --- NVFP4 checkpoint ---

#: The FP8 config check, reused for everything except quantization.
_fp8_check_config = check_config  # noqa: F821 (defined by the FP8 source above)

#: ``quantization_config`` value that satisfies the FP8 check's block-scale test.
_FP8_QUANTIZATION = {"fmt": "e4m3", "weight_block_size": [128, 128]}

#: First and last target layer whose routed experts are NVFP4.
_FIRST_MOE_LAYER = 3

def check_config(spec: ModelSpec, config: Mapping[str, object]) -> list[str]:  # noqa: F821
    """Return every way an NVFP4 checkpoint ``config.json`` differs from ``spec``.

    Parameters
    ----------
    spec : ModelSpec
        The model the caller intends to build.
    config : Mapping[str, object]
        The checkpoint's decoded ``config.json``.

    Returns
    -------
    list[str]
        Human-readable problems; empty when the checkpoint matches.
    """

    quantization = config.get("quantization_config")
    problems = _fp8_check_config(
        spec, {**config, "quantization_config": _FP8_QUANTIZATION}
    )
    if not isinstance(quantization, Mapping):  # noqa: F821
        return [*problems, "quantization_config is missing"]
    if (quantization.get("quant_method"), quantization.get("quant_algo")) != (
        "modelopt",
        "MIXED_PRECISION",
    ):
        problems.append("quantization must be ModelOpt MIXED_PRECISION")
    layers = quantization.get("quantized_layers")
    if not isinstance(layers, Mapping):  # noqa: F821
        return [*problems, "quantized_layers is missing"]
    expected: dict[str, dict[str, object]] = {}
    for layer in range(_FIRST_MOE_LAYER):
        for name in ("gate_proj", "up_proj", "down_proj", "gate_up_proj"):
            expected[f"model.layers.{layer}.mlp.{name}"] = {"quant_algo": "FP8"}
    for layer in range(_FIRST_MOE_LAYER, TARGET_LAYERS):  # noqa: F821
        expected[f"model.layers.{layer}.mlp.experts"] = {
            "quant_algo": "NVFP4",
            "group_size": 16,
        }
    if dict(layers) != expected:
        problems.append(
            "quantized_layers must be FP8 dense MLPs in layers 0-2 and NVFP4 "
            "(group 16) routed experts in layers 3-77, and nothing else"
        )
    if quantization.get("ignore") != [f"model.layers.{MTP_LAYER}*"]:  # noqa: F821
        problems.append(f"the MTP layer {MTP_LAYER} must be excluded (BF16)")  # noqa: F821
    kv = quantization.get("kv_cache_scheme")
    if not isinstance(kv, Mapping) or (kv.get("num_bits"), kv.get("type")) != (  # noqa: F821
        8,
        "float",
    ):
        problems.append("the KV cache must be FP8")
    return problems

GLM53 = replace(
    GLM53,  # noqa: F821
    repository="nvidia/GLM-5.3-NVFP4",
    revision="e3b8f9f2fad29727dfa95e766c5cac18ea1414bf",
)

#: Every supported model by :attr:`ModelSpec.name`.
MODELS: dict[str, ModelSpec] = {GLM53.name: GLM53}  # noqa: F821
