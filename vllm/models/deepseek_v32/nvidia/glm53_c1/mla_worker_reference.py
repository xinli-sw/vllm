# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent PyTorch reference for one MLA worker launch.

The reference consumes logical per-rank weights (dequantized with the
``pages`` helpers), not packed pages, so it checks the packers
and the kernel together. It reproduces every BF16 rounding point the kernel
publishes: projection outputs, the normalized Q/KV rows, RoPE of rounded values,
the merged attention output, value-B, and each rank's output rows. Arithmetic
between those points is FP32, so results agree within BF16 tolerances rather
than bitwise (the kernel reduces split-K partials in a different order and uses
``exp2``/``rsqrt`` approximations).
"""

from __future__ import annotations

from dataclasses import dataclass
import torch

from .mla_worker_latent import dequantize_latent, quantize_latent, round_e4m3


HIDDEN = 6144

Q_LORA = 2048

KV_LORA = 512

PE_DIM = 64

NOPE_DIM = 192

HEADS = 10

VALUE_DIM = 256

MAX_KEYS = 2048

SOFTMAX_SCALE = 1.0 / 16.0  # 1 / sqrt(qk_nope + qk_rope) = 1 / sqrt(256)

@dataclass(frozen=True)
class WorkerWeights:
    """FP32 logical weights of one worker rank (ten padded heads, or eight).

    The head count ``H`` is ``query.shape[0]``.
    """

    gamma_x: torch.Tensor  # [6144] f32
    qkva: torch.Tensor  # [2624, 6144]
    gamma_q: torch.Tensor  # [2048] f32
    query: torch.Tensor  # [H, 256, 2048]
    absorbed: torch.Tensor  # [H, 512, 192]
    gamma_kv: torch.Tensor  # [512] f32
    value: torch.Tensor  # [H * 256, 512]
    output: torch.Tensor  # [6144, H * 256]

@dataclass(frozen=True)
class WorkerReference:
    """Every boundary one worker launch publishes, for ``Q`` tokens."""

    qa: torch.Tensor  # [Q, 2048] bf16
    kva: torch.Tensor  # [Q, 512] bf16
    q_down: torch.Tensor  # [Q, 1920] bf16
    rotated_q: torch.Tensor  # [Q, 640] bf16
    q_nope: torch.Tensor  # [Q, 5120] bf16
    kv_rows: torch.Tensor  # [Q, 512] bf16 appended latent rows
    pe_rows: torch.Tensor  # [Q, 64] bf16 appended rotated PE rows
    attention_o: torch.Tensor  # [Q, 10, 512] bf16
    kvb_value: torch.Tensor  # [Q, 2560] bf16
    local_o: torch.Tensor  # [Q, 6144] bf16 this rank's contribution
    final: torch.Tensor  # [Q, 6144] bf16

def _bf16(value: torch.Tensor) -> torch.Tensor:
    """Round to BF16 and return FP32 for further reference arithmetic."""

    return value.to(torch.bfloat16).float()

def rms_norm(rows: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """GLM RMSNorm with epsilon 1e-5, rounded to BF16."""

    inverse = torch.rsqrt(rows.float().square().mean(dim=-1, keepdim=True) + 1.0e-5)
    return _bf16(rows.float() * (gamma.float() * inverse))

def rope(rows: torch.Tensor, freq: torch.Tensor) -> torch.Tensor:
    """Interleaved RoPE of BF16-rounded rows with a ``[..., 64]`` cos/sin table.

    ``freq[..., 2i]`` is ``cos`` and ``freq[..., 2i + 1]`` is ``sin`` of pair ``i``.
    """

    rounded = _bf16(rows)
    even, odd = rounded[..., 0::2], rounded[..., 1::2]
    cosine, sine = freq[..., 0::2], freq[..., 1::2]
    out = torch.empty_like(rounded)
    out[..., 0::2] = even * cosine - odd * sine
    out[..., 1::2] = odd * cosine + even * sine
    return _bf16(out)

def attention_keys(
    position: int,
    token: int,
    selected: torch.Tensor | None,
    anchor: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Return the key rows token ``token`` attends to.

    With ``anchor = (row, context)`` (the anchored one-token build) the token
    attends over selection row ``row`` of context ``context`` instead of its own.
    """

    context = position + token + 1
    row = token
    if anchor is not None:
        row, context = anchor[0] + token, anchor[1] + token
    if context <= MAX_KEYS:
        return torch.arange(context)
    if selected is None:
        raise ValueError("contexts beyond 2048 keys need selected IDs")
    return selected[row].long().cpu()

def worker_reference(
    weights: WorkerWeights,
    hidden: torch.Tensor,
    freq: torch.Tensor,
    position: int,
    kv_cache: torch.Tensor,
    pe_cache: torch.Tensor,
    selected: torch.Tensor | None,
    peer_contributions: torch.Tensor,
    rank: int,
    anchor: tuple[int, int] | None = None,
    late_input_rms: bool = False,
    absorbed_query: torch.Tensor | None = None,
    latent_fp8: bool = False,
    pe_fp8: bool = False,
) -> WorkerReference:
    """Compute every published boundary of one worker launch.

    Parameters
    ----------
    weights : WorkerWeights
        Dequantized logical weights of this rank.
    hidden : torch.Tensor
        ``[Q, 6144]`` BF16 layer input, also the residual.
    freq : torch.Tensor
        ``[Q, 64]`` FP32 interleaved cos/sin rows for positions ``position + t``.
    position : int
        Cache position of the first token.
    kv_cache, pe_cache : torch.Tensor
        Caches *before* this step's append (``[capacity, 512]`` / ``[capacity, 64]``):
        BF16, or with ``latent_fp8`` the dequantized FP32 latent.
    selected : torch.Tensor or None
        ``[rows, 2048]`` selected key IDs used when a token's context exceeds
        2048 (row ``t`` for token ``t``, or the anchor's row).
    peer_contributions : torch.Tensor
        ``[8, Q, 6144]`` BF16 output rows of every physical rank; slot ``rank``
        is replaced by this rank's reference contribution.
    rank : int
        This worker's physical rank (1..7).
    anchor : tuple[int, int] or None
        ``(row, context)`` of the anchored build: token ``t`` attends over
        selection row ``row + t`` with context ``context + t``.
    late_input_rms : bool
        Model the late input RMSNorm build: project
        BF16(x * gamma) and multiply the projected rows by the RMS factor
        before their BF16 rounding.
    absorbed_query : torch.Tensor or None
        Model the absorbed-query build: the FP32 ``[H, 512, 2048]``
        dequantized ``M_h`` pages (``absorbed``) project the
        normalized q-LoRA rows straight to ``q_nope`` (``q_down`` is then the
        default build's value, which that build does not publish).
    latent_fp8 : bool
        E4M3 latent cache: this step's appended latent rows are cast to E4M3
        as the cache CTAs cast them (``latent.py``) before attention reads them.
    pe_fp8 : bool
        E4M3 RoPE keys (``fp8_mla_576`` rows): this step's appended rotated RoPE
        rows are cast to E4M3 from FP32 (``latent.round_e4m3``) before attention
        reads them; ``pe_cache`` already holds E4M3 values.
    """

    q = hidden.shape[0]
    x = hidden.float()
    if late_input_rms:
        inverse = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1.0e-5)
        projected = (_bf16(x * weights.gamma_x.float()) @ weights.qkva.T) * inverse
    else:
        normed = rms_norm(x, weights.gamma_x)
        projected = normed @ weights.qkva.T
    qa = _bf16(projected[:, :Q_LORA])
    kva = _bf16(projected[:, Q_LORA : Q_LORA + KV_LORA])
    pe_rows = rope(projected[:, Q_LORA + KV_LORA :], freq)

    normed_q = rms_norm(qa, weights.gamma_q)
    q_heads = torch.einsum("tk,hdk->thd", normed_q, weights.query)
    q_down = _bf16(q_heads[..., :NOPE_DIM])
    rotated_q = rope(q_heads[..., NOPE_DIM:], freq[:, None, :])
    q_nope = _bf16(torch.einsum("thn,hln->thl", q_down, weights.absorbed))
    if absorbed_query is not None:
        q_nope = _bf16(torch.einsum("tk,hlk->thl", normed_q, absorbed_query))

    kv_rows = rms_norm(kva, weights.gamma_kv)
    kv_all = kv_cache.float().clone()
    pe_all = pe_cache.float().clone()
    if latent_fp8:
        kv_all[position : position + q] = dequantize_latent(quantize_latent(kv_rows))
    else:
        kv_all[position : position + q] = kv_rows
    pe_all[position : position + q] = round_e4m3(pe_rows) if pe_fp8 else pe_rows

    heads = weights.query.shape[0]
    attention_o = torch.empty((q, heads, KV_LORA), device=hidden.device)
    for token in range(q):
        keys = attention_keys(position, token, selected, anchor).to(hidden.device)
        latent = kv_all[keys]
        scores = q_nope[token] @ latent.T + rotated_q[token] @ pe_all[keys].T
        probabilities = torch.softmax(scores * SOFTMAX_SCALE, dim=-1)
        attention_o[token] = probabilities @ latent
    attention_o = _bf16(attention_o)

    kvb_value = _bf16(
        torch.einsum(
            "thl,hvl->thv",
            attention_o,
            weights.value.reshape(heads, VALUE_DIM, KV_LORA),
        )
    )
    kvb_value = kvb_value.reshape(q, heads * VALUE_DIM)
    local_o = _bf16(kvb_value @ weights.output.T)

    contributions = peer_contributions.float().clone()
    contributions[rank] = local_o
    total = torch.zeros_like(local_o)
    for physical in range(contributions.shape[0]):
        total = total + contributions[physical]
    final = _bf16(_bf16(total) + x)

    bf16 = torch.bfloat16
    return WorkerReference(
        qa=qa.to(bf16),
        kva=kva.to(bf16),
        q_down=q_down.reshape(q, -1).to(bf16),
        rotated_q=rotated_q.reshape(q, -1).to(bf16),
        q_nope=q_nope.reshape(q, -1).to(bf16),
        kv_rows=kv_rows.to(bf16),
        pe_rows=pe_rows.to(bf16),
        attention_o=attention_o.to(bf16),
        kvb_value=kvb_value.to(bf16),
        local_o=local_o.to(bf16),
        final=final.to(bf16),
    )
