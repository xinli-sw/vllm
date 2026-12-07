# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-independent selector seed state at the start of a request (default on).

Why this exists. A four-token selector node centres its histogram on a seed
taken from the threshold keys its previous launch stored in ``select_state``'s
``STATE_SEED`` words (``launch_seed`` and ``update_seed``). Each
word holds one row's last threshold key, with its lowest bit replaced by that
row's seed request. Nothing resets those words between requests: the decode
server's ``reset`` leaves device state as it is, and installing a continuation
writes no selector state. A request's first launches therefore inherit the
previous request's thresholds and requests, and the seed rule is a feedback
loop (request bit, median of four, hysteresis). Two runs that serve the same
requests in another order can then take very different numbers of exact
full-scan fallbacks on identical outputs; each fallback costs about 0.7 ms.
The selections are exact either way.

What it does. :func:`install_nominal_seeds` overwrites every selector node's
four seed words with a fixed per-node value before a request's first cycle,
so a request's seed trajectory depends only on its own scores.

- A node listed in :data:`NOMINAL_SEED_SCORES` gets that score's ordered key
  with the request bit set. Its first launch is then seeded: a fine window
  around the nominal score instead of plain coarse digits. GLM-5.3 layer 1 is
  the node whose coarse bucket concentrates past ``CAND_CAP``, and its
  thresholds lie at about 60-170. A nominal 100.0
  puts all of them inside the fine band, which runs about 1.5 octaves on
  either side of it (the four-token default lowers the launch's seed by half
  an octave, ``layout.SEED_LOWER_BINS``).
- Every other node gets zeros: no stored threshold and no request, which is an
  unseeded first launch on plain coarse digits. Those nodes' coarse buckets
  stay below the seed-request size, which is why they run unseeded anyway.
"""

from __future__ import annotations

import struct
from collections.abc import Mapping
import torch

from .mla_selector_layout import MAX_Q_TOKENS, STATE_SEED


# Selector node (``layers.<i>`` or ``mtp.<name>``) -> nominal threshold score.
NOMINAL_SEED_SCORES: dict[str, float] = {"layers.1": 100.0}

def ordered_key(score: float) -> int:
    """Return the selector's order-preserving u32 key of an FP32 ``score``.

    Parameters
    ----------
    score : float
        The score (FP32-representable).

    Returns
    -------
    int
        Negative scores bit-inverted, others with the sign bit set; ``-0``
        folds onto ``+0``.
    """

    bits = struct.unpack("<I", struct.pack("<f", score))[0]
    if bits == 0x80000000:
        bits = 0
    return bits ^ 0xFFFFFFFF if bits & 0x80000000 else bits | 0x80000000

def nominal_seed_words(node: str) -> list[int]:
    """Return the four seed words (as int32 values) a request starts with on ``node``.

    Parameters
    ----------
    node : str
        Selector node name, such as ``layers.1``.

    Returns
    -------
    list[int]
        ``MAX_Q_TOKENS`` signed 32-bit words: the nominal key with the
        request bit, or zeros.
    """

    score = NOMINAL_SEED_SCORES.get(node)
    word = 0 if score is None else ordered_key(score) | 1
    signed = word - (1 << 32) if word >= 1 << 31 else word
    return [signed] * MAX_Q_TOKENS

def install_nominal_seeds(tensors: Mapping[str, torch.Tensor]) -> int:
    """Overwrite every selector node's seed words with its nominal request-start value.

    Parameters
    ----------
    tensors : Mapping[str, torch.Tensor]
        The rank's bound state. Every ``<node>.attention.select_state`` int32
        tensor is updated on its device; ranks without selector state are
        left alone.

    Returns
    -------
    int
        The number of selector states updated.
    """

    updated = 0
    for name, state in tensors.items():
        if not name.endswith(".attention.select_state"):
            continue
        node = name.removesuffix(".attention.select_state")
        words = torch.tensor(nominal_seed_words(node), dtype=state.dtype)
        state[STATE_SEED : STATE_SEED + MAX_Q_TOKENS].copy_(words, non_blocking=False)
        updated += 1
    return updated
