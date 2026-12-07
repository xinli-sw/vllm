# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The served cycle's state installers, run before the bind."""

from __future__ import annotations

from collections.abc import MutableMapping

import torch

from .mla_worker_layout import MOE_PREFETCH_OFFSET, MOE_PREFETCH_WORDS, SHARED_MAILBOX_INDEX_WORD
from .model import GLM53, ModelSpec
from .topology import TOPOLOGY

#: Target layers.
LAYERS = 78
#: Words of an attention worker's ``flags`` (cf. the worker kernel's ``FLAG_WORDS``: the timeline words, then
#: the MoE-prefetch words): 15,212 at TP4, 15,804 at TP8, as the served build resolves them.
WORKER_FLAG_WORDS = MOE_PREFETCH_OFFSET + MOE_PREFETCH_WORDS

#: The state installers the served cycle runs before it binds, by tensor-parallel size.
#: The NVFP4 cycle turns the MoE prefetch (``install_moe_prefetch``) off unless asked and has no shared MoE
#: rows-mailbox build (``install_shared_moe_mailbox``); TP4's every-rank workers have no shared exchange mailbox.
SERVED_INSTALLERS = {4: (), 8: ("install_shared_mailbox",)}


def shared_mailbox_layers(model: ModelSpec = GLM53) -> tuple[int, ...]:
    """Return the target layers that share the exchange mailbox, in launch (index) order.

    Parameters
    ----------
    model : ModelSpec
        Model whose IndexCache-shared target layers run the eight-head workers.

    Returns
    -------
    tuple[int, ...]
        The shared target layers in ascending order; a layer's position is its
        ``shared_mailbox`` index.
    """
    return tuple(layer for layer in range(LAYERS) if model.is_shared(layer))


def install_shared_mailbox(tensors: MutableMapping[str, torch.Tensor], model: ModelSpec = GLM53) -> int:
    """Write every shared layer's index among :func:`shared_mailbox_layers` into its worker ``flags``.

    The ``shared_mailbox`` workers read it at
    ``MOE_PREFETCH_OFFSET + SHARED_MAILBOX_INDEX_WORD`` in every launch, so this
    must run before the graph is replayed, after the state exists.

    Parameters
    ----------
    tensors : MutableMapping[str, torch.Tensor]
        The cycle's weights and state (:func:`mtp_state`).
    model : ModelSpec
        Model whose shared layers share the mailbox.

    Returns
    -------
    int
        How many layers' ``flags`` were written.
    """
    written = 0
    for index, layer in enumerate(shared_mailbox_layers(model)):
        flags = tensors.get(f"layers.{layer}.attention.flags")
        if flags is None or flags.numel() != WORKER_FLAG_WORDS:
            continue
        flags[MOE_PREFETCH_OFFSET + SHARED_MAILBOX_INDEX_WORD] = index
        written += 1
    return written


def install_served_state(tensors: MutableMapping[str, torch.Tensor], model: ModelSpec = GLM53) -> None:
    """Run the served cycle's state installers on the allocated state (one lane).

    After the weights and the state exist, before the graph binds and replays. At TP8: every shared layer's index
    among :func:`shared_mailbox_layers` into its worker ``flags`` (checked); at TP4: nothing.

    Parameters
    ----------
    tensors : MutableMapping[str, torch.Tensor]
        The rank's weights and state by extern name.
    model : ModelSpec
        The served model.
    """

    for name in SERVED_INSTALLERS[TOPOLOGY.world]:
        if name == "install_shared_mailbox":
            shared_layers = [layer for layer in shared_mailbox_layers(model) if layer < LAYERS]
            if install_shared_mailbox(tensors, model) != len(shared_layers):
                raise ValueError("install_shared_mailbox missed a shared layer's worker flags")
