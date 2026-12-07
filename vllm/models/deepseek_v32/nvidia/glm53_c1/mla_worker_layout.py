# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Word layout of the MLA worker's tagged handoff buffer (``handoff``).

Most phases of the worker kernel (the kernel generator) hand BF16 rows to CTAs of the
same launch: the fused input projection feeds the query projection and the
cache append, the query projection feeds the absorbed-query projection and
attention, and so on down to the output projection. A completion flag per
producer CTA costs two memory round trips beyond the data itself: the
producer's release must wait for its stores to be acknowledged before the flag
is written, and the consumer reads the data only after it has seen the flag.

Instead, each BF16 value travels in its own 32-bit word together with a 16-bit
launch tag::

    word = tag << 16 | bf16 bits          tag = 0x8000 | (generation & 0x7FFF)

where ``generation`` is the launch epoch plus one. A producer writes each word
once per launch with a relaxed system-scope store. A consumer polls its words
with relaxed (volatile) loads until every word carries this launch's tag, so
the wait costs one round trip after the producer's stores land. A 32-bit access
is single-copy atomic, so a word that carries the current tag holds this
launch's value. No fence or flag has to order the payload.

Every launch rewrites every word, so a stale word carries an older tag. A tag
repeats only after 32768 launches, and the top bit keeps a zero-filled buffer
from ever matching. The buffer is therefore persistent state of one kernel
instance, like its phase flags: it must be zero at allocation, private to the
instance, and never aliased with another tensor, whose bits could carry a
matching tag by accident.

The buffer holds one region per boundary, each token-major, in ``REGIONS``
order. The module has no dependencies, so the kernel generator,
the kernel provider, and the tests share it.

The ``WORLD``-rank exchange at the end of every attention layer tags words too,
but packs them tighter, because it crosses NVLink and its tail is bound by the
bytes in flight. Each word carries 24 payload bits under an 8-bit tag::

    word = tag8 << 24 | payload          tag8 = 0x80 | (generation & 0x7F)

so a word pair holds three BF16 rows and one 16-byte chunk holds six. One
CTA's 48 output rows are eight chunks (32 words, 128 bytes; the MoE exchange
uses the same format). Chunk ``j`` packs the BF16-pair words ``a, b, c`` of
rows ``6 j .. 6 j + 5`` as ``a[0:24]``, ``a[24:32] | b[0:16] << 8``,
``b[16:32] | c[0:8] << 16``, and ``c[8:32]``. A mailbox half is rewritten
every second launch, and ``tag8`` differs from that of the previous record in
the same half; its top bit keeps a zero-filled mailbox from matching. Each
rank owns one receive mailbox per layer instance in the peer arena:
``[token][source slot][parity][CTA][32 words]``. The source slot is the
sender's rank with the receiver's own rank skipped (``PEERS`` slots); the
parity is the generation's.

The rank count comes from ``topology.TOPOLOGY`` (eight at TP8, four at
TP4); this module stays standard-library only, so the kernel generator imports it.
"""

from __future__ import annotations



from .topology import TOPOLOGY


# Tensor-parallel ranks and each rank's exchange peers (``peer_bases.h``'s kRanks,
# ``fused_moe/provider.py``'s WORLD).
WORLD = TOPOLOGY.world

PEERS = TOPOLOGY.peers

HEADS = 10  # heads per rank of the default build (eight: the symmetric layout)

def regions(heads: int = HEADS) -> tuple[tuple[str, int], ...]:
    """Return (name, BF16 values per token) of each boundary, in buffer order.

    Parameters
    ----------
    heads : int
        Heads per rank of the kernel build.
    """

    return (
        ("qa", 2048),  # q-LoRA rows (input projection -> query projection)
        ("kva", 512),  # KV-LoRA rows (input projection -> cache append)
        ("q_down", heads * 192),  # per-head no-PE query rows (query -> absorbed query)
        ("rotated_q", heads * 64),  # rotated query PE rows (query -> attention)
        ("q_nope", heads * 512),  # absorbed 512-D query per head (absorbed query -> attention)
        ("attention_o", heads * 512),  # merged attention output per head (merge -> value-B)
        ("kvb_value", heads * 256),  # value-B rows (value-B -> output projection)
    )

# The default build's regions.
REGIONS = regions()

TOKEN_WORDS = sum(width for _, width in REGIONS)

def region_offsets(q_tokens: int, heads: int = HEADS) -> dict[str, int]:
    """Return the first word of each region for a ``q_tokens``-token kernel.

    Parameters
    ----------
    q_tokens : int
        Query tokens per launch of the kernel instance.
    heads : int
        Heads per rank of the kernel build.

    Returns
    -------
    dict[str, int]
        Word offset of each region; region ``r`` holds ``q_tokens`` rows.
    """

    offsets = {}
    first = 0
    for name, width in regions(heads):
        offsets[name] = first
        first += q_tokens * width
    return offsets

def handoff_words(q_tokens: int, heads: int = HEADS) -> int:
    """Return the buffer size in 32-bit words for ``q_tokens`` tokens.

    Parameters
    ----------
    q_tokens : int
        Query tokens per launch of the kernel instance.
    heads : int
        Heads per rank of the kernel build.
    """

    return q_tokens * sum(width for _, width in regions(heads))

# Die placement (``die_place`` builds; the default with the symmetric heads, ``GLM53_DIE_PLACE=0`` opts
# out). A B200 is two dies, and every 4 KiB granule of memory is homed
# on one die's L2. A handoff costs least when its producer CTA, its consumer CTAs and the polled word all sit on
# one die. A ``die_place`` build therefore separates the *logical* CTA, which picks every role of the kernel,
# from the hardware ``blockIdx``. The host groups the logical CTAs by die: CTAs 0-63 hold the query, absorb and
# value-B roles and tokens 0-1 of attention, and CTAs 64-127 hold tokens 2-3. It then homes every granule of
# the tagged words on its consumers' die.
#
# The kernel's ``handoff`` tensor then holds only two tables, and the tagged words live in a separate pool of
# 4 KiB granules that the host picks:
#
#     handoff[b]                     logical CTA | die << 16 of the CTA with blockIdx.x == b (b < DIE_GRID)
#     handoff[DIE_GRID + 2 g .. +1]  little-endian device address of granule g of the mapped word space
#
# Word ``i`` of the mapped space is ``granule[i >> 10] + (i & 1023)``. The space is the regular regions
# (``region_offsets``), then one replica each of ``kvb_value`` and ``qa``, then one granule of split-partial
# flags per token. Producers write both copies of the two all-gathered regions and consumers with die bit 1
# read the replica, so either die's consumers can poll words homed on their own die.
DIE_GRID = 148

DIE_GRANULE_WORDS = 1024

def die_place_layout(q_tokens: int, heads: int = HEADS) -> dict[str, int]:
    """Return the mapped word space of a ``die_place`` build (see the comment above).

    Parameters
    ----------
    q_tokens : int
        Query tokens per launch; ``die_place`` builds are four-token builds.
    heads : int
        Heads per rank of the kernel build.

    Returns
    -------
    dict[str, int]
        ``replica`` (first word of the ``kvb_value`` replica), ``qa_replica`` (of the ``qa``
        replica), ``partial_flags``
        (first word of token 0's partial-flag granule), ``granules`` (granules of
        the mapped space), ``map`` (first ``handoff`` word of the granule map) and
        ``handoff_words`` (the ``handoff`` tensor's length).

    Raises
    ------
    ValueError
        If a region boundary of the mapped space is not granule-aligned.
    """

    words = handoff_words(q_tokens, heads)
    offsets = region_offsets(q_tokens, heads)
    value_words = q_tokens * heads * 256
    qa_words = q_tokens * 2048
    if words % DIE_GRANULE_WORDS or offsets["kvb_value"] % DIE_GRANULE_WORDS or value_words % DIE_GRANULE_WORDS:
        raise ValueError(f"die placement needs granule-aligned regions (q_tokens={q_tokens}, heads={heads})")
    partial_flags = words + value_words + qa_words
    granules = partial_flags // DIE_GRANULE_WORDS + q_tokens
    return {
        "replica": words,
        "qa_replica": words + value_words,
        "partial_flags": partial_flags,
        "granules": granules,
        "map": DIE_GRID,
        "handoff_words": DIE_GRID + 2 * granules,
    }

def lse_stride(heads: int = HEADS) -> int:
    """FP32 words per (token, split) row of the worker's ``partial_lse``: 12, or 16 for more than 12 heads.

    Parameters
    ----------
    heads : int
        Heads per rank of the kernel build.
    """

    return 12 if heads <= 12 else 16

def launch_tag(generation: int) -> int:
    """Return the 16-bit tag of launch ``generation`` (epoch plus one).

    Parameters
    ----------
    generation : int
        One-based launch count of the kernel instance.
    """

    return 0x8000 | (generation & 0x7FFF)

def exchange_tag(generation: int) -> int:
    """Return the 8-bit exchange tag of launch ``generation`` (epoch plus one).

    Parameters
    ----------
    generation : int
        One-based launch count of the kernel instance.
    """

    return 0x80 | (generation & 0x7F)

def exchange_tag_int32(generation: int) -> int:
    """Return ``exchange_tag(generation) << 24`` as a signed 32-bit integer.

    Parameters
    ----------
    generation : int
        One-based launch count of the kernel instance.
    """

    return (exchange_tag(generation) << 24) - (1 << 32)

# Exchange mailbox (u32 words): [MAX_Q_TOKENS][PEERS slots][2 parities][128 CTAs][32].
EXCHANGE_ROWS = 48  # BF16 rows per CTA and token

EXCHANGE_CHUNKS = 8  # 16-byte chunks of six rows per record

EXCHANGE_RECORD_WORDS = 4 * EXCHANGE_CHUNKS

EXCHANGE_CTAS = 128

EXCHANGE_PARITY_WORDS = EXCHANGE_CTAS * EXCHANGE_RECORD_WORDS

EXCHANGE_SLOT_WORDS = 2 * EXCHANGE_PARITY_WORDS

EXCHANGE_TOKEN_WORDS = PEERS * EXCHANGE_SLOT_WORDS

MAX_Q_TOKENS = 4

MAILBOX_SHAPE = (MAX_Q_TOKENS, PEERS, 2, EXCHANGE_CTAS, EXCHANGE_RECORD_WORDS)

# Builds of more than four rows (``q_tokens`` 5 .. 8, the MTP verifier of K = 4 .. 7 drafts)
# serve one request's rows in groups of four (the generator's ``_ROW_GROUPS``): every
# per-row state below holds ``q_tokens`` rows where the four-row build holds four, row ``j`` at
# position ``p + j``. Builds of at most four rows keep the four-row sizes.
def row_groups(q_tokens: int) -> int:
    """Return how many groups of four rows a ``q_tokens``-row build runs (1 for up to four rows).

    Parameters
    ----------
    q_tokens : int
        Rows per launch of the build.
    """

    return 1 if q_tokens <= MAX_Q_TOKENS else -(-q_tokens // MAX_Q_TOKENS)

def worker_handoff_words(q_tokens: int, heads: int = HEADS) -> int:
    """Return the ``handoff`` tensor's words of a build without die placement.

    Up to four rows: :func:`handoff_words`. Five to eight rows: each row
    group's four-row buffer in turn (``region_offsets(4, heads)`` within a
    group, group ``g``'s words from ``g * handoff_words(4, heads)``).

    Parameters
    ----------
    q_tokens : int
        Rows per launch of the build.
    heads : int
        Heads per rank of the kernel build.
    """

    if q_tokens <= MAX_Q_TOKENS:
        return handoff_words(q_tokens, heads)
    return row_groups(q_tokens) * handoff_words(MAX_Q_TOKENS, heads)

def mailbox_rows(q_tokens: int) -> int:
    """Return the rows of a ``q_tokens``-row build's exchange and selection mailboxes (at least four).

    Parameters
    ----------
    q_tokens : int
        Rows per launch of the build.
    """

    return max(q_tokens, MAX_Q_TOKENS)

def mailbox_shape(q_tokens: int) -> tuple[int, int, int, int, int]:
    """Return the exchange mailbox shape ``[rows][7][2][128][32]`` of a ``q_tokens``-row build.

    Parameters
    ----------
    q_tokens : int
        Rows per launch of the build.
    """

    return (mailbox_rows(q_tokens), 7, 2, EXCHANGE_CTAS, EXCHANGE_RECORD_WORDS)

def mailbox_bytes(q_tokens: int) -> int:
    """Return the exchange mailbox bytes of a ``q_tokens``-row build (``MAILBOX_BYTES`` up to four rows).

    Parameters
    ----------
    q_tokens : int
        Rows per launch of the build.
    """

    return mailbox_rows(q_tokens) * EXCHANGE_TOKEN_WORDS * 4

def selection_shape(q_tokens: int) -> tuple[int, int, int, int]:
    """Return the selection mailbox shape ``[2 parity][rows][1024][4]`` a ``q_tokens``-row worker reads.

    Each row holds 2,048 ``{id, generation}`` u64 records (the selector's
    ``SELECTION_MAILBOX_BYTES`` at four rows).

    Parameters
    ----------
    q_tokens : int
        Rows per launch of the build.
    """

    return (2, mailbox_rows(q_tokens), 1024, 4)

def selection_bytes(q_tokens: int) -> int:
    """Return the selection mailbox bytes a ``q_tokens``-row worker reads.

    Parameters
    ----------
    q_tokens : int
        Rows per launch of the build.
    """

    return 2 * mailbox_rows(q_tokens) * 1024 * 16

# Latent and PE cache capacity limit, in rows. The kernel indexes cache elements
# with 32-bit integers (row * 512 for the latent cache), which stay exact below
# 2**31 elements. Padded key slots of short contexts gather row MAX_CACHE_ROWS,
# which lies past every allowed cache, so TMA fills them with zeros.
MAX_CACHE_ROWS = 1 << 22

MAILBOX_BYTES = MAX_Q_TOKENS * EXCHANGE_TOKEN_WORDS * 4

# Latent staging of a sharded MTP catch-up (D(k), the MTP cycle's
# ``catchup_shards``). The catch-up's selector ranks 1 .. k-1 attend in the
# MTP proposals, so their layer-78 latent and PE caches need the catch-up's four
# rows, which only the workers compute. Worker rank ``k + j - 1`` (``latent_push``
# builds) copies its four freshly appended rows, as tagged 64-bit
# ``{word, generation}`` records, into selector rank ``j``'s staging region,
# which follows the exchange mailbox in the catch-up's output slice; that
# selector (``latent_pull`` builds) writes them into its caches. Records per
# (parity, token): LATENT_STAGE_KV_WORDS latent words (an E4M3 row uses the
# first 128), then LATENT_STAGE_PE_WORDS PE words.
LATENT_STAGE_KV_WORDS = 256

LATENT_STAGE_PE_WORDS = 32

LATENT_STAGE_RECORDS = LATENT_STAGE_KV_WORDS + LATENT_STAGE_PE_WORDS

LATENT_STAGE_BYTES = 2 * MAX_Q_TOKENS * LATENT_STAGE_RECORDS * 8

def latent_stage_offset(parity: int, token: int, record: int) -> int:
    """Byte offset, from the output slice's start, of one latent staging record.

    Parameters
    ----------
    parity : int
        The launch generation's parity.
    token : int
        Query row (0 .. 3).
    record : int
        Latent word (0 .. 255), or ``LATENT_STAGE_KV_WORDS`` + PE word.
    """
    return MAILBOX_BYTES + ((parity * MAX_Q_TOKENS + token) * LATENT_STAGE_RECORDS + record) * 8

# Pushed query operands (the d8 study's every-rank full-layer attention,
# the MTP cycle's ``GLM53_D8_PROBE=3``). A selector rank's full-layer
# eight-head worker runs no MLA front (``skip_front`` with ``pushed``): worker
# rank ``k + s`` computes selector rank ``s``'s absorbed query rows during its
# ID wait (``push_heads``) and stores them as tagged words (a BF16 payload under
# the launch tag, as in the ``handoff`` buffer) into this region of that
# selector rank's output slice, after the exchange mailbox and the latent
# staging records (``latent_push`` with ``push_all``). Words per token: the
# eight heads' 512-D latent queries (``q_nope``), then, after all tokens, the
# eight heads' rotated 64-D PE rows (``rotated_q``), each token-major as in
# ``regions(8)``. One region per slice: a launch's consumer reads it before
# its exchange records leave, which the producer's next launch waits for.
# Sized for the symmetric split's heads (eight at TP8; sixteen at TP4, where every rank attends over sixteen in
# the full layers; eight-head builds use its first half of each part).
PUSH_HEADS = TOPOLOGY.rank_heads

PUSH_QNOPE_WORDS = MAX_Q_TOKENS * PUSH_HEADS * 512

PUSH_ROTATED_WORDS = MAX_Q_TOKENS * PUSH_HEADS * 64

# The d8 builds' staging records follow the predicted MoE list (``MOE_LIST_BYTES``, written by the first
# worker rank's route predictor), then the operands; the catch-up's staging stays at MAILBOX_BYTES.
PUSH_STAGE_OFFSET = MAILBOX_BYTES + 128

PUSH_OPERAND_OFFSET = PUSH_STAGE_OFFSET + LATENT_STAGE_BYTES

PUSH_OPERAND_BYTES = (PUSH_QNOPE_WORDS + PUSH_ROTATED_WORDS) * 4

# The d8 builds' output slice: the mailbox, the MoE list, the staging and the operands.
PUSH_SLICE_BYTES = PUSH_OPERAND_OFFSET + PUSH_OPERAND_BYTES

def latent_stage_bytes(q_tokens: int = MAX_Q_TOKENS) -> int:
    """Return the latent staging records' bytes of a ``q_tokens``-row build (``[2][rows][288]`` u64).

    Parameters
    ----------
    q_tokens : int
        Rows per launch of the build (four or fewer: ``LATENT_STAGE_BYTES``).
    """

    return 2 * mailbox_rows(q_tokens) * LATENT_STAGE_RECORDS * 8

def push_stage_offset(q_tokens: int = MAX_Q_TOKENS) -> int:
    """Return the d8 builds' latent staging offset in an output slice (past the mailbox and the MoE list).

    Parameters
    ----------
    q_tokens : int
        Rows per launch of the build.
    """

    return mailbox_bytes(q_tokens) + MOE_LIST_BYTES

def push_qnope_words(q_tokens: int = MAX_Q_TOKENS) -> int:
    """Return the pushed latent query words (``q_nope``, all rows) that precede the rotated PE rows.

    Parameters
    ----------
    q_tokens : int
        Rows per launch of the build.
    """

    return mailbox_rows(q_tokens) * PUSH_HEADS * 512

def push_operand_offset(q_tokens: int = MAX_Q_TOKENS) -> int:
    """Return the pushed operands' offset in a d8 output slice (past the staging records).

    Parameters
    ----------
    q_tokens : int
        Rows per launch of the build.
    """

    return push_stage_offset(q_tokens) + latent_stage_bytes(q_tokens)

def push_slice_bytes(q_tokens: int = MAX_Q_TOKENS) -> int:
    """Return a d8 build's output slice bytes: mailbox, MoE list, staging and pushed operands.

    Parameters
    ----------
    q_tokens : int
        Rows per launch of the build (``PUSH_SLICE_BYTES`` for four).
    """

    rows = mailbox_rows(q_tokens)
    return push_operand_offset(q_tokens) + (push_qnope_words(q_tokens) + rows * PUSH_HEADS * 64) * 4

# Padded activation rows (``pad_rows`` builds of the four-token worker). The
# input (hidden), query (q-LoRA) and O activation rows, and with
# ``pad_head_rows`` the absorbed-query (q_down) and value-B input rows, are
# multiples of 128 bytes long, so the four token rows that one m16n8k16 B
# fragment reads fall in the same shared-memory banks: every B load is a
# four-way conflict.
# Padded builds start token row ``t`` of a ``width``-element row at byte
# ``t * act_row_bytes(width)`` of the activation region, one 16-byte bank group
# further than the plain layout per token. ACT_REGION_BYTES is the room from
# the region's start to the end of the kernel's shared pool (the 48 KiB region
# plus the pool's last 1 KiB), which the padded hidden rows (48 bytes longer
# than the plain ones) must fit. In the worker that last 1 KiB is unused. In
# the selector it is the end of the refinement CTAs' candidate cache
# (SMEM_REFINE .. SMEM_BYTES); those CTAs run no front or WQI, so no CTA both
# pads its rows and refines.
ACT_ROW_PAD_BYTES = 16

ACT_REGION_BYTES = 0xC400

def act_row_bytes(width: int) -> int:
    """Return the byte pitch of padded activation rows of ``width`` BF16 elements.

    Parameters
    ----------
    width : int
        Elements per token row.
    """

    return 2 * width + ACT_ROW_PAD_BYTES

def act_byte_offset(token, element, width: int):
    """Return the byte offset of ``element`` of token row ``token`` in the padded layout.

    Parameters
    ----------
    token, element
        Row and column; Python ints or traced kernel integers.
    width : int
        Elements per token row.
    """

    return token * act_row_bytes(width) + 2 * element

# Diagnostic timeline (``timeline=True`` builds of the worker and the
# selector): after the phase flags, each CTA owns one u32 per label below,
# the low 32 bits of %globaltimer (ns) when warp 0 (compute) or warp 8
# (loader) passed that point in the latest launch. Default builds never write
# these words; the flags tensors always reserve them.
WORKER_TIMELINE_COMPUTE = (
    "start",
    "x_ready",
    # Input and query phases: the RMSNorm, the first weight page's arrival
    # (query only) and the projection over all pages, then the handoff stores.
    "input_rms",
    # Input page 0 and page 4 (the first page staged after the first ring)
    # have arrived.
    "input_page0",
    "input_page4",
    "input_pages",
    "input_done",
    "qa_received",
    # Compute warps 1-7 finishing their own q-LoRA receive (warp w polls the
    # chunks input CTAs 8w..8w+7 published; warp 0's is qa_received).
    *(f"qa_w{warp}" for warp in range(1, 8)),
    # Warp 0 inside the q-LoRA RMSNorm: its gamma load has returned, the
    # first CTA join (every warp's sums), the scaled rows are stored.
    "q_gamma",
    "q_join1",
    "q_scaled",
    # Per compute warp w, read into registers at each point and stored only
    # after the RMSNorm (no global store inside the window): its receive end
    # (after its lanes reconverge), its rows back from shared memory, its
    # arrival at the first join, and its release from it.
    *(f"d_{point}_w{warp}" for point in ("recv", "rows", "j1in", "j1out") for warp in range(8)),
    "query_rms",
    "query_page0",
    "query_pages",
    "query_done",
    "qdown_received",
    "absorb_done",
    "operands_received",
    "attention_start",
    # Inside attention (active splits): the gathered latent rows are in, then
    # QK, softmax, PV, and warp 0's partial-output stores issued.
    # attention_done follows the PARTIAL flag's release fence.
    "attn_latent",
    "attn_qk",
    "attn_softmax",
    "attn_pv",
    "attn_stored",
    "attention_done",
    "merge_start",
    # Inside the merge: warp 0's LSE weights stored, warp 0's partials landed,
    # weighted sum done.
    "merge_lse",
    "merge_loads",
    "merge_fma",
    "merge_done",
    "kvb_input",
    "kvb_done",
    "o_input",
    "o_page0",
    "o_pages",
    "o_done",
    "exchange_sent",
    "exchange_received",
    "end",
)

WORKER_TIMELINE_LOADER = (
    "start",
    "pdl_done",
    "input_staged",
    "query_staged",
    "ids_ready",
    "gathers_issued",
    "cache_ready",
    "pe_ready",
    "tail_start",
    "tail_issued",
    "receive_done",
    # Per peer slot (physical ranks without this one, in order): when the
    # first lane of that peer's token-0 exchange record saw it complete.
    *(f"arrived_{slot}" for slot in range(PEERS)),
)

SELECTOR_TIMELINE_COMPUTE = (
    "start",
    "x_ready",
    # QAKI CTAs: front pages 0 and 4 have arrived, all six pages projected.
    "front_page0",
    "front_page4",
    "front_pages",
    "front_done",
    "wqi_start",
    # WQI: the first page has arrived, both pages projected.
    "wqi_page0",
    "wqi_pages",
    "wqi_done",
    "key_done",
    "query_start",
    "query_done",
    "score_start",
    # Inside scoring: queries and head weights staged, key tiles scored (after
    # the barrier), coarse histograms published (before the HIST release).
    "queries_staged",
    "keys_scored",
    "hist_published",
    "score_done",
    "hist_ready",
    # Inside four-token compaction: boundary digits found, candidates stored.
    "bounds_found",
    "cands_stored",
    "compact_done",
    "select_start",
    # Inside the multi-token refinement: staged bucket landed, first radix
    # pass done (then refine_done), chosen candidates counted, then the
    # publication's block scan done and (after a timeline-only barrier) every
    # slot record stored.
    "refine_staged",
    "refine_pass1",
    "refine_done",
    "refine_taken",
    "slots_scanned",
    "slots_sent",
    "published",
    "thresh_ready",
    "emitted",
    "exchange_sent",
    "exchange_received",
    "end",
)

SELECTOR_TIMELINE_LOADER = ("start", "pdl_done", "receive_done")

TIMELINE_GRID = 148

TIMELINE_WINDOW_NS = 10_000_000

# ``moe_prefetch`` four-token builds (``_MOE_PREFETCH``,
# the MoE L2 prefetch; ``moe_prefetch=2`` is the MTP cycle's default eight-head
# build with the absorbed query, 1 a diagnostic). The loader warps of the CTAs
# from MOE_PREFETCH_CTA on, which have no role past the query phase, prefetch
# into L2 the routed Up lines of the experts of the next MoE layer's list.
# The list and its parameters live in this node's ``flags`` words from
# MOE_PREFETCH_OFFSET (MOE_PREFETCH_WORDS words past the timeline region, so a
# ``timeline=True`` build can prefetch too): the list length (0: none), the start delay after the loader
# starts (ns), the pace (bytes per microsecond, > 0), a stop time after the
# start (ns, 0: none), the MoE layer's ``routed_up`` address (low and high
# words), the list source (0: the host's IDS words; 1: the kernel's own
# prediction), a spare word, then up to MOE_PREFETCH_MAX host-listed expert IDs.
# The loader warps prefetch the list's first eight entries, the compute warps
# (after their query tile) the rest.
# ``moe_prefetch=2`` builds with the absorbed query (``_MOE_PREDICT``)
# also predict the list: CTAs MOE_PREFETCH_CTA .. + MOE_ROUTER_CTAS - 1 run
# the router as eight more 32-row input-projection tiles over the router pages
# (``pack_router_projection``, MOE_ROUTER_PAGES_SHAPE),
# bound as the node's ``query_weight``, which the absorbed query leaves unread, publish
# each token's 256 logits as tagged BF16 words at MOE_LOGITS, and every
# prefetching CTA's loader turns them into the list (row 0's top 8 by
# ``sigmoid(logit) + bias``, the bias at MOE_ROUTER_BIAS, then the four experts
# most of rows 1-3 select, ties by the best score over the rows). Scores are
# compared as u32 keys: the score's order-preserving bits (the sign bit
# flipped, or all bits of a negative score) with the low 8 cleared and
# ``255 - expert`` there, so equal top-24-bit scores go to the lower expert;
# the vote key is ``votes << 30 | (key >> 10) << 8 | key & 0xFF``. CTA
# MOE_PREFETCH_CTA writes its list, tagged, to MOE_KERNEL_LIST for the host.
MOE_PREFETCH_CTA = 128 + 4

MOE_PREFETCH_OFFSET = (3 + len(WORKER_TIMELINE_COMPUTE) + len(WORKER_TIMELINE_LOADER)) * TIMELINE_GRID

MOE_PREFETCH_COUNT = 0

MOE_PREFETCH_DELAY = 1

MOE_PREFETCH_RATE = 2

MOE_PREFETCH_DEADLINE = 3

MOE_PREFETCH_WEIGHTS = 4

MOE_PREFETCH_SOURCE = 6

MOE_PREFETCH_IDS = 8

MOE_PREFETCH_MAX = 24

MOE_ROUTER_BIAS = 34

# Wide (fourteen-head) builds: their router pages' address (eight-head builds
# bind them as ``query_weight``).
MOE_ROUTER_PAGES = 38

MOE_KERNEL_LIST = 40

MOE_KERNEL_LIST_MAX = 12

MOE_LOGITS = 64

MOE_EXPERTS = 256

# Diagnostic stamps (ns after each role's start) of CTAs MOE_PREFETCH_CTA and
# GRID_CTAS - 1, eight words per CTA: loader list ready, loader loop end,
# compute list wait end, compute loop end, loader predictor start, logits
# polled, top 8 done, compute router tile done (router CTAs).
MOE_STAMPS = MOE_LOGITS + 4 * MOE_EXPERTS + 16

# The region's length: the words above, the stamps, padded to whole 128-byte lines.
MOE_PREFETCH_WORDS = 1152

# The ``shared_mailbox`` builds' index word (the generator's ``_SHARED_MAILBOX``): a host-written spare word of the region
# holding this layer's index among the layers that share one attention exchange mailbox
# (``state.install_shared_mailbox``).
SHARED_MAILBOX_INDEX_WORD = 1151

assert MOE_STAMPS + 16 <= SHARED_MAILBOX_INDEX_WORD < MOE_PREFETCH_WORDS

# The d8 study's ``list_prefetch=4`` consumers (the generator's ``_LIST_BULK``): issuing CTA ``j`` writes
# ``(generation & 0xFF) << 24 | pages issued`` at word LIST_BULK_WORD + j of the region after its bulk
# prefetches, so a run's flags show that every page of the list was issued (no pace, no deadline).
LIST_BULK_CTAS = 12

# ``list_prefetch=5`` (``_LIST_BULK_WIDE``): CTAs 128-147 issue, page g of the list (page g // 12 of entry g % 12)
# from issuer g % 20, so each records at most 58 pages.
LIST_WIDE_CTAS = 20

LIST_BULK_WORD = MOE_STAMPS + 16

# ``list_prefetch=7`` (``_LIST_PACE``): the consumer's first CTA writes its start, the PDL release as this grid
# sees it, as ((globaltimer >> 8) << 8) | (generation & 0xFF): the issuers' common pace anchor.
LIST_ANCHOR_WORD = LIST_BULK_WORD + LIST_WIDE_CTAS

assert LIST_ANCHOR_WORD < SHARED_MAILBOX_INDEX_WORD

# One routed Up page (K pages of 16 x 6 per expert on a rank).
MOE_UP_PAGE_BYTES = 0x8040

def shared_mailbox_generation(epoch: int, index: int, layers: int) -> int:
    """Return the attention exchange generation of a ``shared_mailbox`` worker launch (u32 arithmetic).

    Every layer sharing one exchange mailbox launches once per cycle, in
    ``index`` order, so ``(epoch + 1) * layers + index`` grows by one per
    launch of the shared mailbox: consecutive launches use alternate parity
    halves, and a half's previous launch is two generations back, so its
    8-bit tag (``exchange_tag``) differs from the current one. Without the
    sharing a layer's generation is ``epoch + 1``.

    Parameters
    ----------
    epoch : int
        The launch's ticket epoch (launches of this layer node before it).
    index : int
        The layer's index among the ``layers`` sharing the mailbox.
    layers : int
        How many layers share the mailbox (at most 125, so no two launches of
        one half within a cycle wrap are 128 generations apart).

    Returns
    -------
    int
        The generation modulo ``2**32``, as the kernel computes it.
    """

    if not 0 <= index < layers <= 125:
        raise ValueError(f"index {index} must be below layers {layers} <= 125")
    return ((epoch + 1) * layers + index) % (1 << 32)

MOE_ROUTER_CTAS = 8

# The router pages (``uint8``): MOE_ROUTER_CTAS tiles of six input-format pages.
MOE_ROUTER_PAGES_SHAPE = (MOE_ROUTER_CTAS, 6, 32896)

# One expert's routed Up span on one rank (``routed_up`` holds 256 of them): its row tiles of 16 gate + 16 up
# rows (16 at TP8, 32 at TP4), six pages each, the colocated layout's per-expert stride
# (``fused_moe/expert_layout.py``).
MOE_UP_TILES = TOPOLOGY.expert_shard // 16

MOE_UP_EXPERT_BYTES = MOE_UP_TILES * 6 * MOE_UP_PAGE_BYTES

# ``moe_up_dense`` builds: vLLM's FLASHINFER_TRTLLM ``w13`` keeps one expert's
# 2 * expert_shard rows (512 at TP8) by 6,144 E4M3 K bytes dense, with no scales between experts
# (``expert_layout_fp8.py``), prefetched as as many pages.
MOE_UP_DENSE_EXPERT_BYTES = 2 * TOPOLOGY.expert_shard * 6144

MOE_UP_DENSE_PAGE_BYTES = MOE_UP_DENSE_EXPERT_BYTES // (MOE_UP_TILES * 6)

# The MTP cycle's default prefetch (``install_moe_prefetch``): start 6 us
# after the worker's start, 6 TB/s per role, stop at 13 us: an earlier, denser
# stream that ends before the attention's merge and tail (measured:
# -17.1 and -19.1 us per cycle against 3 TB/s to 16 us).
MOE_PREFETCH_DEFAULT = (6_000, 6_000_000, 13_000)

# D(3) full layers (fourteen-head workers, ``moe_prefetch_full``): the IDs come
# about 40 us after the start at 524,288 keys, so the prefetch has the ID wait.
MOE_PREFETCH_FULL_DEFAULT = (6_000, 3_000_000, 34_000)

# The predicted list's words past a selector rank's output mailbox (written by
# the first worker rank, read by that selector): MOE_KERNEL_LIST_MAX words.
MOE_LIST_BYTES = 128

# The D(3) selectors' prefetch words (``moe_prefetch`` selector builds), past
# their timeline region: the MoE layer's routed Up address on this rank (0:
# none), low word first.
SELECTOR_MOE_OFFSET = (8 + len(SELECTOR_TIMELINE_COMPUTE) + len(SELECTOR_TIMELINE_LOADER)) * TIMELINE_GRID

SELECTOR_MOE_UP = 0

SELECTOR_MOE_WORDS = 32

def _address_words(address: int) -> tuple[int, int]:
    """Return a device address as the two int32 ``flags`` words that store it, low first."""

    low, high = address & 0xFFFFFFFF, address >> 32
    return (low - (1 << 32) if low >= 1 << 31 else low, high)

def moe_prefetch_words(
    routed_up: int,
    correction_bias: int,
    config: tuple[int, int, int] = MOE_PREFETCH_DEFAULT,
    router_pages: int = 0,
) -> dict[int, tuple[int, ...]]:
    """Return a ``moe_prefetch=2`` worker's configuration ``flags`` words.

    The build predicts its own list (source 1) of MOE_KERNEL_LIST_MAX
    experts; the host writes these words once, before the first launch.

    Parameters
    ----------
    routed_up : int
        Device address of the next MoE layer's routed Up pages on this rank,
        256 experts of MOE_UP_EXPERT_BYTES each.
    correction_bias : int
        Device address of that layer's ``[256]`` FP32 routing correction bias.
    config : tuple[int, int, int]
        ``(start delay ns, pace in bytes per microsecond, stop time ns)``
        after the worker's start.
    router_pages : int
        Wide builds: the device address of this layer's router pages (eight-head
        builds bind them as ``query_weight``); 0 (default): not written.

    Returns
    -------
    dict[int, tuple[int, ...]]
        int32 values by the ``flags`` index of the first word they fill.
    """

    delay, rate, stop = config
    if rate <= 0:
        raise ValueError("the prefetch pace must be positive")
    base = MOE_PREFETCH_OFFSET
    return {
        base: (MOE_KERNEL_LIST_MAX, delay, rate, stop, *_address_words(routed_up), 1, 0),
        base + MOE_ROUTER_BIAS: _address_words(correction_bias),
        **({base + MOE_ROUTER_PAGES: _address_words(router_pages)} if router_pages else {}),
    }

def _timeline_stamps(
    words: list[int],
    offset: int,
    compute: tuple[str, ...],
    loader: tuple[str, ...],
) -> dict[str, dict[str, list[int | None]]]:
    """Per role, label and CTA: the stamp in ns relative to the first compute ``start``.

    ``None`` marks a CTA that did not stamp the label in this launch, or whose
    word is stale (outside ``TIMELINE_WINDOW_NS``).
    """

    slots = len(compute) + len(loader)
    rows = [offset + cta * slots for cta in range(TIMELINE_GRID)]
    starts = [words[row] & 0xFFFFFFFF for row in rows if words[row]]
    stamps: dict[str, dict[str, list[int | None]]] = {"compute": {}, "loader": {}}
    if not starts:
        return stamps
    reference = starts[0]

    def relative(word: int, origin: int) -> int:
        """Signed distance from ``origin`` modulo 2**32."""

        delta = (word - origin) & 0xFFFFFFFF
        return delta - (1 << 32) if delta >= 1 << 31 else delta

    origin = reference + min(relative(start, reference) for start in starts)
    for role, labels, first in (
        ("compute", compute, 0),
        ("loader", loader, len(compute)),
    ):
        for index, label in enumerate(labels):
            column: list[int | None] = []
            for row in rows:
                word = words[row + first + index]
                stamp = relative(word & 0xFFFFFFFF, origin) if word else None
                if (
                    stamp is not None
                    and not -TIMELINE_WINDOW_NS < stamp < TIMELINE_WINDOW_NS
                ):
                    stamp = None
                column.append(stamp)
            stamps[role][label] = column
    return stamps

def timeline_report(
    words: list[int],
    offset: int,
    compute: tuple[str, ...],
    loader: tuple[str, ...],
) -> dict[str, dict[str, dict[str, float]]]:
    """Summarize one timeline-build ``flags`` snapshot of an attention kernel.

    Stamps are taken relative to the launch's first compute ``start`` (the
    first CTA past ``griddepcontrol.wait``). For each role and label stamped by
    at least one CTA, the report gives the number of CTAs and the first,
    median and last stamp in microseconds; ``last`` is the critical path.

    Parameters
    ----------
    words : list[int]
        The instance's ``flags`` words after a launch.
    offset : int
        First timeline word (phase flags x grid).
    compute, loader : tuple[str, ...]
        The kernel's compute and loader labels, in stamp-slot order.

    Returns
    -------
    dict[str, dict[str, dict[str, float]]]
        ``{"compute": {label: {...}}, "loader": {label: {...}}}``.
    """

    report: dict[str, dict[str, dict[str, float]]] = {"compute": {}, "loader": {}}
    for role, columns in _timeline_stamps(words, offset, compute, loader).items():
        for label, column in columns.items():
            stamps = sorted(stamp for stamp in column if stamp is not None)
            if stamps:
                report[role][label] = {
                    "ctas": len(stamps),
                    "first_us": stamps[0] / 1000,
                    "median_us": stamps[len(stamps) // 2] / 1000,
                    "last_us": stamps[-1] / 1000,
                }
    return report

def timeline_raw(
    words: list[int],
    offset: int,
    compute: tuple[str, ...],
    loader: tuple[str, ...],
) -> dict[str, dict[str, list[float | None]]]:
    """Return every CTA's stamps of one timeline-build ``flags`` snapshot.

    Same origin as :func:`timeline_report`; entry ``c`` of each list is CTA
    ``c``'s stamp in microseconds, or ``None`` when it did not stamp the label.

    Parameters
    ----------
    words : list[int]
        The instance's ``flags`` words after a launch.
    offset : int
        First timeline word (phase flags x grid).
    compute, loader : tuple[str, ...]
        The kernel's compute and loader labels, in stamp-slot order.

    Returns
    -------
    dict[str, dict[str, list[float | None]]]
        ``{"compute": {label: [148 values]}, "loader": {label: [148 values]}}``.
    """

    return {
        role: {
            label: [None if stamp is None else stamp / 1000 for stamp in column]
            for label, column in columns.items()
        }
        for role, columns in _timeline_stamps(words, offset, compute, loader).items()
    }
