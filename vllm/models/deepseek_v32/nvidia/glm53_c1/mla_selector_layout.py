# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layout of the selector's persistent top-2048 state (``SelectState``).

The rank-0 selector kernel finds each long token's 2048 highest-scoring keys in
four distributed steps (see the kernel generator). First,
every score CTA adds its keys to a coarse histogram. Next, every score CTA finds
the boundary bucket, counts its keys above that bucket per 128-key block, and
appends the keys inside it. Then one refinement CTA per token resolves the
bucket exactly and turns the block counts into each block's first output slot,
which it sends with the threshold to every score CTA as tagged records. Last,
every score CTA writes its own selected IDs from those slots. These steps
communicate through one ``u32`` state tensor per layer instance, which this
module lays out. It has no dependencies, so the kernel generator
and the kernel provider (``kernel.py``) share it.

Contexts up to ``RESIDENT_CONTEXT`` keys (16 score rounds, 294,912 keys) are
"resident": each score CTA keeps its own scores of every round in shared memory
between the scoring and the emission. Longer contexts, up to GLM-5.3's native
``MAX_CONTEXT`` (1,048,576 keys, 57 rounds), are "streaming": the score CTAs
re-read their scores from the kernel's ``scores`` output in 16-round windows.
The selection algorithm, and therefore every selected ID, is the same in both.

The histograms and counters are double-buffered by launch parity. A launch uses
parity ``epoch % 2`` and zeroes the other parity for the next launch, so the
tensor must be zero at allocation and zeroed again whenever the instance's
launch ticket (``full_epoch``) is reset. The block counts are rewritten for
every long token before they are read in the same launch, so they need no
parity. The emission records need none either: each is a 64-bit
``{value, generation}`` word (``generation = epoch + 1`` in the high half, so
a zeroed or older record never matches), written with one volatile store and
polled with one volatile load, which are single-copy atomic. The seeds are
written once per launch by the refinement CTAs, after every score CTA has read
them (the CAND flags order the two).
"""

from __future__ import annotations



from .model import SHARD_COUNTS
from .mla_worker_layout import PEERS, WORLD


MAX_Q_TOKENS = 4

TOP_K = 2048

# Keys per token the selector supports: GLM-5.3's native context (GLM-5.1
# serves 202,752). Block ``b`` holds keys ``128 b .. 128 b + 127``.
MAX_CONTEXT = 1048576

BLOCK_KEYS = 128

# Score CTA ``c`` owns block ``SCORE_CTAS r + c`` of round ``r``: every CTA but
# the four refinement CTAs scores (144 of 148, 18,432 keys per round), so a
# context takes 11% fewer rounds than with the 128 exchange CTAs alone.
SCORE_CTAS = 144

# CTAs per launch; each takes one ticket from ``full_epoch``.
GRID_CTAS = 148

MAX_ROUNDS = -(-MAX_CONTEXT // (SCORE_CTAS * BLOCK_KEYS))

MAX_BLOCKS = MAX_ROUNDS * SCORE_CTAS

# Score rounds whose scores a score CTA keeps in shared memory for all four
# tokens; launches whose keys fit (``RESIDENT_CONTEXT`` = 294,912) never
# re-read their scores.
RESIDENT_ROUNDS = 16

RESIDENT_CONTEXT = RESIDENT_ROUNDS * SCORE_CTAS * BLOCK_KEYS

# Full multi-token builds stream launches past Q4_STREAM_FROM keys (four score
# rounds) and overlap their rounds (the generator's ``stream_from`` and
# ``score_overlap`` defaults): the stash region becomes a second key tile, so
# each round's keys are copied two rounds ahead and round r + 1's MMA runs
# during round r's head reduction. Same selections; in the real TP8 cycle
# -65 / -135 / -81 us at 131K / 261K / 310K keys.
Q4_STREAM_FROM = 4 * SCORE_CTAS * BLOCK_KEYS

# Multi-token launches past KEEP_FROM keys compact and emit from keep lists
# (the generator's ``keep_from``); below it the score passes cost the same.
KEEP_FROM = 65536

# Four-token builds' index keys in stock vLLM's FP8 format (``build``'s
# ``fp8_keys`` default, and so the MTP cycle's and the decode server's): per row
# 128 E4M3 bytes plus one FP32 scale, scored in vLLM's FP8 indexer numerics. The
# cache tensor is ``[capacity * FP8_KEY_ROWS_NUM // FP8_KEY_ROWS_DEN, 128]``
# uint8: ``capacity`` key rows, then the ``capacity`` scales (4 bytes each, 32
# per 128-byte row). ``fp8_keys=False`` is the BF16 opt-out (Hadamard-basis
# BF16 keys, TileRT's numerics). In the real TP8 cycle -60 / -57 us at 310K /
# 492K keys against BF16 keys.
INDEX_KEYS_FP8 = True

FP8_KEY_ROWS_NUM = 33

FP8_KEY_ROWS_DEN = 32

def fp8_key_cache_rows(capacity: int) -> int:
    """Rows of the ``[rows, 128]`` uint8 FP8 index-key cache holding ``capacity`` keys and their scales.

    Parameters
    ----------
    capacity : int
        Key rows; a positive multiple of 128.
    """

    if capacity <= 0 or capacity % 128:
        raise ValueError("the index-key capacity must be a positive multiple of 128")
    return capacity * FP8_KEY_ROWS_NUM // FP8_KEY_ROWS_DEN

def fp8_key_capacity(rows: int) -> int:
    """Key capacity of a ``[rows, 128]`` uint8 FP8 index-key cache (the inverse of :func:`fp8_key_cache_rows`).

    Parameters
    ----------
    rows : int
        Rows of the cache tensor.
    """

    capacity, remainder = divmod(rows * FP8_KEY_ROWS_DEN, FP8_KEY_ROWS_NUM)
    if remainder or capacity <= 0 or capacity % 128:
        raise ValueError(f"{rows} rows are not an FP8 index-key cache")
    return capacity

# Per (token, score CTA): threshold key, tie-ID limit, first slot of each round's block.
EMISSION_RECORDS = 2 + MAX_ROUNDS

# Coarse digit: the top 12 bits of an order-preserving u32 score key (sign,
# eight exponent bits, three mantissa bits, so eighth-octave buckets).
COARSE_BITS = 12

COARSE_BINS = 1 << COARSE_BITS

# Seeded histogram (multi-token builds): with a previous threshold key ``S``,
# the 4096 bins cover keys ``F .. F + 4095`` in units of ``1 << ZOOM_SHIFT``
# (1/256 octave, 16 octaves in all), where ``F`` is ``(S >> ZOOM_SHIFT) - 2048``
# rounded down to a multiple of 32, so each 32-bin group is exactly one coarse
# digit; the last bin also takes every key above that window, and keys below it
# are not counted. Score CTAs publish every group sum but only the bins of the
# fine band (window bins SEED_BAND_FIRST .. + SEED_BAND_BINS - 1, from about one
# octave below ``S`` to two above): each published bin is a global atomic per
# CTA, and publishing all 16 octaves' bins cost ~20 us at 310K keys. The band
# reaches further up because few keys lie above a threshold (its bins are cheap
# to publish) and because GLM-5.3 layer 1's thresholds reach twice the median
# seed (``STATE_SEED_USED``) and, on natural text, stay above about 0.55 times
# it (AgentX-like separator rows reach 0.36 times; SEED_LOWER_BINS). A boundary in
# the band is a bucket of keys sharing their top 17 bits instead of 12, so it
# rarely nears CAND_CAP; a boundary group outside the band is refined as that
# coarse digit's bucket (the unseeded bucket); a boundary in the last group, or
# none at all (the threshold moved more than 8 octaves), takes the exact
# full-scan fallback.
ZOOM_SHIFT = 15

SEED_BAND_FIRST = 1792

SEED_BAND_BINS = 768

# Lowered seed (``seed_lower``, the four-token registrations' default): the launch's seed is the
# rows' median threshold key minus this many fine bins (half an octave), so the
# fine band spans about 1.5 octaves on either side of the median instead of one
# below and two above. On AgentX-like text, layer 1's rows whose query is the
# 64-token block separator have thresholds of 55-58 while the other rows' sit at
# 90-180, so such a threshold lies at 0.36-0.6 times the median; below half of
# it (the default band's floor) it falls into a coarse digit of 16K-148K keys
# and takes the exact full scan. Selections are the same either way.
SEED_LOWER_BINS = 128

# A token row requests a seed for the next launch (which then seeds all its
# rows, STATE_SEED_USED) only when its coarse bucket (the keys sharing the
# threshold's coarse digit: the bucket of an unseeded launch, the threshold's
# group sum in a seeded one, counted exactly by the full scan) holds more than
# SEED_FROM_BUCKET keys; launches without a request keep the plain coarse
# digits, which cost nothing extra and cannot miss a threshold that moved.
# 8,192 rather than 4,096: a request now seeds every row of the launch, and
# GLM-5.3 layer 42's rows (4-7.5K-key buckets at 310K) include thresholds near
# zero that a shared seed's window misses; buckets below CAND_CAP / 2 are safe
# unseeded. Full four-token builds also request a seed for a dense coarse digit
# just below the threshold's (seed hysteresis, next).
SEED_FROM_BUCKET = 8192

# Seed hysteresis (the generator's ``seed_hysteresis``, the default) applies to rows whose
# threshold key is at least this ordered key, the score 32.0: GLM-5.3 layer 1's
# thresholds are about 60-170, while layers 0, 26, 30 and 42 have thresholds
# between about -52 and 15, where a seed shared by the launch's rows can leave
# some rows' thresholds outside the window.
HYSTERESIS_FROM = 0x80000000 | 0x42000000

# Boundary-bucket candidates one refinement CTA handles per token; a larger
# bucket falls back to an exact single-CTA scan of every score. The refinement
# CTA's shared memory holds the block counts, the candidates, and the tie counts
# per block: 2 * MAX_BLOCKS + 2 * CAND_CAP words (``REFINE_WORDS``).
CAND_CAP = 16240

# Word offsets (u32) inside SelectState.
STATE_HIST = 0  # [2 parity][MAX_Q_TOKENS][COARSE_BINS] coarse histograms

# [2][MAX_Q_TOKENS][keys above the bucket, bucket size]
STATE_COUNTS = STATE_HIST + 2 * MAX_Q_TOKENS * COARSE_BINS

# [MAX_Q_TOKENS][MAX_BLOCKS] keys above the bucket per block (lean_select builds, the
# four-token default: the first SCORE_CTAS words per token, one per score CTA).
# Lean sharded builds also use spare words of each token's row: the shard words at
# SHARD_WORD_FIRST + parity * SHARD_WORDS (160-175) and, with early_slots, the
# per-bucket candidate-slot counters at SHARD_WORD_FIRST + 2 * SHARD_WORDS + parity * 8
# (176-191), double-buffered by launch parity (the generator's EARLY_SLOT_WORD).
# [2][MAX_Q_TOKENS][largest key, inverted smallest key] of each bucket's
# candidates (multi-token builds; u32 atomic maxima, zero = empty), in the
# counters' spare words and double-buffered like them.
STATE_MINMAX = STATE_COUNTS + 2 * MAX_Q_TOKENS * 2

STATE_BLOCKS = STATE_COUNTS + 32

if STATE_MINMAX + 2 * MAX_Q_TOKENS * 2 > STATE_BLOCKS:
    raise ValueError("the bucket extremes do not fit in the counters' spare words")

# [MAX_Q_TOKENS][SCORE_CTAS][EMISSION_RECORDS] u64 {value, generation}
STATE_EMISSION = STATE_BLOCKS + MAX_Q_TOKENS * MAX_BLOCKS

# [MAX_Q_TOKENS][CAND_CAP][2] boundary-bucket (ID, key) candidates
STATE_CANDIDATES = STATE_EMISSION + MAX_Q_TOKENS * SCORE_CTAS * EMISSION_RECORDS * 2

# [2][MAX_Q_TOKENS][COARSE_BINS // GROUP_BINS] multi-token builds: sums of each
# 32-bin group of the coarse histograms, double-buffered like them, so the
# boundary search reads 128 group sums and one group instead of 4096 bins.
GROUP_BINS = 32

STATE_GROUPS = STATE_CANDIDATES + MAX_Q_TOKENS * CAND_CAP * 2

# Multi-token builds: [MAX_Q_TOKENS] the threshold key each token row selected
# with in the previous launch (0 = none yet), its lowest bit replaced by the
# row's seed request; then [SEED_STATS] counters: selections refined,
# those that took the exact full-scan fallback, near-top selections (below),
# and bounded-bucket selections refined from a truncated bucket.
STATE_SEED = STATE_GROUPS + 2 * MAX_Q_TOKENS * (COARSE_BINS // GROUP_BINS)

SEED_STATS = 4

STATE_STATS = STATE_SEED + MAX_Q_TOKENS

# Near-top builds (``build(near_top=True)``): per token row, the margin
# below its seed from which scoring lists keys (0 = NEAR_MARGIN_DEFAULT); then
# [2 parity][MAX_Q_TOKENS] the score CTAs whose list overflowed this launch,
# double-buffered like the histograms. The third SEED_STATS counter counts the
# selections compacted and emitted from the lists.
STATE_MARGIN = STATE_STATS + SEED_STATS

STATE_NEAR = STATE_MARGIN + MAX_Q_TOKENS

# Multi-token builds: the seed the launch centred every row's histogram on (0 =
# unseeded), written by score CTA 0 while staging its queries and read by the
# refinement CTAs, which rewrite STATE_SEED meanwhile. A launch is seeded when
# any row requested it; the seed is the median of the rows' stored thresholds
# (the mean of the middle two of four; lowered by SEED_LOWER_BINS with
# ``seed_lower``), so a row whose own threshold moved far
# since the last launch still lands in the fine band, and no row of a node with
# a concentrated score distribution falls back to plain coarse digits (whose
# boundary bucket can exceed CAND_CAP) because its own coarse bucket was small.
STATE_SEED_USED = STATE_NEAR + 2 * MAX_Q_TOKENS

# Half-width boundary bins (the generator's ``fine_bins``, opt-in sharded four-token builds):
# [2 parity][MAX_Q_TOKENS][COARSE_BINS] u64 words in place of STATE_HIST's u32 counts. The low
# u32 of word ``b`` is the bin's count (as in STATE_HIST), the high u32 the count of its upper
# half-width bin (keys whose bit ``shift - 1`` is set); one 64-bit atomic adds both, and the low
# sum never carries (at most one rank's keys of one token). Even-aligned for the 64-bit atomics.
STATE_FINE_HIST = (STATE_SEED_USED + 2) // 2 * 2

SELECT_STATE_WORDS = STATE_FINE_HIST + 2 * MAX_Q_TOKENS * COARSE_BINS * 2

NEAR_MARGIN_DEFAULT = 1 << 20  # 1/8 octave in ordered-key units

# ----------------------------------------------------------------------------
# Row slots per build (MTP with K > 3 drafts). A build for
# ``q_tokens`` rows lays out every per-row array above with ``state_rows(q)``
# row slots: 4 for the one- and four-row builds (the constants above), ``q``
# for the wide builds of 5..8 rows. Every offset keeps its meaning; only the
# row dimension grows, so the four-row layout is unchanged.
# ----------------------------------------------------------------------------
WIDE_Q_TOKENS = (5, 6, 7, 8)

def state_rows(q_tokens: int) -> int:
    """Row slots of every per-row array of a ``q_tokens``-row build (4 up to four rows, else ``q_tokens``).

    Parameters
    ----------
    q_tokens : int
        Query rows per launch: 1, 4, or one of :data:`WIDE_Q_TOKENS`.
    """

    if q_tokens not in (1, 2, 3, 4, *WIDE_Q_TOKENS):
        raise ValueError(f"the selector supports 1..{max(WIDE_Q_TOKENS)} query rows, got {q_tokens}")
    return max(MAX_Q_TOKENS, q_tokens)

def state_layout(q_tokens: int) -> dict[str, int]:
    """Word offsets of ``SelectState`` (the ``STATE_*`` names above) for a ``q_tokens``-row build.

    The arrays and their order are the four-row layout's with
    :func:`state_rows` row slots. The counters' spare words grow with the
    rows (``STATE_BLOCKS`` follows the counts and extremes), ``STATE_SEED``
    stays a multiple of four words (the 16-byte seed loads), and
    ``STATE_FINE_HIST`` stays even (its 64-bit atomics). ``SELECT_STATE_WORDS``
    is the tensor's length.

    Parameters
    ----------
    q_tokens : int
        Query rows per launch.
    """

    rows = state_rows(q_tokens)
    counts = STATE_HIST + 2 * rows * COARSE_BINS
    minmax = counts + 2 * rows * 2
    blocks = counts + max(32, 8 * rows)
    emission = blocks + rows * MAX_BLOCKS
    candidates = emission + rows * SCORE_CTAS * EMISSION_RECORDS * 2
    groups = candidates + rows * CAND_CAP * 2
    seed = groups + 2 * rows * (COARSE_BINS // GROUP_BINS)
    stats = seed + rows
    margin = stats + SEED_STATS
    near = margin + rows
    seed_used = near + 2 * rows
    fine_hist = (seed_used + 2) // 2 * 2
    layout = {
        "STATE_HIST": STATE_HIST,
        "STATE_COUNTS": counts,
        "STATE_MINMAX": minmax,
        "STATE_BLOCKS": blocks,
        "STATE_EMISSION": emission,
        "STATE_CANDIDATES": candidates,
        "STATE_GROUPS": groups,
        "STATE_SEED": seed,
        "STATE_STATS": stats,
        "STATE_MARGIN": margin,
        "STATE_NEAR": near,
        "STATE_SEED_USED": seed_used,
        "STATE_FINE_HIST": fine_hist,
        "SELECT_STATE_WORDS": fine_hist + 2 * rows * COARSE_BINS * 2,
    }
    if minmax + 2 * rows * 2 > blocks or seed % 4 or fine_hist % 2:
        raise ValueError("the SelectState counters, seeds or fine histograms are misaligned")
    return layout

def select_state_words(q_tokens: int) -> int:
    """Length (u32 words) of a ``q_tokens``-row build's ``select_state`` tensor.

    Parameters
    ----------
    q_tokens : int
        Query rows per launch.
    """

    return state_layout(q_tokens)["SELECT_STATE_WORDS"]

# Lanes timeline builds (diagnostic, ``timeline=True``): every lane's block of
# ``select_state`` continues past its one-lane words (rounded up to 32) with a
# per-lane stamp region, label after label, one %globaltimer low word per CTA.
# Compute labels are stamped by compute warp 0, loader labels by warp 8.
LANE_TIMELINE_COMPUTE = (
    "scan_start", "scan_scored", "scan_published", "compact_start", "compact_done", "cand_released", "emitted",
    "refine_start", "refine_done", "copy_done", "refilled", "prelisted", "bounds_set", "cands_stored", "buckets_done",
    "queries_staged",
)

LANE_TIMELINE_LOADER = ("hop_a_pushed", "bounds_found", "cand_seen", "refine_staged")

LANE_TIMELINE_GRID = 148

def lane_state_words(q_tokens: int = MAX_Q_TOKENS, timeline: bool = False) -> int:
    """Words of one lane's block in a lanes build's ``select_state`` (lane ``l`` at ``l`` times this).

    :func:`select_state_words` rounded up to 32 words, so every lane's block
    keeps the 16-byte seed loads and the 64-bit histogram atomics aligned;
    timeline builds append the lane's stamp region there.

    Parameters
    ----------
    q_tokens : int
        Query rows per lane.
    timeline : bool
        Whether the build is a lanes timeline build.
    """

    words = -(-select_state_words(q_tokens) // 32) * 32
    if timeline:
        stamps = (len(LANE_TIMELINE_COMPUTE) + len(LANE_TIMELINE_LOADER)) * LANE_TIMELINE_GRID
        words += -(-stamps // 32) * 32
    return words

if state_layout(MAX_Q_TOKENS) != {name: globals()[name] for name in state_layout(MAX_Q_TOKENS)}:
    raise ValueError("state_layout must reproduce the four-row SelectState layout")

NEAR_MARGIN_MIN = 1 << 16

NEAR_MARGIN_MAX = 1 << 22

# Every-rank selection (test fixture only):
# all ``WORLD`` ranks select, so there are no worker ranks and no worker heads. At TP4 that is D(4), which
# ``SHARD_COUNTS`` already lists.
ALL_SELECT_SHARDS = WORLD

SELECTOR_SHARD_COUNTS = (*(count for count in SHARD_COUNTS if count < WORLD), ALL_SELECT_SHARDS)

# The most heads the MLA worker builds per rank (``pages.WORKER_HEAD_COUNTS``).
MAX_WORKER_HEADS = 16

# Bytes of the workers' selected-ID mailbox (the worker kernel's
# SELECTION_BYTES: [2 parity][MAX_Q_TOKENS][TOP_K] u64 records). Sharded
# graphs reserve the selection slice larger; the hop region follows it.
SELECTION_MAILBOX_BYTES = 2 * MAX_Q_TOKENS * TOP_K * 8

# Hop B: [2 parity][MAX_Q_TOKENS][CAND_CAP] candidates of the global bucket,
# 16 bytes each (u64 {ID, generation}, u64 {ordered key, generation}). Source
# rank s writes its candidates from slot ``sum of lower ranks' bucket counts``.
HOP_CAND_RECORD_BYTES = 16

HOP_CAND_BYTES = 2 * MAX_Q_TOKENS * CAND_CAP * HOP_CAND_RECORD_BYTES

# Hop A: [2 parity][source rank][MAX_Q_TOKENS][COARSE_BINS bins, then the
# COARSE_BINS // GROUP_BINS group sums] u64 {count, generation} records of each
# source rank's whole histogram (its own slot is unused).
HOP_HIST_WORDS = COARSE_BINS + COARSE_BINS // GROUP_BINS

# Per (parity, token) words of a sharded launch's global bucket, written by
# score CTA 0 after hop A and read by the refinement CTAs, in the spare words
# of lean builds' per-token STATE_BLOCKS rows (which use the first SCORE_CTAS):
# [keys above the bucket (all ranks), bucket keys (all ranks; CAND_CAP + 1
# when the exact full scan selects), this rank's first candidate slot (lower
# ranks' bucket keys), this rank's bucket keys, lower ranks' keys above the
# bucket, 3 spare].
SHARD_WORD_FIRST = 160

SHARD_WORDS = 8

# Replicated refinement (``build(replicated_refine=True)``, opt-in): the
# worker ranks refine the global bucket themselves from hop B, which then goes
# to all ``WORLD`` ranks. Rank 0's score CTA 0 sends each worker rank one header
# record per (parity, token), ``{keys above the bucket | refined bucket keys
# << 16, generation}`` (refined bucket keys CAND_CAP + 1 when the selectors
# emit every slot themselves), at this byte offset of the hop region: the
# first hop-A records, which only the selector ranks use.
REFINE_HEADER_FIRST = HOP_CAND_BYTES

# The score CTAs of replicated-refinement builds reserve their slots for the
# keys above the bucket with one atomic per (CTA, token) on this rank's
# counter: spare shard word ``SHARD_WORD_FIRST + parity * SHARD_WORDS +
# SHARD_ABOVE_COUNTER`` of the token's STATE_BLOCKS row, zeroed for the other
# parity by every launch.
SHARD_ABOVE_COUNTER = 5

def selection_mailbox_bytes(q_tokens: int = MAX_Q_TOKENS) -> int:
    """Bytes of the selected-ID mailbox of a ``q_tokens``-row build: [2 parity][rows][TOP_K] u64 records.

    ``rows`` is :func:`state_rows`; the four-row value is :data:`SELECTION_MAILBOX_BYTES`.

    Parameters
    ----------
    q_tokens : int
        Query rows per launch.
    """

    return 2 * state_rows(q_tokens) * TOP_K * 8

def hop_cand_bytes(q_tokens: int = MAX_Q_TOKENS) -> int:
    """Bytes of hop B ([2 parity][rows][CAND_CAP] 16-byte candidates) of a ``q_tokens``-row build.

    It is also the byte offset of the replicated refinement's header records
    in the hop region (:data:`REFINE_HEADER_FIRST` for four rows).

    Parameters
    ----------
    q_tokens : int
        Query rows per launch.
    """

    return 2 * state_rows(q_tokens) * CAND_CAP * HOP_CAND_RECORD_BYTES

def shard_hop_bytes(shards: int, q_tokens: int = MAX_Q_TOKENS) -> int:
    """Bytes of a sharded launch's hop region (hop B candidates, then hop A histograms).

    Parameters
    ----------
    shards : int
        Selector ranks ``k`` (one of :data:`SELECTOR_SHARD_COUNTS`).
    q_tokens : int
        Query rows per launch (the hop arrays have :func:`state_rows` rows).
    """

    if shards not in SELECTOR_SHARD_COUNTS:
        raise ValueError(f"sharded selection supports {SELECTOR_SHARD_COUNTS} selector ranks, got {shards}")
    return hop_cand_bytes(q_tokens) + 2 * shards * state_rows(q_tokens) * HOP_HIST_WORDS * 8

def shard_selection_bytes(shards: int, q_tokens: int = MAX_Q_TOKENS) -> int:
    """Bytes of a sharded graph's selection slice: the workers' mailbox, then the hop region.

    Parameters
    ----------
    shards : int
        Selector ranks ``k``.
    q_tokens : int
        Query rows per launch.
    """

    return selection_mailbox_bytes(q_tokens) + shard_hop_bytes(shards, q_tokens)

# The attention exchange's mailbox is the worker's (mla_worker_layout.py,
# [MAX_Q_TOKENS][PEERS slots][2 parities][128 CTAs][32] u32 words, token-major), and a
# latent-pull catch-up build's output slice also holds the paired worker's
# staged rows after it ([2 parity][rows][LATENT_STAGE_RECORDS] u64). Wide
# builds keep both layouts with :func:`state_rows` rows, so token ``t``'s words
# stay where the four-row layout puts them. kernel.py checks these two sizes
# against the worker's constants.
EXCHANGE_TOKEN_BYTES = PEERS * 2 * 128 * 32 * 4

LATENT_STAGE_RECORD_BYTES = (256 + 32) * 8

def exchange_mailbox_bytes(q_tokens: int = MAX_Q_TOKENS) -> int:
    """Bytes of the attention exchange mailbox (one rank's output slice) of a ``q_tokens``-row build.

    Parameters
    ----------
    q_tokens : int
        Query rows per launch.
    """

    return state_rows(q_tokens) * EXCHANGE_TOKEN_BYTES

def latent_stage_bytes(q_tokens: int = MAX_Q_TOKENS) -> int:
    """Bytes of the latent-pull staging records after the exchange mailbox of a ``q_tokens``-row build.

    Parameters
    ----------
    q_tokens : int
        Query rows per launch.
    """

    return 2 * state_rows(q_tokens) * LATENT_STAGE_RECORD_BYTES

def shard_global_key(local: int, rank: int, shards: int) -> int:
    """Global key (context position) of selector rank ``rank``'s local key ``local``.

    Parameters
    ----------
    local : int
        Index among the rank's own keys, in ascending global order.
    rank : int
        Selector rank, ``0 <= rank < shards``.
    shards : int
        Selector ranks ``k``.
    """

    return ((local // BLOCK_KEYS) * shards + rank) * BLOCK_KEYS + local % BLOCK_KEYS

def shard_local_keys(live: int, rank: int, shards: int) -> int:
    """Keys of selector rank ``rank`` among the first ``live`` global keys.

    A rank's keys below a global bound are a prefix of its local keys (the
    map of :func:`shard_global_key` is increasing), so local key ``l`` is live
    exactly when ``l < shard_local_keys(live, rank, shards)``.

    Parameters
    ----------
    live : int
        Global keys of the context.
    rank : int
        Selector rank.
    shards : int
        Selector ranks ``k``.
    """

    full, rest = divmod(live, BLOCK_KEYS)
    owned = max(0, (full - rank + shards - 1) // shards)
    tail = rest if rest and full % shards == rank else 0
    return owned * BLOCK_KEYS + tail

def shard_worker_heads(shards: int) -> int:
    """Heads per worker rank of a D(k) full layer: the ``WORLD - k`` workers cover 64 heads.

    The worker build streams its O columns in pages of two heads, so the
    count is rounded up to an even one (at TP8: 12 for k = 2, 72 slots; 14
    for k = 3, 70; 16 for k = 4, 64); worker ``w`` (rank ``k + w``) owns
    heads ``w * h ..``, and the slots past head 63 are zero-weight padding.

    At TP4 (``WORLD`` = 4) no D(k) leaves enough worker ranks: D(2) would
    need 32 heads per worker and D(3) 64, beyond ``MAX_WORKER_HEADS``, and
    D(4) has none. TP4's full layers instead run the every-rank form (the
    d8 study's mode 3): ranks ``0 .. k-1`` select without the exchange and
    every rank attends over ``64 // WORLD`` (16) heads. This function
    therefore rejects every TP4 shard count instead of returning a head
    count the worker cannot build.

    Parameters
    ----------
    shards : int
        Selector ranks ``k``.

    Raises
    ------
    ValueError
        When ``shards`` is not a shard count, or its workers would need more
        than ``MAX_WORKER_HEADS`` heads each (every count at TP4).
    """

    if shards not in SHARD_COUNTS:
        raise ValueError(f"sharded selection supports {SHARD_COUNTS} selector ranks, got {shards}")
    workers = WORLD - shards
    heads = -(-64 // workers) if workers > 0 else 0
    heads += heads % 2
    if not 0 < heads <= MAX_WORKER_HEADS:
        raise ValueError(
            f"D({shards}) at {WORLD} ranks leaves {workers} worker rank(s) for 64 heads; the worker builds at most "
            f"{MAX_WORKER_HEADS} heads per rank, so this example's full layers run the every-rank form "
            f"(each rank attends over {64 // WORLD} heads after the selection)"
        )
    return heads
