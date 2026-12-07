# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 prefill sparse MLA on 2-token union tiles (pkern2).

The shipped prefill path runs trtllm-gen's sparse MLA decode kernel with one 64-row
(64-head) MMA tile per token; that tile shape caps the kernel at ~1.5 PF (M=64 tcgen05
rate), while a 128-row 2-CTA tile runs at ~2.5-2.8 PF. Adjacent prefill tokens share most
of their top-2048 keys (union x1.14-1.26 at 147-311K contexts), so here two adjacent
tokens' 64 heads form one 128-row tile over the UNION of their selections, and each
token's rows mask the keys only the other token selected:

* ``build_union`` merges the two rows' physical indices (sort + dedup) and tags each union
  entry with bit 30 (not in token 0's list) / bit 29 (not in token 1's list);
* the vendored FlashInfer prims_ts 2-CTA sparse MLA kernel (``glm53_smla_ts``, H=128,
  CTA rank r holds token r's 64 heads) masks a CTA's scores on its flag and strips both
  flags from the gather coordinates.

Numerics: every token attends to exactly its own selected keys (masked scores are -inf,
exactly 0 after exp); only the KV tile grouping and the accumulation order differ from a
per-token call (Q2). Query, KV and P stay FP8 as in the kernel's FP8 path.
"""

from __future__ import annotations

import os

import torch

_BIG = 1 << 62
_FLAG_NOT_T0 = 1 << 30
_FLAG_NOT_T1 = 1 << 29
#: Union lists are at most 2 x top-k long; planned capacity (multiple of 128).
_UNION_CAP = 4096
#: Pairs per kernel call (the plan's row capacity); larger calls are chunked.
_MAX_PAIRS = int(os.environ.get("VLLM_GLM53_SMLA_UNION_MAX_PAIRS", "4096"))


_UNION_CUDA = r"""
extern "C" __global__ void __launch_bounds__(256)
glm53_union_build(const int* __restrict__ topk, const int* __restrict__ counts, const int K,
                  const int cap, int* __restrict__ out, int* __restrict__ ulen) {
  // One CTA per adjacent token pair (2p, 2p + 1). Shared-memory open-addressing set (8192 slots,
  // load <= 0.5): token 0's keys first, then token 1's; a hit marks a shared key. Output order is
  // the table order (the attention result does not depend on it).
  __shared__ int keys[8192];
  __shared__ unsigned char fl[8192];
  __shared__ int n_out;
  const int p = blockIdx.x;
  for (int i = threadIdx.x; i < 8192; i += blockDim.x) { keys[i] = -1; fl[i] = 0; }
  if (threadIdx.x == 0) n_out = 0;
  __syncthreads();
  for (int tok = 0; tok < 2; ++tok) {
    const long row = 2L * p + tok;
    const int c = counts[row];
    for (int i = threadIdx.x; i < c && i < K; i += blockDim.x) {
      const int k = topk[row * K + i];
      if (k < 0) continue;
      unsigned h = ((unsigned)k * 2654435761u) >> 19;  // 13 bits
      while (true) {
        const int old = atomicCAS(&keys[h], -1, k);
        if (old == -1) { fl[h] = (unsigned char)(1 << tok); break; }
        if (old == k) { fl[h] |= (unsigned char)(1 << tok); break; }  // tok 1 hit (keys unique per token)
        h = (h + 1) & 8191u;
      }
    }
    __syncthreads();
  }
  for (int i = threadIdx.x; i < 8192; i += blockDim.x) {
    const int k = keys[i];
    if (k >= 0) {
      const int f = fl[i];
      const int e = k | ((f & 1) ? 0 : (1 << 30)) | ((f & 2) ? 0 : (1 << 29));
      const int pos = atomicAdd(&n_out, 1);
      if (pos < cap) out[(long)p * cap + pos] = e;
    }
  }
  __syncthreads();
  const int n = n_out < cap ? n_out : cap;
  for (int i = n + threadIdx.x; i < cap; i += blockDim.x) out[(long)p * cap + i] = -1;
  if (threadIdx.x == 0) ulen[p] = n;
}
"""
_union_kernel = None


def _get_union_kernel():
    global _union_kernel
    if _union_kernel is None:
        import cupy

        _union_kernel = cupy.RawKernel(_UNION_CUDA, "glm53_union_build", options=("-std=c++17",))
    return _union_kernel


# pkern3 U1 (VLLM_GLM53_PGLUE names union): the same sets and flags in about half the time.
_UNION2_CUDA = r"""
extern "C" __global__ void __launch_bounds__(256)
glm53_union_build2(const int* __restrict__ topk, const int* __restrict__ counts, const int K,
                   const int cap, int* __restrict__ out, int* __restrict__ ulen) {
  // U1: the same union sets and membership flags as glm53_union_build, built as
  //   A) token 0's keys into a shared hash set (same hash, linear probe), each thread keeping its slots;
  //   B) token 1's keys probed (no insertion): a hit marks the slot (bit 30), a miss is emitted at once;
  //   C) token 0's keys emitted from registers with their marks.
  // Half the shared atomics of the stock builder, no 8192-slot scan; emission is warp-aggregated (one shared
  // atomicAdd per warp per step, coalesced stores). Entry order is arbitrary in both (attention does not depend
  // on it beyond FP summation order, which the stock builder's atomic emission already varies run to run).
  __shared__ int keys[8192];
  __shared__ int n_out;
  const int p = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const long r0 = 2L * p, r1 = r0 + 1;
  const int c0 = min(counts[r0], K), c1 = min(counts[r1], K);
  int v0[8], v1[8], s0[8];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int i = tid + 256 * m;
    v0[m] = (i < c0) ? __ldg(topk + r0 * K + i) : -1;
    v1[m] = (i < c1) ? __ldg(topk + r1 * K + i) : -1;
  }
  {
    int4* k4 = reinterpret_cast<int4*>(keys);
    for (int i = tid; i < 2048; i += 256) k4[i] = make_int4(-1, -1, -1, -1);
    if (tid == 0) n_out = 0;
  }
  __syncthreads();
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int k = v0[m];
    s0[m] = -1;
    if (k < 0) continue;
    unsigned h = ((unsigned)k * 2654435761u) >> 19;
    while (true) {
      const int old = atomicCAS(&keys[h], -1, k);
      if (old == -1 || old == k) { s0[m] = (int)h; break; }  // old == k: a duplicate within token 0 (none expected)
      h = (h + 1) & 8191u;
    }
  }
  __syncthreads();
  int* o = out + (long)p * cap;
  const int kMask = (1 << 30) - 1;
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int k = v1[m];
    bool emit = false;
    if (k >= 0) {
      unsigned h = ((unsigned)k * 2654435761u) >> 19;
      while (true) {
        const int cur = keys[h];
        if (cur == -1) { emit = true; break; }
        if ((cur & kMask) == k) { keys[h] = k | (1 << 30); break; }
        h = (h + 1) & 8191u;
      }
    }
    const unsigned b = __ballot_sync(0xffffffffu, emit);
    if (b) {
      int base = 0;
      if (lane == 0) base = atomicAdd(&n_out, __popc(b));
      base = __shfl_sync(0xffffffffu, base, 0);
      if (emit) {
        const int pos = base + __popc(b & ((1u << lane) - 1u));
        if (pos < cap) o[pos] = k | (1 << 30);  // token 1 only: not in token 0
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    const int k = v0[m];
    const bool emit = k >= 0;
    const unsigned b = __ballot_sync(0xffffffffu, emit);
    if (b) {
      int base = 0;
      if (lane == 0) base = atomicAdd(&n_out, __popc(b));
      base = __shfl_sync(0xffffffffu, base, 0);
      if (emit) {
        const bool both = (keys[s0[m]] & (1 << 30)) != 0;
        const int pos = base + __popc(b & ((1u << lane) - 1u));
        if (pos < cap) o[pos] = both ? k : (k | (1 << 29));
      }
    }
  }
  __syncthreads();
  const int n = n_out < cap ? n_out : cap;
  for (int i = n + tid; i < cap; i += 256) o[i] = -1;
  if (tid == 0) ulen[p] = n;
}
"""
_union2_kernel = None


def _get_union2_kernel():
    global _union2_kernel
    if _union2_kernel is None:
        import cupy

        _union2_kernel = cupy.RawKernel(_UNION2_CUDA, "glm53_union_build2", options=("-std=c++17",))
    return _union2_kernel


def build_union_cuda2(topk: torch.Tensor, counts: torch.Tensor, cap: int = _UNION_CAP):
    """pkern3 U1: build_union_cuda's sets and flags (token 0 hashed, token 1 probed and emitted, token 0 emitted
    from registers; warp-aggregated emission). Needs K <= 2048 (8 entries per thread)."""
    import cupy
    import numpy as np

    T, K = topk.shape
    assert T % 2 == 0 and K <= 2048 and topk.dtype == torch.int32 and topk.is_contiguous(), (T, K, topk.dtype)
    counts = counts.to(torch.int32).contiguous()
    P = T // 2
    out = torch.empty((P, cap), dtype=torch.int32, device=topk.device)
    ulen = torch.empty((P,), dtype=torch.int32, device=topk.device)
    kern = _get_union2_kernel()
    with cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        kern((P,), (256,), (np.uint64(topk.data_ptr()), np.uint64(counts.data_ptr()), np.int32(K),
                            np.int32(cap), np.uint64(out.data_ptr()), np.uint64(ulen.data_ptr())))
    return out, ulen


def _pglue_union_on(rows: int) -> bool:
    raw = os.environ.get("VLLM_GLM53_PGLUE", "")
    if not raw or raw == "0":
        return False
    from . import glm53_pglue

    return glm53_pglue.on("union", rows)


def build_union_cuda(topk: torch.Tensor, counts: torch.Tensor, cap: int = _UNION_CAP):
    """build_union on one CTA per pair (NVRTC via CuPy, on the current torch stream); same
    sets and flags as ``build_union``, entries in hash-table order."""
    import cupy
    import numpy as np

    T, K = topk.shape
    assert T % 2 == 0 and topk.dtype == torch.int32 and topk.is_contiguous(), (T, topk.dtype)
    counts = counts.to(torch.int32).contiguous()
    P = T // 2
    out = torch.empty((P, cap), dtype=torch.int32, device=topk.device)
    ulen = torch.empty((P,), dtype=torch.int32, device=topk.device)
    kern = _get_union_kernel()
    with cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        kern((P,), (256,), (np.uint64(topk.data_ptr()), np.uint64(counts.data_ptr()), np.int32(K),
                            np.int32(cap), np.uint64(out.data_ptr()), np.uint64(ulen.data_ptr())))
    return out, ulen


def build_union(topk: torch.Tensor, counts: torch.Tensor, cap: int = _UNION_CAP):
    """Union lists of adjacent row pairs.

    topk: [T, K] int32 physical KV rows (-1 holes allowed), T even; counts: [T] int32
    valid leading entries per row. Returns (union [T/2, cap] int32 with the membership
    flags, -1 padded; ulen [T/2] int32)."""
    T, K = topk.shape
    assert T % 2 == 0, T
    dev = topk.device
    pos = torch.arange(K, device=dev, dtype=torch.int32)
    valid = (topk >= 0) & (pos[None, :] < counts.view(-1, 1))
    src = (torch.arange(T, device=dev, dtype=torch.int64) & 1).view(-1, 1)
    key = torch.where(valid, topk.to(torch.int64) * 2 + src, torch.full_like(src, _BIG))
    key = key.view(T // 2, 2 * K)
    key, _ = torch.sort(key, dim=1)
    live = key < _BIG
    slot = key >> 1
    s = key & 1
    same = slot[:, 1:] == slot[:, :-1]
    prev_same = torch.zeros_like(live)
    prev_same[:, 1:] = same
    next_same = torch.zeros_like(live)
    next_same[:, :-1] = same
    first = live & ~prev_same
    # The first copy of a key has src 0 when token 0 selected it; a second copy means both.
    in0 = (s == 0) | next_same
    in1 = (s == 1) | next_same
    entry = (slot | ((~in0).to(torch.int64) << 30) | ((~in1).to(torch.int64) << 29)).to(
        torch.int32
    )
    idx = torch.cumsum(first.to(torch.int32), dim=1) - 1
    ulen = first.sum(dim=1, dtype=torch.int32)
    out = torch.full((T // 2, cap + 1), -1, dtype=torch.int32, device=dev)
    tgt = torch.where(first, idx.to(torch.int64), torch.full_like(idx, cap, dtype=torch.int64))
    out.scatter_(1, tgt, entry)
    return out[:, :cap], ulen


class UnionSparseMLA:
    """Planned union-tile kernels for one device (row capacities = powers of two up to
    ``_MAX_PAIRS`` pairs); plan before CUDA graph capture, run on any pair count."""

    def __init__(self, device: torch.device, cap: int = _UNION_CAP, max_pairs: int = _MAX_PAIRS):
        try:
            from .glm53_smla_ts import (
                BatchSparseMLADecodePagedTSWrapper,
                get_prims_ts_sparse_mla_decode_workspace_size,
            )
        except ImportError:  # loaded as a top-level module (kernel tests)
            from glm53_smla_ts import (  # type: ignore[no-redef]
                BatchSparseMLADecodePagedTSWrapper,
                get_prims_ts_sparse_mla_decode_workspace_size,
            )

        self.device = device
        self.cap = cap
        self.builds = 0
        self.reuses = 0
        kwargs = dict(
            max_topk=cap,
            max_q_len=1,
            packed_query=True,
            q_dtype=torch.float8_e4m3fn,
            qk_rope_head_dim=64,
            kv_cache_format="native",
            return_lse=False,
        )
        # Plan capacities >= 128 pairs only: prims_ts picks the 2-CTA H128 family (the one
        # carrying the union masks) for rows * 2 >= SM count; smaller capacities would pick the
        # 1-CTA families, which ignore the membership flags. Fewer pairs run on the 128 plan.
        self.buckets = tuple(c for c in (128, 256, 512, 1024, 2048, 4096, 8192) if c <= max(128, max_pairs))
        if self.buckets[-1] < max_pairs:
            self.buckets = self.buckets + (max_pairs,)
        size = max(
            get_prims_ts_sparse_mla_decode_workspace_size(device, rows, 128, **kwargs)
            for rows in self.buckets
        )
        self.workspace = torch.empty(size, dtype=torch.uint8, device=device)
        self.plans = {}
        for rows in self.buckets:
            plan = BatchSparseMLADecodePagedTSWrapper(self.workspace)
            plan.plan(device, rows, 128, **kwargs)
            self.plans[rows] = (plan, torch.arange(rows + 1, dtype=torch.int32, device=device))

    def union_of(self, topk, counts):
        if not topk.is_contiguous() or topk.dtype != torch.int32:
            topk = topk.to(torch.int32).contiguous()
        if topk.shape[1] <= 2048 and _pglue_union_on(topk.shape[0]):
            from . import glm53_pglue

            glm53_pglue.note_union(topk.shape[0])
            return build_union_cuda2(topk, counts, self.cap)
        try:
            return build_union_cuda(topk, counts, self.cap)
        except ImportError:
            return build_union(topk, counts, self.cap)

    def run_pairs(self, q2, kv_rows, union, ulen, softmax_scale, output_scale, out2):
        """q2 [P, 128, 576] FP8 (token pairs), union [P, cap] int32, ulen [P],
        out2 [P, 128, 512] BF16."""
        import bisect

        P = q2.shape[0]
        top = self.buckets[-1]
        for start in range(0, P, top):
            end = min(P, start + top)
            n = end - start
            capacity = self.buckets[bisect.bisect_left(self.buckets, n)]
            plan, qo = self.plans[capacity]
            if n < capacity:
                qo = qo.clamp(max=n)
            plan.run(
                q2[start:end],
                kv_rows,
                union[start:end],
                ulen[start:end],
                qo_indptr=qo,
                softmax_scale=softmax_scale,
                output_scale=output_scale,
                out=out2[start:end],
                lse=None,
                validate=False,
            )

    def run(self, q, kv_rows, topk, counts, softmax_scale, output_scale, out, odd_tail_fn=None,
            cache_key=None):
        """q [T, 64, 576] FP8, topk [T, K] int32 physical rows, counts [T] int32,
        out [T, 64, 512] BF16. Pairs run in chunks of the largest plan; an odd last token
        goes through ``odd_tail_fn(lo, hi)`` (the per-token kernel)."""
        T, H, D = q.shape
        assert H == 64, H
        Te = T - (T & 1)
        step = 2 * self.buckets[-1]
        key = (_versions[0], _versions[1], T, topk.shape[1], cache_key)
        reuse = cache_key is not None and key == getattr(self, "_cache_key", None)
        if not reuse:
            self._cache_key = None
            self._cache = [
                self.union_of(topk[s0:min(Te, s0 + step)], counts[s0:min(Te, s0 + step)])
                for s0 in range(0, Te, step)
            ]
            self._cache_key = key if cache_key is not None else None
            self.builds += 1
        else:
            self.reuses += 1
        for ci, s0 in enumerate(range(0, Te, step)):
            e0 = min(Te, s0 + step)
            union, ulen = self._cache[ci]
            self.run_pairs(
                q[s0:e0].view((e0 - s0) // 2, 2 * H, D),
                kv_rows,
                union,
                ulen,
                softmax_scale,
                output_scale,
                out[s0:e0].view((e0 - s0) // 2, 2 * H, out.shape[-1]),
            )
        if T & 1:
            assert odd_tail_fn is not None
            odd_tail_fn(Te, T)
        return out


_instances: dict = {}
# Union reuse across an index group: within one step (metadata build) and between two
# indexer calls, every layer converts the same logical top-k with the same block table, so
# its physical top-k (and union) is the same. Bumped by FlashInferMLASparseMetadataBuilder.build
# and by sparse_attn_indexer.
_versions = [0, 0]


def bump_step() -> None:
    _versions[0] += 1


def bump_topk_version() -> None:
    _versions[1] += 1


def get_union_sparse_mla(device: torch.device) -> UnionSparseMLA:
    """Per-device planned instance (all layers share it; plan before graph capture)."""
    key = (device.type, device.index if device.index is not None else torch.cuda.current_device())
    inst = _instances.get(key)
    if inst is None:
        inst = UnionSparseMLA(torch.device(device.type, key[1]))
        _instances[key] = inst
    return inst
