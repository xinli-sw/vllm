# GLM-5.3 NVFP4 on GB300: build and run this branch

This branch (`glm-53-gb` of https://github.com/xinli-sw/vllm) is the vLLM nightly commit `c2cc003c5b644095cabcd5212d2967546ce344f8`
(the base commit, the one inside `vllm/vllm-openai:cu135-nightly-c2cc003c5b644095cabcd5212d2967546ce344f8`) plus the
GLM-5.3 NVFP4 GB300 changes. The version notes below (v3, v3.1, ...) name the successive releases of these changes.

## What the delta is

- **Everything serving needs is under `vllm/`, and it is Python.** Kernels are compiled at run time: CuTe DSL and
  Triton; and the branch's CUDA sources (`vllm/models/deepseek_v32/nvidia/ops/csrc/{moex_tail,moex_route,frecv}.cu`,
  `vllm/model_executor/layers/csrc/dvp_comm.cu`), which FlashInfer's JIT (nvcc) builds at boot.
- **No `csrc/`, CMake or Rust changes.** The precompiled extensions of c2cc003c (`_moe_C`, flash-attn, vllm-rs and the
  rest) are therefore exact for this branch.
- **Outside `vllm/`:**
  - `setup.py`: a `package_data` line that ships `vllm/model_executor/layers/csrc/*.cu`;
  - tests under `tests/`;
  - this note.
- **Patch form,** for the stock nightly image (for example, to run it in a benchmark sweep):
  - `glm53-<sha12>.patch` = `git diff --binary --no-renames --full-index <base commit> <this branch> -- vllm/`, about
    550 files.
  - Apply it with GNU `patch -p1` in the directory that holds the installed `vllm` package.
  - The image plus the patch and a wheel of this branch give byte-identical `vllm/` trees, except `_version.py`.

## Get an image

Use [examples/glm-53-gb300-agentx](examples/glm-53-gb300-agentx/README.md): its Dockerfile copies this branch's
`vllm/` tree over the installed package of `vllm/vllm-openai:cu135-nightly-c2cc003c5b644095cabcd5212d2967546ce344f8`,
and its README runs the GB300 AgentX points with the InferenceX launcher. The image's precompiled extensions are the
right ones for this branch, because the branch changes no compiled code.

If you build a wheel of this branch instead, build it from a git checkout with `git` installed: from a git-less tree
(tarball, sdist) setuptools-scm drops tracked non-Python files, among them `vllm/utils/numa_wrapper.sh`, which vLLM's
NUMA auto-binding on GB300 needs (`vllm serve` then dies about 40 s into boot with `BrokenPipeError`). Take the
precompiled binaries from the target image: the cu135 nightly is built against `torch 2.16.0.dev20261116+cu135`, and
the c2cc003c wheel on wheels.vllm.ai (cu132, torch 2.14) is not ABI-compatible with it.

## Run: recipe per point

All points: GB300 NVL72, checkpoint `nvidia/GLM-5.3-NVFP4`.

**Common engine args:**
- `--kv-cache-dtype fp8 --block-size 64 --attention-backend FLASHINFER_MLA_SPARSE --enable-prefix-caching`
- `--max-model-len 1048576 --gpu-memory-utilization 0.9 --stream-interval 60`
- `--reasoning-parser glm45 --tool-call-parser glm47 --enable-auto-tool-choice`

**MTP:**
- `--speculative-config '{"method":"mtp","num_speculative_tokens":K}'`.
- Throughput runs add `"rejection_sample_method":"synthetic","synthetic_acceptance_length":<golden AL>`; the drafter
  still runs. Golden AL: K3 2.94, K4 3.28, K6 3.70. Accuracy runs verify for real.

**P/D points (MID and HT)**
- **Prefill trays:** one PP4 server per node (`--tensor-parallel-size 1 --pipeline-parallel-size 4 --max-num-seqs 16 --max-num-batched-tokens 16384`).
  - `--kv-transfer-config`: a MultiConnector with `"kv_load_failure_policy":"recompute"`, holding:
    - NixlConnector, `kv_producer`, `"kv_lease_duration":120`;
    - OffloadingConnector with `"exclusive":true,"host_memory":"anonymous"`, a local host tier of about 670-686 GiB
      per tray, and optional `"lend":{"peers_file":...,"staging_bytes":25769803776}`.
  - Env: `VLLM_SUF_ADMISSION=1 VLLM_SUF_AGING=3000 VLLM_SUF_YIELD=1`.
  - HT trays (v3.4, opt-in head-of-line fix): add `VLLM_SUF_YIELD_RETRY_S=0.5 VLLM_SUF_GUARD_SCAN_BUDGET=1
    VLLM_SUF_GUARD_ALLOC_ONLY=1` (see New in v3.4).
- **Decode:**
  - `--kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both","kv_load_failure_policy":"fail","kv_buffer_device":"cuda","kv_connector_extra_config":{"backends":["UCX"],"kv_lease_duration":120}}'`
  - `--enable-expert-parallel --max-num-batched-tokens 2048 --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'`
  - `--api-server-count 4` on the DP head.
  - The all2all backend defaults to one-sided NVLink for this checkpoint (`flashinfer_nvlink_one_sided`).
- **Lend (optional):** each decode node runs `python3 -m vllm.v1.kv_offload.cpu.lend serve` (512 GiB). Each tray
  borrows a slice of every lender through its peers file.
- **UCX for NIXL:** `UCX_TLS=rc,cuda_copy`, `UCX_NET_DEVICES=<the RDMA rails>`,
  `UCX_MEMTYPE_CACHE=n UCX_MEMTYPE_REG_WHOLE=n UCX_CUDA_IPC_ENABLE_MNNVL=n UCX_RNDV_PIPELINE_ERROR_HANDLING=y`.

| point | decode | decode env | K | max-num-seqs per DP rank |
|---|---|---|---|---|
| MID (x 188-318, C112-C320) | DP8 x TP4, EP32 (one DP rank per node) | `VLLM_GLM53_DECODE_GEMM=1 VLLM_DP_VOCAB_PARALLEL_HEAD=1 VLLM_GLM53_CUTE_SWAPAB=only` | 6 | 6-10 |
| HT (x 89-139, C320-C960) | DEP16 or DEP32 (TP1, DP16/32, EP) | none; **leave `VLLM_GLM53_CUTE_SWAPAB` unset** | 3 (DEP16), 4 (DEP32) | 7-14 |

- **New defaults in v3.2** (no recipe change; each has a kill switch below):
  - **moex a1f MoE tail, now also at attention TP 1 (HT).** One kernel finalizes each received expert row, stores it
    into its source rank's Lamport combine slot and reduces this rank's own tokens, so no combine kernel sits on the
    critical path. It was already the default at MID (TP > 1 with `VLLM_GLM53_DECODE_GEMM=1`). HT: DEP32 L10 K4
    -0.81 ms per decode step, DEP16 L12 K3 -0.39 ms; bit-exact.
  - **frecv fused receive (MID).** `VLLM_FRECV=auto` = on at attention TP > 1 where a1f is the MoE tail: one Lamport
    dispatch kernel lands the received NVFP4 rows where the expert GEMM reads them and writes its routing metadata, so
    the copy-out and the routing kernel are gone. MID L8 -0.16 ms per decode step, L3 -0.25 ms; bit-exact; +20 MiB of
    MNNVL memory per rank at EP32. Off at TP 1 (HT), where it loses (+0.20 ms per step at DEP16 L12): do not set
    `VLLM_FRECV` in HT recipes.
  - **DP vocab-parallel LM head on one-shot MNNVL collectives at attention TP 1 (HT).** `VLLM_DVP_FAST_COMM` auto is
    now on at TP 1 too: the head's DP gathers and the verify all-to-all run on JIT one-shot kernels
    (`dvp_comm.cu`) instead of NCCL. DEP32 L10 K4 -0.44 ms per decode step, DEP16 L12 K3 -0.15 ms; bit-exact. MID
    (TP > 1) keeps its CustomAllreduce transport.
  - **Decode indexer row split (MID).** With `VLLM_GLM53_IDXSPLIT` unset (auto), the DSA indexer's decode
    scoring is split over the attention TP group at TP > 1, on decode steps with >= 42 rows
    (`VLLM_GLM53_IDXSPLIT_MIN_ROWS`, default 42), on the target indexer layers (the MTP layer keeps the stock path),
    without DCP/PCP. Each TP rank scores whole requests (key-balanced) on full rows with the stock DeepGEMM logits and
    top-k kernels, then the ranks all-gather the selected indices over MNNVL. Per-row logits are bit-identical and the
    top-2048 sets identical to the unsplit path (index order varies as stock gvr2's already does). MID L8 -0.37 ms per
    decode step at 131K contexts, -0.95 ms on mixed 64K-393K contexts; L6 -0.26 ms.

- **New in v3.3:**
  - **prims_ts sparse MLA at MID (new default).** `VLLM_GLM53_DATTN_MLA` defaults to `auto`: FlashInfer's prims_ts
    sparse-MLA decode kernel below 64 query heads per rank (MID TP4: 16 heads), trtllm-gen at >= 64 (HT TP1 decode
    and the PP4 prefill trays, which plan and compile nothing for prims_ts and keep v3.2's path). trtllm-gen at 16
    heads slows as a served cache's KV blocks scatter over 2 MB regions (20.7 -> 35.2 us per call); prims_ts stays
    flat (20.5 -> 23.8 us). On a served MID x 188 hour (paired 3600 s runs, L10 NP3 C320): mean decode step at matched
    load -0.55 ms (90% CI [-0.73, -0.35]; 14.67 vs 15.28 ms GPU-timed), step drift -42% (+0.0098 vs +0.0169
    ms/min), x p90 240.5 vs 230.1 (+4.5%), y 45,728 vs 45,179 (+1.2%). Not bit-exact (a different reduction order): GSM8K x2 MID
    0.9780 / 0.9773 and the paired long-context check vs v3.2 (pooled -0.051 nat, 90% CI [-0.120, +0.019]) passed
    on the item's bytes. Cold boots JIT-compile its CuTe kernels (~+5 min to READY at MID).
  - **CuTe routing slot (MID, new default).** `VLLM_GLM53_CUTE_SLOT=auto` = on where the frecv fused receive and the
    CuTe swap-AB MoE (`VLLM_GLM53_CUTE_SWAPAB=only`) are both on (MID decode): the dispatch receive writes the CuTe
    MoE's moe_sort outputs (routing slot, tile 32) from a lean routing CTA, so the CuTe MoE skips its moe_sort
    kernel. MID L7 -0.24 ms per decode step (L12 ~0); bit-exact. HT (TP 1, frecv off) is untouched.
  - **Cooperative local top-k in the indexer row split (MID, new default).** `VLLM_GLM53_IDXSPLIT_TOPK` defaults
    to `stock`: idxsplit's local rows use the configured cooperative top-k kernel instead of gvr2 (the stock
    selection kernel at these row counts: the same top-2048 set of the same FP32 logits). MID L7 p50 -0.14 ms,
    p90 13.57 -> 12.91 ms; L12 mixed p50 -0.17, p90 17.10 -> 15.98 (gvr2's split-form tail is gone).
  - **Slot-aware DP-rank redirect (opt-in).** `VLLM_DP_SOFT_RANK=1` on DP decode workers: a request pinned to a DP
    rank that is full (running + waiting >= max-num-seqs, from the DP coordinator's counts) goes to the
    least-occupied rank with a free slot among the worker's managed ranks (`VLLM_DP_SOFT_RANK_POOL`, 0 = all; a
    Dynamo per-node worker manages its node's 4 ranks). Length-blind; the router's pin is unchanged. Off unless set.
    It cuts the HT decode-leg wait tail (A/B: D-leg p90 -1.4 to -1.6 s, TTFT p90 -1.15 s) and fires on the
    Dynamo pyworker path (hybrid LB).

- **New in v3.4:**
  - **SUF head-of-line fix on the PP prefill trays (opt-in, scheduling only).** SUF's progress guard stayed on until
    an admission, so one yield that admitted nothing (deferred lookups, loads in flight, an allocation failure) left
    a long running prefill alone at the full step budget and the waiting scan never ran again until it ended.
    `VLLM_SUF_YIELD_RETRY_S=<s>` retries a blocked yield after s seconds; `VLLM_SUF_GUARD_SCAN_BUDGET=1` blocks
    yielding only when the waiting scan had budget; `VLLM_SUF_GUARD_ALLOC_ONLY=1` blocks it only on a KV allocation
    failure. All default off (unchanged behaviour). With all three on (0.5 s) at the HT x 103 shape (DEP16 K3 L16 +
    NP6, C640, paired 1800 s runs): client TTFT p90 7.50 -> 5.97 s (-20.4%) at equal load, y +0.8%, 0 failures.
    With the retry set, each SUF window line ends with `; yield retries N`. `VLLM_REQUEST_RECORD_LOG_DIR=<dir>` (off by
    default) writes one JSON line per finished request and per scheduler step with waiting work (diagnostics).
  - **Decode indexer row split from 35 rows (MID, new default).** `VLLM_GLM53_IDXSPLIT_MIN_ROWS` defaults to 35
    (5 requests at K6; was 42). MID L5 (35 rows) -0.30 ms per decode step at 131K contexts and -0.50 on a 64K-393K
    mix with the gvr2 local top-k, -0.09 / -0.16 with the cooperative one. The split is exact (per-row logits
    bit-identical, the same selection kernel's top-2048 set), so only the row floor moves.

- **New in v3.5:**
  - **prims_ts schedule A1 for small MID decode grids (new default, exact).** For 16-head D576 FP8 prims_ts decode
    plans whose FlashInfer schedule is the small-grid fallback (Swap-AB M16, split 4), A1 keeps the split, tile order
    and reduction and changes only loader resources: 8 gather issuers (was 4) and the K tile retained through PV (12
    stages), so outputs are bit-identical. In served MID graphs it applies at row capacities 21 / 24 / 28 (L3-L4 at
    K6); L5+ is untouched. Per call -21..-29% (L3 19.6-19.8 -> 14.0-15.6 us, L4 19.5-20.6 -> 14.3-16.3 us).
    `VLLM_GLM53_SMLA_SCHED=auto` (default) | `off`. Boot log: `GLM-5.3 dattn: prims_ts schedule A1 (...)`.

- **`VLLM_GLM53_CUTE_SWAPAB=only` is a MID decode flag only.**
  - It is bit-exact with the default trtllm-gen MoE path, and saves 0.24-0.40 ms per MID decode step.
  - At HT it loses: DEP32 L10 +0.93 ms per step, L8 +0.66 ms.
  - Prefill trays leave it unset.
- **Kill switches:**
  - `VLLM_GLM53_PDL_PROLOGUE=0` (PDL prologue of the norm kernels);
  - `VLLM_GLM53_ROUTER_PROLOGUE=0` (router GEMM prologue);
  - `VLLM_GLM53_DATTN_TOPK_MIN_ROWS=<n>` (rows per step before the decode top-k moves to FlashInfer's gvr2 kernel);
  - `VLLM_MOEX_TAIL=0` (the a1f MoE tail, and with it frecv; `=m1` restores v3.1's HT behaviour);
  - `VLLM_FRECV=0` (the fused receive);
  - `VLLM_DVP_FAST_COMM=0` (the DP head's fast collectives; `VLLM_DVP_A2A=0` returns only the verify all-to-all to
    NCCL);
  - `VLLM_GLM53_IDXSPLIT=off` (the MID decode indexer row split; `VLLM_GLM53_IDXSPLIT_MIN_ROWS=<n>` moves its
    row floor);
  - `VLLM_GLM53_DATTN_MLA=trtllm` (the MID prims_ts sparse MLA; v3.2's trtllm-gen kernel everywhere);
  - `VLLM_GLM53_CUTE_SLOT=0` (the CuTe routing slot; the CuTe MoE runs its own moe_sort again);
  - `VLLM_GLM53_IDXSPLIT_TOPK=rows` (v3.2's local top-k choice: gvr2 from 14 rows);
  - `VLLM_GLM53_IDXSPLIT_MIN_ROWS=42` (v3.3's row floor for the split);
  - `VLLM_GLM53_SMLA_SCHED=off` (the A1 prims_ts schedule at small MID grids).

## Gates

Every version of this branch passed all of the following first, on that exact commit:

- **GSM8K x2:** InferenceX's lm-eval method (`local-chat-completions --apply_chat_template`, thinking on,
  strict-match), real acceptance, through the served P/D stack. Both a MID shape and an HT shape must reach
  >= 0.9626, which is the stock mean minus 0.015 (stock 0.9735-0.9776).
- **P/D smoke test:** the teacher-forced token check served vs prefill (FAIL if mean > 0.75 or p95 > 3.0 nats).
- **The git-checkout wheel boots without the patch.**
- **A teacher-forced long-context check:** 20 prompts of 100K-400K tokens, decoded concurrently on a MID-shaped server
  and scored by stock vLLM, compared paired against the previous version.
- **Stacked small items (from v3.4):** a version whose new items are all scheduling-only or exact (bit-identical
  outputs, shown by a greedy tokens + logprobs probe with shared tactics) passes on the P/D smoke test for both shapes, the
  probe, one MID GSM8K pass and the wheel boot; GSM8K x2 and the long-context check are rerun for anything else.

| version | GSM8K strict-match (MID / HT) |
|---|---|
| v3 | MID 0.9727 / 0.9757, HT 0.9780 / 0.9750 |
| v3.1 | MID 0.9750 / 0.9765, HT 0.9735 / 0.9765 |
| v3.2 | MID 0.9742 / 0.9719, HT 0.9765 / 0.9757 |
| v3.3 | MID 0.9773 / 0.9742, HT 0.9735 / 0.9750 |
| v3.4 | MID 0.9765 (one pass, stacked-items rule; HT P/D smoke test only) |

Later versions, including this commit, are checked by the GSM8K evals of the AgentX points: see the results in
[examples/glm-53-gb300-agentx](examples/glm-53-gb300-agentx/README.md).
