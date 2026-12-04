# MiniMax-M3.1-Flash on Vera Rubin NVL72: reproduce the InferenceX Dynamo + vLLM AgentX Pareto curve

This folder runs the six published **Vera Rubin NVL72 (Dynamo vLLM)** MiniMax-M3.1-Flash
AgentX points of [InferenceX](https://inferencex.semianalysis.com) with the vLLM code on this
branch, using only public images and packages. A point is one deployment at one concurrency
(c14 is 14 concurrent conversations); together, the six points form InferenceX's curve of
throughput per GPU against interactivity.

**Status:** the results tables are being filled in as runs finish. So far, the upstream
baseline's c14 point and its two evals, and this branch's c14 GSM8K eval, are complete.

The published points were measured with an image (the "published image") that includes
components this branch does not; [Known gaps](#known-gaps-to-the-published-points) lists
what each point is missing. This tutorial's recipes leave those components out, and use
vLLM's DeepGEMM MegaMoE where the published ones used other MegaMoE kernels.
[How the recipes differ](#how-the-recipes-differ-from-the-published-ones) and
[inferencex/recipe_changes.json](inferencex/recipe_changes.json) list every difference. So
the numbers this tutorial produces are what this branch does with public components.
[Results](#results) has the numbers measured so far.

[../gb300_m31](../gb300_m31) runs the published GB300 NVL72 points the same way, with this
tutorial's image and scripts.

## What runs

Each point is one Dynamo deployment of MiniMax-M3.1-Flash in FP4 with its DSpark draft model
(7 draft tokens per step). Dynamo's `dynamo.vllm` worker runs vLLM behind Dynamo's frontend
and router:

| Point | Recipe | Deployment | Nodes (GPUs) | KV cache | MoE | KV from prefill to decode | Host KV cache |
| --- | --- | --- | --- | --- | --- | --- | --- |
| c8 | `agg-tp8-c8` | 1 aggregated worker, TP8 | 2 (8) | FP8 | FlashInfer TRT-LLM | - | none |
| c10 | `agg-tp2-c10` | 1 aggregated worker, TP2 (GPUs 0 and 2) | 1 (2) | FP8 | FlashInfer TRT-LLM | - | none |
| c14 | `agg-tp4-c14` | 1 aggregated worker, TP4 | 1 (4) | FP8 | FlashInfer TRT-LLM | - | none |
| c126 | `disagg-1pdep2-1ddep8-c126` | 1 prefill DEP2, 1 decode DEP8 | 3 (10) | NVFP4 | MegaMoE (prefill and decode) | NIXL | Mooncake store in EGM, 339 / 562 GiB per NUMA node |
| c240 | `disagg-1pdep2-1ddep8-c240` | 1 prefill DEP2, 1 decode DEP8 | 3 (10) | NVFP4 | FlashInfer TRT-LLM (prefill), MegaMoE (decode) | NIXL | Mooncake store in EGM, 339 / 562 GiB per NUMA node |
| c640 | `disagg-4pdep2-1ddep8-c640` | 4 prefill DEP2, 1 decode DEP8 | 4 (16) | NVFP4 | MegaMoE (prefill and decode) | NIXL | Mooncake store in EGM, 547 / 560 GiB per NUMA node |

TP*n* is tensor parallelism over *n* GPUs, and DEP*n* is data-parallel attention over *n*
GPUs with expert-parallel MoE. MegaMoE is `moe_backend: deep_gemm_mega_moe`, on the DeepGEMM
that vLLM vendors. The host KV cache is a Mooncake store whose pool lives in EGM (extended
GPU memory: host memory that the GPUs reach over NVLink). On each node, one provider process
per NUMA node holds that NUMA node's part of the pool (the table gives the size per NUMA node
as prefill node / decode node), and the vLLM ranks read and write the pool over NVLink. In
the disaggregated points, the drafter keeps its KV cache in its own block pool
(`VLLM_DRAFT_KV_POOL=1`, which needs vLLM's hybrid KV cache manager). The drafter reads its
KV only in a window before the end of each request, so Mooncake store lookups and loads need
drafter KV only for that window (`VLLM_DFLASH_DRAFT_KV_TAIL=1`).

- The workload is InferenceX **AgentX**: multi-turn agentic coding traces
  (`semianalysisai/cc-traces-weka-062126`), one fixed concurrency per deployment, a
  60-minute measured window.
- Speculative decoding uses InferenceX's synthetic acceptance: the drafter runs, but the
  number of tokens accepted per step follows InferenceX's fixed reference curve for
  MiniMax-M3.1-Flash with DSpark (4.04 tokens per step with 7 draft tokens), so results from
  different submissions are comparable. The accuracy evals (step 5) verify draft tokens
  normally.
- The recipes and their InferenceX configuration entries ship in [inferencex/](inferencex);
  [setup_inferencex.py](setup_inferencex.py) installs them into a clone of the public
  InferenceX repository, whose launcher runs every point.
- Other terms: p90 interactivity is InferenceX's 90th-percentile output tokens per second
  per user, and TTFT is the time to first token. PDL is CUDA's programmatic dependent launch.
  FC2 is the second GEMM of each MoE expert; mode Q quantizes its input with the
  checkpoint's fixed scale instead of a per-token scale. MNNVL is multi-node NVLink, and
  IMEX channels let the processes of a job share GPU memory across the nodes of an NVLink
  domain. GRES are Slurm's generic resources, such as GPUs.

## How the image is built

The image has two parts:

1. **vLLM's release image of the upstream commit this branch is based on**
   ([image/UPSTREAM](image/UPSTREAM), `217c2e30e`) for aarch64 with CUDA 13.5. vLLM's
   release pipeline (`.buildkite/release-pipeline.yaml`) runs for commits merged to main; on
   its nightly builds, the job "Build release image - aarch64 - Rubin CUDA 13.5" builds this
   repository's `docker/Dockerfile` and pushes it as
   `public.ecr.aws/q9t5s3a7/vllm-release-repo:<commit>-aarch64-cu135`. This one is
   `public.ecr.aws/q9t5s3a7/vllm-release-repo:217c2e30eac02c272966b9606c5f3368fd4d08a2-aarch64-cu135`.
   It has vLLM `0.34.1rc1.dev438+g217c2e30e` on Python 3.14, PyTorch 2.16 (nightly, CUDA
   13.5), FlashInfer 0.7.6, NIXL 1.5.2 and Mooncake 0.3.14 (`mooncake-transfer-engine-cuda13`,
   with the EGM store pool).
2. **A serving layer** ([image/](image)) with two parts. First, Dynamo 1.5.0, installed from
   its public PyPI wheels (`ai-dynamo`, `ai-dynamo-runtime`) into the image's Python and
   patched with [image/dynamo/dynamo.patch](image/dynamo/dynamo.patch) for imports that moved
   in vLLM after Dynamo 1.5.0; the recipes run `python -m dynamo.frontend` and
   `python -m dynamo.vllm` from the image. Second, vLLM's Mooncake EGM provider
   ([examples/disaggregated/mooncake_store/egm_provider.py](../disaggregated/mooncake_store/egm_provider.py)),
   copied to `/opt/vr_m31/bin/egm_provider.py`, which the disaggregated recipes start.

The branch's MiniMax-M3.1 commits change Python only (CUDA ops are built just in time or
are CuTe DSL), so [build_image.sh](build_image.sh) starts from the release image, checks that
its `vllm` package is the upstream snapshot (every Python file byte-identical), copies in
this branch's changed files, and adds the layer. With `STOCK=1` it leaves out this branch's
files; that image is the upstream baseline: upstream vLLM at `217c2e30e`, with the same
serving layer.

## Prerequisites

- VR NVL72 nodes under Slurm with Pyxis/enroot, which InferenceX's launcher uses. c8 needs 2
  nodes and each disaggregated point 3 or 4, all in one NVLink domain and with IMEX channels
  in the job: the job's GPUs talk across nodes over NVLink, and the disaggregated points also
  read the EGM pool that way.
- A directory `<IMAGE_DIR>` for images, on storage every node sees, and internet access from
  the compute nodes (public container registries, PyPI, Hugging Face) and from the login
  node (PyPI, GitHub).
- This vLLM checkout, `<VLLM_DIR>`, cloned with its full history (the scripts need commit
  `217c2e30e`) and on storage every node sees: the smoke test mounts it and runs `git` on
  the compute node.
- The checkpoint `MiniMaxAI/MiniMax-M3.1-Flash` at revision `262ae683` (it carries the
  DSpark drafter in `dspark/`), as a directory of real files `<MODEL_DIR>` on storage every
  node sees:
  `hf download MiniMaxAI/MiniMax-M3.1-Flash --revision 262ae6830934f3512211081b8a3f16425b93a239 --local-dir <MODEL_DIR>`.
  A snapshot inside a Hugging Face cache does not work as `<MODEL_DIR>`: its files are links
  into the cache's `blobs/` directory, which do not resolve once the snapshot alone is
  mounted at `/model`.
- A Hugging Face hub cache `<HF_HUB_CACHE>` on storage every node sees, holding the dataset:
  `HF_HUB_CACHE=<HF_HUB_CACHE> hf download --repo-type dataset semianalysisai/cc-traces-weka-062126`.
- A directory `<AIPERF_CACHE_DIR>` for the benchmark client's dataset cache.
- On the login node: `git`, `python3`, `patch`, `rsync`, `uv` and the `hf` command (from
  `huggingface_hub`). `status.sh` also uses Slurm's `sacct`.
- The disaggregated recipes name the nodes' network interface `eth0` (in
  `GLOO_SOCKET_IFNAME`, `NCCL_SOCKET_IFNAME` and `UCX_NET_DEVICES`), and their EGM services
  ask for 352 CPUs per node. If your nodes differ, step 3 sets both: `--net-if`, and the CPU
  count it reads from `sinfo` (or `--cpus-per-node`).

## Step by step

### 1. Build the image from this branch

From the repository root, on a login node:

```bash
SLURM_ACCOUNT=<SLURM_ACCOUNT> SLURM_PARTITION=<SLURM_PARTITION> OUT_DIR=<IMAGE_DIR> \
  bash examples/vr_m31/build_image.sh      # prints IMAGE=vllm-m31-vr-branch-<sha>
```

It stages this branch's `vllm/` changes and the serving layer on the login node (the Dynamo
wheels come from PyPI, checked against PyPI's sha256), then runs one job on a compute node
that pulls the release image, applies them and saves `<IMAGE_DIR>/vllm-m31-vr-branch-<sha>.sqsh`
(a few minutes once the job starts). The script waits for that job. The image records its
sources in `/opt/vr_m31/provenance/BUILD`. Add `STOCK=1` to build the upstream baseline
image `vllm-m31-vr-stock-217c2e3`. Set `JOBID=<job>` to run the build inside a Slurm
allocation you already hold.

vLLM does not promise to keep these per-commit images in its release registry. Keep a copy,
and build from it with `BASE_IMAGE=<IMAGE_DIR>/vllm-release-217c2e3-aarch64-cu135.sqsh`:

```bash
NVIDIA_VISIBLE_DEVICES=void srun -N1 -A <SLURM_ACCOUNT> -p <SLURM_PARTITION> \
  --container-image='public.ecr.aws#q9t5s3a7/vllm-release-repo:217c2e30eac02c272966b9606c5f3368fd4d08a2-aarch64-cu135' \
  --container-env=NVIDIA_VISIBLE_DEVICES --no-container-mount-home \
  --container-save=<IMAGE_DIR>/vllm-release-217c2e3-aarch64-cu135.sqsh true
```

If the registry no longer has the image, build it from `docker/Dockerfile` (target
`vllm-openai`) with the `--build-arg` values of the release job above, except `USE_SCCACHE`.
Convert it with `enroot import -o <IMAGE_DIR>/vllm-release-217c2e3-aarch64-cu135.sqsh dockerd://<tag>`
and pass that file as `BASE_IMAGE`. Build it from commit `217c2e30e`. If you build it from
this branch instead, also set `OVERLAY=0`; the script then names the image
`vllm-m31-vr-source-<sha>`, so use that name in the later steps.

### 2. Smoke-test it on one node

```bash
sbatch -N1 --exclusive --gpus-per-node=4 -t 02:00:00 -A <SLURM_ACCOUNT> -p <SLURM_PARTITION> \
  --export=ALL,IMAGE=<IMAGE_DIR>/vllm-m31-vr-branch-<sha>.sqsh,OUT=<SMOKE_DIR> \
  examples/vr_m31/smoke_test.sh
```

Leave out `--gpus-per-node=4` where the nodes define no GPU GRES. For the `STOCK=1` image,
add `TESTS=none` to `--export`: the unit tests need this branch's vLLM.

On a VR GPU, the job imports the MiniMax-M3 model and drafter, the Dynamo frontend and
worker, Mooncake's store and NIXL, prints the versions, and runs the unit tests this branch
adds or changes (they download small public test models). That takes about 45 minutes. On
the image from step 1, the tests end with 2537 passed, 495 skipped and 23 failed, so the job
ends as failed. None of the 23 comes from this branch:

- seven `TestFlashInferDistributionMatch` cases need scipy, and
  `test_multi_connector_mixed_hma_disables_hybrid_kv_cache` needs ray; neither is in the image;
- `test_multi_example_connector_consistency` needs a gated Hugging Face model;
- 14 NVFP4 indexer cases of `tests/kernels/attention/test_minimax_m3.py`
  (`test_nvfp4_indexer_impl_matches_reference`, `test_nvfp4_indexer_decode_cuda_graph_replay`)
  fail the same way on upstream vLLM `217c2e30e`.

Any failure in `$OUT/pytest.log` that is not in this list is new; check it before you go on.

### 3. Set up the InferenceX launcher

Clone the public InferenceX repository at the commit this tutorial was run with; its
`inferencex-e2e` directory is `<INFX_DIR>` below:

```bash
git clone https://github.com/SemiAnalysisAI/InferenceX.git
cd InferenceX && git checkout 129ca31a89430fc3c23199699b737a7b3df957d0
git submodule update --init inferencex-e2e/utils/srt-slurm
cd inferencex-e2e && uv sync --locked
.venv/bin/python <VLLM_DIR>/examples/vr_m31/setup_inferencex.py . \
  --partition <SLURM_PARTITION> --account <SLURM_ACCOUNT> \
  --hf-hub-cache <HF_HUB_CACHE> --aiperf-cache-dir <AIPERF_CACHE_DIR> \
  --image-dir <IMAGE_DIR> --model-dir <MODEL_DIR> --egm-headroom-gib <HEADROOM_GIB>
  # optional: [--mem-clock-mhz <MEM_CLOCK_MHZ>] [--net-if <IFACE>] [--no-gpu-gres] [--segment]
```

[setup_inferencex.py](setup_inferencex.py) installs the six recipes and their configuration
entries from [inferencex/](inferencex), and applies
[inferencex/collect.patch](inferencex/collect.patch) so that the launcher also collects
AgentX results from the job's `logs/agentic` directory. It adds a cluster record
`vrnvl72-local` to `configs/runners.yaml`, with runner names `vrnvl72-local_0` .. `_7` and
the checkpoint as model `MiniMax-M3.1-Flash`, mounted at `/model` (so the drafter is
`/model/dspark`). The record also holds the host memory and CPUs per node that Slurm lets a
job use, from `sinfo` (or `--cpu-dram-mib` and `--cpus-per-node`); InferenceX gives each
worker step its GPUs' share of that memory as `--mem`. Last, it registers the cluster with
InferenceX's multi-node Dynamo launcher (an entry in `infx/launch/drivers/srt/lanes.py`).

Run it again whenever an option changes. Each run rewrites the six recipes and the
`vrnvl72-local` record with the options it is given, so pass all of them every time.

The disaggregated recipes' EGM pools (two per node, up to 562 GiB each) take up to
1,124 GiB of a decode node's host memory, and the workers, their containers and the page
cache need the rest. `--egm-headroom-gib <HEADROOM_GIB>` scales the pools down where a node
would keep less than that beside them, and `--egm-pool-scale <factor>` sets the factor by
hand. Without either option, the script stops if a node's Slurm memory is 1,124 GiB or less;
otherwise it keeps the published pool sizes and leaves the workers only the memory above
1,124 GiB. The script prints how much memory each pool layout takes and leaves per node;
check it before you run a disaggregated point.

The other options:

- `--mem-clock-mhz <MEM_CLOCK_MHZ>` makes the recipes' host check also require that GPU
  memory clock ([Troubleshooting](#troubleshooting)).
- `--net-if <IFACE>` replaces `eth0` wherever the disaggregated recipes name the nodes'
  network interface (`GLOO_SOCKET_IFNAME`, `NCCL_SOCKET_IFNAME`, `UCX_NET_DEVICES`).
- `--no-gpu-gres` is for nodes that define no GPU GRES (jobs are exclusive, so each still
  gets all 4 GPUs), and `--segment` is for a Slurm that needs `--segment` to place a job's
  nodes in one NVLink domain.

Then check that this checkout's vLLM reads every variable the recipes set:

```bash
.venv/bin/python <VLLM_DIR>/examples/vr_m31/check_recipes.py
```

It prints each variable the recipes set with the vLLM file that reads it, and ends with
`0 variable(s) set by the recipes and read by nothing in vllm/`. A line marked `NOT READ` is
a setting the run would silently lack.

### 4. Run the six points

Start this step only after `build_image.sh` has printed `IMAGE=...`. InferenceX's launcher
submits its own Slurm job and ignores `SBATCH_DEPENDENCY`, so a point launched earlier would
not wait for the build; `run_point.py` refuses to launch while the image file is missing. To
make a point wait for another job (a smoke test, say), add the dependency to the point's job
once it is submitted: `scontrol update JobId=<point job> Dependency=afterok:<other job>`
(`status.sh` prints the point's job ID).

```bash
export INFX_DIR=<INFX_DIR> M31VR_WORK=<WORK_DIR>
bash examples/vr_m31/run_pareto.sh vllm-m31-vr-branch-<sha>
bash examples/vr_m31/status.sh          # one line per point
```

Each point is one Slurm job driven by InferenceX's own launcher (`python -m infx.launch run`),
which [run_point.py](run_point.py) starts with the environment variables that InferenceX's
GitHub Actions benchmark workflow would set. The six points together ask for 14 nodes. To
run one point alone:
`python3 examples/vr_m31/run_point.py agg-tp4-c14 --image vllm-m31-vr-branch-<sha> --runner <N>`,
with a runner index `<N>` that no running point uses (`run_pareto.sh` uses 0 to 5). A job
starts the servers (about 15 minutes for an aggregated point), then the client warms up and
measures for 60 minutes; the c14 job took 1 h 23 min. A point's result is
`$M31VR_WORK/runs/<run>/<result name>_conc<N>.json`; server logs are in that run directory's
`LOGS/`.

**Keep the launchers alive.** `run_point.py` starts each launcher as a background process on
the login node. The launcher submits the job, follows it, and copies the results into the
run directory when the job ends. It survives logout, but not a reboot of the login node: if
it dies, the Slurm job (named `inferencex-vrnvl72-local_<N>`) keeps running or stays queued,
and nobody collects its results. Run `status.sh` on the login node where you launched the
points; for a launcher on another host it shows `check on <host>`. `NO-COLLECTOR` means that
the launcher has exited while its job is still pending or running: cancel the job
(`scancel <job>`) and launch the point again.

Submitting needs an interactive login, and cluster maintenance often reboots the login nodes
too. Plan the full run (14 nodes for about 1.5 hours) for a time with no maintenance
scheduled (`scontrol show reservation`).

For the upstream baseline, run the six points again with the stock image once the first
series has finished (both series use runners 0 to 5):

```bash
bash examples/vr_m31/run_pareto.sh vllm-m31-vr-stock-217c2e3
```

`run_pareto.sh` tags a series `stock` when the image name contains `-stock-` (otherwise
`branch`), and `summarize.py` names each series by its tag. Upstream vLLM ignores the
settings that only this branch reads (`branch_env` in
[inferencex/recipe_changes.json](inferencex/recipe_changes.json)), so a stock run of a
disaggregated recipe runs the same recipe without those features.

### 5. Check accuracy

Run InferenceX's two evals as eval-only jobs on an aggregated deployment (one node for
`agg-tp4-c14`; any point works). The evals verify draft tokens normally instead of using the
synthetic acceptance, so the scores reflect the model's own output:

```bash
# GSM8K (lm-eval, 1,319 questions)
python3 examples/vr_m31/run_point.py agg-tp4-c14 --eval gsm8k --image vllm-m31-vr-branch-<sha> --runner 6
# MiniMax's tool-call suite (minimax-vendor, minimax_m3_full: 102 provider cases)
python3 examples/vr_m31/run_point.py agg-tp4-c14 --eval toolcall --image vllm-m31-vr-branch-<sha> --runner 7
```

Scores are in each run directory's `results_*.json`. From that directory,
`$INFX_DIR/.venv/bin/python -m infx.evals.validate_scores --results-glob 'results_*.json'
--meta-env meta_env.json` applies InferenceX's thresholds: 0.90 for GSM8K; the tool-call
suite is diagnostic (threshold 0), but a request the server rejects fails it.

### 6. Compare with InferenceX

```bash
python3 examples/vr_m31/summarize.py $M31VR_WORK/runs --plot pareto.png   # table vs inferencex_vr_targets.json
```

## How the recipes differ from the published ones

This tutorial's recipes for the published InferenceX VR NVL72 points keep every setting
that vLLM (this branch or upstream), Dynamo, NIXL, UCX, NCCL or Mooncake reads, and change
only what follows. Settings of components that this branch does not include are described by
what the component did. [inferencex/recipe_changes.json](inferencex/recipe_changes.json) has
the same list in structured form.

| What | Points (roles) | Change | Why |
| --- | --- | --- | --- |
| Low-latency decode path: `--hf-overrides`, `--additional-config` and two environment variables | c8, c10, c14 | removed | they selected and configured the published image's low-latency decode path, which this branch does not include; the model runs as `MiniMaxM3SparseForConditionalGeneration` from its `config.json` |
| Low-bit all-reduce for prefill: three environment variables | c10 | removed | they switched on and configured the published image's low-bit all-reduce, which this branch does not include |
| MegaMoE decode experts: the `--kernel-config` `moe_backend` value and four environment variables | c126, c640 (decode) | `moe_backend: deep_gemm_mega_moe`; the variables removed | the published decode ran MegaMoE experts that this branch does not include; vLLM's DeepGEMM MegaMoE runs instead |
| Replacement MegaMoE decode kernels: four environment variables | c240 (decode) | removed | they replaced the MegaMoE decode kernels with ones that this branch does not include; decode keeps `deep_gemm_mega_moe` |
| A separate MegaMoE kernel build for prefill: three environment variables | c126, c640 (prefill) | removed | this branch does not include it; vLLM's vendored DeepGEMM runs instead |
| A MegaMoE prefill kernel for large batches: two environment variables | c126, c640 (prefill) | removed | this branch does not include it |
| The shared expert on a side partition of the GPU: one environment variable | c126, c640 (both roles) | removed | it works only with the published image's MegaMoE kernels; vLLM's DeepGEMM MegaMoE fuses the shared expert |
| NVFP4 pre-quantization for the FlashInfer all-to-all: one environment variable | c240 (prefill) | removed | it needs a FlashInfer all-to-all (`MoeAlltoAll`) that the image's FlashInfer 0.7.6 no longer has, and this branch does not carry it |
| The published image's own FlashInfer build: one environment variable | c8, c10, c14, c240 | removed | the image runs the public FlashInfer 0.7.6 |
| A switch that reserved the MiniMax-M3 prefill workspace during memory profiling | c126, c640 (both roles) | removed | upstream vLLM now does this itself, with no switch ([vllm#64856](https://github.com/vllm-project/vllm/pull/64856)) |
| 34 settings of other features of the published image | all six | removed | nothing in vLLM reads them: scheduling, a fused draft sampler, decode and engine-step paths, data-parallel load balancing, NIXL transfer posting, KV-event and lease handling, CPU pinning, GC tuning, logging, an ahead-of-time compile switch and a checkpoint page-cache drop. The MultiConnector KV-event drain is unconditional on this branch. c126 keeps its `drop-ckpt-cache` service, which drops the checkpoint's page cache; c640 has no such service |
| Settings this branch reads under its own names: `VLLM_KV_CONTIG_ALLOC` (c126, c240, c640), `VLLM_KV_CONTIG_POOL` (c126, c640); `VLLM_SHORT_PREFILL_SLOT`, `VLLM_SHORT_PREFILL_SLOT_MAX_LOOKUPS`, `VLLM_SHORT_PREFILL_SLOT_RECHECK_JITTER`, `VLLM_MOONCAKE_STORE_EGM_COALESCE`, `VLLM_MOONCAKE_STORE_EGM_COALESCE_VERIFY` (c126, c240, c640 prefill); `VLLM_MOONCAKE_STORE_FAST_LOOKUP` (c240 prefill); `VLLM_MINIMAX_M3_SCORER_ONE_WAVE` (c10, c14); `VLLM_MINIMAX_M3_DEP_FUSED_NORM`, `VLLM_MINIMAX_M3_DEP_TOPK_PDL`, `VLLM_MINIMAX_M3_DEP_QKV_PDL_PREFETCH` (c126, c640, both roles); `VLLM_MINIMAX_M3_DEP_QKV_PDL_OVER_CUBLASLT` (c126, c640 decode) | as listed | renamed | the published image read the same settings under its own names; same values |
| `VLLM_NVFP4_MOE_STATIC_FC2_SCALE=1` (mode Q of the locality-domain NVFP4 MoE, under this branch's name) | c10, c14, c240 (prefill) | commented out | mode Q needs a FlashInfer whose TRT-LLM NVFP4 MoE ops take `per_token_scale_gemm2`, and 0.7.6's do not. Unlike the rest of the locality-domain MoE, it does not fall back on 0.7.6: vLLM stops at startup with an error. Uncomment it with such a FlashInfer |
| The same setting in c240's decode role | c240 (decode) | removed | c240's decode runs vLLM's DeepGEMM MegaMoE, which always quantizes the FC2 input with the checkpoint's fixed scale; only the FlashInfer TRT-LLM NVFP4 MoE reads the setting, so it cannot engage there |
| EGM provider services (`egm-p-s0` .. `egm-d-s1`) | c126, c240, c640 | `python3 -u /opt/vr_m31/bin/egm_provider.py --hostname {node_ip} --master {infra_ip}:{master_port} --size-gib N --numa-nodes S`, with the same N (scaled when you pass `--egm-headroom-gib` or `--egm-pool-scale`), S and `CUDA_VISIBLE_DEVICES` | vLLM's Mooncake EGM provider example in place of the published image's provider. It does not drop the page cache before it pins the pool ([Troubleshooting](#troubleshooting)) |
| `disable-hybrid-kv-cache-manager: true` | c126, c240, c640 (both roles) | removed | the drafter-KV pool (next row) needs the hybrid KV cache manager |
| The published image's drafter-KV store layout: five environment variables per prefill role, one or two per decode role | c126, c240, c640 | removed; `VLLM_DRAFT_KV_POOL=1` and `VLLM_DFLASH_DRAFT_KV_TAIL=1` added (both roles) | this branch has one design for the drafter's KV cache: its own block pool under the hybrid KV cache manager, whose store hits and loads cover only the window before the end of each request ([Known gaps](#known-gaps-to-the-published-points)) |
| `VLLM_MEGAMOE_NVFP4_ROW_STAGING=1` | c126, c640 (both roles), c240 (decode) | added | on this branch, the row-block kernel that stages the NVFP4 MegaMoE inputs is opt-in; the published image used it by default |
| `UCX_MODULE_DIR` | c8, c126, c240, c640 | set to `/usr/local/lib/python3.14/dist-packages/nixl_cu13.libs/ucx` | where NIXL's bundled UCX is in the release image, whose Python is 3.14 |
| Memory clock check (`host_setup` commands and teardown) | all six | every GPU must report the same memory clock, and the value of `setup_inferencex.py --mem-clock-mhz` if given | the right memory clock depends on the platform, so the tutorial fixes none. The check does not set clocks; it fails the job if the GPUs report different memory clocks (or not the one you passed) |
| Mooncake store `cache_prefix` | c126, c640 (both roles) | `m31-vr-c126`, `m31-vr-c640` | a name for the store's keys only; the store lives for one job, so the name has no other effect |

The configuration entries ([inferencex/minimaxm31flash-vrnvl72.yaml](inferencex/minimaxm31flash-vrnvl72.yaml))
keep the published points' deployments, concurrencies, recipes, router and KV offload
settings. They follow InferenceX `129ca31a`'s schema, which is newer than the one they were
written for: each role declares `gpus-per-worker` (its TP), the aggregated entries drop
`num-nodes` (InferenceX derives it), and the disaggregated entries drop
`dram-utilization: 1.0` (no longer a field). Each run passes its own image (`--image`), and
the runner is the cluster record that step 3 adds.

Everything else in the recipes is as published, including settings this branch reads that
upstream vLLM does not (`branch_env` in recipe_changes.json): contiguous KV allocation, the
prefill short-request slot and fast store lookup, the Mooncake store's EGM copy coalescing,
the drafter-KV pool and its window before the request end, the MegaMoE row staging, the DEP
kernel switches (`VLLM_MINIMAX_M3_DEP_*`), the MXFP8 cuBLASLt dispatch, the one-wave scorer,
the locality-domain NVFP4 MoE settings (its static FC2 scale is commented out), and the
MiniMax-M3 prefill chunking and indexer score buffer. [check_recipes.py](check_recipes.py)
shows which file of this checkout reads each recipe variable; on this branch, none is unread.

The recipes do not use the Mooncake store's HBM pool (`hbm_pool` in the store connector's
configuration): the store's pool is in EGM, held by the provider services, and the vLLM
ranks mount no segment of their own (`global_segment_size: 0`).

## Known gaps to the published points

The published points ran with parts that this tutorial leaves out or that the image cannot
run. Each gap can cost performance at the points it affects, so expect this branch's numbers
there to be below the published ones:

| Gap | Points | What runs instead |
| --- | --- | --- |
| MegaMoE kernels | c126, c240, c640 decode; c126 and c640 prefill (most of all for large prefill batches) | The published DEP points ran MegaMoE kernels that this branch does not include: other decode experts (c126, c640), replacement decode kernels (c240), and in prefill a separate kernel build, with large batches sent to another kernel. Here vLLM's vendored DeepGEMM MegaMoE (`deep_gemm_mega_moe`) runs throughout. |
| Low-latency decode path | c8, c10, c14 | The published c8, c10 and c14 runs used a low-latency decode path that this branch does not include; here vLLM's MiniMax-M3 model runs as is. |
| Low-bit prefill all-reduce | c10 | The published c10 prefill used a low-bit all-reduce that this branch does not include; vLLM's all-reduce runs. |
| FlashInfer newer than 0.7.6 | c8, c10, c14, c240 (locality-domain NVFP4 MoE); c10, c14, c240 prefill (static FC2 scale); c126, c640 decode (PDL qkv GEMM) | The image's FlashInfer 0.7.6 lacks the TRT-LLM NVFP4 MoE arguments that the locality-domain MoE passes (`per_token_scale_gemm2` among them) and the SM107 MXFP8 GEMM code that the PDL qkv GEMM reuses. On 0.7.6, this branch detects that and falls back to the full-width MoE and the stock GEMM. The static FC2 scale does not fall back (vLLM stops at startup with it), so the recipes carry it commented out. |
| Drafter-KV store layout | c126, c240, c640 | The drafter's KV is its own pool here, so each drafter block is one store object (655,360 bytes); the published image merged these small objects into larger ones. With more, smaller objects, the Mooncake store may fail more allocations as it fills up. This drafter-KV configuration had not been run end to end before this tutorial. |
| All-to-all NVFP4 pre-quantization, post-attention fused norm | c240 prefill (pre-quantization); c126, c640 (norm) | The NVFP4 pre-quantization for the FlashInfer all-to-all is not carried (it needs an all-to-all that FlashInfer 0.7.6 does not have), and the fused post-attention norm, which served only the published image's MegaMoE kernels, is not ported; the stock paths run. The fused pre-attention norm (`VLLM_MINIMAX_M3_DEP_FUSED_NORM`) is on this branch. |
| 34 settings of other features | all six | Scheduling, a fused draft sampler, decode and engine-step paths, data-parallel load balancing, NIXL transfer posting, GC tuning and logging, among others ([table above](#how-the-recipes-differ-from-the-published-ones)). |

## Results

The table compares two series, both measured with this tutorial's scripts on VR NVL72 nodes,
with the published InferenceX points (`inferencex_vr_targets.json`): this branch's image, and
the `STOCK=1` image (upstream vLLM `217c2e30e` with the same serving layer and recipes).
Throughput is tokens per second per GPU (input + output) over all GPUs of the deployment;
interactivity is p90 tokens per second per user. A dash is a point not measured yet.

| Point | GPUs | p90 interactivity: InferenceX | this branch | upstream (stock) | tok/s/GPU: InferenceX | this branch | upstream (stock) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| c8 | 8 | 1,204.8 | - | - | 8,964.9 | - | - |
| c10 | 2 | 806.5 | - | - | 38,498.3 | - | - |
| c14 | 4 | 1,098.9 | - | 50.5 | 22,911.1 | - | 4,245.3 |
| c126 | 10 | 510.2 | - | - | 85,253.0 | - | - |
| c240 | 10 | 429.2 | - | - | 174,997.8 | - | - |
| c640 | 16 | 375.9 | - | - | 254,868.8 | - | - |

Stock c14 in detail: TTFT p50 / p90 was 64.16 / 144.73 s; 522 requests succeeded and 156
(23.0% of 678) failed with `InvalidInferenceResultError` (the response had no content).

Accuracy, as eval-only jobs (real draft verification instead of the synthetic acceptance):

| Eval | Deployment | InferenceX threshold | this branch | upstream (stock) |
| --- | --- | ---: | ---: | ---: |
| GSM8K (lm-eval, 1,319 questions) | c14 | 0.90 | 0.966 strict, 0.965 flexible | 0.963 strict, 0.962 flexible |
| `minimax_m3_full` (102 provider cases) | c14 | 0 (diagnostic) | - | 0.990 (102 of 102 completed) |
| GSM8K | c126 | 0.90 | - | - |
| `minimax_m3_full` | c126 | 0 (diagnostic) | - | - |

Upstream vLLM runs the c14 recipe and passes both evals, but it is far slower, and 23% of the
benchmark's requests came back empty (above). A decode step of 3 requests takes about 80 ms
(acceptance follows the golden 4.04 tokens per step), so a user sees about 50 tokens/s. The
recipe captures CUDA graphs for 1 and 8 tokens only, so such a step (24 tokens) runs without
one on upstream vLLM. With `max-num-seqs: 3` the other conversations queue, which is the
64 s median TTFT.

Where this branch's numbers fall short of the published ones, the
[known gaps](#known-gaps-to-the-published-points) say which missing part applies to the point.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| A job's servers never start: the sweep log repeats `srun: Job ... step creation still disabled, retrying (Requested nodes are busy)` and there is no worker log | The worker steps ask for more memory (`--mem`) than a node has. InferenceX sizes them from the cluster record's `available-cpu-dram-mib`; it must not exceed the node memory Slurm schedules (`sinfo -o %m`). Run `setup_inferencex.py` again (with `--cpu-dram-mib` if `sinfo` is not available); it rewrites the record. |
| `sbatch: error: Invalid generic resource (gres) specification` | The nodes define no GPU GRES. Run `setup_inferencex.py` again with `--no-gpu-gres`. |
| NCCL or MNNVL errors at startup, or EGM pool reads failing across nodes | The job's nodes are not in one NVLink domain, or the job has no IMEX channel. If your Slurm places jobs in NVLink domains with `--segment`, run `setup_inferencex.py` again with `--segment`. |
| NCCL, Gloo or UCX cannot find the network interface `eth0` | Your nodes name it otherwise (`ip -br addr` on a compute node). Run `setup_inferencex.py` again with `--net-if <IFACE>`. |
| `run_point.py` stops with `no image at ...` | The image file does not exist (yet). Wait until `build_image.sh` has printed `IMAGE=...`, or check `--image` against the files in `<IMAGE_DIR>`. |
| `status.sh` shows `NO-COLLECTOR` | The point's launcher has exited (a login-node reboot, say) while its job is still pending or running, so nobody will collect the results. Cancel the job (`scancel <job>`) and launch the point again. |
| A point stays pending with the reason `ReqNodeNotAvail, Reserved for maintenance` | A maintenance reservation begins before the job's 4-hour time limit would end. Check `scontrol show reservation` before you submit. Maintenance often also reboots the login nodes, which stops the launchers ([step 4](#4-run-the-six-points)). |
| An `egm-*` service is OOM-killed (`Detected 1 oom_kill event in StepId=...`) when the workers start | The pinned EGM pools leave too little host memory for the workers and their containers. Run `setup_inferencex.py` again with a larger `--egm-headroom-gib` or a smaller `--egm-pool-scale` (for example, lower it in steps of 0.05). |
| An `egm-*` service fails with `CUDA result 2` (out of memory) | The provider pins its pool from free host memory in large blocks, and memory held by the page cache does not count as free. Ask an administrator to drop the node's page cache, or run `setup_inferencex.py` again with a smaller `--egm-pool-scale`, and rerun. |
| `ValueError: Master config entry ... failed validation` from the matrix generator | The InferenceX checkout is not at commit `129ca31a`, whose schema the entries follow. |
| `ERROR: Missing srt-slurm submodule` | Run `git submodule update --init utils/srt-slurm` in `<INFX_DIR>`. |
| `build_image.sh` stops with `the image's vLLM is not this branch's upstream snapshot` | `BASE_IMAGE` is not vLLM's release image of `image/UPSTREAM`. Use the default or a saved copy of it (or, for an image built from this branch, set `OVERLAY=0`). |
| The Mooncake master or the store clients log allocation failures as the store fills (c126, c240, c640) | Each drafter KV block is its own small store object on this branch (see [Known gaps](#known-gaps-to-the-published-points)). A put that fails leaves those blocks out of the store, so later lookups miss them; compare the store hit rate with the stock run of the same point. |
| `Unknown vLLM environment variable detected: ...` | Harmless for variables of other components. For a `VLLM_*` variable, run `check_recipes.py`: a variable this checkout does not read is a setting the run silently lacks. |
| A job's host setup fails after printing the GPUs' memory clocks | The recipes' host check (`host_setup`, run again at teardown) requires every GPU to report the same memory clock (`nvidia-smi --query-gpu=clocks.mem`), and the value given to `setup_inferencex.py --mem-clock-mhz`, if any. Lock all GPUs' memory clocks to one value as your platform's documentation describes; the published points were measured with every GPU at one locked memory clock. |
| Benchmark exits 127: `/infmax-workspace/benchmarks/srt_agentic.sh: No such file or directory` | The launch workspace is mounted into the job as `/infmax-workspace`, and symlinks out of it do not resolve. `run_point.py` copies the launcher tree into each run directory, so launch points with it. |
