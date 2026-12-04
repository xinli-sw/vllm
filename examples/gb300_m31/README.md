# MiniMax-M3.1-Flash on GB300 NVL72: reproduce the InferenceX Dynamo + vLLM AgentX points

This folder runs the six published **GB300 NVL72 (Dynamo vLLM)** MiniMax-M3.1-Flash AgentX
points of [InferenceX](https://inferencex.semianalysis.com) with the vLLM code on this
branch, using only public images and packages. It is the GB300 companion of
[../vr_m31](../vr_m31): the image, the smoke test, the InferenceX checkout and the scripts
that launch, follow and compare the points are that tutorial's, and this one adds what
differs on GB300. Read the VR tutorial's [What runs](../vr_m31/README.md#what-runs) for the
workload and the terms.

**Status:** all six points are measured with this branch. At c4, c18, c260 and c340 it is
within 2.5% of the published numbers. At c590 and c950 it falls short by more than half,
because without the published image's Mooncake build the Mooncake store keeps its pool in
host memory instead of GPU memory. The published image, run with its pool in host memory
too, falls short at c590 by the same amount, and this branch is within 3.5% of it
([Results](#results)).

Unlike the VR points, the published GB300 recipes are public: they are in InferenceX at the
commit this tutorial pins, next to their configuration entries. So this tutorial ships no
recipes. [setup_inferencex.py](setup_inferencex.py) makes one copy of them per series
(below), with the few changes listed in
[How the series' recipes differ](#how-the-series-recipes-differ-from-the-published-ones).

## What runs

| Point | Published recipe | Deployment | Nodes (GPUs) | KV cache | KV from prefill to decode | Host KV cache |
| --- | --- | --- | --- | --- | --- | --- |
| c4 | `agg-cu135-variants.yaml:override_tp8_c4` | 1 aggregated worker, TP8 | 2 (8) | NVFP4 | - | none |
| c18 | `agg-cu135-variants.yaml:override_tp4_c18` | 1 aggregated worker, TP4 | 1 (4) | NVFP4 | - | none |
| c260 | `disagg-cu135-variants.yaml:override_1p1d_dep16_c260` | 1 prefill DEP4, 1 decode DEP16 | 6 (20) | NVFP4 | NIXL | Mooncake store |
| c340 | `disagg-cu135-variants.yaml:override_1p1d_dep16_c340` | 1 prefill DEP4, 1 decode DEP16 | 6 (20) | NVFP4 | NIXL | Mooncake store |
| c590 | `disagg-cu135-variants.yaml:override_2p1d_dep16_c590` | 2 prefill DEP4, 1 decode DEP16 | 7 (24) | NVFP4 | NIXL | Mooncake store |
| c950 | `disagg-cu135-variants.yaml:override_4p1d_dep16_c950` | 4 prefill DEP4, 1 decode DEP16 | 9 (32) | NVFP4 | NIXL | Mooncake store |

The recipes are in InferenceX's
`benchmarks/multi_node/srt-slurm-recipes/minimaxm31flash/vllm/gb300-fp4/agentx/`. Every
point serves MiniMax-M3.1-Flash in FP4 with its DSpark draft model (7 draft tokens per
step) behind Dynamo's frontend and KV router. The aggregated points run the low-batch
decode path (`decode_backend` in `--additional-config`). The disaggregated points run
vLLM's DeepGEMM MegaMoE (`moe_backend: deep_gemm_mega_moe`) in both roles, and the decode
worker spans 4 nodes over multi-node NVLink. A disaggregated job also takes one node for
the frontend and the benchmark client, so it has one node more than its GPUs need. The
recipes install Dynamo 1.6.0.dev20261023 from PyPI when the job starts, and run
vLLM-rs, a gRPC server that vLLM's release image includes, beside each worker.

A **series** is one image with its copy of the recipes:

| Series | Image | Points | Recipes |
| --- | --- | --- | --- |
| `published` | the published image | all six | as published |
| `published_hostmem` | the published image | c260 to c950 | as published, but the Mooncake store keeps its pool in host memory, as on this branch |
| `branch` | this branch's image | all six | changed for this branch and public components |
| `stock` | vLLM's release image of the upstream commit | c18 | changed for upstream vLLM |

The `published` series checks that your cluster and launcher reproduce the published
numbers; `published_hostmem` measures what the Mooncake store's pool costs on its own
([Known gaps](#known-gaps-to-the-published-points)); `branch` is this branch; `stock` is
the upstream baseline. Upstream vLLM cannot run c4 as published, and the disaggregated
points were not run on it ([Results](#results)).

## The images

1. **This branch:** the image of the VR tutorial's
   [step 1](../vr_m31/README.md#1-build-the-image-from-this-branch),
   `vllm-m31-vr-branch-<sha>`: vLLM's aarch64 CUDA 13.5 release image of the upstream
   commit this branch is based on (`217c2e30e`), with this branch's `vllm/` files and a
   serving layer. The GB300 recipes do not use that layer's Dynamo 1.5.0: they install
   their own Dynamo at launch.
2. **The published image:** `vllm/vllm-openai:minimax-m31-flash-arm64-cu135-ddd43a5`
   (digest `sha256:af9226f5a9575088611050e71bf7666d90e4faac41dd8166fb9d63cfa27f88c8`), public
   on Docker Hub. It has vLLM `0.34.0rc1.dev398+g153dc0464` on Python 3.12 with the
   MiniMax-M3.1 GB300 changes that this branch ports, FlashInfer 0.7.4, and Mooncake
   `0.3.13.post1+hbm`, a Mooncake build whose source is not public.
3. **The upstream baseline:** vLLM's release image of `217c2e30e` itself, unchanged
   (`vllm-release-217c2e3-aarch64-cu135`). The VR tutorial saves it to build from it.

## Prerequisites

- GB300 NVL72 nodes with 4 GPUs each under Slurm with Pyxis/enroot. c4 needs 2 nodes and
  the disaggregated points 6 to 9, all in one NVLink domain and with IMEX channels in the
  job.
- For the disaggregated points, RDMA NICs for the KV transfer and the Mooncake store, one
  per GPU. The recipes name them `mlx5_0` to `mlx5_3`; step 3 sets yours.
- Everything else as in the VR tutorial's
  [Prerequisites](../vr_m31/README.md#prerequisites): `<IMAGE_DIR>`, this checkout
  (`<VLLM_DIR>`) with its full history, the checkpoint `<MODEL_DIR>` at revision
  `262ae683`, the dataset in `<HF_HUB_CACHE>`, `<AIPERF_CACHE_DIR>`, and the login-node
  tools. The EGM and network-interface notes there do not apply here.

## Step by step

### 1. Get the three images

Build this branch's image as in the VR tutorial's
[step 1](../vr_m31/README.md#1-build-the-image-from-this-branch); it prints
`IMAGE=vllm-m31-vr-branch-<sha>`. Save the upstream baseline as that step shows
(`<IMAGE_DIR>/vllm-release-217c2e3-aarch64-cu135.sqsh`). Save the published image the same
way:

```bash
NVIDIA_VISIBLE_DEVICES=void srun -N1 -A <SLURM_ACCOUNT> -p <SLURM_PARTITION> \
  --container-image='vllm/vllm-openai@sha256:af9226f5a9575088611050e71bf7666d90e4faac41dd8166fb9d63cfa27f88c8' \
  --container-env=NVIDIA_VISIBLE_DEVICES --no-container-mount-home \
  --container-save=<IMAGE_DIR>/vllm-m31-gb300-published-ddd43a5.sqsh true
```

`run_point.py` looks for these two under these names.

### 2. Smoke-test this branch's image on one node

Run the VR tutorial's [smoke test](../vr_m31/README.md#2-smoke-test-it-on-one-node) on a
GB300 node; the command is the same. On GB300 it also runs the low-batch decode tests
(`tests/models/minimax_m3/nvidia/low_batch_decode/`), which skip on VR, and the 14 NVFP4
indexer cases that fail on VR pass. Expect the job to end as failed with nine failures, all
from the environment: seven `TestFlashInferDistributionMatch` cases (scipy),
`test_multi_connector_mixed_hma_disables_hybrid_kv_cache` (ray) and
`test_multi_example_connector_consistency` (a gated model). It takes about 1 h 20 min.

### 3. Set up the InferenceX launcher

Clone InferenceX at the commit the VR tutorial uses, as in its
[step 3](../vr_m31/README.md#3-set-up-the-inferencex-launcher) (the `git clone` to
`uv sync --locked` lines), then:

```bash
.venv/bin/python <VLLM_DIR>/examples/gb300_m31/setup_inferencex.py . \
  --partition <SLURM_PARTITION> --account <SLURM_ACCOUNT> \
  --hf-hub-cache <HF_HUB_CACHE> --aiperf-cache-dir <AIPERF_CACHE_DIR> \
  --image-dir <IMAGE_DIR> --model-dir <MODEL_DIR>
  # optional: [--rdma-devices <DEV0>,<DEV1>,<DEV2>,<DEV3>] [--no-gpu-gres] [--segment]
```

The script writes one recipe file per series and deployment kind next to the published
ones (`agg-cu135-gb300local-<series>-variants.yaml`,
`disagg-cu135-gb300local-<series>-variants.yaml`), and one configuration entry for each in
`configs/nvidia-master.yaml`, copied from the published entries
(`minimaxm31flash-fp4-gb300-dynamo-vllm-agentic-dspark-cu135-agg` and `-disagg`). Like the
VR setup, it applies [collect.patch](../vr_m31/inferencex/collect.patch), adds a cluster
record `gb300-local` (runners `gb300-local_0` .. `_7`) to `configs/runners.yaml` and
registers it with the multi-node Dynamo launcher. The published recipe files are left as
they are.

Options:

- `--rdma-devices` names the RDMA devices of the GPUs' NICs on a node, in GPU order
  (default `mlx5_0,mlx5_1,mlx5_2,mlx5_3`, as in the recipes). `ibv_devices` on a compute
  node lists them. They go to the cluster record, which the recipes' NCCL, UCX and Mooncake
  settings read, and to the recipes' `NVSHMEM_HCA_PE_MAPPING`.
- The host memory and CPUs per node come from `sinfo`, or from `--cpu-dram-mib` and
  `--cpus-per-node`. The CPU count replaces the recipes' 144 CPUs per task.
- `--no-gpu-gres` and `--segment` are as in the VR setup.

Run it again whenever an option changes, with all options; it rewrites the series' recipes
and the record. Then check that this checkout's vLLM reads every variable the branch's
recipes set:

```bash
.venv/bin/python <VLLM_DIR>/examples/vr_m31/check_recipes.py \
  benchmarks/multi_node/srt-slurm-recipes/minimaxm31flash/vllm/gb300-fp4/agentx/*-gb300local-branch-variants.yaml
```

It ends with `0 variable(s) set by the recipes and read by nothing in vllm/`.

### 4. Run the series

Use a work directory of its own for GB300 (not the VR tutorial's): the launcher's matrix
in it holds the GB300 entries only.

```bash
export INFX_DIR=<INFX_DIR> M31VR_WORK=<GB300_WORK_DIR>
bash examples/gb300_m31/run_series.sh published                     # calibration
bash examples/gb300_m31/run_series.sh branch vllm-m31-vr-branch-<sha>
bash examples/vr_m31/status.sh                                      # one line per point
```

Run one series at a time: each uses runners 0 to 5. After those two, run `stock` (c18) and,
for the disaggregated points, `published_hostmem`. To run one point:
`python3 examples/gb300_m31/run_point.py <series> <point> [--image <image>] --runner <N>`,
for example `run_point.py branch c340 --image vllm-m31-vr-branch-<sha> --runner 0`. A run's
directory is `$M31VR_WORK/runs/<stamp>-<series>-<point>-<recipe>/`.

[run_point.py](run_point.py) is the VR tutorial's launcher with this tutorial's entries,
so the VR tutorial's notes apply as they are: the launcher runs detached on the login node
and must stay alive to collect the results ([Keep the launchers
alive](../vr_m31/README.md#4-run-the-six-points)), and a point refuses to launch while its
image file is missing. An aggregated job took about 1 h 25 min, of which 60 minutes are
the measured window; a disaggregated job takes longer to start. All jobs are within the
4-hour limit of the cluster record.

### 5. Compare with InferenceX

```bash
python3 examples/vr_m31/summarize.py $M31VR_WORK/runs \
  --targets examples/gb300_m31/inferencex_gb300_targets.json \
  --title "MiniMax-M3.1-Flash FP4, GB300 NVL72, Dynamo + vLLM, AgentX" --plot pareto.png
```

`run_point.py <series> <point> --eval gsm8k` (or `toolcall`) runs InferenceX's evals as in
the VR tutorial's [step 5](../vr_m31/README.md#5-check-accuracy); they were not run on
GB300 with this tutorial ([Results](#results) has the GSM8K scores measured otherwise).

## How the series' recipes differ from the published ones

| What | Series (points) | Change | Why |
| --- | --- | --- | --- |
| The recipe's name and its variants' names | all | the series appended | to tell the copies apart in the launcher's logs |
| `cpus-per-task` | all | your nodes' CPUs (step 3) | the recipes ask for 144 |
| `NVSHMEM_HCA_PE_MAPPING` | all (disaggregated) | your RDMA devices (step 3) | the recipes name `mlx5_0` to `mlx5_3` |
| `frontend.worker_selection` | all (disaggregated) | moved to `frontend.router_policy_config.worker_selection` | the recipes were written for an older srt-slurm; the srt-slurm that InferenceX `129ca31a` pins rejects `worker_selection`, and takes the router's whole policy document as `router_policy_config`. The router gets the same document |
| `"decode_backend":"latency_specialized"` | `branch` (c4, c18) | `"decode_backend":"low_batch"` | the published image's low-batch decode is `low_batch` on this branch. Upstream vLLM has a different `latency_specialized` decode ([vllm#66324](https://github.com/vllm-project/vllm/pull/66324)) |
| The same setting | `stock` (c18) | removed | upstream's `latency_specialized` needs FP8 KV and indexer caches, and the recipe uses NVFP4 ones; upstream runs its default decode |
| `VLLM_MOONCAKE_STORE_HBM_POOL` and each `hbm_pool` of the Mooncake store connector | `branch`, `published_hostmem` (c260 to c950) | removed | the store's pool in GPU memory needs the published image's Mooncake build, which is not public; Mooncake 0.3.14 in vLLM's release image cannot mount it. The store then keeps its pool in host memory, in the segments the recipes already set up (`global_segment_size`) |
| `UCX_MODULE_DIR` | `branch` (c260 to c950) | `/usr/local/lib/python3.14/dist-packages/nixl_cu13.libs/ucx` | where NIXL's bundled UCX is in vLLM's release image, whose Python is 3.14 (3.12 in the published image) |
| `VLLM_FLASHINFER_MXFP8_COLD_CHAIN_LAUNCHES` | `branch` (c260, c340) | removed | nothing in this branch reads it: it tuned the published image's choice of FlashInfer MXFP8 GEMM tactics, which FlashInfer 0.7.6 makes itself |

Everything else is as published, including every setting that this branch reads and
upstream vLLM does not. The prefill recipes' DeepGEMM settings (`DG_NVFP4_MOE_BLOCK_M`,
`DG_NVFP4_MOE_DECODE_SHAPED`) are read by the DeepGEMM that vLLM vendors. The
configuration entries are the published ones on the runner `cluster:gb300-local`, with
each series' recipe file; the `stock` entry keeps c18 only, and the `branch` entry records
Mooncake 0.3.14 as the KV offload backend of the disaggregated points.

## Known gaps to the published points

| Gap | Points | What runs instead |
| --- | --- | --- |
| The Mooncake store's pool in GPU memory | c260, c340, c590, c950 | The store keeps its pool in host memory. The `published_hostmem` series measures this change alone, on the published image: about 2% at c340, more than half the throughput at c590 ([Results](#results)). |
| MXFP8 attention output ([vllm-project/MSA#49](https://github.com/vllm-project/MSA/pull/49)) | c260, c340, c590, c950 (both roles) | The MSA kernels that vLLM pins do not have it yet, so `VLLM_MINIMAX_M3_MSA_MXFP8_OUTPUT=1` declines with one warning: attention writes BF16, which is then quantized for `o_proj`. |
| Newer software | all six | vLLM's upstream base is `217c2e30e` instead of `153dc046`, Python 3.14 instead of 3.12, FlashInfer 0.7.6 instead of 0.7.4. This can move numbers either way. |

## Results

Measured with InferenceX's launcher as this tutorial runs it, on GB300 NVL72 nodes, next to the published InferenceX
points ([inferencex_gb300_targets.json](inferencex_gb300_targets.json), 2026-11-25). Throughput
is tokens per second per GPU (input + output) over all GPUs of the deployment; interactivity
is p90 tokens per second per user. "not run" is a point we did not measure.

Throughput (tok/s/GPU):

| Point | GPUs | InferenceX | `published` | `published_hostmem` | `branch` | `stock` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| c4 | 8 | 5,512.7 | 5,649.2 (+2.5%) | - | 5,391.9 (-2.2%) | cannot start |
| c18 | 4 | 34,692.0 | 34,506.6 (-0.5%) | - | 34,808.1 (+0.3%) | 31,578.2 (-9.0%) |
| c260 | 20 | 94,530.1 | not run | not run | 94,123.7 (-0.4%) | - |
| c340 | 20 | 117,040.7 | not run | 114,658.4 (-2.0%) | 114,179.7 (-2.4%) | - |
| c590 | 24 | 164,037.2 | not run | 75,346.3 (-54.1%) | 72,815.2 (-55.6%) | - |
| c950 | 32 | 179,857.2 | not run | not run | 61,209.7 (-66.0%) | - |

p90 interactivity (tok/s/user):

| Point | InferenceX | `published` | `published_hostmem` | `branch` | `stock` |
| --- | ---: | ---: | ---: | ---: | ---: |
| c4 | 813.0 | 798.6 (-1.8%) | - | 827.5 (+1.8%) | cannot start |
| c18 | 581.4 | 578.6 (-0.5%) | - | 580.9 (-0.1%) | 477.2 (-17.9%) |
| c260 | 398.4 | not run | not run | 399.3 (+0.2%) | - |
| c340 | 383.1 | not run | 381.3 (-0.5%) | 383.6 (+0.1%) | - |
| c590 | 322.6 | not run | 356.2 (+10.4%) | 361.5 (+12.1%) | - |
| c950 | 261.8 | not run | not run | 340.4 (+30.0%) | - |

- The published image lands within 2.5% of InferenceX at c4 and c18, so these runs are
  comparable with the published numbers.
- At c260 and c340 this branch is within 2.5% of InferenceX. At c340 it is within 0.6% of
  the published image run with the same host-memory store (`published_hostmem`), so keeping
  the store's pool in host memory costs about 2% there. TTFT p50 / p90 at c340 was 1.56 /
  3.69 s (`published_hostmem`) and 1.50 / 3.66 s (this branch); at c260, 0.85 / 2.04 s.
- At c590 and c950 the host-memory store limits every image. Nearly all reused context then
  comes from the store (about 89% of prefix hits at c590 and 77% at c950, against 2-7% from
  GPU memory), and the servers' input rate levels off at 2.2 to 2.8 million tokens per
  second whether one (c340), two (c590) or four (c950) prefill workers serve it. Requests
  queue at the frontend (about 60 waiting throughout; TTFT p50 25.8 s at c590 and 52.5 s at
  c950), and p90 interactivity is higher than published only because fewer requests run at
  once. The published image with the same store misses c590 by the same amount, and this
  branch is within 3.4% of its throughput and 1.5% of its interactivity. How far a
  host-memory store falls short depends on the network between the nodes, so these two
  points can differ on your cluster. The `published` series, with the pool in GPU memory,
  was not run at the disaggregated points.
- The tutorial's own scripts, run as this README describes, gave this branch 34,694.5
  tok/s/GPU and 584.4 p90 at c18, within 0.6% of the run in the table.
- At c18, this branch is 10.2% ahead of upstream vLLM in throughput and 21.7% in p90
  interactivity, with the same recipe apart from the decode setting. TTFT p50 / p90 was
  1.23 / 8.15 s (published image), 1.15 / 8.11 s (this branch) and 3.30 / 12.68 s
  (upstream).
- At c4, about 99% of the throughput is input tokens, so it follows how many long-context
  requests finish in the window (875 with the published image, 816 with this branch); this
  branch's interactivity is the higher one.
- Every run lost some requests to `InvalidInferenceResultError` (a response without
  content), the same number on every image at a point: 203 at c18, 46 at c4, 2,914 at c260,
  3,789 at c340, 6,554 at c590 and 10,533 at c950. The published image's c18 run also lost
  45 to connection and HTTP errors.
- Upstream vLLM `217c2e30e` cannot start c4 as published: "MiniMax-M3 does not support an
  NVFP4 KV cache with tensor_parallel_size=8 yet" (each rank holds 8 query heads and its
  NVFP4 attention kernels need 16). This branch pads the heads
  (`VLLM_MINIMAX_M3_MSA_PREFILL_PAD_HEADS`, `VLLM_MINIMAX_M3_LOW_BATCH_ATTN_PAD_HEADS`). With
  FP8 caches instead, one of its two nodes failed at worker start with the NUMA-binding race
  in the Troubleshooting table, which this branch and newer upstream vLLM fix.

GSM8K on GB300, measured without this tutorial's launcher: `vllm serve` with the c18
recipe's model settings (this branch with its decode setting and switches, upstream
without), lm-eval with InferenceX's GSM8K task (5-shot, 1,319 questions, temperature 0),
three runs per image. Strict match: this branch 0.961, 0.965, 0.964; upstream vLLM 0.964,
0.961, 0.964.

## Troubleshooting

The VR tutorial's [Troubleshooting](../vr_m31/README.md#troubleshooting) table applies,
except for its EGM and `eth0` rows. On GB300 also:

| Symptom | Cause and fix |
| --- | --- |
| Binding a disaggregated point fails on `frontend.worker_selection` | The point uses a published recipe as is; InferenceX `129ca31a`'s srt-slurm rejects that field. Run the series' points with `run_point.py`, whose recipes move it (step 3). |
| A disaggregated worker fails while it sets up the Mooncake store's HBM pool | A recipe with `hbm_pool` on an image with public Mooncake. Only the `published` series keeps the pool; run this branch as the `branch` series. |
| NCCL, UCX, NVSHMEM or Mooncake cannot open `mlx5_0` | Your RDMA devices are named otherwise. Run `setup_inferencex.py` again with `--rdma-devices`. |
| `uv sync --locked` or the launcher fails with `Failed to read from zip file` | uv's download cache is on a shared file system that returned truncated archives. Set `UV_CACHE_DIR` to a local disk for both the setup and the launcher, then run `uv sync --locked` again. |
| `run_point.py` stops with `matrix.json has no GB300 entries` | `M31VR_WORK` is the VR tutorial's work directory. Use one of its own for GB300. |
| Upstream vLLM: `MiniMax-M3 does not support an NVFP4 KV cache with tensor_parallel_size=8 yet` | Expected at c4 ([Results](#results)); the `stock` series runs c18 only. |
| Upstream vLLM: the `latency_specialized` decode backend asks for an fp8 (E4M3) KV cache and indexer cache | The published aggregated recipe on upstream vLLM. Run upstream as the `stock` series, whose recipe leaves `decode_backend` out. |
| A multi-node worker of upstream vLLM fails at start with `Executable was changed during NUMA binding context` | Upstream `217c2e30e` starts its workers at once under automatic NUMA binding. This branch starts them one by one, and newer upstream vLLM fixes it too ([vllm#69978](https://github.com/vllm-project/vllm/pull/69978)). |
