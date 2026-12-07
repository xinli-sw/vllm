# GLM-5.3 NVFP4 on GB300 NVL72: reproduce the Dynamo + vLLM AgentX points

This folder runs the nine GLM-5.3 NVFP4 **GB300 NVL72 (Dynamo + vLLM)** AgentX points of
[InferenceX](https://github.com/xinli-sw/InferenceX/tree/glm53-gb300-dynamo-vllm-agentx) with
the vLLM code on this branch, using only public images and packages. There is nothing to
compile: the image is vLLM's public CUDA 13.5 image of the upstream commit this branch is
based on, with this branch's `vllm/` tree copied over it.

**Status:** all nine points reproduced on 2026-12-07, using an image built as in step 2 from this branch's code. Every point is within 1.3% of the published numbers on throughput and p90 interactivity, and both GSM8K checks match the published scores (see [Results](#results)).

## What runs

The configurations are in InferenceX, branch
[`glm53-gb300-dynamo-vllm-agentx`](https://github.com/xinli-sw/InferenceX/tree/glm53-gb300-dynamo-vllm-agentx),
commit [`403b7fd5`](https://github.com/xinli-sw/InferenceX/commit/403b7fd5f2d9502474176f274fffbc674806ed09):
the configuration entries `glm5.3-fp4-gb300-dynamo-vllm-agentic-mtp-agg` and `-disagg` in
`inferencex-e2e/configs/nvidia-master.yaml`, and their recipes in
`inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/glm5.3/vllm/gb300-fp4/agentx/`
([`agg-variants.yaml`](https://github.com/xinli-sw/InferenceX/blob/glm53-gb300-dynamo-vllm-agentx/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/glm5.3/vllm/gb300-fp4/agentx/agg-variants.yaml),
[`disagg-pp4-variants.yaml`](https://github.com/xinli-sw/InferenceX/blob/glm53-gb300-dynamo-vllm-agentx/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/glm5.3/vllm/gb300-fp4/agentx/disagg-pp4-variants.yaml)).
This folder uses the recipes as they are.

| Point | Recipe | Deployment | GPUs | Nodes |
| --- | --- | --- | ---: | ---: |
| `c1-tp8` | `agg-variants.yaml:override_tp8_c1` | 1 aggregated worker, TP8 over 2 trays | 8 | 2 |
| `c1-tp4` | `agg-variants.yaml:override_tp4_c1` | 1 aggregated worker, TP4 | 4 | 1 |
| `c48` | `disagg-pp4-variants.yaml:override_2p1d_pp4_dp8tp4_c48` | 2 prefill PP4, 1 decode DP8 x TP4 | 40 | 11 |
| `c112` | `disagg-pp4-variants.yaml:override_3p1d_pp4_dp8tp4_c112` | 3 prefill PP4, 1 decode DP8 x TP4 | 44 | 12 |
| `c140` | `disagg-pp4-variants.yaml:override_3p1d_pp4_dp8tp4_c140` | 3 prefill PP4, 1 decode DP8 x TP4 | 44 | 12 |
| `c150` | `disagg-pp4-variants.yaml:override_2p1d_pp4_dp8tp4_c150` | 2 prefill PP4, 1 decode DP8 x TP4 | 40 | 11 |
| `c312` | `disagg-pp4-variants.yaml:override_4p1d_pp4_dp8tp4_c312` | 4 prefill PP4, 1 decode DP8 x TP4 | 48 | 13 |
| `c544` | `disagg-pp4-variants.yaml:override_5p1d_pp4_dp8tp4_c544` | 5 prefill PP4, 1 decode DP8 x TP4 | 52 | 14 |
| `c704` | `disagg-pp4-variants.yaml:override_6p1d_pp4_dep16_c704` | 6 prefill PP4, 1 decode DEP16 | 40 | 11 |

Every point serves `nvidia/GLM-5.3-NVFP4` with an FP8 KV cache and MTP speculative
decoding behind Dynamo's frontend (Dynamo is built from source at commit `92b661bdad` when
the job starts). The two concurrency-1 points run this branch's one-request decode path
(`VLLM_GLM53_C1V`) with 3 draft tokens. The disaggregated points run PP4 prefill workers,
each with a host-memory KV tier (vLLM's `OffloadingConnector`), move KV to the decode
worker over NIXL, and route with Dynamo's KV router; the decode worker spans 4 or 8 nodes
over multi-node NVLink, with 6 draft tokens (DP8 x TP4) or 3 (DEP16). A disaggregated job
takes one more node than its GPUs need, for the frontend and the benchmark client. Each
point is a one-hour AgentX run; throughput runs use InferenceX's synthetic acceptance at the
measured acceptance length, and the GSM8K evals verify the draft tokens for real.

## The image

[Dockerfile](Dockerfile) and [build_image.sh](build_image.sh) make the same image:

1. vLLM's public image of this branch's upstream base,
   `vllm/vllm-openai:cu135-nightly-c2cc003c5b644095cabcd5212d2967546ce344f8` (arm64, CUDA
   13.5, Python 3.14);
2. this branch's `vllm/` tree copied over the installed `vllm` package.

That is the whole difference. This branch changes only Python sources and CUDA sources that
vLLM compiles at run time (CuTe DSL, Triton, NVRTC and FlashInfer's JIT), so the base
image's compiled extensions are the right ones and stay as they are. The image's version
string stays the nightly's (`0.34.1rc1.dev100+gc2cc003c5`).

Why a nightly image and not a numbered release: this branch is based on upstream commit
`c2cc003c5b` (November 25, 2026). The latest release, v0.34.0, is about 1,300 commits older,
and this branch does not apply to it. v0.35.0 will contain this base; until it ships, the
nightly image of the base commit is the released image that matches it exactly.

The published InferenceX numbers ([below](#results)) were measured with
`vllm/vllm-openai:glm53-arm64-cu135-d6f7e54`, an image of the same code built from source.

## Prerequisites

- GB300 NVL72 nodes with 4 GPUs each, under Slurm with Pyxis and enroot. The aggregated
  points need 1 or 2 nodes, the disaggregated points 11 to 14 nodes each, all in one NVLink
  domain, with IMEX channels in the job. Each node needs about 920 GiB of host memory free
  for the job (the prefill workers' KV tier takes 766 GiB).
- For the disaggregated points, RDMA NICs for the KV transfer, one per GPU. `ibv_devices` on
  a compute node lists their names; step 3 takes them.
- The checkpoint [`nvidia/GLM-5.3-NVFP4`](https://huggingface.co/nvidia/GLM-5.3-NVFP4) in
  `<MODEL_PARENT_DIR>/GLM-5.3-NVFP4` (about 433 GB) as real files, not links into a Hugging
  Face cache.
- A Hugging Face cache directory `<HF_HUB_CACHE>` (the AgentX dataset is downloaded there on
  first use) and an aiperf cache directory `<AIPERF_CACHE_DIR>`, both on a file system the
  compute nodes share.
- `<IMAGE_DIR>` for the image (28 GB) on a shared file system.
- On the login node: git, Python 3.10+, [uv](https://docs.astral.sh/uv/), and a checkout of
  this branch (`<VLLM_DIR>`).

## Step by step

### 1. Get this branch

```bash
git clone -b glm-53-gb https://github.com/xinli-sw/vllm.git <VLLM_DIR>
cd <VLLM_DIR>
```

### 2. Build the image

On a Slurm login node:

```bash
bash examples/glm-53-gb300-agentx/build_image.sh --account <SLURM_ACCOUNT> \
  --partition <SLURM_PARTITION> --image-dir <IMAGE_DIR> [--gpus-per-node 4]
```

It pulls the base image, copies `vllm/` of the checkout's `HEAD` into it on a compute node,
saves `<IMAGE_DIR>/glm53-gb300-<sha>.sqsh` and prints `IMAGE=glm53-gb300-<sha>`. Pass
`--gpus-per-node 4` where the partition refuses a job that asks for no GPUs. It takes about
10 minutes.

With docker instead (on an arm64 host, or with buildx), from `<VLLM_DIR>`:

```bash
docker build --platform linux/arm64 -f examples/glm-53-gb300-agentx/Dockerfile \
  -t glm53-gb300:$(git rev-parse --short=10 HEAD) .
```

Then push it where your cluster can pull it, or import it with `enroot import` into
`<IMAGE_DIR>/glm53-gb300-<sha>.sqsh`.

### 3. Set up the InferenceX launcher

```bash
git clone -b glm53-gb300-dynamo-vllm-agentx https://github.com/xinli-sw/InferenceX.git <INFX_CLONE>
cd <INFX_CLONE>
git checkout 403b7fd5f2d9502474176f274fffbc674806ed09
git submodule update --init inferencex-e2e/utils/srt-slurm
cd inferencex-e2e && uv sync --locked
.venv/bin/python <VLLM_DIR>/examples/glm-53-gb300-agentx/setup_inferencex.py . \
  --account <SLURM_ACCOUNT> --partition <SLURM_PARTITION> \
  --model-dir <MODEL_PARENT_DIR> --hf-hub-cache <HF_HUB_CACHE> \
  --aiperf-cache-dir <AIPERF_CACHE_DIR> --image-dir <IMAGE_DIR> \
  --rdma-devices <DEV0>,<DEV1>,<DEV2>,<DEV3>
  # optional: [--no-gpu-gres] [--segment] [--cpu-dram-mib MIB] [--cpus-per-node N]
```

`<INFX_CLONE>/inferencex-e2e` is `<INFX_DIR>` below. [setup_inferencex.py](setup_inferencex.py)
leaves the recipes as they are and adds:

- a cluster record `gb300-local` (runners `gb300-local_0` to `_7`) to `configs/runners.yaml`,
  with your partition, account, directories and RDMA devices, and its multi-node lane;
- the entries `glm5.3-fp4-gb300-dynamo-vllm-agentic-mtp-agg-local` and `-disagg-local` to
  `configs/nvidia-master.yaml`: the published entries on that cluster, with power measurement
  off (the record declares no GPU power exporter, and InferenceX refuses a point that asks
  for power without one; throughput is not affected);

`--no-gpu-gres` is for clusters whose Slurm has no GPU resource, `--segment` for those that
place a job inside one NVLink domain with `--segment`. Host memory and CPUs per node come
from `sinfo` unless you pass them. Run the script again, with all options, whenever one
changes.

### 4. Run the points

```bash
export INFX_DIR=<INFX_DIR> GLM53_WORK=<WORK_DIR>
bash examples/glm-53-gb300-agentx/run_all.sh glm53-gb300-<sha> agg      # c1-tp8, c1-tp4
bash examples/glm-53-gb300-agentx/run_all.sh glm53-gb300-<sha> disagg   # the 7 others
bash examples/glm-53-gb300-agentx/status.sh                             # one line per run
```

`run_all.sh ... all` runs both groups, the aggregated points first. To run one point:

```bash
$INFX_DIR/.venv/bin/python examples/glm-53-gb300-agentx/run_point.py c150 \
  --image glm53-gb300-<sha> --runner 0      # --dry-run prints the launch instead
```

[run_point.py](run_point.py) sets the environment of InferenceX's workflow and starts
InferenceX's launcher (`python -m infx.launch run`) detached on the login node; the launcher
submits the Slurm job, follows it and collects the results into
`$GLM53_WORK/runs/<stamp>-<point>-.../`. Keep the login-node processes alive until the jobs
end (use `tmux` or `screen` if your session may drop); `status.sh` shows `NO-COLLECTOR` for
a run whose launcher died. Each running point takes one runner (0 to 7), so at most eight
run at once. The disaggregated group asks for 84 nodes if all seven run at once; run them a
few at a time with `run_point.py` if your allocation is smaller. An aggregated job takes
about 1.5 hours, a disaggregated one up to about 2.5 hours (loading the checkpoint, building
the decode path's weight packs and capturing CUDA graphs, then the one-hour run); the
cluster record's limit is 4 hours.

### 5. Compare with the published points

```bash
python3 examples/glm-53-gb300-agentx/summarize.py $GLM53_WORK/runs
```

It prints each point next to [inferencex_targets.json](inferencex_targets.json), the
published numbers of [xinli-sw/InferenceX#1](https://github.com/xinli-sw/InferenceX/issues/1).

To check accuracy, add `--eval gsm8k` to `run_point.py`: it runs the point's `_eval` recipe
(the same server, with real verification of the draft tokens) and InferenceX's GSM8K eval.

## Results

Measured on a GB300 NVL72 cluster, one one-hour AgentX run per point, with the recipes of InferenceX
commit [`403b7fd5`](https://github.com/xinli-sw/InferenceX/commit/403b7fd5f2d9502474176f274fffbc674806ed09)
unchanged and GPU power measurement off. "Published" is the run of the same recipes in
[xinli-sw/InferenceX#1](https://github.com/xinli-sw/InferenceX/issues/1), which used the published image
`vllm/vllm-openai:glm53-arm64-cu135-d6f7e54`. The image measured here was built from an earlier
revision of this branch's commit that differs only in comments, docstrings and two error messages.

| Point | Topology | GPUs | p90 interactivity, tok/s/user (published) | Δ | Throughput, tok/s/GPU (published) | Δ | TTFT p50 / p90, s | GSM8K strict (published) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| c1 TP8 | agg, TP8 | 8 | 555.66 (560.44) | −0.9% | 3,634.6 (3,644) | −0.3% | 0.24 / 0.49 | not run |
| c1 TP4 | agg, TP4 | 4 | 412.33 (411.88) | +0.1% | 6,194.0 (6,194) | 0.0% | 0.25 / 0.85 | 0.9757 (0.9757) |
| c48 | 2 prefill + DP8×TP4 decode | 40 | 337.39 (337.63) | −0.1% | 9,148.1 (9,189) | −0.4% | 0.36 / 0.79 | not run |
| c112 | 3 prefill + DP8×TP4 decode | 44 | 326.30 (327.83) | −0.5% | 17,463.2 (17,358) | +0.6% | 0.42 / 1.73 | not run |
| c140 | 3 prefill + DP8×TP4 decode | 44 | 323.13 (323.29) | 0.0% | 21,425.0 (21,430) | 0.0% | 0.44 / 1.62 | not run |
| c150 | 2 prefill + DP8×TP4 decode | 40 | 301.98 (301.94) | 0.0% | 25,470.5 (25,144) | +1.3% | 0.54 / 2.01 | 0.9780 (0.9780) |
| c312 | 4 prefill + DP8×TP4 decode | 48 | 267.13 (266.89) | +0.1% | 44,660.4 (44,632) | +0.1% | 0.68 / 2.52 | not run |
| c544 | 5 prefill + DP8×TP4 decode | 52 | 234.25 (233.85) | +0.2% | 64,441.4 (63,760) | +1.1% | 1.74 / 3.91 | not run |
| c704 | 6 prefill + DEP16 decode | 40 | 154.71 (154.61) | +0.1% | 97,179.3 (96,787) | +0.4% | 1.73 / 3.35 | not run |

- p90 interactivity is 1 / p90 of the full-response inter-token latency (`full_response_intvty.p90`
  in the result JSON). Throughput counts input (including cached) plus output tokens per second over all
  prefill and decode GPUs (`per_gpu.total_tput_tps`). `summarize.py` prints both.
- The only client-side errors were `InvalidInferenceResultError`, on about 1–2% of requests at every point;
  there were no connection or server errors.
- GSM8K is strict exact match over all 1,319 problems, run with `--eval gsm8k` on the `_eval` recipes.
- The nine runs took about 140 node-hours, plus about 5 for the two GSM8K checks. Disaggregated points
  use one extra node for etcd, the Dynamo frontend and the benchmark client.
- One GSM8K startup at c150 failed once on a single decode rank with `CUDA error: unspecified launch failure`
  during kernel warm-up; the retry, and the perf run of the same recipe, started cleanly. If a point hangs at
  startup with this error, cancel and resubmit it.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| The launcher stops with `Missing srt-slurm submodule` | Run `git submodule update --init inferencex-e2e/utils/srt-slurm` in the InferenceX clone. |
| The image build job is refused (`requires a GPU`, or similar) | The partition refuses jobs that ask for no GPUs: pass `--gpus-per-node 4` to `build_image.sh`. |
| InferenceX refuses a point that sets `power: true` | Use the `-local` entries that `setup_inferencex.py` adds (`run_point.py` does); they turn power measurement off. |
| NIXL or NCCL cannot open an RDMA device | Your devices are named otherwise: run `setup_inferencex.py` again with `--rdma-devices`. |
| The model fails to load from `<MODEL_PARENT_DIR>` | The checkpoint must be real files in `GLM-5.3-NVFP4/`, not Hugging Face cache symlinks that point outside the mounted directory. |
| `status.sh` shows `NO-COLLECTOR` | The login-node launcher of that run died; the Slurm job may still finish, but nothing collects its results. Run the point again. |
| `uv sync --locked` fails with `Failed to read from zip file` | uv's cache is on a shared file system that returned truncated archives. Set `UV_CACHE_DIR` to a local disk and run it again. |
