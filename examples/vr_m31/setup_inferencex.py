#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Prepare a public InferenceX checkout for this tutorial on a VR NVL72 cluster.

INFX_DIR is the inferencex-e2e directory of a clone of
https://github.com/SemiAnalysisAI/InferenceX at commit 129ca31a (the directory that
holds infx/, configs/ and benchmarks/). The script adds what this tutorial needs
there:

1. The six MiniMax-M3.1-Flash VR NVL72 AgentX recipes and their configuration entries,
   from inferencex/ (benchmarks/multi_node/srt-slurm-recipes/minimaxm31flash/vllm/
   vr200-fp4/agentx/ and configs/nvidia-master.yaml).
2. inferencex/collect.patch: the launcher also collects AgentX results from the job's
   logs/agentic directory.
3. configs/runners.yaml: a cluster record `vrnvl72-local`, with runners
   vrnvl72-local_0 .. _7 (one per concurrent job), whose model entry is MODEL_DIR and
   whose host memory and CPUs are what Slurm schedules on the partition's nodes
   (InferenceX gives each worker step its GPUs' share of the memory as `--mem`).
4. infx/launch/drivers/srt/lanes.py: that cluster's multi-node Dynamo + vLLM lane.

Every run rewrites the six recipes and the `vrnvl72-local` record with the options
given to that run, so pass the same options each time. The configuration entries,
collect.patch and the lane are added once.

With --egm-headroom-gib, the disaggregated recipes' EGM pools are scaled down where a
node would otherwise keep less host memory than that beside them (--egm-pool-scale sets
the factor by hand); the script prints the memory each pool layout leaves per node.
With --mem-clock-mhz, the recipes' host check, which requires the same memory clock on
every GPU, also requires that value. --net-if names the network interface the
disaggregated recipes give NCCL, Gloo and UCX.

Usage:

```
setup_inferencex.py INFX_DIR --partition P --account A --hf-hub-cache DIR
    --aiperf-cache-dir DIR --image-dir DIR [--model-dir DIR]
    [--cpu-dram-mib MIB] [--cpus-per-node N]
    [--egm-headroom-gib GIB | --egm-pool-scale X]
    [--mem-clock-mhz MHZ] [--net-if IFACE] [--no-gpu-gres] [--segment]
```
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

VENDORED = Path(__file__).resolve().parent / "inferencex"
NAME = "vrnvl72-local"
RUNNERS = "configs/runners.yaml"
LANES = "infx/launch/drivers/srt/lanes.py"
MASTER = "configs/nvidia-master.yaml"
CONFIG_PREFIX = "minimaxm31flash-fp4-vrnvl72-dynamo-vllm-agentic-dspark-"
RECIPE_DIR = (
    "benchmarks/multi_node/srt-slurm-recipes/minimaxm31flash/vllm/vr200-fp4/agentx"
)
RECIPES = (
    "agg-tp8-c8.yaml",
    "agg-tp2-c10.yaml",
    "agg-tp4-c14.yaml",
    "disagg-1pdep2-1ddep8-c126.yaml",
    "disagg-1pdep2-1ddep8-c240.yaml",
    "disagg-4pdep2-1ddep8-c640.yaml",
)
# MiniMaxAI/MiniMax-M3.1-Flash at this revision, with its DSpark drafter in dspark/.
MODEL_REVISION = "262ae6830934f3512211081b8a3f16425b93a239"
INFX_COMMIT = "129ca31a89430fc3c23199699b737a7b3df957d0"
# The recipes' EGM pools (two per node, one per NUMA node) take up to 2 x 562 GiB of a
# decode node's host memory; the rest is for the workers, their containers and the page
# cache.
EGM_LARGEST_NODE_POOLS_GIB = 1124
EGM_SIZE_FLAG = "  - --size-gib"
# The line that places a service on the nodes of a role (prefill, decode).
PLACEMENT = "    node: "
# The recipes' host check: every GPU reports the same memory clock, and `want` if set.
MEM_CLOCK_CHECK = "awk -v want= "
# The network interface the disaggregated recipes name, and the variables that name it.
NET_IF = "eth0"
NET_IF_VARS = ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "UCX_NET_DEVICES")
# CPUs per node that the recipes' EGM services ask for.
RECIPE_CPUS_PER_NODE = 352

LABEL = f"  cluster:{NAME}:\n" + "".join(f"    - {NAME}_{i}\n" for i in range(8))
RECORD_HEAD = (
    "  # VR NVL72 cluster for vLLM's examples/vr_m31"
    " (written by setup_inferencex.py).\n"
)
RECORD_TAIL = "          hf-hub-cache: /hf_hub_cache\n"
RECORD = (
    RECORD_HEAD
    + """\
  {name}:
    gpus-per-node: 4
    available-cpu-dram-mib: {cpu_dram_mib}
    arch: aarch64
    models:
      entries:
        MiniMax-M3.1-Flash:
          root: m31-model
          dir: {model_name}
    scheduler: slurm
    slurm:
      partition: {partition}
      account: {account}
      exclusive: true
      cpus-per-task: {cpus_per_node}
      volumes:
        m31-model:
          path: {model_parent}
        hf-hub-cache:
          path: {hf_hub_cache}
        aiperf-cache:
          path: {aiperf_cache_dir}
      squash:
        dir: {image_dir}
        visibility: shared
        import: unchecked
      srt-slurm:
        network-interface: ''
        job-tag: vrnvl72
        preflight: false
        default-time-limit: 04:00:00
        # false when the nodes define no GPU GRES; exclusive jobs get all 4 GPUs anyway.
        gpus-per-node-directive: {gres}
        # true when Slurm needs --segment to keep a job's nodes in one NVLink domain.
        segment-directive: {segment}
        env:
          ENROOT_ROOTFS_WRITABLE: '1'
        volume-mounts:
          aiperf-cache: /aiperf_mmap_cache
"""
    + RECORD_TAIL
)
LANE = f"""\
    ("{NAME}", LaunchPath.SRT_MULTI): SrtLane(
        frameworks=any_of("dynamo-vllm"),
        write_eval_meta=True,
    ),
"""


def insert_after(text: str, anchor, block: str, path: str) -> str:
    """Insert block after the first line for which anchor(line) is true."""
    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if anchor(line.rstrip("\n")):
            return "".join(lines[: i + 1]) + block + "".join(lines[i + 1 :])
    raise SystemExit(f"{path}: found no anchor line; make this edit by hand")


def scale_egm_sizes(text: str, scale: float) -> str:
    """Scale each EGM provider's `--size-gib` value (the line after the flag)."""
    lines = text.splitlines(keepends=True)
    for i in range(1, len(lines)):
        value = lines[i].rstrip("\n")
        if lines[i - 1].rstrip("\n") == EGM_SIZE_FLAG and value.startswith("  - '"):
            gib = int(value[len("  - '") : -1])
            lines[i] = f"  - '{int(gib * scale)}'\n"
    return "".join(lines)


def egm_node_pools(text: str) -> dict[str, int]:
    """GiB of EGM pool per node of each role (prefill, decode) in a recipe: each
    provider's `--size-gib` value, added up by the role of the placement after it."""
    pools: dict[str, int] = {}
    size = None
    lines = text.splitlines()
    for previous, line in zip(lines, lines[1:]):
        if previous == EGM_SIZE_FLAG:
            size = int(line.removeprefix("  - ").strip("'"))
        elif size is not None and line.startswith(PLACEMENT):
            role = line.removeprefix(PLACEMENT).strip()
            pools[role] = pools.get(role, 0) + size
            size = None
    return pools


def set_mem_clock(text: str, mhz: int | None) -> str:
    """Make the recipe's host check also require this GPU memory clock (MHz)."""
    if mhz is None:
        return text
    if MEM_CLOCK_CHECK not in text:
        raise SystemExit("a recipe has no memory clock check to set")
    return text.replace(MEM_CLOCK_CHECK, f"awk -v want={mhz} ")


def set_net_if(text: str, net_if: str) -> str:
    """Name `net_if` wherever the recipe names the nodes' network interface."""
    if net_if == NET_IF:
        return text
    quoted = "'" + net_if.replace("'", "''") + "'"
    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        name, sep, value = line.strip().partition(": ")
        if name in NET_IF_VARS and sep and value == NET_IF:
            lines[i] = line[: line.index(name)] + f"{name}: {quoted}\n"
    return "".join(lines)


def set_cpus(text: str, cpus: int) -> str:
    """Give the recipe's services this many CPUs per node instead of the recipe's."""
    old = f"cpus_per_task: {RECIPE_CPUS_PER_NODE}\n"
    return text.replace(old, f"cpus_per_task: {cpus}\n")


def edit(root: Path, path: str, change) -> None:
    file = root / path
    old = file.read_text() if file.exists() else ""
    new = change(old)
    print(f"{'updated' if new != old else 'unchanged'}: {path}")
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(new)


def apply_patch(root: Path, patch: Path) -> None:
    """Apply a -p1 patch to root unless it is already applied."""
    common = ["patch", "-p1", "-s", "-f", "-d", str(root), "-i", str(patch)]
    if (
        subprocess.run([*common, "-R", "--dry-run"], capture_output=True).returncode
        == 0
    ):
        print(f"unchanged: {patch.name}")
        return
    if subprocess.run(common).returncode != 0:
        raise SystemExit(
            f"{patch.name} does not apply; use InferenceX commit {INFX_COMMIT[:8]}"
        )
    print(f"applied: {patch.name}")


def sinfo_min(partition: str, field: str) -> int | None:
    """The smallest value of an sinfo field (%m memory, %c CPUs) on the partition's
    nodes, or None where sinfo is not available or reports none."""
    if shutil.which("sinfo") is None:
        return None
    out = subprocess.run(
        ["sinfo", "-h", "-p", partition, "-o", field],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    values = [int(v.rstrip("+")) for v in out.split() if v.rstrip("+").isdigit()]
    return min(values) if values else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("infx_dir", type=Path)
    for name in ("partition", "account", "hf-hub-cache", "aiperf-cache-dir"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--image-dir", required=True, help="holds <image>.sqsh files")
    parser.add_argument(
        "--model-dir",
        help="the MiniMax-M3.1-Flash checkpoint as a directory of real files, with its "
        "DSpark drafter in dspark/ (default: its snapshot in the Hugging Face hub "
        "cache, whose links into the cache's blobs/ do not resolve in the containers)",
    )
    parser.add_argument(
        "--cpu-dram-mib",
        type=int,
        help="host memory per node in MiB that Slurm can give a job "
        "(default: the partition's smallest node memory, from sinfo)",
    )
    parser.add_argument(
        "--cpus-per-node",
        type=int,
        help="CPUs per node that Slurm can give a job (default: the partition's "
        "smallest node CPU count, from sinfo, else the recipes' "
        f"{RECIPE_CPUS_PER_NODE})",
    )
    egm = parser.add_mutually_exclusive_group()
    egm.add_argument(
        "--egm-headroom-gib",
        type=float,
        help="host memory (GiB) a node must keep beside the disaggregated recipes' EGM "
        "pools; the pools are scaled down where the node's memory is too small for "
        "that (default: none, the pools as published)",
    )
    egm.add_argument(
        "--egm-pool-scale",
        type=float,
        help="scale the disaggregated recipes' EGM pool sizes by this factor "
        "(default: 1, or what --egm-headroom-gib needs)",
    )
    parser.add_argument(
        "--mem-clock-mhz",
        type=int,
        help="the GPU memory clock (MHz) the recipes' host check requires on every "
        "GPU, besides the same clock on all of them (default: no fixed value)",
    )
    parser.add_argument(
        "--net-if",
        default=NET_IF,
        help="the nodes' network interface for GLOO_SOCKET_IFNAME, NCCL_SOCKET_IFNAME "
        f"and UCX_NET_DEVICES in the disaggregated recipes (default: {NET_IF})",
    )
    parser.add_argument(
        "--no-gpu-gres",
        action="store_true",
        help="the nodes define no GPU GRES: request no GPUs per node",
    )
    parser.add_argument(
        "--segment",
        action="store_true",
        help="pass --segment so that a job's nodes share one NVLink domain",
    )
    args = parser.parse_args()
    root = args.infx_dir.resolve()
    model = Path(
        args.model_dir
        or f"{args.hf_hub_cache}/models--MiniMaxAI--MiniMax-M3.1-Flash/snapshots/"
        f"{MODEL_REVISION}"
    )
    if not (model / "config.json").is_file() or not (model / "dspark").is_dir():
        print(f"warning: {model} has no config.json or no dspark/ (the drafter)")
    elif (model / "config.json").is_symlink():
        print(
            f"warning: {model} holds links (a Hugging Face cache snapshot); they do "
            "not resolve once the directory is mounted at /model. Pass --model-dir "
            "with a directory of real files (hf download ... --local-dir DIR)."
        )

    cpu_dram_mib = args.cpu_dram_mib or sinfo_min(args.partition, "%m")
    if cpu_dram_mib is None:
        raise SystemExit(
            f"no node memory from sinfo for {args.partition}: pass --cpu-dram-mib "
            "(a node's Slurm memory)"
        )
    cpus_per_node = args.cpus_per_node or sinfo_min(args.partition, "%c")
    if cpus_per_node is None:
        cpus_per_node = RECIPE_CPUS_PER_NODE
        print(
            f"note: no CPU count from sinfo for {args.partition}; using the recipes' "
            f"{cpus_per_node} CPUs per node (pass --cpus-per-node to change it)"
        )
    record = RECORD.format(
        name=NAME,
        cpu_dram_mib=cpu_dram_mib,
        cpus_per_node=cpus_per_node,
        model_name=model.name,
        model_parent=model.parent,
        partition=args.partition,
        account=args.account,
        hf_hub_cache=args.hf_hub_cache,
        aiperf_cache_dir=args.aiperf_cache_dir,
        image_dir=args.image_dir,
        gres=str(not args.no_gpu_gres).lower(),
        segment=str(args.segment).lower(),
    )

    def master(text: str) -> str:
        block = (VENDORED / "minimaxm31flash-vrnvl72.yaml").read_text()
        keys = [
            line for line in block.splitlines()
            if line.startswith(CONFIG_PREFIX) and line.endswith(":")
        ]  # fmt: skip
        present = set(text.splitlines())
        if all(k in present for k in keys):
            return text
        return text.rstrip("\n") + "\n\n" + block

    def runners(text: str) -> str:
        if f"\n  cluster:{NAME}:\n" not in text:
            text = insert_after(text, lambda line: line == "labels:", LABEL, RUNNERS)
        if f"\n  {NAME}:\n" not in text:
            return insert_after(text, lambda line: line == "clusters:", record, RUNNERS)
        # Rewrite the record this script wrote earlier, so that new options apply.
        start = text.find(RECORD_HEAD)
        end = text.find(RECORD_TAIL, start) if start >= 0 else -1
        if end < 0:
            raise SystemExit(
                f"{RUNNERS} has a {NAME} record that this script did not write; "
                "delete it and run this again"
            )
        return text[:start] + record + text[end + len(RECORD_TAIL) :]

    def lanes(text: str) -> str:
        if f'("{NAME}", LaunchPath.SRT_MULTI)' in text:
            return text
        return insert_after(
            text,
            lambda line: line.startswith("SRT_LANES: dict[") and line.endswith("] = {"),
            LANE,
            LANES,
        )

    node_gib = cpu_dram_mib / 1024
    scale = args.egm_pool_scale
    if scale is None and args.egm_headroom_gib is not None:
        room = node_gib - args.egm_headroom_gib
        scale = min(1.0, room / EGM_LARGEST_NODE_POOLS_GIB)
    elif scale is None:
        if node_gib <= EGM_LARGEST_NODE_POOLS_GIB:
            raise SystemExit(
                f"the EGM pools (up to {EGM_LARGEST_NODE_POOLS_GIB} GiB on a node) do "
                f"not fit in {node_gib:.0f} GiB: pass --egm-headroom-gib or "
                "--egm-pool-scale"
            )
        scale = 1.0
    if not 0 < scale <= 1:
        raise SystemExit(f"EGM pool scale {scale:.3f} is out of range (0, 1]")
    texts = {
        recipe: scale_egm_sizes((VENDORED / recipe).read_text(), scale)
        for recipe in RECIPES
    }
    print(
        f"EGM pools scaled by {scale:.3f}; per node of {node_gib:.0f} GiB "
        "(Slurm's memory), they take and leave:"
    )
    for recipe, text in texts.items():
        for role, gib in sorted(egm_node_pools(text).items(), reverse=True):
            print(
                f"  {recipe.removesuffix('.yaml')} {role} node: {gib} GiB of pools, "
                f"{node_gib - gib:.0f} GiB left"
            )
    for recipe, text in texts.items():
        text = set_mem_clock(text, args.mem_clock_mhz)
        text = set_net_if(text, args.net_if)
        text = set_cpus(text, cpus_per_node)
        edit(root, f"{RECIPE_DIR}/{recipe}", lambda _, t=text: t)
    edit(root, MASTER, master)
    apply_patch(root, VENDORED / "collect.patch")
    edit(root, RUNNERS, runners)
    edit(root, LANES, lanes)
    try:
        import yaml
    except ImportError:
        return 0
    cluster = yaml.safe_load((root / RUNNERS).read_text())["clusters"].get(NAME, {})
    written = (
        cluster.get("slurm", {}).get("partition"),
        cluster.get("available-cpu-dram-mib"),
        cluster.get("slurm", {}).get("cpus-per-task"),
    )
    if written != (args.partition, cpu_dram_mib, cpus_per_node):
        raise SystemExit(
            f"{RUNNERS}: the {NAME} record has partition, memory and CPUs {written}, "
            f"not {(args.partition, cpu_dram_mib, cpus_per_node)}; fix it by hand"
        )
    master_keys = yaml.safe_load((root / MASTER).read_text())
    entries = sum(k.startswith(CONFIG_PREFIX) for k in master_keys)
    if entries != len(RECIPES):
        raise SystemExit(
            f"{MASTER} has {entries} entries named {CONFIG_PREFIX}*, not "
            f"{len(RECIPES)}; remove the extra ones and run this again"
        )
    for recipe in RECIPES:
        yaml.safe_load((root / RECIPE_DIR / recipe).read_text())
    compile((root / LANES).read_text(), LANES, "exec")
    print(f"checked: {RUNNERS}, {MASTER} and the recipes parse, {LANES} compiles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
