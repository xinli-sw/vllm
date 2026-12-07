#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Prepare an InferenceX checkout to run the GLM-5.3 NVFP4 GB300 AgentX points here.

INFX_DIR is the inferencex-e2e directory (the one that holds infx/, configs/ and
benchmarks/) of a clone of https://github.com/xinli-sw/InferenceX, branch
glm53-gb300-dynamo-vllm-agentx, at commit 403b7fd5. That commit has the two published
configuration entries (glm5.3-fp4-gb300-dynamo-vllm-agentic-mtp-agg and -disagg) and
their recipes (benchmarks/multi_node/srt-slurm-recipes/glm5.3/vllm/gb300-fp4/agentx/).
The recipes are used as they are. The script adds:

1. configs/runners.yaml: a cluster record `gb300-local` for your Slurm cluster, with
   the runners gb300-local_0 .. _7 (one per concurrent job). It points at your model,
   cache and image directories and names your nodes' RDMA devices; its host memory
   and CPUs are what Slurm gives a job on one node.
2. infx/launch/drivers/srt/lanes.py: the multi-node (srt-slurm) lane of that cluster.
3. configs/nvidia-master.yaml: the entries <published key>-local, copies of the two
   published entries that run on `cluster:gb300-local`, without power measurement
   (the record declares no GPU power exporter, and InferenceX refuses a point that
   asks for power on such a cluster; throughput is not affected).

Every run rewrites the `gb300-local` record with the options given to that run, so
pass the same options each time. The entries and the lane are added once.

Usage:

```
setup_inferencex.py INFX_DIR --account <SLURM_ACCOUNT> --partition <SLURM_PARTITION>
    --model-dir <MODEL_PARENT_DIR> --hf-hub-cache <HF_CACHE_DIR>
    --aiperf-cache-dir <AIPERF_CACHE_DIR> --image-dir <IMAGE_DIR>
    [--rdma-devices D0,D1,D2,D3] [--no-gpu-gres] [--segment]
    [--cpu-dram-mib MIB] [--cpus-per-node N]
```
"""

from __future__ import annotations

import argparse
import copy
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

INFX_COMMIT = "403b7fd5f2d9502474176f274fffbc674806ed09"
NAME = "gb300-local"
RUNNERS = "configs/runners.yaml"
LANES = "infx/launch/drivers/srt/lanes.py"
MASTER = "configs/nvidia-master.yaml"
RECIPE_DIR = "benchmarks/multi_node/srt-slurm-recipes/glm5.3/vllm/gb300-fp4/agentx"
RECIPES = ("agg-variants.yaml", "disagg-pp4-variants.yaml")
PUBLISHED_KEYS = (
    "glm5.3-fp4-gb300-dynamo-vllm-agentic-mtp-agg",
    "glm5.3-fp4-gb300-dynamo-vllm-agentic-mtp-disagg",
)
LOCAL_SUFFIX = "-local"
MODEL_NAME = "GLM-5.3-NVFP4"
# What the published recipes were run with: one NIC per GPU, 144 CPUs per node.
DEFAULT_RDMA_DEVICES = ("mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3")
DEFAULT_CPUS_PER_NODE = 144

LABEL = f"  cluster:{NAME}:\n" + "".join(f"    - {NAME}_{i}\n" for i in range(8))
RECORD_HEAD = (
    "  # GB300 cluster for vLLM's examples/glm-53-gb300-agentx"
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
        {model_name}:
          root: glm-model
          dir: {model_name}
    scheduler: slurm
    slurm:
      partition: {partition}
      account: {account}
      exclusive: true
      cpus-per-task: {cpus_per_node}
      volumes:
        glm-model:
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
        # The RDMA devices of the GPUs' NICs, in GPU order (the recipes'
        # @fabric.rdma-devices and @fabric.rdma-device-ports).
        fabric:
          rdma-devices: [{rdma_devices}]
          rdma-device-ports: [{rdma_ports}]
        job-tag: gb300local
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
# No time_limit here: InferenceX refuses a lane limit that the record's
# default-time-limit would shadow.
LANE = f"""\
    ("{NAME}", LaunchPath.SRT_MULTI): SrtLane(
        write_eval_meta=True,
    ),
"""


def config_keys() -> list[str]:
    """The configuration entries this script adds."""
    return [key + LOCAL_SUFFIX for key in PUBLISHED_KEYS]


def local_entries(master: dict) -> dict[str, dict]:
    """Copies of the published entries on this cluster's runners, without power."""
    entries = {}
    for key in PUBLISHED_KEYS:
        entry = copy.deepcopy(master[key])
        entry["runner"] = f"cluster:{NAME}"
        for scenario in entry["scenarios"].values():
            for group in scenario:
                for point in group["search-space"]:
                    point["power"] = False
        entries[key + LOCAL_SUFFIX] = entry
    return entries


def insert_after(
    text: str, anchor: Callable[[str], bool], block: str, path: str
) -> str:
    """Insert block after the first line for which anchor(line) is true."""
    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if anchor(line.rstrip("\n")):
            return "".join(lines[: i + 1]) + block + "".join(lines[i + 1 :])
    raise SystemExit(f"{path}: found no anchor line; make this edit by hand")


def edit(root: Path, path: str, change: Callable[[str], str]) -> None:
    """Rewrite one file of the checkout with change(old text)."""
    file = root / path
    old = file.read_text()
    new = change(old)
    print(f"{'updated' if new != old else 'unchanged'}: {path}")
    if new != old:
        file.write_text(new)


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
    parser.add_argument("infx_dir", type=Path, help="InferenceX's inferencex-e2e dir")
    parser.add_argument("--account", required=True, help="Slurm account")
    parser.add_argument("--partition", required=True, help="Slurm partition")
    parser.add_argument(
        "--model-dir",
        required=True,
        help=f"the directory that holds {MODEL_NAME}/ (the checkpoint as real files)",
    )
    parser.add_argument(
        "--hf-hub-cache", required=True, help="Hugging Face hub cache (AgentX dataset)"
    )
    parser.add_argument(
        "--aiperf-cache-dir", required=True, help="cache directory of the AgentX client"
    )
    parser.add_argument(
        "--image-dir", required=True, help="holds the <image>.sqsh files"
    )
    parser.add_argument(
        "--rdma-devices",
        default=",".join(DEFAULT_RDMA_DEVICES),
        help="the RDMA devices of the GPUs' NICs on a node, in GPU order "
        f"(default: {','.join(DEFAULT_RDMA_DEVICES)}; see ibv_devices on a node)",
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
        f"smallest node CPU count, from sinfo, else {DEFAULT_CPUS_PER_NODE})",
    )
    args = parser.parse_args()
    import yaml  # InferenceX's .venv has PyYAML

    root = args.infx_dir.resolve()
    for path in (RUNNERS, LANES, MASTER, *(f"{RECIPE_DIR}/{r}" for r in RECIPES)):
        if not (root / path).is_file():
            raise SystemExit(
                f"no {root / path}: INFX_DIR must be the inferencex-e2e directory of "
                f"InferenceX commit {INFX_COMMIT[:8]}"
            )
    rdma = [dev.strip() for dev in args.rdma_devices.split(",") if dev.strip()]
    if len(rdma) != 4:
        raise SystemExit("--rdma-devices takes four devices, one per GPU of a node")
    model = Path(args.model_dir) / MODEL_NAME
    if not (model / "config.json").is_file():
        print(f"warning: no {model}/config.json; is --model-dir the right directory?")
    elif (model / "config.json").is_symlink():
        print(
            f"warning: {model} holds links (a Hugging Face cache snapshot?); links out "
            "of the directory do not resolve in the containers. Use a directory of "
            "real files (hf download ... --local-dir DIR)."
        )

    cpu_dram_mib = args.cpu_dram_mib or sinfo_min(args.partition, "%m")
    if cpu_dram_mib is None:
        raise SystemExit(
            f"no node memory from sinfo for {args.partition}: pass --cpu-dram-mib "
            "(a node's memory as Slurm reports it)"
        )
    cpus_per_node = args.cpus_per_node or sinfo_min(args.partition, "%c")
    if cpus_per_node is None:
        cpus_per_node = DEFAULT_CPUS_PER_NODE
        print(
            f"note: no CPU count from sinfo for {args.partition}; using "
            f"{cpus_per_node} CPUs per node (pass --cpus-per-node to change it)"
        )
    record = RECORD.format(
        name=NAME,
        cpu_dram_mib=cpu_dram_mib,
        cpus_per_node=cpus_per_node,
        model_name=MODEL_NAME,
        model_parent=Path(args.model_dir),
        partition=args.partition,
        account=args.account,
        hf_hub_cache=args.hf_hub_cache,
        aiperf_cache_dir=args.aiperf_cache_dir,
        image_dir=args.image_dir,
        rdma_devices=", ".join(rdma),
        rdma_ports=", ".join(f"{dev}:1" for dev in rdma),
        gres=str(not args.no_gpu_gres).lower(),
        segment=str(args.segment).lower(),
    )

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

    def master(text: str) -> str:
        entries = yaml.safe_load(text)
        missing = [key for key in PUBLISHED_KEYS if key not in entries]
        if missing:
            raise SystemExit(
                f"{MASTER} has no {missing}; use InferenceX commit {INFX_COMMIT[:8]}"
            )
        new = {
            key: entry
            for key, entry in local_entries(entries).items()
            if key not in entries
        }
        if not new:
            return text
        block = (
            "# GLM-5.3 GB300 AgentX entries on a local cluster, written by vLLM's\n"
            "# examples/glm-53-gb300-agentx/setup_inferencex.py.\n"
        )
        block += yaml.safe_dump(new, sort_keys=False, width=1000)
        return text.rstrip("\n") + "\n\n" + block

    edit(root, RUNNERS, runners)
    edit(root, LANES, lanes)
    edit(root, MASTER, master)

    # Check what was written.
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
    entries = yaml.safe_load((root / MASTER).read_text())
    for key in config_keys():
        if entries.get(key, {}).get("runner") != f"cluster:{NAME}":
            raise SystemExit(f"{MASTER}: {key} does not run on cluster:{NAME}")
    for recipe in RECIPES:
        yaml.safe_load((root / RECIPE_DIR / recipe).read_text())
    compile((root / LANES).read_text(), LANES, "exec")
    print(f"checked: {RUNNERS}, {MASTER} and the recipes parse, {LANES} compiles")
    print(f"config keys: {' '.join(config_keys())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
