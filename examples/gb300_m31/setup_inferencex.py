#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Prepare a public InferenceX checkout for this tutorial on a GB300 NVL72 cluster.

INFX_DIR is the inferencex-e2e directory of a clone of
https://github.com/SemiAnalysisAI/InferenceX at commit 129ca31a (the directory that
holds infx/, configs/ and benchmarks/). That commit already has the published GB300
MiniMax-M3.1-Flash AgentX recipes (benchmarks/multi_node/srt-slurm-recipes/
minimaxm31flash/vllm/gb300-fp4/agentx/agg-cu135-variants.yaml and
disagg-cu135-variants.yaml) and their two configuration entries. The script leaves
them as they are and adds, next to them:

1. One recipe file per series and deployment kind
   (`*-gb300local-<series>-variants.yaml`), made from the published ones with the
   changes in SERIES below and this cluster's CPUs per node and RDMA devices.
2. One configuration entry per series and kind (CONFIG_PREFIX + `<key>-agg` or
   `-disagg`) in configs/nvidia-master.yaml, copied from the published entries, on the
   runner `cluster:gb300-local`.
3. examples/vr_m31/inferencex/collect.patch: the launcher also collects AgentX results
   from the job's logs/agentic directory.
4. configs/runners.yaml: a cluster record `gb300-local`, with runners gb300-local_0 ..
   _7 (one per concurrent job), whose model entry is MODEL_DIR and whose host memory
   and CPUs are what Slurm schedules on the partition's nodes.
5. infx/launch/drivers/srt/lanes.py: that cluster's multi-node Dynamo + vLLM lane.

Every run rewrites the series' recipes and the `gb300-local` record with the options
given to that run, so pass the same options each time. The configuration entries,
collect.patch and the lane are added once.

Usage:

```
setup_inferencex.py INFX_DIR --partition P --account A --hf-hub-cache DIR
    --aiperf-cache-dir DIR --image-dir DIR [--model-dir DIR]
    [--cpu-dram-mib MIB] [--cpus-per-node N] [--rdma-devices DEV,DEV,DEV,DEV]
    [--no-gpu-gres] [--segment]
```
"""

from __future__ import annotations

import argparse
import copy
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLLECT_PATCH = HERE.parent / "vr_m31" / "inferencex" / "collect.patch"
NAME = "gb300-local"
RUNNERS = "configs/runners.yaml"
LANES = "infx/launch/drivers/srt/lanes.py"
MASTER = "configs/nvidia-master.yaml"
RECIPE_DIR = (
    "benchmarks/multi_node/srt-slurm-recipes/minimaxm31flash/vllm/gb300-fp4/agentx"
)
INFX_COMMIT = "129ca31a89430fc3c23199699b737a7b3df957d0"
# MiniMaxAI/MiniMax-M3.1-Flash at this revision, with its DSpark drafter in dspark/.
MODEL_REVISION = "262ae6830934f3512211081b8a3f16425b93a239"
# The published entries and recipe files at INFX_COMMIT.
PUBLISHED_KEYS = {
    "agg": "minimaxm31flash-fp4-gb300-dynamo-vllm-agentic-dspark-cu135-agg",
    "disagg": "minimaxm31flash-fp4-gb300-dynamo-vllm-agentic-dspark-cu135-disagg",
}
PUBLISHED_RECIPES = {
    "agg": "agg-cu135-variants.yaml",
    "disagg": "disagg-cu135-variants.yaml",
}
CONFIG_PREFIX = "minimaxm31flash-fp4-gb300local-dynamo-vllm-agentic-dspark-"
# The image the published points ran (public on Docker Hub), and the name of its
# squash file in the image directory.
PUBLISHED_IMAGE = (
    "vllm/vllm-openai:minimax-m31-flash-arm64-cu135-ddd43a5"
    "@sha256:af9226f5a9575088611050e71bf7666d90e4faac41dd8166fb9d63cfa27f88c8"
)
PUBLISHED_SQUASH = "vllm-m31-gb300-published-ddd43a5"
# vLLM's release image of the upstream commit this branch is based on, saved as in
# examples/vr_m31 (step 1); the upstream baseline.
STOCK_SQUASH = "vllm-release-217c2e3-aarch64-cu135"
AGG_POINTS = (4, 18)
DISAGG_POINTS = (260, 340, 590, 950)

# Each series: the key in its configuration entries, the points it runs, its default
# image (None: --image is required), the Python of its image (where NIXL's bundled UCX
# is), and the recipe changes:
#   decode_backend  the aggregated recipes' `decode_backend` (None: removed)
#   host_store      the Mooncake store keeps its pool in host memory, not in an HBM pool
#   drop_env        settings removed because nothing in the image reads them
SERIES: dict[str, dict] = {
    "published": {
        "key": "pub",
        "points": AGG_POINTS + DISAGG_POINTS,
        "image": PUBLISHED_SQUASH,
        "python": "3.12",
        "decode_backend": "latency_specialized",
        "host_store": False,
        "drop_env": (),
    },
    "published_hostmem": {
        "key": "pubhostmem",
        "points": DISAGG_POINTS,
        "image": PUBLISHED_SQUASH,
        "python": "3.12",
        "decode_backend": "latency_specialized",
        "host_store": True,
        "drop_env": (),
    },
    "branch": {
        "key": "branch",
        "points": AGG_POINTS + DISAGG_POINTS,
        "image": None,
        "python": "3.14",
        "decode_backend": "low_batch",
        "host_store": True,
        "drop_env": ("VLLM_FLASHINFER_MXFP8_COLD_CHAIN_LAUNCHES",),
    },
    "stock": {
        "key": "stock",
        "points": (18,),
        "image": STOCK_SQUASH,
        "python": "3.14",
        "decode_backend": None,
        "host_store": True,
        "drop_env": ("VLLM_FLASHINFER_MXFP8_COLD_CHAIN_LAUNCHES",),
    },
}

# The published recipes' RDMA devices (NVSHMEM_HCA_PE_MAPPING) and CPUs per node.
RECIPE_RDMA_DEVICES = ("mlx5_0", "mlx5_1", "mlx5_2", "mlx5_3")
RECIPE_CPUS_PER_NODE = 144
HCA_MAPPING = "NVSHMEM_HCA_PE_MAPPING: "
DECODE_BACKEND = 'additional-config: \'{"decode_backend":"latency_specialized"}\''
HBM_POOL_ENV = "        VLLM_MOONCAKE_STORE_HBM_POOL: '1'\n"
# Each Mooncake store connector's `hbm_pool` setting starts so and ends at the next }.
HBM_POOL_CONFIG = ',"hbm_pool":{'
UCX_MODULE_DIR = (
    "UCX_MODULE_DIR: /usr/local/lib/python3.12/dist-packages/nixl_cu13.libs/ucx"
)

LABEL = f"  cluster:{NAME}:\n" + "".join(f"    - {NAME}_{i}\n" for i in range(8))
RECORD_HEAD = (
    "  # GB300 NVL72 cluster for vLLM's examples/gb300_m31"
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
LANE = f"""\
    ("{NAME}", LaunchPath.SRT_MULTI): SrtLane(
        frameworks=any_of("dynamo-vllm"),
        write_eval_meta=True,
    ),
"""


def recipe_file(series: str, kind: str) -> str:
    """The recipe file of a series for `agg` or `disagg` points."""
    return f"{kind}-cu135-gb300local-{series}-variants.yaml"


def config_keys() -> list[str]:
    """The configuration entries this script adds, one per series and kind."""
    keys = []
    for spec in SERIES.values():
        for kind, points in (("agg", AGG_POINTS), ("disagg", DISAGG_POINTS)):
            if any(p in spec["points"] for p in points):
                keys.append(f"{CONFIG_PREFIX}{spec['key']}-{kind}")
    return keys


def replace_once(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(
            f"{what}: expected one {old!r} in the published recipe; use InferenceX "
            f"commit {INFX_COMMIT[:8]}"
        )
    return text.replace(old, new)


def move_worker_selection(text: str) -> str:
    """Move each `frontend.worker_selection` under `frontend.router_policy_config`.

    The recipes were written for an srt-slurm whose `worker_selection` field became the
    `worker_selection` key of the router's policy document; the srt-slurm that
    InferenceX 129ca31a pins only accepts that document, `router_policy_config`, and
    rejects the old field. Both give the router the same document.
    """
    out: list[str] = []
    inside = False
    moved = 0
    for line in text.splitlines(keepends=True):
        if line.rstrip("\n") == "    worker_selection:":
            out += ["    router_policy_config:\n", "      worker_selection:\n"]
            inside = True
            moved += 1
            continue
        indent = len(line) - len(line.lstrip(" "))
        if inside and line.strip() and indent <= 4:
            inside = False
        out.append("  " + line if inside and line.strip() else line)
    if moved == 0 or "\n    worker_selection:" in "".join(out):
        raise SystemExit("found no frontend.worker_selection to move")
    return "".join(out)


def drop_env(text: str, names: tuple[str, ...]) -> str:
    """Remove each `NAME: value` line of these environment variables."""
    prefixes = tuple(f"{name}: " for name in names)
    lines = text.splitlines(keepends=True)
    return "".join(line for line in lines if not line.lstrip(" ").startswith(prefixes))


def drop_hbm_pool(text: str) -> str:
    """Remove each `hbm_pool` setting from the Mooncake store connectors' JSON."""
    while (start := text.find(HBM_POOL_CONFIG)) >= 0:
        end = text.index("}", start + len(HBM_POOL_CONFIG))
        text = text[:start] + text[end + 1 :]
    return text


def series_recipe(text: str, series: str, kind: str, cpus: int, rdma: list[str]) -> str:
    """A published recipe file, changed for one series and this cluster."""
    spec = SERIES[series]
    # The base name and the variants' names, which start with it.
    name = f"name: {yaml_base_name(text)}"
    text = text.replace(name, f"{name}-{series}")
    text = replace_once(
        text,
        f"cpus-per-task: '{RECIPE_CPUS_PER_NODE}'",
        f"cpus-per-task: '{cpus}'",
        "CPUs per node",
    )
    if kind == "agg":
        if spec["decode_backend"] is None:
            text = replace_once(
                text, f"        {DECODE_BACKEND}\n", "", "decode_backend"
            )
        else:
            backend = DECODE_BACKEND.replace(
                "latency_specialized", spec["decode_backend"]
            )
            text = replace_once(text, DECODE_BACKEND, backend, "decode_backend")
        return drop_env(text, spec["drop_env"])
    published_map = ",".join(f"{dev}:1:1" for dev in RECIPE_RDMA_DEVICES)
    text = replace_once(
        text,
        HCA_MAPPING + published_map,
        HCA_MAPPING + ",".join(f"{dev}:1:1" for dev in rdma),
        "NVSHMEM HCA mapping",
    )
    text = move_worker_selection(text)
    if spec["host_store"]:
        if text.count(HBM_POOL_ENV) != 2:
            raise SystemExit("expected VLLM_MOONCAKE_STORE_HBM_POOL in both roles")
        text = text.replace(HBM_POOL_ENV, "")
        text = drop_hbm_pool(text)
        if "hbm_pool" in text or "HBM_POOL" in text:
            raise SystemExit("an HBM pool setting is left in the recipe")
    if spec["python"] != "3.12":
        if text.count(UCX_MODULE_DIR) != 2:
            raise SystemExit("expected UCX_MODULE_DIR in both roles")
        text = text.replace(
            UCX_MODULE_DIR, UCX_MODULE_DIR.replace("3.12", spec["python"])
        )
    return drop_env(text, spec["drop_env"])


def yaml_base_name(text: str) -> str:
    """The `name` of the recipe file's `base` section."""
    head = "\nbase:\n  name: "
    start = text.find(head)
    if start < 0:
        raise SystemExit("the published recipe has no base name")
    start += len(head)
    return text[start : text.index("\n", start)].strip()


def series_entries(master: dict) -> dict[str, dict]:
    """The configuration entries of every series, copied from the published ones."""
    entries = {}
    for series, spec in SERIES.items():
        for kind, points in (("agg", AGG_POINTS), ("disagg", DISAGG_POINTS)):
            wanted = [p for p in points if p in spec["points"]]
            if not wanted:
                continue
            entry = copy.deepcopy(master[PUBLISHED_KEYS[kind]])
            entry["runner"] = f"cluster:{NAME}"
            for scenario in entry["scenarios"]["agentic-coding"]:
                space = [
                    s for s in scenario["search-space"] if s["conc-list"][0] in wanted
                ]
                for s in space:
                    s["srt-recipe"] = s["srt-recipe"].replace(
                        PUBLISHED_RECIPES[kind], recipe_file(series, kind)
                    )
                    if kind == "disagg" and series == "branch":
                        # The release image's public Mooncake.
                        s["kv-offload-backend"] = {
                            "name": "mooncake",
                            "version": "0.3.14",
                        }
                scenario["search-space"] = space
            entries[f"{CONFIG_PREFIX}{spec['key']}-{kind}"] = entry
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
    parser.add_argument(
        "--rdma-devices",
        default=",".join(RECIPE_RDMA_DEVICES),
        help="the RDMA devices of the GPUs' NICs on a node, in GPU order "
        f"(default: the recipes' {','.join(RECIPE_RDMA_DEVICES)})",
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
    import yaml  # the launcher's Python (INFX_DIR/.venv) has PyYAML

    root = args.infx_dir.resolve()
    rdma = [dev.strip() for dev in args.rdma_devices.split(",") if dev.strip()]
    if len(rdma) != 4:
        raise SystemExit("--rdma-devices takes four devices, one per GPU of a node")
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
        rdma_devices=", ".join(rdma),
        rdma_ports=", ".join(f"{dev}:1" for dev in rdma),
        gres=str(not args.no_gpu_gres).lower(),
        segment=str(args.segment).lower(),
    )

    published = {}
    for kind, recipe in PUBLISHED_RECIPES.items():
        path = root / RECIPE_DIR / recipe
        if not path.is_file():
            raise SystemExit(f"no {path}: use InferenceX commit {INFX_COMMIT[:8]}")
        published[kind] = path.read_text()
    for series, spec in SERIES.items():
        for kind, points in (("agg", AGG_POINTS), ("disagg", DISAGG_POINTS)):
            if any(p in spec["points"] for p in points):
                text = series_recipe(published[kind], series, kind, cpus_per_node, rdma)
                edit(
                    root,
                    f"{RECIPE_DIR}/{recipe_file(series, kind)}",
                    lambda _, t=text: t,
                )

    def master(text: str) -> str:
        entries = yaml.safe_load(text)
        missing = [key for key in PUBLISHED_KEYS.values() if key not in entries]
        if missing:
            raise SystemExit(
                f"{MASTER} has no {missing}; use InferenceX commit {INFX_COMMIT[:8]}"
            )
        new = {
            key: entry
            for key, entry in series_entries(entries).items()
            if key not in entries
        }
        if not new:
            return text
        block = "# MiniMax-M3.1-Flash GB300 series of vLLM's examples/gb300_m31.\n"
        block += yaml.safe_dump(new, sort_keys=False, width=1000)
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

    edit(root, MASTER, master)
    apply_patch(root, COLLECT_PATCH)
    edit(root, RUNNERS, runners)
    edit(root, LANES, lanes)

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
    have = sorted(k for k in entries if k.startswith(CONFIG_PREFIX))
    if have != sorted(config_keys()):
        raise SystemExit(
            f"{MASTER} has the entries {have} named {CONFIG_PREFIX}*, not "
            f"{sorted(config_keys())}; remove them and run this again"
        )
    for series, spec in SERIES.items():
        for kind, points in (("agg", AGG_POINTS), ("disagg", DISAGG_POINTS)):
            if any(p in spec["points"] for p in points):
                yaml.safe_load(
                    (root / RECIPE_DIR / recipe_file(series, kind)).read_text()
                )
    compile((root / LANES).read_text(), LANES, "exec")
    print(f"checked: {RUNNERS}, {MASTER} and the recipes parse, {LANES} compiles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
