#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Launch one GLM-5.3 NVFP4 GB300 AgentX point through InferenceX's own launcher.

The script sets the environment that InferenceX's multi-node benchmark workflow sets,
with a local runner name, and starts `python -m infx.launch run`. The launcher then
submits the point's Slurm job, follows it and collects its results, as it does in
InferenceX's CI. The point comes from the matrix that `infx.matrix.generate` makes of
the two `-local` configuration entries that setup_inferencex.py adds, so its recipe,
its node count and its settings are InferenceX's.

The launcher runs detached on the host where you start this script. Its log is
<run dir>/launch.log and <run dir>/launch.pid holds HOST:PID. It survives a logout
but not a reboot of that host; if it dies, the job runs on and nobody collects it.

The image must already be a squash file in the image directory of the cluster record
(<IMAGE_DIR>/<IMAGE>.sqsh, which build_image.sh writes): the launcher hands that path
to Pyxis as it is, and its job does not wait for a build.

Power measurement is off: the local cluster record has no GPU power exporter. This
does not change the throughput or latency numbers.

Environment:
  INFX_DIR     the inferencex-e2e directory prepared by setup_inferencex.py, with its
               `uv sync --locked` .venv
  GLM53_WORK   work directory (default: the current directory); it holds matrix.json
               (made on first use) and runs/<stamp>-<point>/, one per launch
  GLM53_IMAGE  default for --image

Usage:

```
run_point.py POINT [--image IMAGE] [--runner N] [--eval gsm8k] [--dry-run]
```

  POINT is c1-tp8, c1-tp4, c48, c112, c140, c150, c312, c544 or c704. Give each job
  that runs at the same time its own --runner (0 to 7). --eval gsm8k runs InferenceX's
  GSM8K eval on the point's deployment instead of the throughput benchmark. --dry-run
  prints the launch command and its environment and launches nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

# The point names of this example and the recipe overrides they run.
POINTS = {
    "c1-tp8": "override_tp8_c1",
    "c1-tp4": "override_tp4_c1",
    "c48": "override_2p1d_pp4_dp8tp4_c48",
    "c112": "override_3p1d_pp4_dp8tp4_c112",
    "c140": "override_3p1d_pp4_dp8tp4_c140",
    "c150": "override_2p1d_pp4_dp8tp4_c150",
    "c312": "override_4p1d_pp4_dp8tp4_c312",
    "c544": "override_5p1d_pp4_dp8tp4_c544",
    "c704": "override_6p1d_pp4_dep16_c704",
}
CONFIG_KEYS = (
    "glm5.3-fp4-gb300-dynamo-vllm-agentic-mtp-agg-local",
    "glm5.3-fp4-gb300-dynamo-vllm-agentic-mtp-disagg-local",
)
CLUSTER = "gb300-local"
# Labels the runs (BENCHMARK_REF, TEST_NAME).
EXAMPLE = "glm-53-gb300-agentx"
EVALS = {"gsm8k": ("lm-eval", "")}


def infx_dir() -> Path:
    """The inferencex-e2e directory from $INFX_DIR."""
    value = os.environ.get("INFX_DIR")
    if not value:
        raise SystemExit("set INFX_DIR to InferenceX's inferencex-e2e directory")
    return Path(value).resolve()


def work_dir() -> Path:
    return Path(os.environ.get("GLM53_WORK", ".")).resolve()


def load_matrix(e2e: Path, python: Path) -> list[dict]:
    """$GLM53_WORK/matrix.json, made from the two -local entries on first use."""
    path = work_dir() / "matrix.json"
    if not path.exists() or path.stat().st_size == 0:
        result = subprocess.run(
            [str(python), "-m", "infx.matrix.generate", "test-config", "--no-evals"]
            + ["--config-files", "configs/nvidia-master.yaml"]
            + ["--config-keys", *CONFIG_KEYS],
            cwd=e2e,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise SystemExit(
                "infx.matrix.generate failed (did setup_inferencex.py run?):\n"
                + result.stderr.strip()
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(result.stdout)
    return json.loads(path.read_text())


def matrix_entry(matrix: list[dict], point: str) -> dict:
    """The throughput entry of a point, found by its recipe override."""
    override = POINTS[point]
    for entry in matrix:
        recipe = entry.get("srt-recipe", "")
        if recipe.split(":")[-1] == override and not entry.get("eval-only"):
            if entry.get("runner") != f"cluster:{CLUSTER}":
                break
            return entry
    raise SystemExit(
        f"no matrix entry for {point} ({override}) on cluster:{CLUSTER}; delete "
        f"{work_dir() / 'matrix.json'} after running setup_inferencex.py"
    )


def image_file(e2e: Path, python: Path, image: str) -> Path:
    """The squash file that the cluster record hands Pyxis for `image`.

    InferenceX names it <squash dir>/<image, with / : @ # as _>.sqsh. The squash
    directory is read with the launcher's Python, which has PyYAML.
    """
    read = (
        "import sys, yaml; record = yaml.safe_load(open(sys.argv[1]))['clusters']"
        "[sys.argv[2]]; print(record['slurm']['squash']['dir'])"
    )
    found = subprocess.run(
        [str(python), "-c", read, str(e2e / "configs/runners.yaml"), CLUSTER],
        capture_output=True,
        text=True,
    )
    if found.returncode != 0:
        raise SystemExit(
            f"cannot read the squash directory of {CLUSTER} from configs/runners.yaml "
            f"(run setup_inferencex.py first):\n{found.stderr.strip()}"
        )
    key = image.translate(str.maketrans("/:@#", "____"))
    return Path(found.stdout.strip()) / f"{key}.sqsh"


def role(entry: dict, name: str) -> dict:
    """The prefill or decode section of an entry, with InferenceX's defaults."""
    section = entry.get(name) or entry.get("worker") or {}
    return {
        "num-worker": 1,
        "tp": 1,
        "pp": 1,
        "dcp-size": 1,
        "pcp-size": 1,
        "ep": 1,
        "dp-attn": False,
        **section,
    }


def workflow_env(
    cfg: dict, image: str, runner: str, run_dir: Path, stamp: str, label: str,
    e2e: Path, python: Path, eval_name: str | None,
) -> dict[str, str]:  # fmt: skip
    """The variables InferenceX's multi-node workflow sets for this point."""
    eval_framework, eval_suite = EVALS.get(eval_name or "", ("", ""))
    eval_only = eval_name is not None
    conc_list = [str(c) for c in cfg["conc"]]
    p, d = role(cfg, "prefill"), role(cfg, "decode")
    offload = cfg.get("kv-offload-backend")
    agentic = cfg["scenario-type"] == "agentic-coding"
    env = {
        # Workflow-level variables.
        "PYTHONPATH": str(e2e),
        "INFERENCEX_E2E_ROOT": str(run_dir),
        "PORT": "8888",
        "INFMAX_CONTAINER_WORKSPACE": "/workspace",
        "ENROOT_IMPORT_TIME_LIMIT": "120",
        "SALLOC_TIME_LIMIT": "480",
        "IS_MULTINODE": "true",
        "RANDOM_RANGE_RATIO": "0.8",
        "EXP_NAME": cfg["exp-name"],
        "RECIPE_FINGERPRINT": cfg.get("recipe-fingerprint", ""),
        "SRT_RECIPE": cfg.get("srt-recipe", ""),
        "EVAL_SRT_RECIPE": cfg.get("eval-srt-recipe", ""),
        "IMAGE": image,
        "THINKING_MODE": "thinking_on",
        "MODEL_PREFIX": cfg["model-prefix"],
        "MODEL": cfg["model"],
        "FRAMEWORK": cfg["framework"],
        "PRECISION": cfg["precision"],
        "ISL": "0" if agentic else str(cfg["isl"]),
        "OSL": "0" if agentic else str(cfg["osl"]),
        "MAX_MODEL_LEN": "0" if agentic else str(cfg["max-model-len"]),
        "CONC_LIST": " ".join(conc_list),
        "SPEC_DECODING": cfg["spec-decoding"],
        "DISAGG": str(cfg["disagg"]).lower(),
        "PREFILL_HARDWARE": str(p.get("hardware", "")),
        "DECODE_HARDWARE": str(d.get("hardware", "")),
        # An eval-only run runs its eval (RUN_EVAL and EVAL_ONLY both true).
        "RUN_EVAL": "true" if eval_only else "false",
        "EVAL_ONLY": "true" if eval_only else "false",
        "EVAL_FRAMEWORK": eval_framework,
        "EVAL_SUITE": eval_suite,
        "EVAL_CONC": conc_list[0] if eval_only else "",
        "EVAL_LIMIT": "",
        # No GPU or CPU power exporter in the local cluster record.
        "POWER": "0",
        "CPU_POWER": "0",
        "REQUIRE_POWER": "0",
        "POWER_PRODUCER_SHA": "",
        "AL_GATE_DATASET": "",
        "SCENARIO_TYPE": cfg["scenario-type"],
        "IS_AGENTIC": "1" if agentic else "0",
        "CONC": conc_list[0] if len(conc_list) == 1 else "",
        "DURATION": str(cfg.get("duration", "3600")),
        "AIPERF_EXPERIMENTAL_FAST": "0",
        "KV_OFFLOADING": cfg.get("kv-offloading", "") if agentic else "",
        "KV_OFFLOAD_BACKEND": offload["name"] if agentic and offload else "",
        "KV_OFFLOAD_BACKEND_METADATA": json.dumps(offload)
        if agentic and offload
        else "",
        "ROUTER_METADATA": json.dumps(cfg["router"]) if cfg.get("router") else "",
        "KV_P2P_TRANSFER": cfg.get("kv-p2p-transfer", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPYCACHEPREFIX": "/tmp/inferencex-pycache",
        "NODE_COUNT": str(cfg["node-count"]),
        "BENCHMARK_REF": f"{EXAMPLE}-example",
        "PR_NUMBER": "",
        "TEST_NAME": f"{EXAMPLE}-{label}",
        "PREFILL_GPUS_PER_WORKER": str(p.get("gpus-per-worker", "")),
        "PREFILL_NUM_WORKERS": str(p["num-worker"]),
        "PREFILL_TP": str(p["tp"]),
        "PREFILL_PP_SIZE": str(p["pp"]),
        "PREFILL_DCP_SIZE": str(p["dcp-size"]),
        "PREFILL_PCP_SIZE": str(p["pcp-size"]),
        "PREFILL_DWDP_SIZE": str(p.get("dwdp-size", 1)),
        "PREFILL_EP": str(p["ep"]),
        "PREFILL_DP_ATTN": str(p["dp-attn"]).lower(),
        "DECODE_GPUS_PER_WORKER": str(d.get("gpus-per-worker", "")),
        "DECODE_NUM_WORKERS": str(d["num-worker"]),
        "DECODE_TP": str(d["tp"]),
        "DECODE_PP_SIZE": str(d["pp"]),
        "DECODE_DCP_SIZE": str(d["dcp-size"]),
        "DECODE_PCP_SIZE": str(d["pcp-size"]),
        "DECODE_EP": str(d["ep"]),
        "DECODE_DP_ATTN": str(d["dp-attn"]).lower(),
        # Step-level variables.
        "PREFILL_ADDITIONAL_SETTINGS": json.dumps(p.get("additional-settings") or []),
        "DECODE_ADDITIONAL_SETTINGS": json.dumps(d.get("additional-settings") or []),
        "RUNNER_NAME": runner,
        "RUNNER_TYPE": cfg["runner"],
        "RUNNER_TEMP": str(run_dir / "tmp"),
        "GITHUB_WORKSPACE": str(run_dir),
        "GITHUB_RUN_ID": stamp.replace("-", ""),
        "GITHUB_RUN_ATTEMPT": "1",
        "INFERENCEX_RESULTS_PYTHON": str(python),
        "INFERENCEX_LAUNCH_PYTHON": str(python),
    }
    dwdp = f"-dwdp{p['dwdp-size']}" if p.get("dwdp-size", 1) > 1 else ""
    env["RESULT_FILENAME_BASE"] = (
        f"{cfg['exp-name']}_{cfg['precision']}_{cfg['framework']}"
        f"_prefill-tp{p['tp']}-pp{p['pp']}-dcp{p['dcp-size']}-pcp{p['pcp-size']}{dwdp}"
        f"-ep{p['ep']}-dp{str(p['dp-attn']).lower()}-nw{p['num-worker']}"
        f"_decode-tp{d['tp']}-pp{d['pp']}-dcp{d['dcp-size']}-pcp{d['pcp-size']}"
        f"-ep{d['ep']}-dp{str(d['dp-attn']).lower()}-nw{d['num-worker']}"
        f"_disagg-{str(cfg['disagg']).lower()}_spec-{cfg['spec-decoding']}"
        f"_conc{'x'.join(conc_list)}_a1_{runner}"
    )
    return env


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("point", choices=list(POINTS))
    parser.add_argument(
        "--image",
        default=os.environ.get("GLM53_IMAGE"),
        help="image name that build_image.sh printed (IMAGE=...); default $GLM53_IMAGE",
    )
    parser.add_argument(
        "--runner",
        type=int,
        default=0,
        choices=range(8),
        metavar="N",
        help=f"runner {CLUSTER}_N (0 to 7); one per job running at the same time",
    )
    parser.add_argument("--eval", choices=sorted(EVALS), help="run this eval instead")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the launch command and environment; launch nothing",
    )
    args = parser.parse_args()
    if not args.image:
        raise SystemExit(
            "pass --image (or set GLM53_IMAGE): the IMAGE=... of build_image.sh"
        )

    e2e = infx_dir()
    python = e2e / ".venv/bin/python"
    if not python.is_file():
        raise SystemExit(f"no {python}: run `uv sync --locked` in {e2e}")
    cfg = matrix_entry(load_matrix(e2e, python), args.point)
    runner = f"{CLUSTER}_{args.runner}"
    squash = image_file(e2e, python, args.image)
    if not squash.is_file():
        message = (
            f"no image at {squash}: wait until build_image.sh has printed "
            f"IMAGE={args.image} (the launched job would not wait for it)"
        )
        if not args.dry_run:
            raise SystemExit(message)
        print(f"warning: {message}", file=sys.stderr)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    label = args.point + (f"-{args.eval}" if args.eval else "")
    run_dir = work_dir() / "runs" / f"{stamp}-{label}"
    env = workflow_env(
        cfg, args.image, runner, run_dir, stamp, label, e2e, python, args.eval
    )
    script = f"""set -eo pipefail
cd {shlex.quote(str(run_dir))}
export RESULT_FILENAME=$({shlex.quote(str(python))} -m infx.results.result_filename)
echo "RESULT_FILENAME=$RESULT_FILENAME"
source benchmarks/runtime_settings.sh
source benchmarks/multi_node/runtime_settings.sh
export IS_MULTINODE=true
{shlex.quote(str(python))} -m infx.launch run
"""
    if args.dry_run:
        print(f"# point {args.point}: {cfg['srt-recipe']}")
        print(
            f"# {cfg['node-count']} nodes, concurrency {cfg['conc'][0]}, "
            f"runner {runner}, image {squash}"
        )
        print(f"# run directory (not created): {run_dir}")
        for name, value in env.items():
            print(f"export {name}={shlex.quote(value)}")
        print(script, end="")
        return 0

    run_dir.mkdir(parents=True)
    (run_dir / "tmp").mkdir()
    # The launcher's workspace is the run directory, and the job mounts it into the
    # containers, so it must be a real copy of INFX_DIR (links out of it do not resolve
    # there). The srt-slurm submodule is only needed on the submit host: link it.
    subprocess.run(
        [
            "rsync",
            "-a",
            "--exclude=.venv/",
            "--exclude=utils/srt-slurm/",
            "--exclude=__pycache__/",
            f"{e2e}/",
            f"{run_dir}/",
        ],
        check=True,
    )
    (run_dir / "utils/srt-slurm").symlink_to(e2e / "utils/srt-slurm")
    (run_dir / "launch.sh").write_text(script)
    point = {**cfg, "image": args.image, "point": args.point, "eval": args.eval}
    (run_dir / "point.json").write_text(json.dumps(point, indent=1))
    with open(run_dir / "launch.log", "w") as log:
        proc = subprocess.Popen(
            ["bash", str(run_dir / "launch.sh")],
            env={**os.environ, **env},
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=run_dir,
        )
    # status.sh can only check the launcher from the host it runs on.
    (run_dir / "launch.pid").write_text(f"{socket.gethostname()}:{proc.pid}")
    print(run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
