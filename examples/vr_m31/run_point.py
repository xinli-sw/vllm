#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Launch one InferenceX multi-node AgentX point the way InferenceX's workflow does.

Sets the environment of InferenceX's multi-node benchmark workflow, with a local
runner name, so that `python -m infx.launch run` binds, submits, follows and collects
the point unchanged. The launcher runs detached on the submit host; its log is
<run dir>/launch.log and <run dir>/launch.pid holds HOST:PID. It survives logout but
not a reboot of that host: if it dies, the job runs on and nobody collects it.

The image must already be a squash file in the cluster record's squash directory
(<IMAGE_DIR>/<image>.sqsh): the launcher hands that path to Pyxis unchecked, and
submits its own Slurm job, which does not wait for a build (SBATCH_DEPENDENCY is not
passed on).

Environment:
  INFX_DIR      InferenceX launcher checkout prepared by setup_inferencex.py, with its
                `uv sync --locked` .venv
  M31VR_WORK    work directory: matrix.json (generated on first use from the six
                MiniMax-M3.1-Flash VR entries of configs/nvidia-master.yaml) and runs/
                (default: cwd)
  RUNNER_PREFIX runner names of the cluster label in configs/runners.yaml
                (default: vrnvl72-local, i.e. vrnvl72-local_0 .. _7)

Usage:

```
run_point.py POINT [--image IMAGE] [--tag TAG] [--runner N] [--eval gsm8k|toolcall]
```

  POINT is a recipe name (agg-tp8-c8, ..., disagg-4pdep2-1ddep8-c640) or an exp-name
  from matrix.json; use one --runner per concurrent job. A point runs its throughput
  benchmark only. --eval runs an eval-only job on the point's deployment instead: GSM8K
  (lm-eval) or MiniMax's tool-call suite (minimax-vendor, minimax_m3_full).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

E2E = Path(os.environ["INFX_DIR"]).resolve()
WORK = Path(os.environ.get("M31VR_WORK", ".")).resolve()
PY = E2E / ".venv/bin/python"
RUNNER_PREFIX = os.environ.get("RUNNER_PREFIX", "vrnvl72-local")
# The tutorial that launches the points: it labels the runs (BENCHMARK_REF, TEST_NAME).
TUTORIAL = "vr_m31"
CONFIG_PREFIX = "minimaxm31flash-fp4-vrnvl72-dynamo-vllm-agentic-dspark-"
POINTS = (
    "tp8-c8",
    "tp2-c10",
    "tp4-c14",
    "1pdep2-1ddep8-c126",
    "1pdep2-1ddep8-c240",
    "4pdep2-1ddep8-c640",
)
EVALS = {"gsm8k": ("lm-eval", ""), "toolcall": ("minimax-vendor", "minimax_m3_full")}


def load_matrix() -> list[dict]:
    """$M31VR_WORK/matrix.json, generated from the master config on first use."""
    path = WORK / "matrix.json"
    if not path.exists() or path.stat().st_size == 0:
        matrix = subprocess.run(
            [str(PY), "-m", "infx.matrix.generate", "test-config", "--no-evals"]
            + ["--config-files", "configs/nvidia-master.yaml"]
            + ["--config-keys", *(CONFIG_PREFIX + p for p in POINTS)],
            cwd=E2E,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        WORK.mkdir(parents=True, exist_ok=True)
        path.write_text(matrix)
    return json.loads(path.read_text())


def matrix_entry(point: str) -> dict:
    """The throughput entry of a recipe name (agg-tp8-c8, ...) or an exp-name."""
    matrix = load_matrix()
    for entry in matrix:
        recipe = Path(entry.get("srt-recipe", "")).stem
        if point in (entry["exp-name"], recipe) and not entry.get("eval-only"):
            return entry
    names = sorted(Path(e.get("srt-recipe", "")).stem for e in matrix)
    raise SystemExit(f"no matrix entry {point!r}; have {names}")


def image_file(cluster: str, image: str) -> Path:
    """The squash file the cluster record hands Pyxis for `image`.

    Read with the launcher's Python, which has PyYAML; InferenceX names the file
    <squash dir>/<image, with / : @ # as _>.sqsh.
    """
    read = (
        "import sys, yaml; record = yaml.safe_load(open(sys.argv[1]))['clusters']"
        "[sys.argv[2]]; print(record['slurm']['squash']['dir'])"
    )
    found = subprocess.run(
        [str(PY), "-c", read, str(E2E / "configs/runners.yaml"), cluster],
        capture_output=True,
        text=True,
    )
    if found.returncode != 0:
        raise SystemExit(
            f"cannot read the squash directory of {cluster} from configs/runners.yaml "
            f"(run setup_inferencex.py first):\n{found.stderr.strip()}"
        )
    key = image.translate(str.maketrans("/:@#", "____"))
    return Path(found.stdout.strip()) / f"{key}.sqsh"


def role(entry: dict, name: str) -> dict:
    """The prefill or decode section; an aggregated entry has one worker for both."""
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("point")
    parser.add_argument("--image", help="override the master config image")
    parser.add_argument(
        "--tag", default="branch", help="run label, part of the run directory"
    )
    parser.add_argument("--eval", choices=sorted(EVALS), help="run this eval instead")
    parser.add_argument(
        "--runner",
        type=int,
        default=0,
        help="runner index N (RUNNER_PREFIX_N); one per concurrent job",
    )
    args = parser.parse_args()
    runner = f"{RUNNER_PREFIX}_{args.runner}"

    cfg = matrix_entry(args.point)
    eval_only = args.eval is not None
    eval_framework, eval_suite = EVALS.get(args.eval, ("", ""))
    image = args.image or cfg["image"]
    squash = image_file(cfg["runner"].removeprefix("cluster:"), image)
    if not squash.is_file():
        raise SystemExit(
            f"no image at {squash}: wait until build_image.sh has printed "
            f"IMAGE={image} (the launched job would not wait for it)"
        )
    stamp = time.strftime("%Y%m%d-%H%M%S")
    label = args.tag + (f"-{args.eval}" if eval_only else "")
    run_dir = WORK / "runs" / f"{stamp}-{label}-{Path(cfg['srt-recipe']).stem}"
    run_dir.mkdir(parents=True)
    conc_list = [str(c) for c in cfg["conc"]]
    p, d = role(cfg, "prefill"), role(cfg, "decode")
    offload = cfg.get("kv-offload-backend")
    agentic = cfg["scenario-type"] == "agentic-coding"

    env = dict(os.environ)
    env.update(
        {
            # workflow-level env
            "PYTHONPATH": str(E2E),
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
            # An eval-only row runs its eval (run-eval and eval-only both true).
            "RUN_EVAL": "true" if eval_only else "false",
            "EVAL_ONLY": "true" if eval_only else "false",
            "EVAL_FRAMEWORK": eval_framework,
            "EVAL_SUITE": eval_suite,
            "EVAL_CONC": conc_list[0] if eval_only else "",
            "EVAL_LIMIT": "",
            "POWER": "1" if cfg.get("power") else "0",
            "CPU_POWER": "1" if cfg.get("cpu-power") else "0",
            "AL_GATE_DATASET": "",
            "REQUIRE_POWER": "0",
            "POWER_PRODUCER_SHA": "",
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
            "BENCHMARK_REF": f"{TUTORIAL}-tutorial",
            "PR_NUMBER": "",
            "TEST_NAME": f"{TUTORIAL}-{label}",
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
            # step-level env
            "PREFILL_ADDITIONAL_SETTINGS": json.dumps(
                p.get("additional-settings") or []
            ),
            "DECODE_ADDITIONAL_SETTINGS": json.dumps(
                d.get("additional-settings") or []
            ),
            "RUNNER_NAME": runner,
            "RUNNER_TYPE": cfg["runner"],
            "RUNNER_TEMP": str(run_dir / "tmp"),
            "GITHUB_WORKSPACE": str(run_dir),
            "GITHUB_RUN_ID": stamp.replace("-", ""),
            "GITHUB_RUN_ATTEMPT": "1",
            "INFERENCEX_RESULTS_PYTHON": str(PY),
            "INFERENCEX_LAUNCH_PYTHON": str(PY),
        }
    )
    (run_dir / "tmp").mkdir()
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
    # The workspace is the launcher tree (INFX_DIR), and the job mounts it at
    # /infmax-workspace, so it must be a real copy (symlinks out of it do not resolve in
    # the containers). The srt-slurm submodule is only cloned on the submit host: link
    # it instead of copying.
    subprocess.run(
        [
            "rsync",
            "-a",
            "--exclude=.venv/",
            "--exclude=utils/srt-slurm/",
            "--exclude=__pycache__/",
            f"{E2E}/",
            f"{run_dir}/",
        ],
        check=True,
    )
    (run_dir / "utils/srt-slurm").symlink_to(E2E / "utils/srt-slurm")

    script = f"""
set -eo pipefail
cd {run_dir}
export RESULT_FILENAME=$({PY} -m infx.results.result_filename)
echo "RESULT_FILENAME=$RESULT_FILENAME"
source benchmarks/runtime_settings.sh
source benchmarks/multi_node/runtime_settings.sh
export IS_MULTINODE=true
{PY} -m infx.launch run
"""
    (run_dir / "launch.sh").write_text(script)
    (run_dir / "point.json").write_text(json.dumps({**cfg, "image": image}, indent=1))
    with open(run_dir / "launch.log", "w") as log:
        proc = subprocess.Popen(
            ["bash", str(run_dir / "launch.sh")],
            env=env,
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
