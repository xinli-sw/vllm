#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare measured GLM-5.3 GB300 AgentX points with the reference numbers.

The script reads the AgentX result of every run that run_point.py launched
(<run dir>/<result name>_conc<N>.json, which InferenceX's launcher copies to the top
of the run directory) and prints one Markdown row per run. Each row shows the p90
interactivity (tok/s/user) and the throughput per GPU (input and output tokens over
all GPUs), each next to the reference value in inferencex_targets.json and the
difference in percent, then TTFT, end-to-end latency and the request counts.

Interactivity is computed the way InferenceX's dashboard plots it for AgentX:
1 / p90 of the full-response inter-token latency (or of the inter-token latency,
for a result without full-response values).

Usage:

```
summarize.py RUNS [RUNS ...] [--targets inferencex_targets.json] [--csv out.csv]
```

RUNS is $GLM53_WORK/runs (every run in it) or one run directory. Runs without a
result (still running, failed, or GSM8K eval runs) are listed below the table.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_dirs(base: Path) -> list[Path]:
    """`base` if it is a run directory (run_point.py writes point.json in each),
    else the run directories in it."""
    if (base / "point.json").is_file():
        return [base]
    return sorted(p for p in base.iterdir() if (p / "point.json").is_file())


def point_name(run: Path, point: dict) -> str:
    """The example's point name (c1-tp8, c48, ...) of a run."""
    if point.get("point"):
        return point["point"]
    return run.name.split("-", 2)[-1]


def p90_interactivity(latency: dict) -> float | None:
    """1 / p90 full-response inter-token latency, else 1 / p90 inter-token latency."""
    for key in ("full_response_intvty", "intvty"):
        value = (latency.get(key) or {}).get("p90")
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
    return None


def load_result(run: Path) -> tuple[dict | None, str]:
    """The run's AgentX result, or None and the reason there is none."""
    files = [
        f
        for f in sorted(run.glob("*_conc[0-9]*.json"))
        if not f.name.startswith(("agg_", "al_gate_"))
    ]
    for f in files:
        data = json.loads(f.read_text())
        if "request_metrics" in data:
            return data, f.name
    return None, "no AgentX result"


def measure(run: Path) -> dict | None:
    """One row of measured values for a run, or None when it has no result."""
    point = json.loads((run / "point.json").read_text())
    data, _ = load_result(run)
    if data is None:
        return None
    metrics = data["request_metrics"]
    lat, tput = metrics["latency"], metrics["throughput"]
    total = data.get("num_requests_total", 0)
    errors = data.get("request_accounting", {}).get("records_error_dropped", 0)
    return {
        "run": run.name,
        "point": point_name(run, point),
        "image": data.get("image", point.get("image", "")),
        "conc": int(data["conc"]),
        "gpus": int(data["num_gpus"]),
        "p90_interactivity": p90_interactivity(lat),
        "tput_per_gpu": tput["per_gpu"]["total_tput_tps"],
        "ttft_p50": lat["ttft"]["p50"],
        "ttft_p90": lat["ttft"]["p90"],
        "e2e_p50": lat["e2el"]["p50"],
        "e2e_p90": lat["e2el"]["p90"],
        "ok": data["num_requests_successful"],
        "total": total,
        "errors": errors,
    }


def pct(measured: float | None, reference: float | None) -> str:
    if measured is None or not reference:
        return "-"
    return f"{100.0 * (measured - reference) / reference:+.1f}%"


def num(value: float | None, fmt: str) -> str:
    return "-" if value is None else format(value, fmt)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument(
        "--targets", type=Path, default=HERE / "inferencex_targets.json"
    )
    parser.add_argument("--csv", type=Path, help="also write the rows to this file")
    args = parser.parse_args()

    reference = json.loads(args.targets.read_text())
    targets = {p["point"]: p for p in reference["points"]}
    order = {name: i for i, name in enumerate(targets)}
    rows, missing = [], []
    whole = any(not (base / "point.json").is_file() for base in args.runs)
    for base in args.runs:
        for run in run_dirs(base):
            row = measure(run)
            if row is None:
                point = json.loads((run / "point.json").read_text())
                kind = "GSM8K eval run" if point.get("eval") else "no AgentX result yet"
                missing.append(f"{run.name}: {kind}")
            else:
                rows.append(row)
    rows.sort(key=lambda r: (order.get(r["point"], len(order)), r["run"]))
    if not rows and not missing:
        raise SystemExit("no runs found (directories with point.json)")

    print(f"Reference: {reference['image']}, {reference['source']}\n")
    print(
        "| Point | GPUs | p90 interactivity (tok/s/user) | reference | diff "
        "| tok/s/GPU | reference | diff | TTFT p50 / p90 (s) "
        "| E2E p50 / p90 (s) | requests ok | errors |"
    )
    print("| --- |" + " ---: |" * 7 + " --- | --- | ---: | ---: |")
    for r in rows:
        t = targets.get(r["point"], {})
        ref_i, ref_t = t.get("p90_interactivity"), t.get("tput_per_gpu")
        print(
            f"| {r['point']} | {r['gpus']} | {num(r['p90_interactivity'], '.1f')} "
            f"| {num(ref_i, '.1f')} | {pct(r['p90_interactivity'], ref_i)} "
            f"| {r['tput_per_gpu']:,.0f} | {num(ref_t, ',.0f')} "
            f"| {pct(r['tput_per_gpu'], ref_t)} "
            f"| {r['ttft_p50']:.2f} / {r['ttft_p90']:.2f} "
            f"| {r['e2e_p50']:.2f} / {r['e2e_p90']:.2f} | {r['ok']:,} "
            f"| {r['errors']:,} ({100.0 * r['errors'] / max(r['total'], 1):.1f}%) |"
        )
    done = {r["point"] for r in rows}
    not_run = [name for name in targets if name not in done] if whole else []
    if missing or not_run:
        print()
    for line in missing:
        print(f"- {line}")
    if not_run:
        print(f"- no result for: {', '.join(not_run)}")

    if args.csv and rows:
        with args.csv.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
