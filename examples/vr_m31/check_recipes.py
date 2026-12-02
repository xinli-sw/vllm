#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""List the environment variables the recipes set, and whether this checkout reads them.

For every variable in a role's, service's, frontend's or benchmark's `env` of the six
recipes in inferencex/, print which recipes set it and the first file under vllm/ that
names it. Variables of other components (NCCL, UCX, Mooncake, Dynamo, glog, Python,
the benchmark client) are listed as external. Exits 1 if any other variable is read by
nothing, so a rename in the vLLM code shows up before a run silently ignores it.

Usage: check_recipes.py [--all]
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1]
EXTERNAL = (
    "AIPERF_", "CUDA_", "CUTE_DSL_", "DYN_", "ETCD_", "GLOG_", "GLOO_", "HF_", "MC_",
    "NCCL_", "PYTHON", "TMPDIR", "UCX_", "WITH_NVIDIA_PEERMEM",
)  # fmt: skip


def recipe_env() -> dict[str, set[str]]:
    found: dict[str, set[str]] = defaultdict(set)
    for path in sorted((HERE / "inferencex").glob("*.yaml")):
        recipe = yaml.safe_load(path.read_text())
        if not isinstance(recipe, dict) or recipe.get("schema") != 2:
            continue
        sections = [
            *((role.get("env") or {}) for role in (recipe.get("roles") or {}).values()),
            *((svc.get("env") or {}) for svc in recipe.get("services") or []),
            (recipe.get("frontend") or {}).get("env") or {},
            (recipe.get("benchmark") or {}).get("env") or {},
            recipe.get("environment") or {},
        ]
        for env in sections:
            for name in env:
                found[name].add(path.stem)
    return found


def names_word(text: str, name: str) -> bool:
    """Whether `name` occurs in `text` as a whole word (not inside a longer name)."""
    start = text.find(name)
    while start >= 0:
        end = start + len(name)
        before = text[start - 1] if start else " "
        after = text[end] if end < len(text) else " "
        if not (before.isalnum() or before == "_" or after.isalnum() or after == "_"):
            return True
        start = text.find(name, start + 1)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--all", action="store_true", help="also list external variables"
    )
    args = parser.parse_args()
    sources = [(p, p.read_text(errors="ignore")) for p in (SRC / "vllm").rglob("*.py")]
    unread = 0
    for name, recipes in sorted(recipe_env().items()):
        reader = next((p for p, text in sources if names_word(text, name)), None)
        if reader is not None:
            status = f"read by {reader.relative_to(SRC)}"
        elif name.startswith(EXTERNAL):
            if not args.all:
                continue
            status = "external"
        else:
            status = "NOT READ"
            unread += 1
        print(f"{name:45} {status:70} {','.join(sorted(recipes))}")
    print(f"{unread} variable(s) set by the recipes and read by nothing in vllm/")
    return 1 if unread else 0


if __name__ == "__main__":
    sys.exit(main())
