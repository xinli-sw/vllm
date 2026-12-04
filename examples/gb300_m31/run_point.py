#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Launch one MiniMax-M3.1-Flash GB300 AgentX point through InferenceX's launcher.

This is examples/vr_m31/run_point.py with the GB300 configuration entries that
setup_inferencex.py adds: it picks the matrix entry of a series and a point, and
names the run <stamp>-<series>-<point>-<recipe>. Everything else (the environment of
InferenceX's workflow, the detached launcher, the image check, --eval) is the VR
tutorial's; see that file.

Environment: INFX_DIR and M31VR_WORK as for examples/vr_m31/run_point.py. Use a work
directory of its own for GB300: matrix.json in it holds the GB300 entries only.
RUNNER_PREFIX defaults to gb300-local.

Usage:

```
run_point.py SERIES POINT [--image IMAGE] [--runner N] [--eval gsm8k|toolcall]
```

  SERIES is published, published_hostmem, branch or stock (see setup_inferencex.py
  and the README); POINT is c4, c18, c260, c340, c590 or c950. --image defaults to
  the series' image (published: the published image; stock: vLLM's release image of
  the upstream commit) and is required for the branch.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import setup_inferencex as gb  # noqa: E402


def load_vr_run_point():
    spec = importlib.util.spec_from_file_location(
        "vr_m31_run_point", HERE.parent / "vr_m31" / "run_point.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("series", choices=sorted(gb.SERIES))
    parser.add_argument("point", help="c4, c18, c260, c340, c590 or c950")
    parser.add_argument("--image", help="squash file name in the image directory")
    parser.add_argument("--runner", type=int, default=0, help="runner index N")
    parser.add_argument("--eval", choices=("gsm8k", "toolcall"))
    args = parser.parse_args()
    spec = gb.SERIES[args.series]
    conc = int(args.point.removeprefix("c")) if args.point[1:].isdigit() else -1
    if conc not in spec["points"]:
        raise SystemExit(
            f"series {args.series} runs {', '.join(f'c{p}' for p in spec['points'])}"
        )
    image = args.image or spec["image"]
    if image is None:
        raise SystemExit(
            f"pass --image for the {args.series} series: the name that "
            "examples/vr_m31/build_image.sh printed (IMAGE=vllm-m31-vr-branch-<sha>)"
        )

    rp = load_vr_run_point()
    rp.TUTORIAL = "gb300_m31"
    rp.RUNNER_PREFIX = os.environ.get("RUNNER_PREFIX", gb.NAME)
    rp.CONFIG_PREFIX = ""
    rp.POINTS = tuple(gb.config_keys())
    kind = "agg" if conc in gb.AGG_POINTS else "disagg"
    recipe = gb.recipe_file(args.series, kind)

    def matrix_entry(point: str) -> dict:
        matrix = rp.load_matrix()
        for entry in matrix:
            file = Path(entry.get("srt-recipe", "")).name.split(":")[0]
            if (
                file == recipe
                and entry["conc"] == [conc]
                and not entry.get("eval-only")
            ):
                return entry
        if not any(gb.NAME in entry.get("runner", "") for entry in matrix):
            raise SystemExit(
                f"{rp.WORK / 'matrix.json'} has no GB300 entries: use a work directory "
                "of its own for GB300 (M31VR_WORK)"
            )
        raise SystemExit(
            f"no matrix entry for {args.series} {point} ({recipe}); delete "
            f"{rp.WORK / 'matrix.json'} after running setup_inferencex.py again"
        )

    rp.matrix_entry = matrix_entry
    squash = rp.image_file(gb.NAME, image)
    if image == spec["image"] and not squash.is_file():
        raise SystemExit(
            f"no image at {squash}: save {args.series}'s image there first "
            "(README, step 1)"
        )
    sys.argv = [
        sys.argv[0],
        args.point,
        "--tag",
        f"{args.series}-{args.point}",
        "--image",
        image,
        "--runner",
        str(args.runner),
        *(("--eval", args.eval) if args.eval else ()),
    ]
    return rp.main()


if __name__ == "__main__":
    sys.exit(main())
