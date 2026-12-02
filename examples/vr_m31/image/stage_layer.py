#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Stage the MiniMax-M3.1 serving layer in OUT_DIR on the build host (for layer.sh).

The layer adds what the recipes in ../inferencex run besides vLLM, from public sources:
- wheels/: Dynamo 1.5.0 from its public PyPI wheels (ai-dynamo, and ai-dynamo-runtime
  for aarch64), checked against PyPI's sha256; layer.sh installs them into the image;
- dynamo.patch: the patch in dynamo/ that layer.sh applies to the installed `dynamo`
  package (imports that moved in vLLM since Dynamo 1.5.0 was released);
- opt/bin/egm_provider.py: vLLM's Mooncake EGM store-pool provider
  (examples/disaggregated/mooncake_store/egm_provider.py of this checkout), which the
  disaggregated recipes start on each node; it runs on the image's Mooncake;
- opt/provenance/: filled in by build_image.sh.

Usage: stage_layer.py OUT_DIR
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2]
DYNAMO_VERSION = "1.5.0"
WHEELS = {
    "ai-dynamo": "ai_dynamo-1.5.0-py3-none-any.whl",
    "ai-dynamo-runtime": (
        "ai_dynamo_runtime-1.5.0-cp310-abi3-manylinux_2_28_aarch64.whl"
    ),
}
EGM_PROVIDER = SRC / "examples/disaggregated/mooncake_store/egm_provider.py"


def download(project: str, filename: str, dest: Path) -> Path:
    """Fetch one release file from PyPI and check it against PyPI's sha256."""
    meta = json.load(
        urllib.request.urlopen(
            f"https://pypi.org/pypi/{project}/{DYNAMO_VERSION}/json", timeout=60
        )
    )
    entry = next(u for u in meta["urls"] if u["filename"] == filename)
    path = dest / filename
    with urllib.request.urlopen(entry["url"], timeout=600) as r, path.open("wb") as f:
        shutil.copyfileobj(r, f)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != entry["digests"]["sha256"]:
        raise SystemExit(f"{filename}: sha256 {digest} does not match PyPI")
    return path


def main() -> int:
    out = Path(sys.argv[1]).resolve()
    if out.exists():
        shutil.rmtree(out)
    (out / "wheels").mkdir(parents=True)
    for project, filename in WHEELS.items():
        download(project, filename, out / "wheels")
        print(f"{filename}: from PyPI, sha256 checked")
    shutil.copy(HERE / "dynamo" / "dynamo.patch", out / "dynamo.patch")
    (out / "opt/bin").mkdir(parents=True)
    shutil.copy(EGM_PROVIDER, out / "opt/bin/egm_provider.py")
    (out / "opt/provenance").mkdir()
    print(f"staged {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
