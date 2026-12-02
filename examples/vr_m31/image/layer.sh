#!/bin/bash
# Add this branch and the MiniMax-M3.1 serving layer to the image this script runs in.
# Runs as root inside the image being built (see ../build_image.sh), with the staging
# directory that build_image.sh prepared mounted at /mnt (an existing, empty directory:
# Pyxis cannot save an image with a bind-mount point it had to create):
#   /mnt/overlay   this branch's vllm/ files that differ from the upstream snapshot
#                  (empty for a stock image)
#   /mnt/deleted   vllm/ files this branch deletes (one path per line)
#   /mnt/snapshot  the upstream snapshot's vllm/ tree, to check the installed package
#   /mnt/layer     Dynamo wheels and patch, and the /opt/vr_m31 tree (stage_layer.py)
# With OVERLAY=1 (an image whose vLLM is the upstream snapshot) the installed vllm
# package is patched to this branch; with OVERLAY=0 (vLLM built from this branch) it
# is only checked to have this branch's changed files.
set -euo pipefail
: "${OVERLAY:?set OVERLAY=1 or 0}"
export PYTHONDONTWRITEBYTECODE=1
umask 022
SP=$(python3 -c 'import importlib.util as u, os; print(os.path.dirname(os.path.dirname(u.find_spec("vllm").origin)))')
echo "[layer] python $(python3 -c 'import sys; print(sys.version.split()[0])'), vllm under $SP"

if [ "$OVERLAY" = 1 ]; then
  echo "[layer] checking the installed vLLM against the upstream snapshot"
  bad=0
  while read -r f; do
    cmp -s "/mnt/snapshot/$f" "$SP/$f" || { echo "differs: $f"; bad=1; }
  done < <(cd /mnt/snapshot && find vllm -name '*.py')
  [ "$bad" = 0 ] || {
    echo "the image's vLLM is not this branch's upstream snapshot" \
      "(for an image whose vLLM is built from this branch, set OVERLAY=0)" >&2
    exit 1
  }
  echo "[layer] applying this branch's vllm/ changes ($(find /mnt/overlay -type f | wc -l) files)"
  while read -r f; do rm -f "$SP/$f"; done < /mnt/deleted
  if [ -d /mnt/overlay/vllm ]; then
    cp -r --no-preserve=mode,ownership /mnt/overlay/vllm/. "$SP/vllm/"
  fi
  find "$SP/vllm" -name '__pycache__' -prune -exec rm -rf {} +
else
  echo "[layer] checking that the installed vLLM is this branch"
  bad=0
  while read -r f; do
    cmp -s "/mnt/overlay/$f" "$SP/$f" || { echo "differs: $f"; bad=1; }
  done < <(cd /mnt/overlay && find vllm -name '*.py')
  while read -r f; do [ ! -e "$SP/$f" ] || { echo "present: $f"; bad=1; }; done < /mnt/deleted
  [ "$bad" = 0 ] || {
    echo "the image's vLLM is not this branch; OVERLAY=0 is for an image whose vLLM" \
      "is built from this branch" >&2
    exit 1
  }
fi

echo "[layer] installing Dynamo 1.5.0 from its PyPI wheels"
python3 -m pip install -q --no-deps --no-index --no-compile --disable-pip-version-check \
  --break-system-packages --root-user-action=ignore /mnt/layer/wheels/*.whl
DYN=$(python3 -c 'import dynamo; print(list(dynamo.__path__)[0])')
patch -s -p1 -d "$DYN" -i /mnt/layer/dynamo.patch
find "$DYN" -name '__pycache__' -prune -exec rm -rf {} +

echo "[layer] installing /opt/vr_m31"
rm -rf /opt/vr_m31
mkdir -p /opt/vr_m31
cp -r --no-preserve=mode,ownership /mnt/layer/opt/. /opt/vr_m31/
chmod -R u=rwX,go=rX /opt/vr_m31
chmod 755 /opt/vr_m31/bin/egm_provider.py

python3 -c "import vllm; print('vllm', vllm.__version__, vllm.__file__)"
python3 -c "import dynamo.frontend.main, dynamo.vllm.main; print('dynamo frontend and worker import')"
python3 -c "import importlib.metadata as m; print('ai-dynamo', m.version('ai-dynamo'), 'mooncake', m.version('mooncake-transfer-engine-cuda13'), 'nixl', m.version('nixl'))"
python3 /opt/vr_m31/bin/egm_provider.py --help > /dev/null && echo "egm provider ok"
# Mooncake and the GPU paths need a GPU; smoke_test.sh checks them.
echo "[layer] done"
