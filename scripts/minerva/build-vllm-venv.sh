#!/bin/bash
# Build the vLLM generation venv on Minerva (docs/minerva.md). Run it on a login node:
#
#   scripts/minerva/build-vllm-venv.sh <venv path>
#   LOCAL_LLM_VLLM_VENV=<venv path> scripts/minerva/build-vllm-venv.sh
#
# Settings, with their defaults:
#   PYTHON_MODULE=python/3.12.5   the Python the venv is made from (vLLM 0.35.0 needs 3.11 or newer)
#   VLLM_SPEC=vllm==0.35.0        what uv installs
#   TORCH_BACKEND=                empty: plain PyPI, which gives vLLM 0.35.0 the torch it pins,
#                                 built for CUDA 13.0 (torch 2.14.0+cu130 on Minerva, 2026-12-11).
#                                 Set it (e.g. cu130) to have uv take torch from PyTorch's own
#                                 index for that CUDA build instead. Never "auto": on a login
#                                 node, which has no GPU, it quietly installs the CPU torch.
#   UV_CACHE_DIR=<venv>.uv-cache  uv's download cache, beside the venv and not in the home folder
#
# It refuses a path that already exists (it never deletes or overwrites anything), and one at or
# above the work folder (/sc/arion/work/$USER, or any folder that holds it). At the end it writes
# <venv>/local-llm-venv.json: the module, its library folder (the venv's Python links that
# libpython, so local_llm puts it on LD_LIBRARY_PATH for the child), and the versions installed;
# and <venv>/local-llm-freeze.txt, every package at its version.
set -euo pipefail

VENV=${1:-${LOCAL_LLM_VLLM_VENV:-}}
[ -n "$VENV" ] || { echo "give the venv path, or set LOCAL_LLM_VLLM_VENV" >&2; exit 2; }
PYTHON_MODULE=${PYTHON_MODULE:-python/3.12.5}
VLLM_SPEC=${VLLM_SPEC:-vllm==0.35.0}
TORCH_BACKEND=${TORCH_BACKEND:-}

case "$VENV" in /*) ;; *) echo "give an absolute path: $VENV" >&2; exit 2 ;; esac
if [ -e "$VENV" ]; then
    echo "$VENV already exists; this script builds only a new venv" >&2
    exit 2
fi
work="/sc/arion/work/$USER"
case "$work/" in
    "${VENV%/}/"*) echo "refused: $VENV is at or above $work" >&2; exit 2 ;;
esac
export UV_CACHE_DIR=${UV_CACHE_DIR:-${VENV%/}.uv-cache}

# The module's Python links its own libpython; the module also puts Minerva's bundled packages
# (an old torch) on PYTHONPATH, ahead of the venv's, so that is cleared.
module load "$PYTHON_MODULE"
unset PYTHONPATH
python3 -m venv "$VENV"
# shellcheck disable=SC1091
. "$VENV/bin/activate"
python -m pip install --quiet uv
# Plain PyPI by default. On Minerva, 2026-12-11, every --torch-backend failed to resolve with
# vllm 0.35.0: cu130 on torchaudio==2.11.1, cu129 and cu128 on torch==2.14.0, cu126 on
# torchaudio. PyPI's own torch 2.14.0 is the CUDA 13.0 build, and that venv works.
if [ -n "$TORCH_BACKEND" ]; then
    uv pip install "$VLLM_SPEC" --torch-backend="$TORCH_BACKEND"
else
    uv pip install "$VLLM_SPEC"
fi

# a CPU torch would load and then fail at the first job; stop here instead
python - <<'PY'
import sys
import torch
if not torch.version.cuda:
    sys.exit(f"torch {torch.__version__} has no CUDA; see docs/minerva.md, Building it")
PY

uv pip freeze > "$VENV/local-llm-freeze.txt"
python - "$VENV/local-llm-venv.json" "$PYTHON_MODULE" "$VLLM_SPEC" "${TORCH_BACKEND:-pypi}" <<'PY'
import datetime
import json
import platform
import sys
import sysconfig

import torch
import vllm

path, module, spec, backend = sys.argv[1:]
record = {
    "python_module": module,
    "python": platform.python_version(),
    "libdir": sysconfig.get_config_var("LIBDIR"),
    "vllm_spec": spec,
    "torch_backend": backend,
    "vllm": vllm.__version__,
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "built": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
}
with open(path, "w", encoding="utf-8") as f:
    json.dump(record, f, indent=1)
print(json.dumps(record, indent=1))
PY
echo "built $VENV"
