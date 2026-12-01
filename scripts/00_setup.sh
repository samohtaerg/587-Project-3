#!/usr/bin/env bash
# On the login node (internet): install uv if missing and build the environment on /scratch.
# Inside the Slurm job: only report the GPU and the software versions.
source "$(dirname "$0")/_common.sh"
if [ -z "${SLURM_JOB_ID:-}" ]; then
  if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh || exit 1
    export PATH="$HOME/.local/bin:$PATH"
  fi
  uv python install 3.12 || exit 1
  # rebuild the env if it was made from a Python without development headers
  if [ -x "$UV_PROJECT_ENVIRONMENT/bin/python" ] && ! "$UV_PROJECT_ENVIRONMENT/bin/python" -c \
      "import os, sysconfig, sys; sys.exit(0 if os.path.exists(os.path.join(sysconfig.get_paths()['include'], 'Python.h')) else 1)"; then
    echo "existing env lacks Python.h: rebuilding"; rm -rf "$UV_PROJECT_ENVIRONMENT"
  fi
  uv sync --frozen || exit 1
  "$UV_PROJECT_ENVIRONMENT/bin/python" -c \
    "import os, sysconfig; h=os.path.join(sysconfig.get_paths()['include'], 'Python.h'); assert os.path.exists(h), h; print('Python.h found:', h)" || exit 1
  echo "environment ready at $UV_PROJECT_ENVIRONMENT"
else
  nvidia-smi || true
  "${PY[@]}" -c "import torch, triton; print('torch', torch.__version__, '| triton', triton.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
  command -v nsys >/dev/null && nsys --version || echo "nsys not found (step 03 will try to load a module)"
fi
