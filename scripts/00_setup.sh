#!/usr/bin/env bash
# Login node (has internet): install uv and build the environment on /scratch.
# Inside the Slurm job: report the GPU and software versions.
source "$(dirname "$0")/_common.sh"
set -e
if [ -z "${SLURM_JOB_ID:-}" ]; then
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  uv python install 3.12
  uv sync --frozen
else
  nvidia-smi
  "${PY[@]}" -c "import torch, triton; print('torch', torch.__version__, '| triton', triton.__version__, '|', torch.cuda.get_device_name(0))"
  nsys --version
fi
