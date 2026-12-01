#!/usr/bin/env bash
# Create the environment and print what hardware we are on.
source "$(dirname "$0")/_common.sh"
command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
uv sync --frozen
nvidia-smi || true
"${PY[@]}" -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
command -v nsys && nsys --version || echo "nsys not on PATH (module load nsight-systems / cuda?)"
