#!/usr/bin/env bash
# Sourced by every job script: cd to the repo root, point uv at /scratch, define `PY`.
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p results logs
export PYTHONUNBUFFERED=1

# Keep the (multi-GB) environment and caches on /scratch, out of the home quota.
SCRATCH_DIR="/scratch/$USER"
[ -d "$SCRATCH_DIR" ] || SCRATCH_DIR="$REPO_ROOT/.scratch"
export UV_CACHE_DIR="$SCRATCH_DIR/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$SCRATCH_DIR/.local/share/uv/python"
export UV_PROJECT_ENVIRONMENT="$SCRATCH_DIR/venvs/cse587-a3"
# Triton and torch.compile build C extensions: they need Python.h, which uv-managed Pythons ship
# and the system /usr/bin/python3.12 on Torch does not.
export UV_PYTHON_PREFERENCE=only-managed
export TRITON_CACHE_DIR="$SCRATCH_DIR/.cache/triton"
export PATH="$HOME/.local/bin:$PATH"
# Inside a Slurm job the environment is already installed: never touch the network there.
[ -n "${SLURM_JOB_ID:-}" ] && export UV_OFFLINE=1

PY=(uv run --frozen python)
