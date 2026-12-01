#!/usr/bin/env bash
# Sourced by every job script: cd to the repo root, make results/ and logs/, define `run`.
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
mkdir -p results logs
export PYTHONUNBUFFERED=1
# uv run: use the locked environment (uv sync happens in 00_setup.sh)
PY=(uv run --frozen python)
