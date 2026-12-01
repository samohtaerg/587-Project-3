#!/usr/bin/env bash
# FlashAttention tests (PyTorch + Triton, forward + backward), written to results/test_attention.txt
source "$(dirname "$0")/_common.sh"
uv run --frozen pytest -v tests/test_attention.py 2>&1 | tee results/test_attention.txt
