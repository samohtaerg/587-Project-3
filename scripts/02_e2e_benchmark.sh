#!/usr/bin/env bash
# §1.1.3 (b, c), §1.1.5 (c), §1.3 torch_compile (b)
source "$(dirname "$0")/_common.sh"
"${PY[@]}" -m systems.sweep e2e
"${PY[@]}" -m systems.sweep warmup
"${PY[@]}" -m systems.sweep mixed
"${PY[@]}" -m systems.sweep compile
