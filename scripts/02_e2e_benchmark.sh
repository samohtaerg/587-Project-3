#!/usr/bin/env bash
# §1.1.3 (b, c), §1.1.5 (c), §1.3 torch_compile (b)
source "$(dirname "$0")/_common.sh"
# SWEEPS="compile" reruns only that sweep (each sweep resets its own results/<sweep>.jsonl)
for s in ${SWEEPS:-e2e warmup mixed compile}; do
  "${PY[@]}" -m systems.sweep "$s"
done
