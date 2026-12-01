#!/usr/bin/env bash
# §1.1.5 mixed_precision_accumulation + benchmarking_mixed_precision (a)
source "$(dirname "$0")/_common.sh"
"${PY[@]}" -m systems.mixed_precision --out results/mixed_precision.json
