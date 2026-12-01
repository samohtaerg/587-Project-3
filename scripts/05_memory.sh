#!/usr/bin/env bash
# §1.1.6: memory snapshots of the small model (ctx 128/256/512; forward and train step; FP32 and BF16)
source "$(dirname "$0")/_common.sh"
"${PY[@]}" -m systems.sweep memory
"${PY[@]}" -m systems.memory_analysis results/memory/*.pickle --out-dir results/memory
