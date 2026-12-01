#!/usr/bin/env bash
# §1.3 flash_benchmarking (run on an H100)
source "$(dirname "$0")/_common.sh"
"${PY[@]}" -m systems.bench_flash --out results/flash.jsonl
