#!/usr/bin/env bash
# §1.2.1 pytorch_attention and §1.3 torch_compile (a)
source "$(dirname "$0")/_common.sh"
"${PY[@]}" -m systems.bench_attention --impl eager compiled --out results/attention.jsonl
