#!/usr/bin/env bash
# Tables (results/tables), figures (results/figures); writeup/writeup.tex reads both.
source "$(dirname "$0")/_common.sh"
"${PY[@]}" -m systems.make_tables --results results --out results/tables
"${PY[@]}" -m systems.plot_results --results results --out results/figures
