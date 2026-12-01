#!/usr/bin/env bash
# §1.1.4: one Nsight Systems profile per (size, context): a full training step with NVTX ranges
# around forward / backward / optimizer_step and inside attention. Warm-up is excluded by the
# analysis script through the "measure" NVTX range.
source "$(dirname "$0")/_common.sh"
if ! command -v nsys >/dev/null; then
  # try the module system (Lmod / environment modules); their init scripts are not `set -u` safe
  set +u
  for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
    [ -f "$f" ] && source "$f" && break
  done
  if type module >/dev/null 2>&1; then
    for m in nsight-systems nsight_systems nsys cuda; do
      module load "$m" >/dev/null 2>&1 && command -v nsys >/dev/null && break
    done
  fi
  set -u
fi
if ! command -v nsys >/dev/null; then echo "nsys not found; skipping"; exit 0; fi
echo "using $(command -v nsys)"
mkdir -p results/nsys
for size in small medium; do
  for ctx in 128 256 512 1024; do
    name="results/nsys/${size}_${ctx}"
    uv run --frozen nsys profile --trace=cuda,nvtx --force-overwrite=true -o "$name" \
      python -m systems.benchmark --size "$size" --context-length "$ctx" --mode train_step \
      --warmup 5 --steps 5 --nvtx --annotate-attention --output results/nsys/runs.jsonl --tag nsys \
      || echo "profile $name failed (OOM?)"
    if [ -f "$name.nsys-rep" ]; then
      nsys export --type sqlite --force-overwrite=true -o "$name.sqlite" "$name.nsys-rep" || true
    fi
  done
done
"${PY[@]}" -m systems.nsys_analyze results/nsys/*.sqlite --out results/nsys/summary.json
# Kernel summary for the forward ranges of one profile, from nsys itself (for cross-checking).
nsys stats --report cuda_gpu_kern_sum --format csv --output results/nsys/small_512 results/nsys/small_512.nsys-rep >/dev/null 2>&1 || true
