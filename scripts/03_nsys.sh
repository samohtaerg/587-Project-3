#!/usr/bin/env bash
# §1.1.4: one Nsight Systems profile per (size, context): a full training step with NVTX ranges
# around forward / backward / optimizer_step and inside attention. Warm-up is excluded by the
# analysis script through the "measure" NVTX range.
source "$(dirname "$0")/_common.sh"
mkdir -p results/nsys
for size in small medium; do
  for ctx in 128 256 512 1024; do
    name="results/nsys/${size}_${ctx}"
    uv run --frozen nsys profile --trace=cuda,nvtx --force-overwrite=true -o "$name" \
      python -m systems.benchmark --size "$size" --context-length "$ctx" --mode train_step \
      --warmup 5 --steps 5 --nvtx --annotate-attention --output results/nsys/runs.jsonl --tag nsys
    nsys export --type sqlite --force-overwrite=true -o "$name.sqlite" "$name.nsys-rep"
  done
done
"${PY[@]}" -m systems.nsys_analyze results/nsys/*.sqlite --out results/nsys/summary.json
# nsys's own kernel summary of one profile, to cross-check the analysis
nsys stats --report cuda_gpu_kern_sum --format csv --output results/nsys/small_512 results/nsys/small_512.nsys-rep
