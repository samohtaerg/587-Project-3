# How to run everything

All GPU work is driven by one master script. On the Torch login node, from the repo root:

```bash
bash scripts/run_all.sh                       # builds the env on /scratch, then sbatch's itself (H200, torch_pr_651_general)
bash scripts/run_all.sh --constraint=l40s     # extra arguments are passed to sbatch
```

The environment lives in `/scratch/$USER/venvs/cse587-a3` (uv caches under `/scratch/$USER/.cache`).

It runs, in order (each step logs to `logs/<step>.log`; a failing step does not stop the rest):

| step | script | what it produces | handout problem |
|---|---|---|---|
| 00 | `00_setup.sh` | `uv sync`, GPU / nsys check | |
| 01 | `01_tests.sh` | `results/test_attention.txt` | flash_forward, flash_backward |
| 04 | `04_mixed_precision.sh` | `results/mixed_precision.json` | mixed_precision_accumulation, benchmarking_mixed_precision (a) |
| 02 | `02_e2e_benchmark.sh` | `results/{e2e,warmup,mixed,compile}.jsonl` | benchmarking_script, benchmarking_mixed_precision (c), torch_compile (b) |
| 05 | `05_memory.sh` | `results/memory/*` (pickles, timeline PNGs, memory_viz HTML) | memory_profiling |
| 03 | `03_nsys.sh` | `results/nsys/*` (`.nsys-rep`, `.sqlite`, `summary.json`) | nsys_profile |
| 06 | `06_attention_bench.sh` | `results/attention.jsonl` | pytorch_attention, torch_compile (a) |
| 07 | `07_flash_bench.sh` | `results/flash.jsonl` | flash_benchmarking |
| 08 | `08_tables_writeup.sh` | `results/tables/*`, `results/figures/*`, `writeup/writeup.pdf` | all |

Run a subset with `ONLY="02 08" bash scripts/run_all.sh`, skip with `SKIP="03"`.
`nsys` must be on `PATH` for step 03 (e.g. `module load cuda` / `nsight-systems` on the cluster).

`writeup/writeup.tex` pulls every measured number from `results/tables/` (tables plus `autotext.tex`);
anything not yet run shows a red "[not run yet]" marker. If the cluster has no LaTeX, copy `writeup/` and
`results/` to a machine that has it (or Overleaf) and build `writeup.tex` there.

Then `bash test_and_make_submission.sh` builds `code.zip`.

## Code map (`systems/`)

- `flash_attention.py` — `FlashAttentionPytorch` (tiled forward), `FlashAttentionTriton` (Triton forward,
  compiled PyTorch backward), `FlashAttentionTritonFull` (Triton forward and backward)
- `benchmark.py` — end-to-end benchmark / profiling CLI; `sweep.py` — the sweeps, one process per config
- `annotated_attention.py` — NVTX-annotated attention swapped into `basics.model`
- `nsys_analyze.py` — kernel summaries per NVTX range from the nsys SQLite export
- `memory_analysis.py` — timelines, memory_viz HTML, largest allocations from snapshots
- `bench_attention.py`, `bench_flash.py` — attention benchmarks
- `mixed_precision.py`, `make_tables.py`, `plot_results.py`

`.python-version` pins Python 3.12: with 3.11, the locked environment lacks `setuptools`, which
Triton 3.2 imports.
