#!/usr/bin/env bash
#SBATCH --job-name=cse587-a3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=logs/run_all_%j.out
## Uncomment / edit for your cluster:
##SBATCH --partition=<gpu partition with H100s>
##SBATCH --account=<allocation>
#
# Master script: runs every job end to end (setup -> tests -> benchmarks -> profiles -> tables -> PDF).
#   bash scripts/run_all.sh            # on an interactive GPU node
#   sbatch scripts/run_all.sh          # as a batch job (run from the repo root)
# Skip steps with SKIP="03 07", run only some with ONLY="02 08".
# A failing step is logged and the remaining steps still run.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs
STEPS=(00_setup 01_tests 04_mixed_precision 02_e2e_benchmark 05_memory 03_nsys 06_attention_bench 07_flash_bench 08_tables_writeup)
status=()
for step in "${STEPS[@]}"; do
  id="${step%%_*}"
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $id "* ]]; then continue; fi
  if [[ " ${SKIP:-} " == *" $id "* ]]; then continue; fi
  echo "==================== $step ($(date)) ===================="
  start=$(date +%s)
  if bash "scripts/$step.sh" > "logs/$step.log" 2>&1; then r=ok; else r="FAILED"; fi
  status+=("$step: $r ($(( $(date +%s) - start ))s)")
  echo "$step: $r -- log in logs/$step.log"
done
echo "==================== summary ===================="
printf '%s\n' "${status[@]}"
