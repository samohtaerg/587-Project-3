#!/usr/bin/env bash
#SBATCH --job-name=cse587-a3
#SBATCH --account=torch_pr_651_general
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=logs/run_all_%j.out
#
# Master script. On the Torch login node, from the repo root:
#   bash scripts/run_all.sh
# builds the environment on /scratch (needs internet), then submits itself with sbatch.
# Extra arguments go to sbatch, e.g.  bash scripts/run_all.sh --constraint=l40s --time=04:00:00
# Run only some steps with ONLY="02 08", skip some with SKIP="03".
# A failing step is logged in logs/<step>.log and the remaining steps still run.

if [ -z "${SLURM_JOB_ID:-}" ]; then
  cd "$(dirname "$0")/.."
  mkdir -p logs
  echo "== setting up the environment on the login node =="
  bash scripts/00_setup.sh || { echo "setup failed"; exit 1; }
  echo "== submitting =="
  sbatch "$@" scripts/run_all.sh
  exit $?
fi

cd "$SLURM_SUBMIT_DIR"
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
