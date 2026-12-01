#!/usr/bin/env bash
#SBATCH --job-name=cse587-a3-submit
#SBATCH --account=torch_pr_651_general
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/make_submission_%j.out
#
# Runs test_and_make_submission.sh on a GPU node, so the Triton tests run and are recorded in
# test_results.xml, which Gradescope grades. From the repo root on the login node:
#   sbatch scripts/make_submission.sh
cd "$SLURM_SUBMIT_DIR"
source scripts/_common.sh
bash test_and_make_submission.sh
grep -o 'tests="[0-9]*" .*' test_results.xml | head -1
