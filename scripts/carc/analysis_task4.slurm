#!/bin/bash
#SBATCH --job-name=analysis-task4
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --array=0%2
#SBATCH --output=logs/analysis_task4-%A_%a.out
# CPU only. W3 analysis 2, per-task diagnosis on seen data: episodes.csv (train + seen_val rows only; unseen_test
# rows are dropped on load) and the R1 depth sweep's saved seen_val scores at layers 29, 31, 32. No feature file is
# opened, nothing is trained.
#
#   export ANALYSIS_PYTHON=<env>/bin/python ANALYSIS_OUT_ROOT=<output folder> CACHE_DIR=<cache>/v1 \
#          ANALYSIS_SWEEP_DIR=<depth-sweep root>/mean-trainnorm-train_full-framework_mlp_b6-b4
#   sbatch --account=<account> --export=ALL scripts/carc/analysis_task4.slurm
# Optional: TASK4_LAYERS (default "29 31 32"), TASK4_FOCUS (default 4).
# Sizing: one CSV and 9 small score files; under a minute, < 1 GB. Requests: 2 CPUs, 4 GB, 20 min.
ANALYSIS_NAME=task4
source "${SLURM_SUBMIT_DIR:?}/scripts/carc/analysis_common.sh"
[ -n "${CACHE_DIR:-}" ] || die "set CACHE_DIR to the cache version folder (with episodes.csv)"
CACHE="$CACHE_DIR"
[ -n "${ANALYSIS_SWEEP_DIR:-}" ] || die "set ANALYSIS_SWEEP_DIR to the R1 depth-sweep run folder"
SWEEP="$ANALYSIS_SWEEP_DIR"
read -r -a LAYERS <<< "${TASK4_LAYERS:-29 31 32}"
run_py scripts/analyses/task4_diagnosis.py --cache "$CACHE" --scores "$SWEEP" --out "$OUT" \
  --layers "${LAYERS[@]}" --focus-task "${TASK4_FOCUS:-4}" ${NO_PLOT[@]+"${NO_PLOT[@]}"}
