#!/bin/bash
#SBATCH --job-name=analysis-early
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --array=0%2
#SBATCH --output=logs/analysis_early-%A_%a.out
# CPU only. W3 analysis 3, early detection by layer: reads the per-step seen_val scores that every depth-sweep row
# already saved (rows/L{LL|avg}_seed{S}.scores.npz) and trains nothing. Reproduces R1 exactly at fraction 1.0 (same
# score files, same B4 code) and checks that against the committed R1 results.csv / summary.csv (exit 5 if the max
# abs diff exceeds 1e-9). unseen_test is never read.
#
#   export ANALYSIS_PYTHON=<env>/bin/python ANALYSIS_OUT_ROOT=<output folder> \
#          ANALYSIS_SWEEP_DIR=<depth-sweep root>/mean-trainnorm-train_full-framework_mlp_b6-b4
#   sbatch --account=<account> --export=ALL scripts/carc/analysis_early.slurm
# Optional: EARLY_REFERENCE (default: the committed R1 folder in this checkout), EARLY_KIND (sweep | loto),
#   EARLY_SPLIT (default seen_val; loto_oof for LOTO scores), EARLY_LAYERS (e.g. 0-33,avg).
# If the R1 score files are gone, regenerate them with the depth sweep itself (same code path, 2 at a time):
#   SWEEP_NORMALIZE=1 SWEEP_PYTHON=$ANALYSIS_PYTHON SWEEP_OUT=<new folder> \
#     scripts/carc/submit_depth_sweep.sh --account <account> --layers 0-33,avg --max-parallel 2
# then point ANALYSIS_SWEEP_DIR at <new folder>; the check then measures training reproducibility.
#
# Sizing: 35 layers x 3 seeds x 140 episodes of scores (a few MB) and 4 fractions of B4's metrics: well under a
# minute and < 1 GB. Requests: 2 CPUs, 4 GB, 20 min.
ANALYSIS_NAME=early
source "${SLURM_SUBMIT_DIR:?}/scripts/carc/analysis_common.sh"
[ -n "${ANALYSIS_SWEEP_DIR:-}" ] || die "set ANALYSIS_SWEEP_DIR to the R1 depth-sweep run folder (with rows/*.scores.npz)"
SWEEP="$ANALYSIS_SWEEP_DIR"
REF="${EARLY_REFERENCE:-experiments/results/depth_sweep/mean-trainnorm-train_full-framework_mlp_b6-b4}"
ARGS=(scripts/analyses/early_detection.py --scores "$SWEEP" --kind "${EARLY_KIND:-sweep}"
      --split "${EARLY_SPLIT:-seen_val}" --out "$OUT" --reference "$REF")
[ -n "${EARLY_LAYERS:-}" ] && ARGS+=(--layers "$EARLY_LAYERS")
run_py "${ARGS[@]}" ${NO_PLOT[@]+"${NO_PLOT[@]}"}
