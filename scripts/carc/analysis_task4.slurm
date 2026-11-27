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
# SAFE MLP comparison (B6 L32 vs SAFE MLP L32, per task, paired bootstrap CIs): the raw C1 seen_val scores are
# committed (experiments/results/C1_safe_mlp/scores_seen_val_s{0,1,2}.csv); the normalized ones are read with
# `git show $TASK4_SAFE_NORM_REF:experiments/results/C1_safe_mlp_norm/...` (default ref origin/akash/c1-normalized;
# run `git fetch origin` in the CARC clone first) and skipped with a warning if that ref is not there.
# TASK4_SAFE=0 leaves SAFE out.
# Sizing: one CSV and 9 small score files; under a minute, < 1 GB. Requests: 2 CPUs, 4 GB, 20 min.
ANALYSIS_NAME=task4
source "${SLURM_SUBMIT_DIR:?}/scripts/carc/analysis_common.sh"
[ -n "${CACHE_DIR:-}" ] || die "set CACHE_DIR to the cache version folder (with episodes.csv)"
CACHE="$CACHE_DIR"
[ -n "${ANALYSIS_SWEEP_DIR:-}" ] || die "set ANALYSIS_SWEEP_DIR to the R1 depth-sweep run folder"
SWEEP="$ANALYSIS_SWEEP_DIR"
read -r -a LAYERS <<< "${TASK4_LAYERS:-29 31 32}"
SAFE=()
RAW=experiments/results/C1_safe_mlp
if [ "${TASK4_SAFE:-1}" = 1 ] && [ -f "$RAW/scores_seen_val_s0.csv" ]; then
  SAFE+=(--safe "SAFE MLP raw=$RAW/scores_seen_val_s0.csv,$RAW/scores_seen_val_s1.csv,$RAW/scores_seen_val_s2.csv")
fi
NREF="${TASK4_SAFE_NORM_REF:-origin/akash/c1-normalized}"
mkdir -p "$OUT/safe_mlp_norm"
ok="${TASK4_SAFE:-1}"
[ "$ok" = 1 ] && for s in 0 1 2; do
  git show "$NREF:experiments/results/C1_safe_mlp_norm/scores_seen_val_s$s.csv" \
    > "$OUT/safe_mlp_norm/scores_seen_val_s$s.csv" 2>/dev/null || ok=0
done
if [ "$ok" = 1 ]; then
  N="$OUT/safe_mlp_norm"
  SAFE+=(--safe "SAFE MLP norm=$N/scores_seen_val_s0.csv,$N/scores_seen_val_s1.csv,$N/scores_seen_val_s2.csv")
elif [ "${TASK4_SAFE:-1}" = 1 ]; then
  echo "[$(ts)] WARNING: $NREF has no C1_safe_mlp_norm scores here (git fetch origin?); SAFE MLP norm skipped"
fi
run_py scripts/analyses/task4_diagnosis.py --cache "$CACHE" --scores "$SWEEP" --out "$OUT" \
  --layers "${LAYERS[@]}" --focus-task "${TASK4_FOCUS:-4}" ${SAFE[@]+"${SAFE[@]}"} ${NO_PLOT[@]+"${NO_PLOT[@]}"}
