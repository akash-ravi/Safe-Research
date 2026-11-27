#!/bin/bash
#SBATCH --job-name=analysis-taskci
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --array=0-2%2
#SBATCH --output=logs/analysis_taskci-%A_%a.out
# CPU only. Per-task ROC-AUC with stratified bootstrap 95% CIs (1000 resamples, metric averaged over seeds inside
# each resample), the CI heatmap and the task pattern check (tasks 8, 9: best early-middle vs best late vs L32), from
# saved episode scores: depth-sweep rows/L{LL|avg}_seed{S}.scores.npz (R1, R4) or W1's LOTO
# <loto_out>/<detector>/rows/task{T}_seed{S}.scores.npz. Trains nothing; unseen_test is never read.
#
# One array task per run in TASKCI_RUNS (space-separated NAME:KIND:FOLDER, KIND = sweep | loto):
#   export ANALYSIS_PYTHON=<env>/bin/python ANALYSIS_OUT_ROOT=<output folder> \
#     TASKCI_RUNS="R1:sweep:<depth-sweep root>/mean-trainnorm-train_full-framework_mlp_b6-b4 \
#                  R4:sweep:<depth-sweep root>/mean-raw-train_full-framework_mlp_b6-b4 LOTO:loto:<loto_out>"
#   sbatch --account=<account> --export=ALL --array=0-2%2 scripts/carc/analysis_taskci.slurm
# Outputs: $ANALYSIS_OUT_ROOT/taskci/{task_ci_<NAME>.csv, task_ci_<NAME>_boot.npz, heatmap_ci_<NAME>.png,
# pattern_check_<NAME>.csv}. R1 and R4 point estimates are checked against the committed per_task.csv (exit 5 on a
# mismatch > 1e-9); LOTO against <loto_out>/per_task.csv when it exists. Optional: TASKCI_N_BOOT (1000).
# Sizing: 35-36 detectors x 3 seeds of small score files; the bootstrap is vectorized (7 tasks x 1000 resamples x
# <= 50 episodes per detector): a few minutes, < 2 GB. Requests: 2 CPUs, 4 GB, 30 min.
ANALYSIS_NAME=taskci
source "${SLURM_SUBMIT_DIR:?}/scripts/carc/analysis_common.sh"
[ -n "${TASKCI_RUNS:-}" ] || die "set TASKCI_RUNS to NAME:KIND:FOLDER entries (see the header)"
read -r -a RUNS <<< "$TASKCI_RUNS"
I="${SLURM_ARRAY_TASK_ID:-0}"
if [ "$I" -ge "${#RUNS[@]}" ]; then
  echo "[$(ts)] array index $I: no run (TASKCI_RUNS has ${#RUNS[@]}); nothing to do"
  exit 0
fi
IFS=: read -r NAME KIND FOLDER <<< "${RUNS[$I]}"
[ -n "$FOLDER" ] && [ -d "$FOLDER" ] || die "run '${RUNS[$I]}': folder '$FOLDER' does not exist"
case "$KIND" in
  sweep) SPLIT=seen_val
         REF="experiments/results/depth_sweep/$(basename "$FOLDER")/per_task.csv" ;;
  loto)  SPLIT=loto_oof
         REF="$FOLDER/per_task.csv" ;;
  *) die "run '${RUNS[$I]}': KIND must be sweep or loto" ;;
esac
ARGS=(scripts/analyses/task_ci.py --scores "$FOLDER" --kind "$KIND" --name "$NAME" --split "$SPLIT" --out "$OUT"
      --n-boot "${TASKCI_N_BOOT:-1000}")
if [ -f "$REF" ]; then ARGS+=(--reference "$REF"); else echo "[$(ts)] no reference per_task.csv at $REF; no check"; fi
run_py "${ARGS[@]}" ${NO_PLOT[@]+"${NO_PLOT[@]}"}
