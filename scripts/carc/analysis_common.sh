# Sourced by scripts/carc/analysis_{early,task4,cka}.slurm (not run on its own). Same conventions as
# depth_sweep.slurm: refuse to run outside Slurm, log to the node's local disk and copy the log into the Slurm log at
# exit (also when cancelled or out of time), umask 022, no .pyc files, CPU only.
#
# Needs, from the environment (submit with --export=ALL):
#   ANALYSIS_PYTHON    interpreter of an env with numpy, pandas, scikit-learn, torch, matplotlib (no default)
#   ANALYSIS_OUT_ROOT  folder for the outputs; each analysis writes to $ANALYSIS_OUT_ROOT/<name> (no default)
# Sets: TS(), die(), PY, OUT, run_py <args...> (runs "$PY" in the background so a TERM is handled at once).
set -euo pipefail
NAME="${ANALYSIS_NAME:-}"
[ -n "$NAME" ] || { echo "analysis_common.sh: set ANALYSIS_NAME before sourcing it" >&2; exit 1; }
die() { echo "analysis_$NAME.slurm: $*" >&2; exit 1; }
[ -n "${SLURM_JOB_ID:-}" ] || die "submit with sbatch (CPU job); never run this on a login node"
ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

TASK="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
LOCAL_LOG="$(mktemp "${TMPDIR:-/tmp}/analysis_$NAME-$TASK.XXXXXX.log")"
exec 3>&1
echo "[$(ts)] analysis_$NAME.slurm start; logging to node-local $LOCAL_LOG, copied here when the task ends" >&3
exec >"$LOCAL_LOG" 2>&1
PY_PID=""
copied=0
copy_log() {
  [ "$copied" = 1 ] && return 0
  copied=1
  cat "$LOCAL_LOG" >&3 || true
  rm -f "$LOCAL_LOG"
}
on_term() {
  echo "[$(ts)] got SIGTERM (cancelled or out of time); copying the log and exiting"
  [ -n "$PY_PID" ] && kill -TERM "$PY_PID" 2>/dev/null
  sleep 2
  copy_log
  exit 143
}
trap 'rc=$?; copy_log; exit "$rc"' EXIT                # keep the exit status through the copy
trap on_term TERM

cd "${SLURM_SUBMIT_DIR:?}"
[ -f scripts/analyses/early_detection.py ] || die "submit from the root of the Safe-Research checkout"
umask 022
export PYTHONDONTWRITEBYTECODE=1                       # never write .pyc files into the shared checkout
export CUDA_VISIBLE_DEVICES=""                         # CPU job
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" \
       OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

[ -n "${ANALYSIS_PYTHON:-}" ] || die "set ANALYSIS_PYTHON to the python of the analysis env (export it, submit with --export=ALL)"
PY="$ANALYSIS_PYTHON"
[ -x "$PY" ] || die "ANALYSIS_PYTHON=$PY is not executable"
[ -n "${ANALYSIS_OUT_ROOT:-}" ] || die "set ANALYSIS_OUT_ROOT (outputs go to \$ANALYSIS_OUT_ROOT/$NAME)"
OUT="$ANALYSIS_OUT_ROOT/$NAME"
mkdir -p "$OUT"
echo "[$(ts)] task $TASK, commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown), out $OUT"
LIMIT=(); command -v timeout >/dev/null && LIMIT=(timeout -k 10 120)
${LIMIT[@]+"${LIMIT[@]}"} "$PY" -I -B -c "import numpy, pandas, sklearn" \
  || die "$PY cannot import numpy/pandas/scikit-learn"
if ! ${LIMIT[@]+"${LIMIT[@]}"} "$PY" -I -B -c "import matplotlib" 2>/dev/null; then
  echo "[$(ts)] WARNING: matplotlib is missing in $PY: tables only (--no-plot); draw the plots elsewhere"
  NO_PLOT=(--no-plot)
else
  NO_PLOT=()
fi

run_py() {
  echo "[$(ts)] $PY $*"
  "$PY" "$@" &
  PY_PID=$!
  local rc=0
  wait "$PY_PID" || rc=$?
  PY_PID=""
  echo "[$(ts)] exit code $rc"
  return "$rc"
}
