#!/bin/bash
#SBATCH --job-name=analysis-cka
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0%2
#SBATCH --output=logs/analysis_cka-%A_%a.out
# CPU only. W3 analysis 4, linear CKA between all 34 cache layers + the avg pseudo-layer on ~4000 steps sampled
# (seed 0, stratified by episode) from train + seen_val, mean pooling; raw and train-normalized features; standard
# and debiased CKA. Reads only the sampled rows of each train / seen_val layer file (np.load mmap, one layer at a
# time). unseen_test is never opened.
#
#   export ANALYSIS_PYTHON=<env>/bin/python ANALYSIS_OUT_ROOT=<output folder> CACHE_DIR=<cache>/v1
#   sbatch --account=<account> --export=ALL scripts/carc/analysis_cka.slurm
# Optional: CKA_N_STEPS (default 4000), CKA_SEED (0), CKA_POOL (mean), CKA_READ (mmap | sequential: read each file
#   whole with the depth sweep's stall-safe reader, if mmap gathers stall on /scratch1).
#
# Sizing (n = 4000 steps, d = 4096, 35 matrices): sampled rows kept as float16 1.1 GB + float64 Grams 35 x 4000^2 x 8
# = 4.5 GB, one normalization at a time; peak ~6-7 GB. Compute: one Gram ~2 s on 4 laptop cores, 2 x 35 Grams +
# pairwise products ~3-6 min. Reading 34 layers x 2 splits of sampled rows: minutes, depending on /scratch1.
# Expected total 10-25 min. Requests: 4 CPUs, 16 GB, 60 min.
ANALYSIS_NAME=cka
source "${SLURM_SUBMIT_DIR:?}/scripts/carc/analysis_common.sh"
[ -n "${CACHE_DIR:-}" ] || die "set CACHE_DIR to the cache version folder (with episodes.csv)"
CACHE="$CACHE_DIR"
run_py scripts/analyses/cka.py --cache "$CACHE" --out "$OUT" --n-steps "${CKA_N_STEPS:-4000}" \
  --seed "${CKA_SEED:-0}" --pool "${CKA_POOL:-mean}" --read "${CKA_READ:-mmap}" ${NO_PLOT[@]+"${NO_PLOT[@]}"}
