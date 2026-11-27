# W3 analyses: layer × task heatmap, task diagnosis, early detection, CKA

These analyses look at what the depth sweep (R1/R4) found, **on seen data only**. They use train and seen_val, and
later the LOTO out-of-fold scores. unseen_test is never read: the code opens only train/seen_val feature files (the
depth sweep's `SeenOnlyCache` split check), it drops unseen rows of `episodes.csv` as soon as it loads them, and it
refuses scores or per-task rows of unseen tasks (`protocol.UNSEEN_TASKS`). The tests run every analysis on a
synthetic cache whose `unseen_test` folders are `chmod 000`. A guard also makes any open of an `unseen_test` path
fail.

Code: `failure_prob/analysis/` (shared logic; `loto_io.py` reads W1's LOTO output), `scripts/analyses/`
(command-line scripts), `scripts/carc/analysis_{early,task4,cka,taskci}.slurm` (+ `analysis_common.sh`), tests in
`tests/test_analyses.py` and `tests/test_analyses_ci.py`.

| # | Analysis | Reads | Where it runs | Output |
|---|---|---|---|---|
| 1 | Layer × task ROC-AUC heatmap | committed `per_task.csv` | local | `experiments/results/analyses/heatmap/` (committed) |
| 2 | Per-task (task 4) diagnosis | `episodes.csv` + R1 `rows/*.scores.npz` | CARC, `analysis_task4.slurm` | `$ANALYSIS_OUT_ROOT/task4/` |
| 3 | Early detection by layer | R1 `rows/*.scores.npz` (+ committed R1 CSVs for the check) | CARC, `analysis_early.slurm` | `$ANALYSIS_OUT_ROOT/early/` |
| 4 | Linear CKA between layers | sampled rows of train + seen_val feature files | CARC, `analysis_cka.slurm` | `$ANALYSIS_OUT_ROOT/cka/` |
| 5 | Per-task bootstrap CIs, CI heatmap, task pattern check (8, 9) | R1/R4 `rows/*.scores.npz`, LOTO `<det>/rows/task*_seed*.scores.npz` | CARC, `analysis_taskci.slurm` | `$ANALYSIS_OUT_ROOT/taskci/` |

## 1. Layer × task heatmap (done; committed)

Each cell is the per-task seen_val ROC-AUC for one layer: the mean over training seeds 0, 1, 2 of the B4 ROC-AUC
computed on that task's 20 seen_val episodes. The extra "task mean" row is the unweighted mean over the 7 seen tasks.
For R1 and R4 it matches `summary.csv`'s `val_roc_auc_taskmean_mean` to ≤ 2.2e-16 (the script checks this when you
pass `--summary`). Cells below 0.5 have an outline and bold text. The color scale is diverging, with gray at 0.5.

```bash
python scripts/analyses/heatmap.py \
  --per-task experiments/results/depth_sweep/mean-trainnorm-train_full-framework_mlp_b6-b4/per_task.csv \
  --summary  experiments/results/depth_sweep/mean-trainnorm-train_full-framework_mlp_b6-b4/summary.csv \
  --name R1 --out experiments/results/analyses/heatmap        # same with mean-raw-... and --name R4
```

Outputs: `heatmap_R1.{png,csv}` and `heatmap_R4.{png,csv}`. The CSV is tidy, with one row per layer × task plus a
`mean` task per layer. It has these columns: `source` (the per_task.csv it was drawn from), `split` (seen_val),
`protocol`, `layer` (-1 = avg), `layer_label`, `layer_name`, `task_id`, `roc_auc`, `roc_auc_std` (over seeds),
`n_episodes`, `n_failures`, `below_chance`.

**What the reader expects.** It reads columns by name. `--format` picks the default names: `sweep` (the depth
sweep's `per_task.csv`), `loto` (W1's `<loto_out>/per_task.csv`: `detector` = L07 / avg / F3, `roc_auc_mean`,
`roc_auc_std`, `roc_auc_ci95_low/high`) or `task_ci` (section 5). Each name can also be set with a flag:
- `--layer-col`: an int, `L07`, -1 / `avg`, or -3 / `F3`.
- `--task-col` (default `task_id`): an int, seen tasks only.
- `--value-col` (default `val_roc_auc_mean`).
- `--std-col` (optional): defaults to the value column's `_std` twin if it exists.
- `--ci-low-col` / `--ci-high-col` (optional; auto-detected as `<value stem>_ci95_low/high`). With CIs, the heatmap
  outlines the cells whose CI excludes 0.5 and greys the text of the cells whose CI includes it.
- `layer_name`, `n_episodes`, `n_failures` are used if present.

If several rows share a (layer, task), for example one per seed, they are averaged and their std is reported (CIs
are then dropped). Pass `--split loto_oof` for LOTO so the outputs are labelled correctly:

```bash
python scripts/analyses/heatmap.py --per-task <loto_out>/per_task.csv --format loto --name LOTO --split loto_oof \
  --out <dir>
```

**Findings (seen_val, B6 probe, B4 scorer, 3 seeds; from `heatmap_R1.csv` / `heatmap_R4.csv`):**
- **R1 (train-normalized):** 12 of 245 cells are below 0.5.
  - Task 6: layers 0, 1, 2, 5, 6, 13, 15.
  - Task 1: layers 0 (0.18), 1, 5.
  - Task 8: layer 31 (0.45).
  - Task 4: layer 10 only (0.49).
- **R4 (raw):** 28 of 245 cells are below 0.5.
  - Task 6: layers 0–11, 13–15.
  - Task 7: layers 2, 6–10.
  - Task 1: layers 1, 4, 5.
  - Task 8: layers 0, 29, 30.
  - Task 4: layer 27 only (0.49).
- **Task 4 is weak but rarely below chance.** In R1 its row is 0.50–0.65 for layers 0–28 (0.495 at L10, the only
  cell under 0.5). It then rises to 0.69 / 0.73 / 0.71 / 0.71 at L29 / L30 / L31 / L32 (0.63 at L33, 0.62 for avg).
  The R1 heatmap does not support "below chance for many layers".
- **Where "task 4 below chance" comes from: SAFE's MLP, not the B6 probe.** The observation is from SAFE MLP's
  (C1) per-task results at L32, `experiments/results/C1_safe_mlp_norm/b4_per_task_raw_vs_norm.csv` on fork branch
  `akash/c1-normalized`. On seen_val, task 4 ROC-AUC for seeds 0 / 1 / 2 is 0.385 / 0.385 / 0.363 (raw) and
  0.429 / 0.374 / 0.396 (train-normalized). B6 is different. In R1, task 4 is 0.50–0.65 at L0–L28 (only L10 = 0.495
  is under 0.5) and 0.69–0.73 at L29–L32.
  - `task4_diagnosis.py --safe` reproduces those SAFE values exactly from the per-episode score files
    (`scores_seen_val_s{0,1,2}.csv`).
  - It adds per-task bootstrap CIs (1000 resamples, stratified by outcome; seen_val, task 4 = 13 failures in 20).
    SAFE MLP raw is 0.377 [0.124, 0.659] and SAFE MLP norm is 0.399 [0.117, 0.689]. Both CIs include 0.5.
  - The direct B6 L32 vs SAFE MLP L32 comparison on task 4 needs the R1 score files, so it comes from the CARC task4
    job (section 2).
- **Task 8 runs against the depth trend.** It is best at early-to-middle layers (0.86 at L6 in R1) and falls to
  0.45–0.54 at L30–L33. The avg pseudo-layer recovers it (0.80).
- **Task 9 also peaks early** (0.85 at L9 in R1, 0.66–0.75 at L29–L33).

## 2. Per-task diagnosis (task 4 highlighted)

Reads `episodes.csv` (train + seen_val rows only), R1's saved seen_val scores at L29, L31 and L32, and optionally
SAFE MLP's (C1) seen_val episode scores. It trains nothing and opens no feature file.

```bash
R=experiments/results/C1_safe_mlp                       # raw C1, committed on main
N=<folder with C1_safe_mlp_norm/scores_seen_val_s{0,1,2}.csv>   # fork branch akash/c1-normalized (git show)
python scripts/analyses/task4_diagnosis.py --cache <cache>/v1 --scores <R1 sweep folder> --out <dir> \
  [--layers 29 31 32] [--focus-task 4] [--compare-layer 32] \
  --safe "SAFE MLP raw=$R/scores_seen_val_s0.csv,$R/scores_seen_val_s1.csv,$R/scores_seen_val_s2.csv" \
  --safe "SAFE MLP norm=$N/scores_seen_val_s0.csv,$N/scores_seen_val_s1.csv,$N/scores_seen_val_s2.csv"
```

`--cache` and `--scores` are optional. Without `--scores`, the SAFE detectors are compared with each other; that is
how the SAFE numbers in section 1 were made locally. The SAFE CSV columns are `trajectory_id`, `task_id`,
`failure`, `task_min_step`, `length`, `score_max_by_tms` (= the B4 episode score) and `score_at_tms`. The seed comes
from the file name (`_s{S}.csv`). With `--cache`, every SAFE episode must be a seen_val episode of the cache.

- `task_episodes.csv`: one row per task and split (train, seen_val, train+seen_val). It gives:
  - success and failure counts;
  - length min / median / max per outcome;
  - `task_min_step`, plus a check that it is constant within the task;
  - per outcome, how many episodes are **truncated** (length > task_min_step, so only the first H steps are
    scored) or end **within the horizon** (the whole episode is scored);
  - the median number of steps scored, and the median fraction of each episode scored.
- `episode_scores.csv`: one row per detector × seed × seen_val episode. Detectors are `B6 L<layer>` and each
  `--safe` name. Columns: the B4 episode score, the step of the max (`peak_step`, B6 only), the horizon H, and the
  length.
- `compare_B6_L32_vs_<SAFE name>.csv`: per task and for the task mean:
  - each detector's seed-mean ROC-AUC with a stratified bootstrap 95% CI;
  - the paired difference B6 − SAFE, from the same resampled episodes, each detector averaged over its own seeds;
  - the share of resamples in which the difference is ≤ 0.
- `score_summary.csv`: one row per detector × task (and `all`) × outcome. Columns: score mean, q10, median and q90
  (per seed, then averaged); per-task ROC-AUC (mean and std over seeds; equal to `per_task.csv`, which a test
  checks); the median position of the max within H; and the share of episodes whose max is at step 0.
- `task_scores.png`: episode scores (mean over seeds) per task, successes vs failures, one panel per detector,
  with task 4 shaded. Score scales differ between detectors.

The script prints the train+seen_val episode table and the task-4-vs-all score summary.

## 3. Early detection by layer

For each episode, H = min(length, task_min_step) is the B4 horizon. At fraction f ∈ {0.25, 0.5, 0.75, 1.0}:

- **Rounding:** the number of steps scored is `k = max(1, ceil(f · H))`. This is computed exactly in integers:
  f is read as a decimal fraction, so `0.3 · 10` is 3, not 4.
- The episode score is the max step score over steps `[0, k)`. Example: for H = 10, k = 3, 5, 8, 10.
- k(1, H) = H, so f = 1 is exactly B4's episode score. k does not decrease as f grows, so each episode's score does
  not decrease either (both are tested).
- The metrics are B4's own (`episode_metrics` with the horizons replaced by k): pooled ROC-AUC, task-mean ROC-AUC,
  PR-AUC and TPR at 5% FPR. Each is reported per seed, then as mean and std over seeds.

**No new training is needed.** Every depth-sweep row already saves the per-step seen_val scores its evaluator saw,
at full length, in `rows/L{LL|avg}_seed{S}.scores.npz` (`depth_sweep._save_eval_input`). R1's `per_task.csv` was
computed from those files. They stay on CARC: the committed folder and the local copies hold only the CSVs. So the
job reads R1's own scores, and **at f = 1 it reproduces R1 exactly by construction**: same scores, same B4 code. The
reproduction check compares f = 1:
- per (layer, seed) against the committed R1 `results.csv` (`val_roc_auc`, `val_roc_auc_taskmean`);
- per layer against `summary.csv` (seed means).

It writes the max abs diffs to `reproduction_check.csv` and exits with code 5 if any exceeds `--tolerance`
(default 1e-9). On synthetic data the diff is ≤ 1.1e-16. No engine file was changed.

```bash
python scripts/analyses/early_detection.py --scores <R1 sweep folder> --out <dir> \
  --reference experiments/results/depth_sweep/mean-trainnorm-train_full-framework_mlp_b6-b4 \
  [--plot-layers 29,31,32,avg] [--layers 0-33,avg]
```

Outputs:
- `early_detection_per_seed.csv` and `early_detection.csv` (mean / std over seeds; also the mean steps scored and
  the mean H);
- `reproduction_check.csv`;
- `early_detection_lines.png`: ROC-AUC vs fraction for L29, L31, L32 and avg, with pooled and task-mean panels;
- `early_detection_heatmap.png`: layer × fraction, pooled and task mean.

**If R1's score files are ever missing,** regenerate them with the depth sweep itself, two tasks at a time (same
code path and seeds):

```bash
SWEEP_NORMALIZE=1 SWEEP_PYTHON=<env>/bin/python SWEEP_OUT=<new folder> \
  scripts/carc/submit_depth_sweep.sh --account <account> --layers 0-33,avg --max-parallel 2
```

Then run the early-detection job on `<new folder>`. The check then measures *training* reproducibility, which is
not guaranteed bit-for-bit: CPU float results can differ between node types or thread counts, and a different
early-stopping epoch then moves the scores. Accept it if every layer's diff is ≤ 1e-6 and the `best_epoch` values
in `probe_fit` agree. Otherwise report the diffs and use the regenerated folder consistently.

**LOTO.** `--kind loto --split loto_oof --scores <loto_out>` reads W1's out-of-fold scores
(`failure_prob/analysis/loto_io.py`, written against `failure_prob/engine/loto.py` and `docs/loto.md` on
`akash/loto`). The layout it reads:
- `<loto_out>/<detector>/config.json`: the detector (L00–L33, avg, F3), seeds, and the folds with their test
  trajectory ids.
- `<detector>/rows/task{T}_seed{S}.json` with `"completed": true`, next to its `task{T}_seed{S}.scores.npz`.

For each seed, the 7 folds are concatenated in config order, as `loto.load_oof` does. A seed is used only if every
fold is complete. Each episode must appear exactly once, and unseen tasks are refused. In the tables, F3 is layer
code -3.

`tests/test_analyses_ci.py` runs W1's own code, loaded by file path from the `loto` worktree, on a synthetic cache.
It checks that our per-task ROC-AUCs equal W1's `per_task.csv` and that our 100% pooled and task-mean ROC-AUCs per
seed equal W1's `summary.csv`. With LOTO, pooled metrics mix 7 fold models; the per-task metric does not.

## 4. Linear CKA between layers

**Definitions.** Features are float64 and centered per dimension. Two variants are computed:
- **Standard CKA:** `<Kc, Lc>_F / (‖Kc‖_F ‖Lc‖_F)` with `Kc = Xc Xcᵀ` (Kornblith et al. 2019).
- **Debiased CKA:** the same ratio with Song et al.'s (2012) unbiased HSIC in place of `<Kc, Lc>` (Kornblith's
  `debiased=True`).

Here n ≈ 4000 steps and d = 4096, so standard linear CKA is biased upward. Independent features with n < d give a
standard CKA well above 0 (a test checks this). **Read the debiased matrix as the main one.** Both are saved.

**Sampling.** 4000 steps from all 350 train + seen_val episodes, drawn with seed 0 and stratified by episode:
- Each episode gets 4000 // 350 = 11 steps. The remaining 150 steps go one each to randomly chosen episodes.
- Steps are drawn uniformly without replacement over the whole episode `[0, length)`.
- The sample is saved in `sample_index.csv`.

**Features.** Mean pooling, two variants:
- **raw:** as stored (float16 → float64).
- **trainnorm:** z-scored with `norm_stats/mean.npz`. These are train-only statistics. That is fine for a seen_val
  analysis because no seen_val episode is in train. The steps sampled from train episodes are, of course, part of
  the data the statistics came from.
- **avg:** the depth sweep's pseudo-layer (mean of z-scored L1–31 and L33), computed on the same rows. It is
  z-scored in both variants.

**Memory.** Only the sampled rows are read: `np.load(mmap_mode="r")`, one layer and split at a time, kept as stored
(float16, 1.1 GB for 34 layers). Grams are built one normalization at a time (35 × 4000² × 8 B = 4.5 GB). Peak is
about 6–7 GB, under the 16 GB requested. `--read sequential` reads each file whole with the depth sweep's stall-safe
reader instead, in case mmap gathers stall on /scratch1.

```bash
python scripts/analyses/cka.py --cache <cache>/v1 --out <dir> [--n-steps 4000] [--seed 0] [--read mmap]
```

Outputs:
- `cka.npz`: layers, labels, n_steps, and `{standard,debiased}_{raw,trainnorm}`, each 35 × 35.
- `cka_<kind>_<variant>.csv` (35 × 35, labelled).
- `cka_late27-33_<kind>_<variant>.csv`: the 7 × 7 block of the late layers 27–33 (all 4096-d). This is the same
  computation, not a separate sample.
- `cka_raw.png`, `cka_trainnorm.png` (standard | debiased).
- `cka_late27-33.png` (annotated 2 × 2).
- `cka_config.json` (all settings plus the cache identity; no paths).

## 5. Per-task bootstrap CIs, CI heatmap, task pattern check

**Inputs.** Episode scores from R1/R4 (`rows/L{LL|avg}_seed{S}.scores.npz`) or LOTO
(`<loto_out>/<detector>/rows/task{T}_seed{S}.scores.npz`).

**Method** (`failure_prob/analysis/task_ci.py`):
- **Point estimate:** the seed-mean of the task's ROC-AUC (B4 episode score). It equals `per_task.csv`, and the
  script checks this with `--reference` (exit 5 above 1e-9).
- **CI:** 1000 bootstrap resamples of that task's episodes, stratified by outcome (failures and successes resampled
  separately, so both counts are kept). In each resample, every seed's ROC-AUC is computed on the same episodes and
  the seeds are averaged. The 95% CI is the percentile interval.
- **Pairing:** a task's resample indices depend only on (bootstrap seed, task) and point into the task's episodes
  sorted by trajectory id. Every detector therefore sees the same resamples, so differences between layers on one
  task get paired CIs.
- **Task-mean row:** the mean over tasks, as a point and per resample.

```bash
python scripts/analyses/task_ci.py --scores <R1 sweep folder> --kind sweep --name R1 --out <dir> \
  --reference experiments/results/depth_sweep/mean-trainnorm-train_full-framework_mlp_b6-b4/per_task.csv
python scripts/analyses/task_ci.py --scores <loto_out> --kind loto --name LOTO --split loto_oof --out <dir> \
  --reference <loto_out>/per_task.csv
python scripts/analyses/task_pattern_check.py --ci-dir <dir> --name R1 [--tasks 8 9] [--early 1-20] \
  [--late 27-33] [--ref 32]
```

**Outputs:**
- `task_ci_<name>.csv`: layer, task (and `mean`), `roc_auc`, `roc_auc_std`, `ci_low`, `ci_high`, `n_episodes`,
  `n_failures`, `n_seeds`, `n_boot`, `below_chance`, `ci_excludes_chance`, source, split.
- `task_ci_<name>_boot.npz`: the bootstrap draws, used for paired comparisons.
- `heatmap_ci_<name>.png`: the axis labels give failures / episodes per task. Outlined bold cells have a 95% CI that
  excludes 0.5; grey text means the CI includes 0.5.
- `pattern_check_<name>.csv`: for tasks 8 and 9, the best early-middle layer (1–20), the best late layer (27–33)
  and L32 with their ROC-AUCs, plus paired 95% CIs of early-middle − L32, early-middle − best late and
  best late − L32.

**Selection caveat.** "Best" is the argmax on the same episodes the CIs use. The best layer's advantage over L32 is
therefore optimistic (winner's curse): a CI that excludes 0 is suggestive only.

**Counts for reference:**

| Split | Episodes per task | t1 | t2 | t4 | t6 | t7 | t8 | t9 |
|---|---|---|---|---|---|---|---|---|
| seen_val failures | 20 | 5 | 10 | 13 | 11 | 6 | 16 | 10 |
| LOTO failures | 50 | 13 | 25 | 33 | 28 | 16 | 40 | 24 |

Task 8 has only 4 successes in seen_val (10 in LOTO), so its per-task AUC moves in steps of 1/64 and its CI is
wide. The script prints a warning when a task has fewer than 5 successes.

## Running on CARC

All the Slurm scripts:
- are CPU only;
- are arrays with `%2` (single task, except `analysis_taskci.slurm`: one task per run, `--array=0-2%2`);
- set `PYTHONDONTWRITEBYTECODE=1`;
- log to node-local disk and copy the log into `logs/analysis_<name>-<job>_<task>.out` at exit, also on cancel or
  timeout;
- have no `--account` line and no default paths.

Submit them from the checkout root:

```bash
export ANALYSIS_PYTHON=<env>/bin/python ANALYSIS_OUT_ROOT=<output folder> CACHE_DIR=<cache>/v1 \
       ANALYSIS_SWEEP_DIR=<depth-sweep root>/mean-trainnorm-train_full-framework_mlp_b6-b4
sbatch --account=<account> --export=ALL scripts/carc/analysis_early.slurm   # 2 CPU, 4G, 20 min; expect < 1 min
sbatch --account=<account> --export=ALL scripts/carc/analysis_task4.slurm   # 2 CPU, 4G, 20 min; expect < 1 min
sbatch --account=<account> --export=ALL scripts/carc/analysis_cka.slurm     # 4 CPU, 16G, 60 min; expect 10-25 min
export TASKCI_RUNS="R1:sweep:<depth-sweep root>/mean-trainnorm-train_full-framework_mlp_b6-b4 \
  R4:sweep:<depth-sweep root>/mean-raw-train_full-framework_mlp_b6-b4 LOTO:loto:<loto_out>"
sbatch --account=<account> --export=ALL --array=0-2%2 scripts/carc/analysis_taskci.slurm  # 2 CPU, 4G, 30 min each
```

The task4 job also compares B6 L32 with SAFE MLP L32:
- **Raw C1:** read from the committed `experiments/results/C1_safe_mlp/scores_seen_val_s*.csv`.
- **Normalized C1:** read with `git show origin/akash/c1-normalized:...`, so run `git fetch origin` in the CARC
  clone first. If that ref is missing, it is skipped with a warning.
- **Turning it off:** `TASK4_SAFE=0`.

The taskci job checks R1/R4 against the committed `per_task.csv` of the folder with the same name, and LOTO against
`<loto_out>/per_task.csv`.

The scripts need these variables:
- `ANALYSIS_PYTHON`: an env with numpy, pandas, scikit-learn and torch (the cache loader imports it), plus
  matplotlib for plots. Without matplotlib the jobs write tables only.
- `ANALYSIS_OUT_ROOT`: outputs go to `$ANALYSIS_OUT_ROOT/<name>/`.
- `CACHE_DIR`: needed by task4 and cka.
- `ANALYSIS_SWEEP_DIR`: needed by early and task4.

Optional variables:
- `EARLY_REFERENCE`, `EARLY_KIND`, `EARLY_SPLIT`, `EARLY_LAYERS`;
- `TASK4_LAYERS`, `TASK4_FOCUS`, `TASK4_SAFE`, `TASK4_SAFE_NORM_REF`;
- `TASKCI_RUNS` (required by taskci), `TASKCI_N_BOOT`;
- `CKA_N_STEPS`, `CKA_SEED`, `CKA_POOL`, `CKA_READ`.

## Caveats

- Every number here is seen_val (or LOTO OOF) and must be labelled that way. Nothing here is a final-benchmark
  number.
- Per-task ROC-AUCs rest on 20 episodes each (5–16 failures). One episode moves a cell by 0.01–0.05, and the seed
  std per cell is in the CSV. Treat single below-chance cells as noise unless a whole row or band is low.
- The heatmap's layer-by-layer pattern was computed on the same seen_val episodes used to rank layers. Choosing
  layers from it is selection on seen_val.
