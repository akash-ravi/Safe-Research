# W3 analyses: layer × task heatmap, task diagnosis, early detection, CKA

These analyses look at what the depth sweep (R1/R4) found, **on seen data only**. They use train and seen_val, and
later the LOTO out-of-fold scores. unseen_test is never read: the code opens only train/seen_val feature files (the
depth sweep's `SeenOnlyCache` split check), it drops unseen rows of `episodes.csv` as soon as it loads them, and it
refuses scores or per-task rows of unseen tasks (`protocol.UNSEEN_TASKS`). The tests run every analysis on a
synthetic cache whose `unseen_test` folders are `chmod 000`. A guard also makes any open of an `unseen_test` path
fail.

Code: `failure_prob/analysis/` (shared logic), `scripts/analyses/` (command-line scripts),
`scripts/carc/analysis_{early,task4,cka}.slurm` (+ `analysis_common.sh`), tests in `tests/test_analyses.py`.

| # | Analysis | Reads | Where it runs | Output |
|---|---|---|---|---|
| 1 | Layer × task ROC-AUC heatmap | committed `per_task.csv` | local | `experiments/results/analyses/heatmap/` (committed) |
| 2 | Per-task (task 4) diagnosis | `episodes.csv` + R1 `rows/*.scores.npz` | CARC, `analysis_task4.slurm` | `$ANALYSIS_OUT_ROOT/task4/` |
| 3 | Early detection by layer | R1 `rows/*.scores.npz` (+ committed R1 CSVs for the check) | CARC, `analysis_early.slurm` | `$ANALYSIS_OUT_ROOT/early/` |
| 4 | Linear CKA between layers | sampled rows of train + seen_val feature files | CARC, `analysis_cka.slurm` | `$ANALYSIS_OUT_ROOT/cka/` |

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

**What the reader expects (for the LOTO table later).** It reads columns by name, and each name can be set with a
flag:
- `--layer-col` (default `layer`): an int, -1, or the string `avg`.
- `--task-col` (default `task_id`): an int, seen tasks only.
- `--value-col` (default `val_roc_auc_mean`).
- `--std-col` (optional): defaults to the value column's `_std` twin if it exists.
- `layer_name`, `n_episodes`, `n_failures` are used if present.

If several rows share a (layer, task), for example one per seed or fold, they are averaged and their std is
reported. Pass `--split loto_oof` so the outputs are labelled correctly.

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
  The R1 heatmap does not support "below chance for many layers". If that claim came from another table (LOTO, or
  another metric), check it against that source.
- **Task 8 runs against the depth trend.** It is best at early-to-middle layers (0.86 at L6 in R1) and falls to
  0.45–0.54 at L30–L33. The avg pseudo-layer recovers it (0.80).
- **Task 9 also peaks early** (0.85 at L9 in R1, 0.66–0.75 at L29–L33).

## 2. Per-task diagnosis (task 4 highlighted)

Reads `episodes.csv` (train + seen_val rows only) and R1's saved seen_val scores at L29, L31 and L32. It trains
nothing and opens no feature file.

```bash
python scripts/analyses/task4_diagnosis.py --cache <cache>/v1 --scores <R1 sweep folder> --out <dir> \
  [--layers 29 31 32] [--focus-task 4]
```

- `task_episodes.csv`: one row per task and split (train, seen_val, train+seen_val). It gives:
  - success and failure counts;
  - length min / median / max per outcome;
  - `task_min_step`, plus a check that it is constant within the task;
  - per outcome, how many episodes are **truncated** (length > task_min_step, so only the first H steps are
    scored) or end **within the horizon** (the whole episode is scored);
  - the median number of steps scored, and the median fraction of each episode scored.
- `episode_scores.csv`: one row per layer × seed × seen_val episode. Columns: the B4 episode score, the step of the
  max (`peak_step`), the horizon H, and the length.
- `score_summary.csv`: one row per layer × task (and `all`) × outcome. Columns: score mean, q10, median and q90
  (per seed, then averaged); per-task ROC-AUC (mean and std over seeds; equal to `per_task.csv`, which a test
  checks); the median position of the max within H; and the share of episodes whose max is at step 0.
- `task_scores.png`: episode scores (mean over seeds) per task, successes vs failures, one panel per layer, with
  task 4 shaded.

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

**LOTO.** `--kind loto --split loto_oof` reads W1's out-of-fold scores through the adapter
`failure_prob/analysis/early.py::load_loto_oof_scores`. Until W1's format is final, the adapter assumes files in the
depth sweep's npz format named `L{LL|avg}_seed{S}*.scores.npz` (for example one per held-out task) anywhere below
the folder. It concatenates them per (layer, seed) and refuses episodes that appear twice or belong to unseen tasks.
If W1's format differs, edit only that function. With LOTO, pooled metrics mix fold models; the per-task metric
does not.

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

## Running on CARC

All three Slurm scripts:
- are CPU only;
- are single-task arrays with `%2`;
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
```

The scripts need these variables:
- `ANALYSIS_PYTHON`: an env with numpy, pandas, scikit-learn and torch (the cache loader imports it), plus
  matplotlib for plots. Without matplotlib the jobs write tables only.
- `ANALYSIS_OUT_ROOT`: outputs go to `$ANALYSIS_OUT_ROOT/<name>/`.
- `CACHE_DIR`: needed by task4 and cka.
- `ANALYSIS_SWEEP_DIR`: needed by early and task4.

Optional variables:
- `EARLY_REFERENCE`, `EARLY_KIND`, `EARLY_SPLIT`, `EARLY_LAYERS`;
- `TASK4_LAYERS`, `TASK4_FOCUS`;
- `CKA_N_STEPS`, `CKA_SEED`, `CKA_POOL`, `CKA_READ`.

## Caveats

- Every number here is seen_val (or LOTO OOF) and must be labelled that way. Nothing here is a final-benchmark
  number.
- Per-task ROC-AUCs rest on 20 episodes each (5–16 failures). One episode moves a cell by 0.01–0.05, and the seed
  std per cell is in the CSV. Treat single below-chance cells as noise unless a whole row or band is low.
- The heatmap's layer-by-layer pattern was computed on the same seen_val episodes used to rank layers. Choosing
  layers from it is selection on seen_val.
