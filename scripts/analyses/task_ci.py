#!/usr/bin/env python
"""Per-task ROC-AUC with stratified bootstrap 95% CIs + CI heatmap (+ the task pattern check), from saved scores.

    # R1 / R4 (depth-sweep folders with rows/L{LL|avg}_seed{S}.scores.npz)
    python scripts/analyses/task_ci.py --scores <R1 sweep folder> --kind sweep --name R1 --out <dir> \
        --reference experiments/results/depth_sweep/mean-trainnorm-train_full-framework_mlp_b6-b4/per_task.csv
    # W1 LOTO (<loto_out>/<detector>/rows/task{T}_seed{S}.scores.npz)
    python scripts/analyses/task_ci.py --scores <loto_out> --kind loto --name LOTO --split loto_oof --out <dir> \
        --reference <loto_out>/per_task.csv

Writes task_ci_<name>.csv (layer, layer_label, task_id incl. 'mean', roc_auc, roc_auc_std, ci_low, ci_high,
n_episodes, n_failures, n_seeds, n_boot, below_chance, ci_excludes_chance, source, split), task_ci_<name>_boot.npz
(bootstrap draws, for paired comparisons), heatmap_ci_<name>.png and, unless --no-pattern, pattern_check_<name>.csv.
--reference checks the point estimates against the run's own per_task.csv (exit 5 if they differ by > 1e-9).
Method: failure_prob/analysis/task_ci.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from failure_prob.analysis import task_ci as TC  # noqa: E402
from failure_prob.analysis.early import load_score_sets  # noqa: E402
from failure_prob.analysis.heatmap import plot_heatmap, read_per_task  # noqa: E402


def check_reference(table: pd.DataFrame, ref: Path, kind: str) -> float:
    r = read_per_task(ref, fmt="loto" if kind == "loto" else "sweep")
    r = r.assign(task_id=r.task_id.astype(str)).set_index(["layer", "task_id"]).value
    m = table[table.task_id != TC.MEAN_TASK].set_index(["layer", "task_id"]).roc_auc
    both = pd.concat([m, r.reindex(m.index)], axis=1, keys=["ours", "ref"]).dropna()
    if not len(both):
        raise ValueError(f"no (layer, task) cell of {ref} matches the scores")
    return float((both.ours - both.ref).abs().max())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--kind", default="sweep", choices=["sweep", "loto"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="seen_val")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ci", type=float, default=0.95)
    ap.add_argument("--reference", type=Path, default=None, help="the run's per_task.csv (point-estimate check)")
    ap.add_argument("--no-pattern", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    if a.split == "unseen_test":
        ap.error("seen_val / LOTO scores only")
    sets = load_score_sets(a.scores, a.kind)
    table, draws = TC.task_cis(sets, a.n_boot, a.ci, a.seed)
    table.insert(0, "split", a.split)
    table.insert(0, "source", f"{a.kind}:{a.scores.name}")
    a.out.mkdir(parents=True, exist_ok=True)
    csv = a.out / f"task_ci_{a.name}.csv"
    table.to_csv(csv, index=False)
    TC.save_draws(a.out / f"task_ci_{a.name}_boot.npz", draws)
    print(f"wrote {csv} and {a.out / f'task_ci_{a.name}_boot.npz'} ({len(sets)} (layer, seed) score sets, "
          f"{a.n_boot} resamples, {a.split})")
    rc = 0
    if a.reference is not None:
        diff = check_reference(table, a.reference, a.kind)
        print(f"point estimates vs {a.reference.name}: max abs diff {diff:.2e}")
        if not diff <= 1e-9:
            print("POINT ESTIMATES DO NOT MATCH THE REFERENCE")
            rc = 5
    cells = table[table.task_id != TC.MEAN_TASK]
    print(f"{int(cells.ci_excludes_chance.sum())} of {len(cells)} layer x task cells have a 95% CI excluding 0.5 "
          f"({int((cells.ci_high < 0.5).sum())} entirely below)")
    if not a.no_pattern:
        pc = TC.pattern_check(draws, counts=cells, ci=a.ci)
        pc.insert(0, "split", a.split)
        pc.insert(0, "run", a.name)
        pc.to_csv(a.out / f"pattern_check_{a.name}.csv", index=False)
        print(f"wrote {a.out / f'pattern_check_{a.name}.csv'}")
    if not a.no_plot:
        tidy = table.rename(columns={"roc_auc": "value", "roc_auc_std": "value_std"})
        png = plot_heatmap(tidy, a.out / f"heatmap_ci_{a.name}.png",
                           title=f"{a.name}: per-task ROC-AUC by layer, {a.split} (x100; outlined = 95% CI excludes "
                                 "0.5, grey = CI includes 0.5)",
                           caption=f"{a.kind}:{a.scores.name}. Mean over seeds; CI = {a.n_boot} bootstrap resamples of "
                                   "the task's episodes, stratified by outcome, metric averaged over seeds per resample; "
                                   "task mean row: mean over tasks per resample.", mark="ci")
        print(f"wrote {png}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
