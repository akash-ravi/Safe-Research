#!/usr/bin/env python
"""Layer x task ROC-AUC heatmap (W3 analysis 1) from a committed per_task.csv. Local; reads CSVs only.

    python scripts/analyses/heatmap.py \
        --per-task experiments/results/depth_sweep/mean-trainnorm-train_full-framework_mlp_b6-b4/per_task.csv \
        --name R1 --out experiments/results/analyses/heatmap
    # W1's LOTO per_task.csv (detector L07/avg/F3, roc_auc_mean, its own 95% CIs -> cells marked by CI):
    python scripts/analyses/heatmap.py --per-task <loto_out>/per_task.csv --format loto --name LOTO \
        --split loto_oof --out <dir>
    # any other table: --value-col / --layer-col / --task-col / --std-col / --ci-low-col / --ci-high-col

Writes <out>/heatmap_<name>.png and <out>/heatmap_<name>.csv (tidy: one row per layer x task, plus a 'mean'
task per layer; columns source, split, protocol, layer, layer_label, task_id, roc_auc, roc_auc_std, n_episodes,
n_failures, below_chance, and ci_low, ci_high, ci_excludes_chance when the table has CIs). With --summary, also checks the 'mean' column against summary.csv's task-mean.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

from failure_prob.analysis.heatmap import FORMATS, plot_heatmap, read_per_task, with_task_mean  # noqa: E402


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return p.name                                  # never write an absolute (personal) path into outputs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-task", type=Path, required=True)
    ap.add_argument("--name", required=True, help="short run name used in file names and the title, e.g. R1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="seen_val", help="evaluation split of the table (default seen_val)")
    ap.add_argument("--protocol", default=None, help="one-line protocol for the title/CSV (default: from the folder)")
    ap.add_argument("--format", default="sweep", choices=["sweep", "loto", "task_ci"],
                    help="default column names: depth-sweep per_task.csv, W1 LOTO per_task.csv, or task_ci.csv")
    ap.add_argument("--value-col", default=None)
    ap.add_argument("--layer-col", default=None)
    ap.add_argument("--task-col", default=None)
    ap.add_argument("--std-col", default=None)
    ap.add_argument("--ci-low-col", default=None)
    ap.add_argument("--ci-high-col", default=None)
    ap.add_argument("--summary", type=Path, default=None,
                    help="summary.csv of the same run: check the task-mean column against val_roc_auc_taskmean_mean")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    if a.split == "unseen_test":
        ap.error("the heatmap is for seen_val / LOTO tables only")

    tidy = with_task_mean(read_per_task(a.per_task, a.value_col, a.layer_col, a.task_col, a.std_col, a.ci_low_col,
                                        a.ci_high_col, fmt=a.format))
    has_ci = bool(tidy.ci_low.notna().any())
    source = _rel(a.per_task)
    vcol = a.value_col or FORMATS[a.format]["value_col"]
    trained = {"sweep": "train on train", "loto": "LOTO: train on the other 6 seen tasks"}.get(a.format)
    protocol = a.protocol or (f"{a.per_task.parent.name}: {trained}, per-task {vcol} on {a.split}" if trained
                              else f"{a.per_task.parent.name}: per-task {vcol} on {a.split}")
    out = tidy.rename(columns={"value": "roc_auc", "value_std": "roc_auc_std"})
    out.insert(0, "protocol", protocol)
    out.insert(0, "split", a.split)
    out.insert(0, "source", source)
    cols = ["source", "split", "protocol", "layer", "layer_label", "layer_name", "task_id", "roc_auc", "roc_auc_std",
            "n_episodes", "n_failures", "below_chance"] + (["ci_low", "ci_high", "ci_excludes_chance"] if has_ci else [])
    a.out.mkdir(parents=True, exist_ok=True)
    csv = a.out / f"heatmap_{a.name}.csv"
    out[cols].to_csv(csv, index=False)
    print(f"wrote {csv}")

    cells = out[out.task_id != "mean"]
    below = cells[cells.below_chance]
    print(f"{len(below)} of {len(cells)} layer x task cells below {0.5} ({a.split}):")
    for task, g in below.groupby("task_id", sort=False):
        print(f"  task {task}: layers {', '.join(g.layer_label)}")
    if a.summary is not None:
        s = pd.read_csv(a.summary).set_index("layer")["val_roc_auc_taskmean_mean"]
        m = out[out.task_id == "mean"].set_index("layer")["roc_auc"]
        diff = (m - s.reindex(m.index)).abs().max()
        print(f"task-mean column vs {_rel(a.summary)} val_roc_auc_taskmean_mean: max abs diff {diff:.2e}")
    if not a.no_plot:
        what = ("outlined = 95% CI excludes 0.5, grey = CI includes 0.5" if has_ci
                else "outlined = below 0.5 before rounding")
        png = plot_heatmap(tidy, a.out / f"heatmap_{a.name}.png",
                           title=f"{a.name}: per-task ROC-AUC by layer, {a.split} (x100, rounded; {what})",
                           caption=f"Source: {source}. {protocol}. Cell = mean over training seeds of the per-task "
                                   "ROC-AUC (B4 episode score: max step score up to min(length, task_min_step)).",
                           mark="ci" if has_ci else "below")
        print(f"wrote {png}")


if __name__ == "__main__":
    main()
