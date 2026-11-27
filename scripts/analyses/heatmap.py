#!/usr/bin/env python
"""Layer x task ROC-AUC heatmap (W3 analysis 1) from a committed per_task.csv. Local; reads CSVs only.

    python scripts/analyses/heatmap.py \
        --per-task experiments/results/depth_sweep/mean-trainnorm-train_full-framework_mlp_b6-b4/per_task.csv \
        --name R1 --out experiments/results/analyses/heatmap
    # a LOTO table later (column names are flags; see failure_prob/analysis/heatmap.py):
    python scripts/analyses/heatmap.py --per-task <loto>/per_task.csv --name LOTO --split loto_oof \
        --value-col <col> [--layer-col layer --task-col task_id --std-col <col>] --out <dir>

Writes <out>/heatmap_<name>.png and <out>/heatmap_<name>.csv (tidy: one row per layer x task, plus a 'mean'
task per layer; columns source, split, protocol, layer, layer_label, task_id, roc_auc, roc_auc_std, n_episodes,
n_failures, below_chance). With --summary, also checks the 'mean' column against summary.csv's task-mean.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402

from failure_prob.analysis.heatmap import read_per_task, plot_heatmap, with_task_mean  # noqa: E402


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
    ap.add_argument("--value-col", default="val_roc_auc_mean")
    ap.add_argument("--layer-col", default="layer")
    ap.add_argument("--task-col", default="task_id")
    ap.add_argument("--std-col", default=None)
    ap.add_argument("--summary", type=Path, default=None,
                    help="summary.csv of the same run: check the task-mean column against val_roc_auc_taskmean_mean")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    if a.split == "unseen_test":
        ap.error("the heatmap is for seen_val / LOTO tables only")

    tidy = with_task_mean(read_per_task(a.per_task, a.value_col, a.layer_col, a.task_col, a.std_col))
    source = _rel(a.per_task)
    protocol = a.protocol or f"{a.per_task.parent.name}: train on train, per-task {a.value_col} on {a.split}"
    out = tidy.rename(columns={"value": "roc_auc", "value_std": "roc_auc_std"})
    out.insert(0, "protocol", protocol)
    out.insert(0, "split", a.split)
    out.insert(0, "source", source)
    cols = ["source", "split", "protocol", "layer", "layer_label", "layer_name", "task_id", "roc_auc", "roc_auc_std",
            "n_episodes", "n_failures", "below_chance"]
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
        png = plot_heatmap(tidy, a.out / f"heatmap_{a.name}.png",
                           title=f"{a.name}: per-task ROC-AUC by layer, {a.split} (x100, rounded; outlined = below 0.5 before rounding)",
                           caption=f"Source: {source}. {protocol}. Cell = mean over training seeds of the per-task "
                                   "ROC-AUC (B4 episode score: max step score up to min(length, task_min_step)).")
        print(f"wrote {png}")


if __name__ == "__main__":
    main()
