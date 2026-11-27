"""Layer x task ROC-AUC heatmap from a per-task table.

The reader is column-name driven. It reads the depth sweep's per_task.csv (default column names), W1's LOTO
per_task.csv (fmt="loto": layer column "detector" with L07 / avg / F3, value "roc_auc_mean", std "roc_auc_std",
CI "roc_auc_ci95_low/high") and the per-task CI tables of failure_prob/analysis/task_ci.py. Per row, one cell:

    layer      layer index, "L07", -1 / "avg", -3 / "F3"                                  (layer_col, default "layer")
    task_id    int seen task id; unseen tasks (protocol.UNSEEN_TASKS) are refused       (task_col, default "task_id")
    value      the per-task metric, e.g. mean over seeds of per-task ROC-AUC      (value_col, default "val_roc_auc_mean")
optional (used when present):
    std        spread over seeds                                      (std_col, default "<value_col with _mean->_std>")
    ci_low, ci_high   a CI of the cell (ci_low_col / ci_high_col; auto-detected as "<value_col stem>_ci95_low/high")
    layer_name, n_episodes, n_failures

Several rows for one (layer, task) (e.g. one per seed) are averaged, and the std over them is used when no std column
is given (CIs are then dropped). A cell is "below chance" when its value is < 0.5; with a CI, it "excludes chance"
when the whole CI is above or below 0.5.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from failure_prob.analysis.common import (TEXT, TEXT2, diverging_cmap, layer_code, layer_label, layer_order,
                                          require_matplotlib)
from failure_prob.protocol import UNSEEN_TASKS

CHANCE = 0.5
MEAN_TASK = "mean"


FORMATS = {
    "sweep": {"layer_col": "layer", "task_col": "task_id", "value_col": "val_roc_auc_mean"},
    "loto": {"layer_col": "detector", "task_col": "task_id", "value_col": "roc_auc_mean", "std_col": "roc_auc_std",
             "ci_low_col": "roc_auc_ci95_low", "ci_high_col": "roc_auc_ci95_high"},
    "task_ci": {"layer_col": "layer", "task_col": "task_id", "value_col": "roc_auc", "std_col": "roc_auc_std",
                "ci_low_col": "ci_low", "ci_high_col": "ci_high"},
}


def read_per_task(path: Path, value_col: str | None = None, layer_col: str | None = None,
                  task_col: str | None = None, std_col: str | None = None, ci_low_col: str | None = None,
                  ci_high_col: str | None = None, fmt: str = "sweep") -> pd.DataFrame:
    """Tidy table: layer, layer_label, layer_name, task_id, value, value_std, ci_low, ci_high, n_episodes,
    n_failures, below_chance, ci_excludes_chance. fmt picks default column names (sweep | loto | task_ci); any
    explicit column argument overrides them."""
    f = FORMATS[fmt]
    value_col = value_col or f["value_col"]
    layer_col = layer_col or f["layer_col"]
    task_col = task_col or f["task_col"]
    std_col = std_col or f.get("std_col")
    df = pd.read_csv(path)
    if std_col is not None and std_col not in df.columns and std_col == f.get("std_col"):
        std_col = None
    stem = value_col[:-5] if value_col.endswith("_mean") else value_col
    ci_low_col = ci_low_col or f.get("ci_low_col") or f"{stem}_ci95_low"
    ci_high_col = ci_high_col or f.get("ci_high_col") or f"{stem}_ci95_high"
    has_ci = ci_low_col in df.columns and ci_high_col in df.columns
    missing = [c for c in (layer_col, task_col, value_col) if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s) {missing}; columns are {list(df.columns)}")
    if std_col is None and value_col.endswith("_mean") and value_col[:-5] + "_std" in df.columns:
        std_col = value_col[:-5] + "_std"
    if std_col is not None and std_col not in df.columns:
        raise ValueError(f"{path}: no std column {std_col!r}")
    t = pd.DataFrame({"layer": df[layer_col].map(layer_code), "task_id": df[task_col].astype(int),
                      "value": df[value_col].astype(float)})
    t["value_std"] = df[std_col].astype(float) if std_col else np.nan
    t["ci_low"] = df[ci_low_col].astype(float) if has_ci else np.nan
    t["ci_high"] = df[ci_high_col].astype(float) if has_ci else np.nan
    for c in ("layer_name", "n_episodes", "n_failures"):
        t[c] = df[c] if c in df.columns else np.nan
    leaked = sorted(set(t.task_id) & set(UNSEEN_TASKS))
    if leaked:
        raise ValueError(f"{path}: rows for unseen tasks {leaked}; the heatmap is for seen tasks only")
    g = t.groupby(["layer", "task_id"], sort=False)
    out = g.agg(value=("value", "mean"), n_rows=("value", "size"), value_std=("value_std", "mean"),
                ci_low=("ci_low", "first"), ci_high=("ci_high", "first"),
                layer_name=("layer_name", "first"), n_episodes=("n_episodes", "first"),
                n_failures=("n_failures", "first")).reset_index()
    spread = g["value"].std(ddof=1).reset_index(drop=True)
    no_std = out.value_std.isna() & (out.n_rows > 1)
    out.loc[no_std, "value_std"] = spread[no_std].to_numpy()
    out.loc[out.n_rows > 1, ["ci_low", "ci_high"]] = np.nan     # a CI of one row does not describe an average
    out.insert(1, "layer_label", out.layer.map(layer_label))
    out["below_chance"] = out.value < CHANCE
    out["ci_excludes_chance"] = (out.ci_low > CHANCE) | (out.ci_high < CHANCE)
    order = {l: i for i, l in enumerate(layer_order(out.layer))}
    return out.sort_values(["layer", "task_id"], key=lambda s: s.map(order) if s.name == "layer" else s) \
              .reset_index(drop=True)


def with_task_mean(tidy: pd.DataFrame) -> pd.DataFrame:
    """Add one 'mean' column per layer: the unweighted mean over tasks of the cell values (NaN tasks skipped).
    For the depth sweep this equals summary.csv's val_roc_auc_taskmean_mean (mean over seeds of the task mean)
    whenever every task has both outcomes."""
    m = tidy.groupby("layer", sort=False).agg(value=("value", "mean"), layer_label=("layer_label", "first"),
                                              layer_name=("layer_name", "first")).reset_index()
    m["task_id"] = MEAN_TASK
    m["below_chance"] = m.value < CHANCE
    m["ci_excludes_chance"] = False
    out = pd.concat([tidy.assign(task_id=tidy.task_id.astype(str)), m], ignore_index=True)
    order = {l: i for i, l in enumerate(layer_order(tidy.layer))}
    out["_o"] = out.layer.map(order)
    out["_t"] = out.task_id.map(lambda x: 10 ** 6 if x == MEAN_TASK else int(x))
    return out.sort_values(["_o", "_t"]).drop(columns=["_o", "_t"]).reset_index(drop=True)


def wide(tidy_with_mean: pd.DataFrame) -> pd.DataFrame:
    """Tasks (and 'mean') as rows, layers as columns, in plotting order."""
    w = tidy_with_mean.pivot(index="task_id", columns="layer", values="value")
    tasks = sorted([t for t in w.index if t != MEAN_TASK], key=int) + ([MEAN_TASK] if MEAN_TASK in w.index else [])
    return w.loc[tasks, layer_order(w.columns)]


def plot_heatmap(tidy_with_mean: pd.DataFrame, path: Path, title: str, caption: str, mark: str = "below") -> Path:
    """mark="below": outline + bold the cells whose value is < 0.5.
    mark="ci": outline + bold the cells whose CI excludes 0.5 (either side); cells whose CI includes 0.5 get grey
    text. Cells without a CI are left plain."""
    plt = require_matplotlib()
    from matplotlib.colors import TwoSlopeNorm
    w = wide(tidy_with_mean)
    vals = w.to_numpy(dtype=float)
    if mark == "ci":
        lo = tidy_with_mean.pivot(index="task_id", columns="layer", values="ci_low").reindex(index=w.index, columns=w.columns).to_numpy(float)
        hi = tidy_with_mean.pivot(index="task_id", columns="layer", values="ci_high").reindex(index=w.index, columns=w.columns).to_numpy(float)
        flagged = (lo > CHANCE) | (hi < CHANCE)
        unsure = ~flagged & np.isfinite(lo) & np.isfinite(hi)
    else:
        flagged = vals < CHANCE
        unsure = np.zeros_like(flagged)
    r = max(0.05, float(np.nanmax(np.abs(vals - CHANCE))))
    norm = TwoSlopeNorm(vcenter=CHANCE, vmin=CHANCE - r, vmax=CHANCE + r)
    n_t, n_l = vals.shape
    fig, ax = plt.subplots(figsize=(max(10, 0.42 * n_l + 2.5), 0.55 * n_t + 2.2))
    im = ax.imshow(vals, cmap=diverging_cmap(), norm=norm, aspect="auto", interpolation="nearest")
    if MEAN_TASK in w.index:                         # separate the task-mean row from the per-task rows
        ax.axhline(n_t - 1.5, color="white", lw=3)
    for i in range(n_t):
        for j in range(n_l):
            v = vals[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.5,
                    color=TEXT2 if unsure[i, j] else TEXT, fontweight="bold" if flagged[i, j] else "normal")
            if flagged[i, j]:                        # outlined, so the mark does not rely on color
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=TEXT, lw=1.1))
    ax.set_xticks(range(n_l), [layer_label(l) for l in w.columns], fontsize=7)
    counts = tidy_with_mean[tidy_with_mean.task_id != MEAN_TASK].groupby("task_id")[["n_episodes", "n_failures"]].first()

    def ylabel(t):
        if t == MEAN_TASK:
            return "task mean"
        if t in counts.index and counts.loc[t].notna().all():
            return f"task {t} ({int(counts.loc[t, 'n_failures'])}/{int(counts.loc[t, 'n_episodes'])} fail)"
        return f"task {t}"
    ax.set_yticks(range(n_t), [ylabel(t) for t in w.index], fontsize=8)
    ax.set_xlabel("layer (0 = embeddings, 32 = final layer after the norm [SAFE], 33 = block 32 before the norm, "
                  "avg = all-layer average, F3 = fusion)", fontsize=8, color=TEXT2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("per-task ROC-AUC", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=9, color=TEXT, loc="left")
    fig.text(0.01, 0.01, caption, fontsize=7, color=TEXT2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return Path(path)
