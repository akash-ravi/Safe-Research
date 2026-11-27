"""Early detection by layer: how well does each layer's probe separate failures when only the first part of the
B4 horizon is looked at?

For an episode with B4 horizon H = min(length, task_min_step) and a fraction f in (0, 1]:

    k(f, H) = max(1, ceil(f * H))          steps scored, computed exactly (f is read as a decimal fraction)
    score   = max of the per-step scores over steps [0, k)

So k(1, H) = H (the B4 episode score itself), k is non-decreasing in f, and the score is therefore non-decreasing
in f for every episode. Example: H = 10 -> k = 3, 5, 8, 10 at f = 0.25, 0.5, 0.75, 1.0.
The metrics are B4's own (failure_prob.engine.episode_metrics.episode_metrics) with the horizons replaced by k, so
at f = 1 they are exactly the depth sweep's metrics for the same score files.

Inputs are "score sets": {(layer, seed): EvalInput} (full-length per-step scores, labels, horizons, task ids,
trajectory ids). load_score_sets() reads them from a depth-sweep folder (rows/*.scores.npz) or, through
load_loto_oof_scores(), from W1's LOTO out-of-fold scores.
"""
from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from failure_prob.analysis.common import (check_seen_only, layer_label, layer_order, load_sweep_scores,
                                          require_matplotlib, SERIES, TEXT, TEXT2, diverging_cmap)
from failure_prob.engine.depth_sweep import load_eval_input, parse_layer
from failure_prob.engine.episode_metrics import episode_metrics, episode_scores
from failure_prob.engine.sweep_plugins import EvalInput

FRACTIONS = (0.25, 0.5, 0.75, 1.0)
LOTO_FILE = re.compile(r"^L(\d+|avg)_seed(\d+)(?:[^0-9].*)?\.scores\.npz$")   # L31_seed0_fold4.scores.npz
METRICS = ("roc_auc", "roc_auc_taskmean", "pr_auc", "tpr_at_5_fpr")


def _fraction(f) -> Fraction:
    q = Fraction(str(f))                              # 0.25 -> 1/4 exactly, no binary rounding
    if not 0 < q <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {f}")
    return q


def steps_scored(horizon: int, fraction) -> int:
    """k(f, H) = max(1, ceil(f * H)), in exact integer arithmetic."""
    h = int(horizon)
    if h < 1:
        raise ValueError(f"horizon must be >= 1, got {h}")
    q = _fraction(fraction)
    return max(1, -(-q.numerator * h // q.denominator))     # integer ceil(q * h)


def early_horizons(horizons, fraction) -> np.ndarray:
    return np.array([steps_scored(h, fraction) for h in np.asarray(horizons).reshape(-1)], dtype=np.int64)


def early_episode_scores(data: EvalInput, fraction) -> np.ndarray:
    """Per-episode score at a fraction of the B4 horizon (B4's episode_scores with horizons k(f, H))."""
    return episode_scores(data.step_scores, early_horizons(data.horizons, fraction))


def early_metrics(data: EvalInput, fraction) -> dict[str, float]:
    return episode_metrics(data.step_scores, data.labels, early_horizons(data.horizons, fraction), data.task_ids)


# ------------------------------------------------------------------------------------------------------ inputs
def load_loto_oof_scores(path: Path, layers=None, seeds=None) -> dict[tuple[int, int], EvalInput]:
    """ADAPTER for W1's LOTO out-of-fold per-step scores (scripts/loto.py; its output format is not final).

    Assumed until W1's layout is fixed (edit only this function when it is):
      * `path` is a folder; every file matching `**/L{LL|avg}_seed{S}*.scores.npz` below it holds scores in the
        depth sweep's format (depth_sweep._save_eval_input: step_scores flat + offsets, labels, horizons =
        min(length, task_min_step), task_ids, trajectory_ids), e.g. one file per held-out task (fold).
      * Files of the same (layer, seed) are concatenated: each episode must appear exactly once (out-of-fold), so a
        duplicate trajectory id is an error. Each episode's scores come from the fold model that did not train on
        its task, so pooled metrics mix models; the per-task metric does not.
      * Only seen tasks may appear (protocol.UNSEEN_TASKS are refused).
    Returns {(layer, seed): EvalInput}, the same shape as load_sweep_scores().
    """
    groups: dict[tuple[int, int], list[Path]] = {}
    for f in sorted(Path(path).rglob("L*_seed*.scores.npz")):
        m = LOTO_FILE.match(f.name)
        if not m:
            continue
        key = (parse_layer(m.group(1)), int(m.group(2)))
        if (layers is not None and key[0] not in layers) or (seeds is not None and key[1] not in seeds):
            continue
        groups.setdefault(key, []).append(f)
    if not groups:
        raise FileNotFoundError(f"no L*_seed*.scores.npz below {path}")
    out = {}
    for key, files in sorted(groups.items()):
        parts = [load_eval_input(f) for f in files]
        ids = [t for p in parts for t in p.trajectory_ids]
        if len(ids) != len(set(ids)):
            raise ValueError(f"layer {key[0]} seed {key[1]}: an episode appears in more than one LOTO file")
        d = EvalInput([s for p in parts for s in p.step_scores], np.concatenate([p.labels for p in parts]),
                      np.concatenate([p.horizons for p in parts]), np.concatenate([p.task_ids for p in parts]), ids)
        check_seen_only(d, f"LOTO scores {files[0].parent}")
        out[key] = d
    return out


def load_score_sets(source: Path, kind: str = "sweep", layers=None, seeds=None) -> dict[tuple[int, int], EvalInput]:
    """kind 'sweep': a depth-sweep folder (rows/*.scores.npz); kind 'loto': see load_loto_oof_scores()."""
    if kind == "sweep":
        return load_sweep_scores(source, layers, seeds)
    if kind == "loto":
        return load_loto_oof_scores(source, layers, seeds)
    raise ValueError(f"unknown score source kind {kind!r} (sweep or loto)")


# ------------------------------------------------------------------------------------------------------ tables
def early_table(score_sets: dict[tuple[int, int], EvalInput], fractions=FRACTIONS) -> pd.DataFrame:
    """Long table: one row per (layer, seed, fraction) with B4's metrics at k(f, H) and the mean steps scored."""
    rows = []
    for (layer, seed), d in sorted(score_sets.items()):
        for f in fractions:
            k = early_horizons(d.horizons, f)
            m = episode_metrics(d.step_scores, d.labels, k, d.task_ids)
            rows.append({"layer": layer, "layer_label": layer_label(layer), "seed": seed, "fraction": float(f),
                         **m, "n_episodes": len(d.labels), "n_failures": int(np.sum(d.labels)),
                         "mean_steps_scored": float(k.mean()), "mean_horizon": float(np.mean(d.horizons))})
    return pd.DataFrame(rows)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Mean / std over seeds per (layer, fraction)."""
    g = table.groupby(["layer", "layer_label", "fraction"])
    cols = [c for c in METRICS if c in table.columns]
    s = g[cols].mean().add_suffix("_mean").join(g[cols].std(ddof=1).add_suffix("_std")).join(g.size().rename("n_seeds"))
    s = s.join(g[["mean_steps_scored", "mean_horizon"]].mean()).reset_index()
    order = {l: i for i, l in enumerate(layer_order(s.layer))}
    return s.assign(_o=s.layer.map(order)).sort_values(["_o", "fraction"]).drop(columns="_o").reset_index(drop=True)


def reproduction_check(table: pd.DataFrame, results_csv: Path | None = None,
                       summary_csv: Path | None = None) -> pd.DataFrame:
    """Compare fraction 1.0 with the committed depth-sweep tables: per (layer, seed) against results.csv
    (val_roc_auc, val_roc_auc_taskmean) and per layer against summary.csv's seed means. Returns one row per layer
    with the max abs differences (NaN where a reference is missing)."""
    full = table[np.isclose(table.fraction, 1.0)]
    out = full.groupby(["layer", "layer_label"])[["roc_auc", "roc_auc_taskmean"]].mean().reset_index()
    out = out.rename(columns={"roc_auc": "ours_roc_auc_mean", "roc_auc_taskmean": "ours_roc_auc_taskmean_mean"})
    if summary_csv is not None:
        s = pd.read_csv(summary_csv).set_index("layer")
        out["ref_roc_auc_mean"] = out.layer.map(s["val_roc_auc_mean"])
        out["ref_roc_auc_taskmean_mean"] = out.layer.map(s["val_roc_auc_taskmean_mean"])
        out["absdiff_summary_roc_auc"] = (out.ours_roc_auc_mean - out.ref_roc_auc_mean).abs()
        out["absdiff_summary_roc_auc_taskmean"] = (out.ours_roc_auc_taskmean_mean - out.ref_roc_auc_taskmean_mean).abs()
    if results_csv is not None:
        r = pd.read_csv(results_csv).set_index(["layer", "seed"])
        m = full.set_index(["layer", "seed"])
        both = m.join(r[["val_roc_auc", "val_roc_auc_taskmean"]], how="left")
        both["d_roc"] = (both.roc_auc - both.val_roc_auc).abs()
        both["d_task"] = (both.roc_auc_taskmean - both.val_roc_auc_taskmean).abs()
        per_layer = both.groupby(level="layer")[["d_roc", "d_task"]].max()
        missing = both.val_roc_auc.isna().groupby(level="layer").sum()
        out["absdiff_per_seed_roc_auc_max"] = out.layer.map(per_layer.d_roc)
        out["absdiff_per_seed_roc_auc_taskmean_max"] = out.layer.map(per_layer.d_task)
        out["n_seeds_without_reference"] = out.layer.map(missing).astype(int)
    order = {l: i for i, l in enumerate(layer_order(out.layer))}
    return out.assign(_o=out.layer.map(order)).sort_values("_o").drop(columns="_o").reset_index(drop=True)


# ------------------------------------------------------------------------------------------------------ plots
def plot_lines(summary: pd.DataFrame, path: Path, layers, title: str, caption: str) -> Path:
    """ROC-AUC vs fraction of the horizon, one line per chosen layer; pooled and task-mean panels."""
    plt = require_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, metric, name in zip(axes, ("roc_auc", "roc_auc_taskmean"), ("pooled ROC-AUC", "task-mean ROC-AUC")):
        for color, layer in zip(SERIES, [l for l in layers if l in set(summary.layer)]):
            s = summary[summary.layer == layer].sort_values("fraction")
            x, m = s.fraction.to_numpy(), s[f"{metric}_mean"].to_numpy()
            sd = s[f"{metric}_std"].fillna(0).to_numpy()
            ax.plot(x, m, marker="o", ms=5, lw=2, color=color, label=f"L{layer_label(layer)}")
            ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.12, lw=0)
        ax.axhline(0.5, color=TEXT2, lw=0.8, ls=":")
        ax.set_xticks(list(FRACTIONS), [f"{int(f * 100)}%" for f in FRACTIONS])
        ax.set_xlabel("fraction of the B4 horizon min(length, task_min_step) scored", fontsize=8)
        ax.set_title(name, fontsize=9, color=TEXT, loc="left")
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("seen_val ROC-AUC (mean over seeds, band = ± std)", fontsize=8)
    axes[0].legend(fontsize=7, loc="lower right", frameon=False)
    fig.suptitle(title, fontsize=9, x=0.01, ha="left")
    fig.text(0.01, 0.01, caption, fontsize=7, color=TEXT2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return Path(path)


def plot_layer_fraction_heatmap(summary: pd.DataFrame, path: Path, title: str, caption: str) -> Path:
    plt = require_matplotlib()
    from matplotlib.colors import TwoSlopeNorm
    layers = layer_order(summary.layer)
    fr = sorted(summary.fraction.unique())
    fig, axes = plt.subplots(2, 1, figsize=(max(10, 0.42 * len(layers) + 2.5), 5.2))
    for ax, metric, name in zip(axes, ("roc_auc", "roc_auc_taskmean"), ("pooled", "task mean")):
        w = summary.pivot(index="fraction", columns="layer", values=f"{metric}_mean").loc[fr, layers]
        v = w.to_numpy(dtype=float)
        r = max(0.05, float(np.nanmax(np.abs(v - 0.5))))
        im = ax.imshow(v, cmap=diverging_cmap(), norm=TwoSlopeNorm(0.5, 0.5 - r, 0.5 + r), aspect="auto")
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                if not np.isnan(v[i, j]):
                    ax.text(j, i, f"{100 * v[i, j]:.0f}", ha="center", va="center", fontsize=6.5, color=TEXT,
                            fontweight="bold" if v[i, j] < 0.5 else "normal")
        ax.set_xticks(range(len(layers)), [layer_label(l) for l in layers], fontsize=7)
        ax.set_yticks(range(len(fr)), [f"{int(round(f * 100))}%" for f in fr], fontsize=7)
        ax.set_ylabel(f"{name}\nfraction scored", fontsize=8)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01).ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("layer", fontsize=8)
    fig.suptitle(title, fontsize=9, x=0.01, ha="left")
    fig.text(0.01, 0.01, caption, fontsize=7, color=TEXT2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return Path(path)
