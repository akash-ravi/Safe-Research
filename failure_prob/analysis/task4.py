"""Per-task diagnosis (W3 analysis 2, motivated by task 4): episode counts, lengths vs the B4 horizon, and the
distribution of episode scores for successes vs failures, from seen data only.

Reads episodes.csv (metadata; rows of unseen_test are dropped on load and never reported) and the depth sweep's
saved seen_val scores (rows/L{LL}_seed{S}.scores.npz). No feature file is opened.

Horizon terms, per episode: H = min(length, task_min_step) = steps the B4 score looks at.
    "truncated"       length > task_min_step: the episode runs past the horizon; only its first H steps are scored
    "within horizon"  length <= task_min_step: the whole episode is scored
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from failure_prob.analysis.common import SERIES, TEXT, TEXT2, layer_label, load_sweep_scores, require_matplotlib
from failure_prob.engine.depth_sweep import ALLOWED_SPLITS
from failure_prob.engine.episode_metrics import _ranking_metrics, episode_scores
from failure_prob.protocol import UNSEEN_TASKS

DEFAULT_LAYERS = (29, 31, 32)


def seen_episodes(cache_dir: Path) -> pd.DataFrame:
    """episodes.csv restricted to train and seen_val (unseen_test rows dropped at once)."""
    df = pd.read_csv(Path(cache_dir) / "episodes.csv")
    df = df[df.split.isin(ALLOWED_SPLITS)].reset_index(drop=True)
    leaked = sorted(set(df.task_id) & set(UNSEEN_TASKS))
    if leaked:
        raise ValueError(f"episodes.csv puts unseen tasks {leaked} in train/seen_val; refusing")
    return df


def _q(x, q):
    return float(np.quantile(x, q)) if len(x) else np.nan


def episode_table(ep: pd.DataFrame) -> pd.DataFrame:
    """Per task x split (and split 'train+seen_val'): counts, lengths and how much of each episode B4 scores."""
    ep = ep.assign(horizon=np.minimum(ep.length, ep.task_min_step))
    rows = []
    for (task, split), g in pd.concat([ep, ep.assign(split="train+seen_val")]).groupby(["task_id", "split"]):
        s, f = g[g.failure == 0], g[g.failure == 1]
        row = {"task_id": int(task), "split": split, "n_episodes": len(g), "n_success": len(s), "n_failure": len(f),
               "failure_rate": len(f) / len(g), "task_min_step": int(g.task_min_step.iloc[0]),
               "task_min_step_consistent": bool(g.task_min_step.nunique() == 1),
               "min_length_in_split": int(g.length.min())}
        for name, part in (("success", s), ("failure", f)):
            L, H = part.length.to_numpy(), part.horizon.to_numpy()
            row.update({f"{name}_len_min": L.min() if len(L) else np.nan, f"{name}_len_median": _q(L, .5),
                        f"{name}_len_max": L.max() if len(L) else np.nan,
                        f"{name}_n_truncated": int((part.length > part.task_min_step).sum()),
                        f"{name}_n_within_horizon": int((part.length <= part.task_min_step).sum()),
                        f"{name}_steps_scored_median": _q(H, .5),
                        f"{name}_frac_scored_median": _q(H / np.maximum(L, 1), .5) if len(L) else np.nan})
        rows.append(row)
    return pd.DataFrame(rows)


def episode_scores_long(sweep_dir: Path, ep: pd.DataFrame, layers=DEFAULT_LAYERS) -> pd.DataFrame:
    """One row per (layer, seed, seen_val episode): B4 episode score, the step of the max, horizon, length."""
    sets = load_sweep_scores(sweep_dir, layers=set(layers))
    missing = sorted(set(layers) - {l for l, _ in sets})
    if missing:
        raise FileNotFoundError(f"no saved scores for layers {missing} under {sweep_dir}/rows")
    meta = ep.set_index("trajectory_id")
    rows = []
    for (layer, seed), d in sorted(sets.items()):
        sc = episode_scores(d.step_scores, d.horizons)
        for i, tid in enumerate(d.trajectory_ids):
            h = int(d.horizons[i])
            m = meta.loc[tid] if tid in meta.index else None
            if m is not None and m.split != "seen_val":
                raise ValueError(f"{tid} is scored but is in split {m.split}, not seen_val")
            rows.append({"layer": layer, "layer_label": layer_label(layer), "seed": seed, "trajectory_id": tid,
                         "task_id": int(d.task_ids[i]), "failure": int(d.labels[i]), "horizon": h,
                         "length": int(m.length) if m is not None else len(d.step_scores[i]),
                         "episode_score": float(sc[i]),
                         "peak_step": int(np.argmax(np.asarray(d.step_scores[i][:h])))})
    return pd.DataFrame(rows)


def score_summary(long: pd.DataFrame) -> pd.DataFrame:
    """Per layer x task (and 'all') x outcome: episode-score quantiles (per seed, then mean over seeds), per-task
    ROC-AUC (mean / std over seeds) and where in the horizon the max sits."""
    out = []
    parts = [(t, g) for t, g in long.groupby("task_id")] + [("all", long)]
    for task, g in parts:
        for (layer, seed), gs in g.groupby(["layer", "seed"]):
            y, s = gs.failure.to_numpy(), gs.episode_score.to_numpy()
            auc = _ranking_metrics(y, s)[0]
            for outcome, go in (("success", gs[gs.failure == 0]), ("failure", gs[gs.failure == 1])):
                x = go.episode_score.to_numpy()
                out.append({"layer": layer, "seed": seed, "task_id": str(task), "outcome": outcome, "n": len(go),
                            "score_mean": float(x.mean()) if len(x) else np.nan, "score_q10": _q(x, .1),
                            "score_median": _q(x, .5), "score_q90": _q(x, .9), "roc_auc": auc,
                            "peak_step_frac_median": _q((go.peak_step / go.horizon).to_numpy(), .5),
                            "peak_at_step0_frac": float((go.peak_step == 0).mean()) if len(go) else np.nan})
    t = pd.DataFrame(out)
    keys = ["layer", "task_id", "outcome", "n"]
    vals = [c for c in t.columns if c not in keys + ["seed"]]
    s = t.groupby(keys)[vals].mean().join(t.groupby(keys)["roc_auc"].std(ddof=1).rename("roc_auc_std"))
    s = s.join(t.groupby(keys).size().rename("n_seeds")).reset_index()
    s.insert(1, "layer_label", s.layer.map(layer_label))
    return s


def plot_scores(long: pd.DataFrame, path: Path, title: str, caption: str, focus_task: int = 4) -> Path:
    """Episode score (mean over seeds) per task, successes vs failures, one panel per layer."""
    plt = require_matplotlib()
    ep = long.groupby(["layer", "trajectory_id", "task_id", "failure"]).episode_score.mean().reset_index()
    layers = sorted(ep.layer.unique())
    tasks = sorted(ep.task_id.unique())
    fig, axes = plt.subplots(1, len(layers), figsize=(4.2 * len(layers), 3.9), sharey=False, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, layer in zip(axes[0], layers):
        g = ep[ep.layer == layer]
        for j, task in enumerate(tasks):
            for off, fail, color, name in ((-0.18, 0, SERIES[0], "success"), (0.18, 1, SERIES[1], "failure")):
                y = g[(g.task_id == task) & (g.failure == fail)].episode_score.to_numpy()
                x = j + off + rng.uniform(-0.07, 0.07, len(y))
                ax.scatter(x, y, s=12, color=color, alpha=0.8, lw=0.4, ec="white",
                           label=name if j == 0 else None)
                if len(y):
                    ax.plot([j + off - 0.12, j + off + 0.12], [np.median(y)] * 2, color=TEXT, lw=1.4)
        if focus_task in tasks:
            k = tasks.index(focus_task)
            ax.axvspan(k - 0.5, k + 0.5, color="#efefef", zorder=0)
        ax.set_xticks(range(len(tasks)), [str(t) for t in tasks], fontsize=8)
        ax.set_xlabel("task", fontsize=8)
        ax.set_title(f"L{layer_label(layer)}", fontsize=9, loc="left", color=TEXT)
        ax.grid(axis="y", alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel("episode score (max logit up to H; mean over seeds)", fontsize=8)
    axes[0][0].legend(fontsize=7, frameon=False, loc="best")
    fig.suptitle(title, fontsize=9, x=0.01, ha="left")
    fig.text(0.01, 0.01, caption, fontsize=7, color=TEXT2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return Path(path)
