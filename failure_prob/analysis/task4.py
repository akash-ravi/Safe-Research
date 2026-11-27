"""Per-task diagnosis (W3 analysis 2, motivated by task 4): episode counts, lengths vs the B4 horizon, and the
distribution of episode scores for successes vs failures, from seen data only.

Reads episodes.csv (metadata; rows of unseen_test are dropped on load and never reported) and the depth sweep's
saved seen_val scores (rows/L{LL}_seed{S}.scores.npz). No feature file is opened.

Horizon terms, per episode: H = min(length, task_min_step) = steps the B4 score looks at.
    "truncated"       length > task_min_step: the episode runs past the horizon; only its first H steps are scored
    "within horizon"  length <= task_min_step: the whole episode is scored
"""
from __future__ import annotations

import re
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


def b6_name(layer) -> str:
    return f"B6 L{layer_label(layer)}"


SAFE_SEED = re.compile(r"_s(\d+)\.csv$")


def read_safe_scores(name: str, paths, ep: pd.DataFrame | None = None, layer: int = 32) -> pd.DataFrame:
    """SAFE MLP (C1) seen_val episode scores: experiments/results/C1_safe_mlp*/scores_seen_val_s{S}.csv with columns
    trajectory_id, task_id, failure, task_min_step, length, score_max_by_tms (= the B4 episode score, max step score
    over [0, task_min_step)), score_at_tms. The seed comes from the file name (_s{S}.csv). Same long layout as
    episode_scores_long (peak_step unknown: NaN)."""
    frames = []
    for p in paths:
        m = SAFE_SEED.search(str(p))
        if not m:
            raise ValueError(f"{p}: cannot read the seed from the file name (expected ..._s<seed>.csv)")
        d = pd.read_csv(p)
        need = {"trajectory_id", "task_id", "failure", "task_min_step", "length", "score_max_by_tms"}
        if need - set(d.columns):
            raise ValueError(f"{p}: missing columns {sorted(need - set(d.columns))}")
        leaked = sorted(set(d.task_id) & set(UNSEEN_TASKS))
        if leaked:
            raise ValueError(f"{p}: scores of unseen tasks {leaked}")
        if ep is not None:
            split = ep.set_index("trajectory_id").split.reindex(d.trajectory_id)
            if split.isna().any() or (split != "seen_val").any():
                raise ValueError(f"{p}: episodes that are not seen_val episodes of this cache")
        frames.append(pd.DataFrame({"detector": name, "layer": layer, "layer_label": str(layer), "seed": int(m.group(1)),
                                    "trajectory_id": d.trajectory_id, "task_id": d.task_id.astype(int),
                                    "failure": d.failure.astype(int),
                                    "horizon": np.minimum(d.length, d.task_min_step).astype(int),
                                    "length": d.length.astype(int), "episode_score": d.score_max_by_tms.astype(float),
                                    "peak_step": np.nan}))
    return pd.concat(frames, ignore_index=True)


def compare_detectors(long: pd.DataFrame, a: str, b: str, n_boot: int = 1000, seed: int = 0,
                      ci: float = 0.95) -> pd.DataFrame:
    """Per task (and the task mean): seed-mean ROC-AUC of detectors a and b with stratified bootstrap 95% CIs, and
    the paired difference a - b (same resampled episodes for both; each detector averaged over its own seeds)."""
    import warnings
    from failure_prob.analysis.task_ci import auc_pos_neg, task_resamples
    with warnings.catch_warnings():                     # one-class tasks give all-NaN draws: NaN CIs, no warning
        warnings.simplefilter("ignore", RuntimeWarning)
        return _compare(long, a, b, n_boot, seed, ci, auc_pos_neg, task_resamples)


def _compare(long, a, b, n_boot, seed, ci, auc_pos_neg, task_resamples):
    lo_q, hi_q = 100 * (1 - ci) / 2, 100 * (1 + ci) / 2
    piv = {d: long[long.detector == d].pivot_table(index="trajectory_id", columns="seed", values="episode_score")
           for d in (a, b)}
    meta = long.drop_duplicates("trajectory_id").set_index("trajectory_id")
    if set(piv[a].index) != set(piv[b].index):
        raise ValueError(f"{a} and {b} were scored on different episodes "
                         f"({len(set(piv[a].index) & set(piv[b].index))} shared of {len(piv[a])} / {len(piv[b])}); "
                         "check the trajectory id format")
    rows, boots = [], {}
    for task in sorted(meta.task_id.unique()):
        ids = sorted(meta.index[meta.task_id == task])
        y = meta.loc[ids, "failure"].to_numpy().astype(int)
        p_idx, n_idx = task_resamples(y, n_boot, seed, task)
        r = {"task_id": str(task), "n_episodes": len(ids), "n_failures": int(y.sum())}
        for name, d in (("a", a), ("b", b)):
            s = piv[d].loc[ids].to_numpy().T                                  # [seeds, n]
            pt = np.mean([auc_pos_neg(x[y == 1][None], x[y == 0][None])[0] for x in s])
            bt = np.mean([auc_pos_neg(x[p_idx], x[n_idx]) for x in s], axis=0)
            boots[(task, name)] = (pt, bt)
            r.update({f"{name}_detector": d, f"{name}_roc_auc": pt, f"{name}_n_seeds": len(s),
                      f"{name}_ci_low": np.nanpercentile(bt, lo_q), f"{name}_ci_high": np.nanpercentile(bt, hi_q)})
        diff = boots[(task, "a")][1] - boots[(task, "b")][1]
        r.update({"diff_a_minus_b": r["a_roc_auc"] - r["b_roc_auc"], "diff_ci_low": np.nanpercentile(diff, lo_q),
                  "diff_ci_high": np.nanpercentile(diff, hi_q), "diff_frac_le_0": float(np.nanmean(diff <= 0))})
        rows.append(r)
    out = pd.DataFrame(rows)
    tasks = sorted(meta.task_id.unique())
    m = {"task_id": "mean", "n_episodes": int(out.n_episodes.sum()), "n_failures": int(out.n_failures.sum())}
    for name, d in (("a", a), ("b", b)):
        bt = np.nanmean([boots[(t, name)][1] for t in tasks], axis=0)
        m.update({f"{name}_detector": d, f"{name}_roc_auc": float(np.nanmean([boots[(t, name)][0] for t in tasks])),
                  f"{name}_n_seeds": out[f"{name}_n_seeds"].iloc[0],
                  f"{name}_ci_low": np.nanpercentile(bt, lo_q), f"{name}_ci_high": np.nanpercentile(bt, hi_q)})
    diff = np.nanmean([boots[(t, "a")][1] for t in tasks], axis=0) - np.nanmean([boots[(t, "b")][1] for t in tasks], axis=0)
    m.update({"diff_a_minus_b": m["a_roc_auc"] - m["b_roc_auc"], "diff_ci_low": np.nanpercentile(diff, lo_q),
              "diff_ci_high": np.nanpercentile(diff, hi_q), "diff_frac_le_0": float(np.nanmean(diff <= 0))})
    return pd.concat([out, pd.DataFrame([m])], ignore_index=True)


def episode_scores_long(sweep_dir: Path, ep: pd.DataFrame | None, layers=DEFAULT_LAYERS) -> pd.DataFrame:
    """One row per (layer, seed, seen_val episode): B4 episode score, the step of the max, horizon, length."""
    sets = load_sweep_scores(sweep_dir, layers=set(layers))
    missing = sorted(set(layers) - {l for l, _ in sets})
    if missing:
        raise FileNotFoundError(f"no saved scores for layers {missing} under {sweep_dir}/rows")
    meta = ep.set_index("trajectory_id") if ep is not None else pd.DataFrame(columns=["split", "length"])
    rows = []
    for (layer, seed), d in sorted(sets.items()):
        sc = episode_scores(d.step_scores, d.horizons)
        for i, tid in enumerate(d.trajectory_ids):
            h = int(d.horizons[i])
            m = meta.loc[tid] if tid in meta.index else None
            if m is not None and m.split != "seen_val":
                raise ValueError(f"{tid} is scored but is in split {m.split}, not seen_val")
            rows.append({"detector": b6_name(layer), "layer": layer, "layer_label": layer_label(layer), "seed": seed,
                         "trajectory_id": tid,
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
        for (det, seed), gs in g.groupby(["detector", "seed"]):
            y, s = gs.failure.to_numpy(), gs.episode_score.to_numpy()
            auc = _ranking_metrics(y, s)[0]
            for outcome, go in (("success", gs[gs.failure == 0]), ("failure", gs[gs.failure == 1])):
                x = go.episode_score.to_numpy()
                out.append({"detector": det, "seed": seed, "task_id": str(task), "outcome": outcome, "n": len(go),
                            "score_mean": float(x.mean()) if len(x) else np.nan, "score_q10": _q(x, .1),
                            "score_median": _q(x, .5), "score_q90": _q(x, .9), "roc_auc": auc,
                            "peak_step_frac_median": _q((go.peak_step / go.horizon).to_numpy(), .5),
                            "peak_at_step0_frac": float((go.peak_step == 0).mean())
                            if len(go) and go.peak_step.notna().all() else np.nan})
    t = pd.DataFrame(out)
    keys = ["detector", "task_id", "outcome", "n"]
    vals = [c for c in t.columns if c not in keys + ["seed"]]
    s = t.groupby(keys)[vals].mean().join(t.groupby(keys)["roc_auc"].std(ddof=1).rename("roc_auc_std"))
    return s.join(t.groupby(keys).size().rename("n_seeds")).reset_index()


def plot_scores(long: pd.DataFrame, path: Path, title: str, caption: str, focus_task: int = 4) -> Path:
    """Episode score (mean over seeds) per task, successes vs failures, one panel per detector."""
    plt = require_matplotlib()
    ep = long.groupby(["detector", "trajectory_id", "task_id", "failure"]).episode_score.mean().reset_index()
    layers = list(dict.fromkeys(long.detector))
    tasks = sorted(ep.task_id.unique())
    fig, axes = plt.subplots(1, len(layers), figsize=(4.2 * len(layers), 3.9), sharey=False, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, layer in zip(axes[0], layers):
        g = ep[ep.detector == layer]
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
        ax.set_title(layer, fontsize=9, loc="left", color=TEXT)
        ax.grid(axis="y", alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel("episode score (max step score up to H; mean over seeds)", fontsize=8)
    axes[0][0].legend(fontsize=7, frameon=False, loc="best")
    fig.suptitle(title, fontsize=9, x=0.01, ha="left")
    fig.text(0.01, 0.01, caption, fontsize=7, color=TEXT2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return Path(path)
