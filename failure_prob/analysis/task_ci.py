"""Per-task ROC-AUC with bootstrap CIs, from saved episode scores (depth sweep R1/R4 or W1's LOTO OOF scores).

For each detector (layer) and seen task:
    point     mean over training seeds of the task's ROC-AUC (B4 episode score = max step score up to
              min(length, task_min_step)); equals the sweep's / LOTO's per_task.csv
    bootstrap 1000 resamples of that task's episodes, drawn with replacement separately among its failures and its
              successes (stratified by outcome, so both counts are kept); in each resample the ROC-AUC is computed for
              every seed on the SAME resampled episodes and averaged over seeds; 95% CI = 2.5 / 97.5 percentiles
    pairing   a task's resample indices depend only on (bootstrap seed, task) and refer to the task's episodes sorted
              by trajectory id, so every detector sees the same resamples: differences between two detectors on one
              task have paired CIs (task_pattern_check, the task-4 comparison)
    task mean the unweighted mean over tasks, point and per resample (tasks are resampled independently)
ROC-AUC is the Mann-Whitney form (ties count 1/2), equal to sklearn's roc_auc_score.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from failure_prob.analysis.common import layer_label, layer_order
from failure_prob.engine.episode_metrics import episode_scores
from failure_prob.engine.sweep_plugins import EvalInput

CHANCE = 0.5
MEAN_TASK = "mean"


def auc_pos_neg(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """ROC-AUC per row: pos [B, n1] failure scores, neg [B, n0] success scores (ties 1/2). NaN if a side is empty."""
    pos, neg = np.atleast_2d(pos), np.atleast_2d(neg)
    if pos.shape[1] == 0 or neg.shape[1] == 0:
        return np.full(max(pos.shape[0], neg.shape[0]), np.nan)
    d = pos[:, :, None] - neg[:, None, :]
    return ((d > 0).sum((1, 2)) + 0.5 * (d == 0).sum((1, 2))) / (pos.shape[1] * neg.shape[1])


class EpisodeScores:
    """One detector's B4 episode scores for every seed, on a canonical episode order (sorted trajectory ids)."""

    def __init__(self, by_seed: dict[int, EvalInput]):
        seeds = sorted(by_seed)
        first = by_seed[seeds[0]]
        self.ids = sorted(first.trajectory_ids)
        self.seeds = seeds
        self.scores = np.empty((len(seeds), len(self.ids)))
        for k, s in enumerate(seeds):
            d = by_seed[s]
            if sorted(d.trajectory_ids) != self.ids:
                raise ValueError("seeds of one detector were scored on different episodes")
            pos = {t: i for i, t in enumerate(d.trajectory_ids)}
            order = [pos[t] for t in self.ids]
            self.scores[k] = episode_scores(d.step_scores, d.horizons)[order]
            if k == 0:
                self.labels = np.asarray(d.labels).astype(int)[order]
                self.tasks = np.asarray(d.task_ids).astype(int)[order]
            elif not (np.array_equal(self.labels, np.asarray(d.labels).astype(int)[order])
                      and np.array_equal(self.tasks, np.asarray(d.task_ids).astype(int)[order])):
                raise ValueError("seeds disagree on labels or tasks")


def group_by_layer(score_sets: dict[tuple[int, int], EvalInput]) -> dict[int, EpisodeScores]:
    by: dict[int, dict[int, EvalInput]] = {}
    for (layer, seed), d in score_sets.items():
        by.setdefault(int(layer), {})[int(seed)] = d
    out = {l: EpisodeScores(v) for l, v in by.items()}
    ref = next(iter(out.values()))
    for l, e in out.items():
        if e.ids != ref.ids:
            raise ValueError(f"layer {layer_label(l)} was scored on different episodes than layer "
                             f"{layer_label(next(iter(out)))}; detectors must share the episodes to be paired")
    return out


def task_resamples(labels: np.ndarray, n_boot: int, seed: int, task: int):
    """(pos_idx [B, n1], neg_idx [B, n0]) into the task's episodes (positions within the task, canonical order)."""
    pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    rng = np.random.default_rng([int(seed), int(task)])
    return (pos[rng.integers(0, len(pos), (n_boot, len(pos)))] if len(pos) else np.zeros((n_boot, 0), int),
            neg[rng.integers(0, len(neg), (n_boot, len(neg)))] if len(neg) else np.zeros((n_boot, 0), int))


def task_cis(score_sets: dict[tuple[int, int], EvalInput], n_boot: int = 1000, ci: float = 0.95, seed: int = 0):
    """(table, draws). table: one row per layer x task (and task 'mean'); draws: dict with layers, tasks,
    draws [L, T, B], taskmean [L, B], point [L, T] for paired comparisons."""
    layers = group_by_layer(score_sets)
    order = layer_order(layers)
    ref = layers[order[0]]
    tasks = sorted(np.unique(ref.tasks).tolist())
    draws = np.full((len(order), len(tasks), n_boot), np.nan)
    point = np.full((len(order), len(tasks)), np.nan)
    rows = []
    lo_q, hi_q = 100 * (1 - ci) / 2, 100 * (1 + ci) / 2
    for ti, task in enumerate(tasks):
        sel = np.flatnonzero(ref.tasks == task)
        y = ref.labels[sel]
        p_idx, n_idx = task_resamples(y, n_boot, seed, task)
        for li, layer in enumerate(order):
            e = layers[layer]
            s = e.scores[:, sel]                                         # [seeds, n_task]
            per_seed_point = np.array([auc_pos_neg(r[y == 1][None], r[y == 0][None])[0] for r in s])
            boot = np.mean([auc_pos_neg(r[p_idx], r[n_idx]) for r in s], axis=0)
            draws[li, ti], point[li, ti] = boot, np.mean(per_seed_point)
            fin = boot[np.isfinite(boot)]
            rows.append({"layer": layer, "layer_label": layer_label(layer), "task_id": str(task),
                         "roc_auc": point[li, ti],
                         "roc_auc_std": float(np.std(per_seed_point, ddof=1)) if len(s) > 1 else np.nan,
                         "ci_low": float(np.percentile(fin, lo_q)) if fin.size else np.nan,
                         "ci_high": float(np.percentile(fin, hi_q)) if fin.size else np.nan,
                         "n_episodes": len(sel), "n_failures": int(y.sum()), "n_seeds": len(s), "n_boot": n_boot})
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            taskmean = np.nanmean(draws, axis=1)
            tm_point = np.nanmean(point, axis=1)
    for li, layer in enumerate(order):
        fin = taskmean[li][np.isfinite(taskmean[li])]
        rows.append({"layer": layer, "layer_label": layer_label(layer), "task_id": MEAN_TASK, "roc_auc": tm_point[li],
                     "roc_auc_std": np.nan,
                     "ci_low": float(np.percentile(fin, lo_q)) if fin.size else np.nan,
                     "ci_high": float(np.percentile(fin, hi_q)) if fin.size else np.nan,
                     "n_episodes": len(ref.ids), "n_failures": int(ref.labels.sum()),
                     "n_seeds": len(layers[layer].seeds), "n_boot": n_boot})
    t = pd.DataFrame(rows)
    t["below_chance"] = t.roc_auc < CHANCE
    t["ci_excludes_chance"] = (t.ci_low > CHANCE) | (t.ci_high < CHANCE)
    t["_o"] = t.layer.map({l: i for i, l in enumerate(order)})
    t["_t"] = t.task_id.map(lambda x: 10 ** 6 if x == MEAN_TASK else int(x))
    t = t.sort_values(["_o", "_t"]).drop(columns=["_o", "_t"]).reset_index(drop=True)
    return t, {"layers": np.array(order), "tasks": np.array(tasks), "draws": draws, "point": point,
               "taskmean": taskmean, "n_boot": n_boot, "seed": seed, "ci": ci}


# ------------------------------------------------------------------------------------- paired comparisons
def paired_diff(draws: dict, task: int, a: int, b: int, ci: float = 0.95) -> dict:
    """a - b on one task: point difference of the seed-mean ROC-AUCs, paired percentile CI, share of resamples with
    a difference <= 0."""
    layers, tasks = list(draws["layers"]), list(draws["tasks"])
    ti, ia, ib = tasks.index(task), layers.index(a), layers.index(b)
    d = draws["draws"][ia, ti] - draws["draws"][ib, ti]
    d = d[np.isfinite(d)]
    lo, hi = (np.percentile(d, 100 * (1 - ci) / 2), np.percentile(d, 100 * (1 + ci) / 2)) if d.size else (np.nan,) * 2
    return {"diff": float(draws["point"][ia, ti] - draws["point"][ib, ti]), "ci_low": float(lo), "ci_high": float(hi),
            "frac_resamples_le_0": float(np.mean(d <= 0)) if d.size else np.nan}


def pattern_check(draws: dict, tasks=(8, 9), early=range(1, 21), late=range(27, 34), ref: int = 32,
                  ci: float = 0.95, counts: pd.DataFrame | None = None) -> pd.DataFrame:
    """For each task: best early-middle layer vs best late layer vs `ref` (L32). "Best" is the argmax of the point
    estimate on the SAME data the CI is computed on, so its advantage is optimistic (winner's curse)."""
    layers = list(draws["layers"])
    rows = []
    for task in tasks:
        if task not in list(draws["tasks"]):
            continue
        ti = list(draws["tasks"]).index(task)
        pts = {l: draws["point"][layers.index(l), ti] for l in layers}

        def best(cands):
            c = [l for l in cands if l in pts and np.isfinite(pts[l])]
            return max(c, key=lambda l: pts[l]) if c else None
        em, lt = best(early), best(late)
        if em is None or lt is None or ref not in pts:
            continue
        row = {"task_id": task, "best_early_middle_layer": em, "best_early_middle_auc": pts[em],
               "best_late_layer": lt, "best_late_auc": pts[lt], "ref_layer": ref, "ref_auc": pts[ref]}
        for name, (a, b) in {"em_minus_ref": (em, ref), "em_minus_late": (em, lt), "late_minus_ref": (lt, ref)}.items():
            p = paired_diff(draws, task, a, b, ci)
            row.update({f"{name}": p["diff"], f"{name}_ci_low": p["ci_low"], f"{name}_ci_high": p["ci_high"],
                        f"{name}_frac_le_0": p["frac_resamples_le_0"]})
        if counts is not None:
            c = counts[counts.task_id.astype(str) == str(task)].iloc[0]
            row.update(n_episodes=int(c.n_episodes), n_failures=int(c.n_failures),
                       n_successes=int(c.n_episodes - c.n_failures))
        row["early_middle_range"] = f"{min(early)}-{max(early)}"
        row["late_range"] = f"{min(late)}-{max(late)}"
        row["selection_note"] = ("best layers are picked on the same episodes the CIs use: their advantage over "
                                 "L32 is optimistic (winner's curse); treat a CI excluding 0 as suggestive only")
        rows.append(row)
    return pd.DataFrame(rows)


def save_draws(path: Path, draws: dict) -> None:
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in draws.items()})


def load_draws(path: Path) -> dict:
    with np.load(path) as z:
        out = {k: z[k] for k in z.files}
    for k in ("n_boot", "seed"):
        out[k] = int(out[k])
    out["ci"] = float(out["ci"])
    out["layers"] = out["layers"].astype(int)
    out["tasks"] = out["tasks"].astype(int)
    return out
