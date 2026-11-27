#!/usr/bin/env python
"""Per-task diagnosis on seen data (W3 analysis 2; task 4 is highlighted). Reads episodes.csv and saved scores only.

    python scripts/analyses/task4_diagnosis.py --cache <cache>/v1 --scores <R1 sweep folder> --out <dir> \
        [--layers 29 31 32] [--focus-task 4] \
        [--safe "SAFE MLP raw=experiments/results/C1_safe_mlp/scores_seen_val_s0.csv,..._s1.csv,..._s2.csv"] \
        [--safe "SAFE MLP norm=<C1_safe_mlp_norm>/scores_seen_val_s0.csv,..."] [--compare-layer 32]

--cache and --scores are both optional (no --cache: no episode table; no --scores: SAFE scores only).
Outputs:
    task_episodes.csv        per task x split (train, seen_val, train+seen_val): counts, success/failure lengths,
                             task_min_step, how many episodes run past the horizon (truncated) or end within it,
                             median steps scored and fraction of the episode scored
    episode_scores.csv       per detector x seed x seen_val episode: B4 episode score, step of the max (B6 only),
                             horizon, length. Detectors: "B6 L<layer>" from the sweep, and each --safe name
    score_summary.csv        per detector x task (and 'all') x outcome: score quantiles, per-task ROC-AUC (seed
                             mean/std), median position of the max within the horizon, share of maxima at step 0
    compare_<a>_vs_<b>.csv   per task (and mean): ROC-AUC of "B6 L<compare-layer>" and of each SAFE detector with
                             stratified bootstrap 95% CIs and the paired difference (same resampled episodes); without
                             --scores, the SAFE detectors are compared with each other
    task_scores.png          episode scores per task, successes vs failures, one panel per detector
unseen_test rows of episodes.csv are dropped on load; no feature file is opened.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from failure_prob.analysis import task4 as T  # noqa: E402


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=None, help="cache version folder (for episodes.csv)")
    ap.add_argument("--scores", type=Path, default=None, help="depth-sweep run folder with rows/*.scores.npz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=list(T.DEFAULT_LAYERS))
    ap.add_argument("--focus-task", type=int, default=4)
    ap.add_argument("--safe", action="append", default=[], metavar="NAME=CSV[,CSV...]",
                    help="SAFE MLP seen_val episode scores (scores_seen_val_s{S}.csv), repeatable")
    ap.add_argument("--compare-layer", type=int, default=32)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    if a.scores is None and not a.safe and a.cache is None:
        ap.error("give --cache, --scores and/or --safe")
    a.out.mkdir(parents=True, exist_ok=True)

    ep = None
    if a.cache is not None:
        ep = T.seen_episodes(a.cache)
        tab = T.episode_table(ep)
        tab.to_csv(a.out / "task_episodes.csv", index=False)
        print(f"wrote {a.out / 'task_episodes.csv'}")
        cols = ["task_id", "n_episodes", "n_success", "n_failure", "task_min_step", "success_len_median",
                "failure_len_median", "failure_n_truncated", "failure_n_within_horizon", "success_n_truncated",
                "failure_steps_scored_median", "failure_frac_scored_median", "success_frac_scored_median"]
        print("train+seen_val:\n" + tab[tab.split == "train+seen_val"][cols].to_string(index=False))
    parts = []
    layers = sorted(set(a.layers) | ({a.compare_layer} if a.safe else set()))
    if a.scores is not None:
        parts.append(T.episode_scores_long(a.scores, ep, layers))
    safe_names = []
    for spec in a.safe:
        name, sep, paths = spec.partition("=")
        if not sep or not paths:
            ap.error(f"--safe {spec!r}: expected NAME=CSV[,CSV...]")
        safe_names.append(name.strip())
        parts.append(T.read_safe_scores(name.strip(), [Path(p) for p in paths.split(",")], ep, a.compare_layer))
    if not parts:
        return
    long = pd.concat(parts, ignore_index=True)
    long.insert(0, "split", "seen_val")
    long.to_csv(a.out / "episode_scores.csv", index=False)
    summ = T.score_summary(long)
    summ.insert(0, "split", "seen_val")
    summ.to_csv(a.out / "score_summary.csv", index=False)
    print(f"wrote {a.out / 'episode_scores.csv'} and {a.out / 'score_summary.csv'}")
    show = summ[summ.task_id.isin([str(a.focus_task), "all"])]
    print(f"seen_val, task {a.focus_task} vs all tasks:\n" + show[
        ["detector", "task_id", "outcome", "n", "score_median", "score_q10", "score_q90", "roc_auc", "roc_auc_std",
         "peak_step_frac_median", "peak_at_step0_frac"]].round(3).to_string(index=False))

    pairs = []
    if a.scores is not None:
        pairs = [(T.b6_name(a.compare_layer), s) for s in safe_names]
    elif len(safe_names) > 1:
        pairs = [(safe_names[i], safe_names[j]) for i in range(len(safe_names)) for j in range(i + 1, len(safe_names))]
    for x, y in pairs:
        c = T.compare_detectors(long, x, y, a.n_boot)
        c.insert(0, "split", "seen_val")
        path = a.out / f"compare_{_slug(x)}_vs_{_slug(y)}.csv"
        c.to_csv(path, index=False)
        r = c[c.task_id == str(a.focus_task)].iloc[0]
        print(f"task {a.focus_task} (seen_val, {r.n_failures}/{r.n_episodes} failures): {x} {r.a_roc_auc:.3f} "
              f"[{r.a_ci_low:.3f}, {r.a_ci_high:.3f}] vs {y} {r.b_roc_auc:.3f} [{r.b_ci_low:.3f}, {r.b_ci_high:.3f}]; "
              f"difference {r.diff_a_minus_b:+.3f} [{r.diff_ci_low:+.3f}, {r.diff_ci_high:+.3f}] (paired); wrote {path}")
    if not a.no_plot:
        png = T.plot_scores(long, a.out / "task_scores.png",
                            f"seen_val episode scores by task (task {a.focus_task} shaded)",
                            "Episode score = B4 score (max per-step score up to H = min(length, task_min_step)), "
                            "averaged over training seeds. Bars = medians. Scales differ between detectors.",
                            a.focus_task)
        print(f"wrote {png}")


if __name__ == "__main__":
    main()
