#!/usr/bin/env python
"""Per-task diagnosis on seen data (W3 analysis 2; task 4 is highlighted). Reads episodes.csv and saved scores only.

    python scripts/analyses/task4_diagnosis.py --cache <cache>/v1 --scores <R1 sweep folder> --out <dir> \
        [--layers 29 31 32] [--focus-task 4]

Outputs:
    task_episodes.csv        per task x split (train, seen_val, train+seen_val): counts, success/failure lengths,
                             task_min_step, how many episodes run past the horizon (truncated) or end within it,
                             median steps scored and fraction of the episode scored
    episode_scores.csv       per layer x seed x seen_val episode: B4 episode score, step of the max, horizon, length
    score_summary.csv        per layer x task (and 'all') x outcome: score quantiles, per-task ROC-AUC (seed mean/std),
                             median position of the max within the horizon, share of episodes whose max is step 0
    task_scores.png          episode scores per task, successes vs failures, one panel per layer
unseen_test rows of episodes.csv are dropped on load; no feature file is opened.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from failure_prob.analysis import task4 as T  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, required=True, help="cache version folder (for episodes.csv)")
    ap.add_argument("--scores", type=Path, default=None, help="depth-sweep run folder with rows/*.scores.npz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=list(T.DEFAULT_LAYERS))
    ap.add_argument("--focus-task", type=int, default=4)
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)

    ep = T.seen_episodes(a.cache)
    tab = T.episode_table(ep)
    tab.to_csv(a.out / "task_episodes.csv", index=False)
    print(f"wrote {a.out / 'task_episodes.csv'}")
    cols = ["task_id", "n_episodes", "n_success", "n_failure", "task_min_step", "success_len_median",
            "failure_len_median", "failure_n_truncated", "failure_n_within_horizon", "success_n_truncated",
            "failure_steps_scored_median", "failure_frac_scored_median", "success_frac_scored_median"]
    print("train+seen_val:\n" + tab[tab.split == "train+seen_val"][cols].to_string(index=False))
    if a.scores is None:
        return
    long = T.episode_scores_long(a.scores, ep, a.layers)
    long.to_csv(a.out / "episode_scores.csv", index=False)
    summ = T.score_summary(long)
    summ.to_csv(a.out / "score_summary.csv", index=False)
    print(f"wrote {a.out / 'episode_scores.csv'} and {a.out / 'score_summary.csv'}")
    show = summ[summ.task_id.isin([str(a.focus_task), "all"])]
    print(f"seen_val, task {a.focus_task} vs all tasks:\n" + show[
        ["layer_label", "task_id", "outcome", "n", "score_median", "score_q10", "score_q90", "roc_auc", "roc_auc_std",
         "peak_step_frac_median", "peak_at_step0_frac"]].round(3).to_string(index=False))
    if not a.no_plot:
        png = T.plot_scores(long, a.out / "task_scores.png",
                            f"seen_val episode scores by task (task {a.focus_task} shaded), source {a.scores.name}",
                            "Episode score = B4 score (max per-step logit up to H = min(length, task_min_step)), "
                            "averaged over training seeds. Bars = medians.", a.focus_task)
        print(f"wrote {png}")


if __name__ == "__main__":
    main()
