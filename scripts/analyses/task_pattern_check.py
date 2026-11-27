#!/usr/bin/env python
"""Task pattern check: for tasks 8 and 9 (default), the best early-middle layer (1-20) vs the best late layer (27-33)
vs L32, with paired per-task bootstrap CIs of the differences. Reads the output of scripts/analyses/task_ci.py.

    python scripts/analyses/task_pattern_check.py --ci-dir <task_ci out dir> --name R1 [--tasks 8 9] \
        [--early 1-20] [--late 27-33] [--ref 32]

"Best" is the argmax of the point estimate on the SAME episodes the CIs are computed on, so the best layer's
advantage over L32 is optimistic (winner's curse). Writes <ci-dir>/pattern_check_<name>.csv and prints a summary.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from failure_prob.analysis import task_ci as TC  # noqa: E402
from failure_prob.engine.depth_sweep import parse_layers  # noqa: E402


def summarize(pc: pd.DataFrame, split: str) -> str:
    lines = []
    for r in pc.itertuples():
        few = f"; only {r.n_successes} successes" if getattr(r, "n_successes", 99) < 5 else ""
        lines.append(
            f"task {r.task_id} ({split}, {getattr(r, 'n_failures', '?')}/{getattr(r, 'n_episodes', '?')} failures{few}): "
            f"best early-middle L{r.best_early_middle_layer} {r.best_early_middle_auc:.3f}, best late "
            f"L{r.best_late_layer} {r.best_late_auc:.3f}, L{r.ref_layer} {r.ref_auc:.3f}; "
            f"early-middle - L{r.ref_layer} = {r.em_minus_ref:+.3f} [{r.em_minus_ref_ci_low:+.3f}, "
            f"{r.em_minus_ref_ci_high:+.3f}] (paired 95% CI; best picked on the same data: optimistic)")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ci-dir", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tasks", type=int, nargs="+", default=[8, 9])
    ap.add_argument("--early", default="1-20")
    ap.add_argument("--late", default="27-33")
    ap.add_argument("--ref", type=int, default=32)
    a = ap.parse_args(argv)
    table = pd.read_csv(a.ci_dir / f"task_ci_{a.name}.csv", dtype={"task_id": str})
    draws = TC.load_draws(a.ci_dir / f"task_ci_{a.name}_boot.npz")
    split = str(table.split.iloc[0]) if "split" in table else "?"
    pc = TC.pattern_check(draws, a.tasks, parse_layers(a.early), parse_layers(a.late), a.ref, draws["ci"],
                          counts=table[table.task_id != TC.MEAN_TASK])
    pc.insert(0, "split", split)
    pc.insert(0, "run", a.name)
    out = a.ci_dir / f"pattern_check_{a.name}.csv"
    pc.to_csv(out, index=False)
    print(summarize(pc, split))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
