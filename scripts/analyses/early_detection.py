#!/usr/bin/env python
"""Early detection by layer (W3 analysis 3). Reads saved per-step seen_val scores only; trains nothing.

    # the R1 run folder on CARC (rows/L{LL|avg}_seed{S}.scores.npz, written by every depth-sweep row)
    python scripts/analyses/early_detection.py --scores <R1 sweep folder> --out <dir> \
        --reference experiments/results/depth_sweep/mean-trainnorm-train_full-framework_mlp_b6-b4
    # W1 LOTO out-of-fold scores: <loto_out> holds L00/ ... L33/, avg/, F3/ (failure_prob/analysis/loto_io.py)
    python scripts/analyses/early_detection.py --scores <loto folder> --kind loto --split loto_oof --out <dir>

Episode score at fraction f = max step score over steps [0, max(1, ceil(f * H))), H = min(length, task_min_step).
Writes early_detection_per_seed.csv, early_detection.csv (mean/std over seeds), reproduction_check.csv (fraction 1.0
vs the reference run's results.csv / summary.csv), early_detection_lines.png, early_detection_heatmap.png.
Exit code 5 if the reproduction check exceeds --tolerance.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from failure_prob.analysis import early as E  # noqa: E402
from failure_prob.analysis.common import layer_code  # noqa: E402
from failure_prob.engine.depth_sweep import parse_layers  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, required=True, help="depth-sweep run folder, or LOTO score folder")
    ap.add_argument("--kind", default="sweep", choices=["sweep", "loto"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="seen_val", help="label for the outputs (seen_val, or loto_oof)")
    ap.add_argument("--fractions", type=float, nargs="+", default=list(E.FRACTIONS))
    ap.add_argument("--layers", default=None, help="e.g. 0-33,avg (default: every layer with scores)")
    ap.add_argument("--plot-layers", default="29,31,32,avg", help="lines in the line plot (default %(default)s)")
    ap.add_argument("--reference", type=Path, default=None,
                    help="folder with the run's committed results.csv / summary.csv (fraction-1.0 check)")
    ap.add_argument("--tolerance", type=float, default=1e-9, help="max abs diff allowed in the check")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    if a.split == "unseen_test":
        ap.error("early detection is for seen_val / LOTO scores only")
    if 1.0 not in a.fractions:
        a.fractions.append(1.0)                       # always keep the B4 score for the check

    layers = parse_layers(a.layers) if a.layers else None
    sets = E.load_score_sets(a.scores, a.kind, layers)
    print(f"loaded {len(sets)} (layer, seed) score sets from {a.kind} source; "
          f"{len(next(iter(sets.values())).labels)} {a.split} episodes each")
    table = E.early_table(sets, sorted(set(a.fractions)))
    table.insert(0, "split", a.split)
    summary = E.summarize(table)
    summary.insert(0, "split", a.split)
    a.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out / "early_detection_per_seed.csv", index=False)
    summary.to_csv(a.out / "early_detection.csv", index=False)
    print(f"wrote {a.out / 'early_detection_per_seed.csv'} and {a.out / 'early_detection.csv'}")

    rc = 0
    if a.reference is not None:
        res, summ = a.reference / "results.csv", a.reference / "summary.csv"
        check = E.reproduction_check(table, res if res.exists() else None, summ if summ.exists() else None)
        check.to_csv(a.out / "reproduction_check.csv", index=False)
        diff_cols = [c for c in check.columns if c.startswith("absdiff")]
        worst = float(check[diff_cols].max().max()) if diff_cols else float("nan")
        print(f"reproduction check at fraction 1.0 vs {a.reference.name}: max abs diff {worst:.3e} over "
              f"{len(check)} layers ({', '.join(diff_cols)}); wrote {a.out / 'reproduction_check.csv'}")
        if not worst <= a.tolerance:
            print(f"REPRODUCTION CHECK FAILED: {worst:.3e} > tolerance {a.tolerance:g}")
            rc = 5

    plot_layers = [layer_code(t) for t in a.plot_layers.split(",") if t.strip()]   # in the order given
    for layer in plot_layers:
        s = summary[summary.layer == layer]
        if len(s):
            print(f"L{E.layer_label(layer)}: " + ", ".join(
                f"{int(r.fraction * 100)}% {r.roc_auc_mean:.3f}/{r.roc_auc_taskmean_mean:.3f}" for r in s.itertuples())
                + "  (pooled / task-mean ROC-AUC, mean over seeds)")
    if not a.no_plot:
        caption = (f"{a.split}, source {a.scores.name} ({a.kind}). Episode score = max step score over the first "
                   "max(1, ceil(f*H)) steps, H = min(length, task_min_step); B4 metrics; mean over training seeds.")
        title = f"Early detection by layer ({a.split})"
        E.plot_lines(summary, a.out / "early_detection_lines.png", plot_layers, title, caption)
        E.plot_layer_fraction_heatmap(summary, a.out / "early_detection_heatmap.png", title + ": layer x fraction",
                                      caption)
        print(f"wrote {a.out / 'early_detection_lines.png'} and {a.out / 'early_detection_heatmap.png'}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
