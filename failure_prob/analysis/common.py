"""Shared helpers for the W3 analyses. Nothing here opens a feature file."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from failure_prob.engine.depth_sweep import AVG_LAYER, load_eval_input, parse_layer
from failure_prob.engine.sweep_plugins import EvalInput
from failure_prob.protocol import UNSEEN_TASKS

SCORE_FILE = re.compile(r"^L(\d+|avg)_seed(\d+)\.scores\.npz$")

# Reference palette (dataviz skill): diverging red <-> gray <-> blue, categorical slots in fixed order.
RED, MID, BLUE = "#ec4647", "#efefef", "#2370cd"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2 = "#191919", "#666666"


def require_matplotlib():
    """Import matplotlib with the Agg backend, or fail with a clear message."""
    try:
        import matplotlib
    except ImportError:
        raise SystemExit("matplotlib is not installed in this environment; install it or pass --no-plot") from None
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("red_gray_blue", [RED, MID, BLUE])


F3_LAYER = -3                      # W1's LOTO "F3" detector (static-weight fusion), drawn after avg
PSEUDO = {AVG_LAYER: "avg", F3_LAYER: "F3"}


def layer_label(layer) -> str:
    """-1 -> 'avg', -3 -> 'F3', 7 -> '7'."""
    return PSEUDO.get(int(layer), str(int(layer)))


def layer_code(token) -> int:
    """7, '7', '7.0', 'L07', -1, 'avg', 'F3' -> the integer code used in every table (avg -1, F3 -3)."""
    s = str(token).strip()
    low = s.lower()
    if low in ("avg", str(AVG_LAYER)):
        return AVG_LAYER
    if low in ("f3", str(F3_LAYER)):
        return F3_LAYER
    if low[:1] == "l" and low[1:].isdigit():
        return int(low[1:])
    return int(float(s))


def layer_order(layers) -> list[int]:
    """Cache layers ascending, then avg, then F3."""
    layers = sorted({int(l) for l in layers})
    return [l for l in layers if l >= 0] + [p for p in (AVG_LAYER, F3_LAYER) if p in layers]


def sweep_score_files(sweep_dir: Path) -> dict[tuple[int, int], Path]:
    """{(layer, seed): path} for every rows/L{LL|avg}_seed{S}.scores.npz of a depth-sweep folder.

    These files hold exactly what the B4 evaluator saw for that row (depth_sweep._save_eval_input): full-length
    per-step seen_val scores, labels, horizons min(length, task_min_step), task ids, trajectory ids."""
    rows = Path(sweep_dir) / "rows"
    if not rows.is_dir():
        raise FileNotFoundError(f"{rows} does not exist (expected a depth-sweep output folder)")
    out = {}
    for f in sorted(rows.iterdir()):
        m = SCORE_FILE.match(f.name)
        if m:
            out[(parse_layer(m.group(1)), int(m.group(2)))] = f
    if not out:
        raise FileNotFoundError(f"no L*_seed*.scores.npz under {rows}")
    return out


def check_seen_only(data: EvalInput, where: str) -> None:
    bad = sorted(set(np.asarray(data.task_ids).tolist()) & set(UNSEEN_TASKS))
    if bad:
        raise ValueError(f"{where}: scores of unseen tasks {bad}; these analyses use seen tasks only")


def load_sweep_scores(sweep_dir: Path, layers=None, seeds=None) -> dict[tuple[int, int], EvalInput]:
    """Load the depth sweep's saved seen_val scores, optionally restricted to some layers / seeds."""
    out = {}
    for (layer, seed), f in sweep_score_files(sweep_dir).items():
        if (layers is not None and layer not in layers) or (seeds is not None and seed not in seeds):
            continue
        d = load_eval_input(f)
        check_seen_only(d, str(f))
        out[(layer, seed)] = d
    return out


def subset(d: EvalInput, idx) -> EvalInput:
    idx = np.asarray(idx, dtype=int)
    return EvalInput([d.step_scores[i] for i in idx], np.asarray(d.labels)[idx], np.asarray(d.horizons)[idx],
                     np.asarray(d.task_ids)[idx], [d.trajectory_ids[i] for i in idx])
