"""Read W1's LOTO output (branch akash/loto: failure_prob/engine/loto.py, docs/loto.md) without importing it.

Layout written by loto.run_detector / loto.save_scores / loto.aggregate:

    <loto_out>/<detector>/config.json                detector ("L07" | "avg" | "F3"), layer (int or null), layer_name,
                                                     seeds, folds = [{held_out, train_tasks, test_trajectory_ids}]
    <loto_out>/<detector>/rows/task{T}_seed{S}.json  one row per (held-out task, seed); "completed": true when done
    <loto_out>/<detector>/rows/task{T}_seed{S}.scores.npz
                                                     the held-out task's OOF scores: step_scores (flat float32, FULL
                                                     length) + offsets, labels, horizons (min(length, task_min_step)),
                                                     task_ids, trajectory_ids, episode_scores (B4)
    <loto_out>/per_task.csv                          detector, layer, layer_name, task_id, n_episodes, n_failures,
                                                     roc_auc_mean, roc_auc_std, roc_auc_ci95_low/high, roc_auc_seed{S}

load_loto_oof_scores() mirrors loto.load_oof: per seed, the folds of config.json are concatenated in config order,
a seed is used only when every fold's row is completed and has its scores file, and every episode must appear exactly
once. It returns full-length per-step scores (as EvalInput), which loto.load_oof reduces to episode scores.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from failure_prob.analysis.common import check_seen_only, layer_code
from failure_prob.engine.depth_sweep import load_eval_input
from failure_prob.engine.sweep_plugins import EvalInput

PER_TASK_COLUMNS = {"layer_col": "detector", "task_col": "task_id", "value_col": "roc_auc_mean",
                    "std_col": "roc_auc_std", "ci_low_col": "roc_auc_ci95_low", "ci_high_col": "roc_auc_ci95_high"}


def detector_dirs(root: Path) -> list[Path]:
    dirs = sorted(p.parent for p in Path(root).glob("*/config.json"))
    if not dirs:
        raise FileNotFoundError(f"no LOTO detector folders (<detector>/config.json) under {root}")
    return dirs


def _row_complete(json_path: Path, detector: str, task: int, seed: int) -> bool:
    try:
        row = json.loads(json_path.read_text())
    except (OSError, ValueError):
        return False
    return (row.get("detector"), row.get("held_out_task"), row.get("seed")) == (detector, task, seed) \
        and row.get("completed") is True and json_path.with_name(json_path.stem + ".scores.npz").exists()


def load_detector(det_dir: Path, seeds=None, log=print) -> dict[int, EvalInput]:
    """{seed: EvalInput over all OOF episodes, in fold order} for one detector folder."""
    det_dir = Path(det_dir)
    conf = json.loads((det_dir / "config.json").read_text())
    det, folds = conf["detector"], conf["folds"]
    ids = [t for f in folds for t in f["test_trajectory_ids"]]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{det_dir}: an episode is in two folds")
    out = {}
    for seed in conf["seeds"]:
        if seeds is not None and int(seed) not in seeds:
            continue
        paths = [det_dir / "rows" / f"task{int(f['held_out'])}_seed{int(seed)}.json" for f in folds]
        if not all(_row_complete(p, det, int(f["held_out"]), int(seed)) for p, f in zip(paths, folds)):
            log(f"LOTO {det} seed {seed}: not every fold is complete; left out")
            continue
        parts = [load_eval_input(p.with_name(p.stem + ".scores.npz")) for p in paths]
        got = [t for d in parts for t in d.trajectory_ids]
        if got != ids:
            raise ValueError(f"{det_dir} seed {seed}: OOF episodes do not match the folds (each exactly once)")
        d = EvalInput([s for p in parts for s in p.step_scores], np.concatenate([p.labels for p in parts]),
                      np.concatenate([p.horizons for p in parts]), np.concatenate([p.task_ids for p in parts]), got)
        check_seen_only(d, str(det_dir))
        out[int(seed)] = d
    return out


def load_loto_oof_scores(root: Path, layers=None, seeds=None, log=print) -> dict[tuple[int, int], EvalInput]:
    """{(layer code, seed): EvalInput} for every detector under a LOTO output folder (L00-L33 -> 0-33, avg -> -1,
    F3 -> -3). Same shape as common.load_sweep_scores()."""
    out = {}
    for d in detector_dirs(root):
        code = layer_code(json.loads((d / "config.json").read_text())["detector"])
        if layers is not None and code not in layers:
            continue
        for seed, ev in load_detector(d, seeds, log).items():
            out[(code, seed)] = ev
    if not out:
        raise FileNotFoundError(f"no complete LOTO detector seeds under {root}")
    return out
