#!/usr/bin/env python
"""Linear CKA between all cache layers (+ the avg pseudo-layer) on sampled train + seen_val steps (W3 analysis 4).

    python scripts/analyses/cka.py --cache <cache>/v1 --out <dir> [--n-steps 4000] [--seed 0] [--pool mean] \
        [--layers 0-33] [--no-avg] [--read mmap|sequential]

Writes cka.npz (layers, labels, n_steps, {standard,debiased}_{raw,trainnorm} 35x35), cka_<kind>_<variant>.csv,
cka_late27-33_<kind>_<variant>.csv, sample_index.csv, cka_config.json, cka_raw.png, cka_trainnorm.png,
cka_late27-33.png. Definitions and memory: failure_prob/analysis/cka.py. unseen_test is never opened.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from failure_prob.analysis import cka as C  # noqa: E402
from failure_prob.engine.depth_sweep import AVG_LAYER, parse_layers  # noqa: E402


def log(msg: str) -> None:
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {msg}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-steps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", default="mean", choices=["mean", "first", "last"])
    ap.add_argument("--layers", default=None, help="e.g. 0-33 (default: every cache layer)")
    ap.add_argument("--no-avg", action="store_true", help="leave out the avg pseudo-layer")
    ap.add_argument("--read", default="mmap", choices=["mmap", "sequential"],
                    help="mmap: np.load(mmap_mode='r') and gather the sampled rows (default); sequential: read each "
                         "layer file whole with the depth sweep's stall-safe reader (more I/O, ~0.7 GB RAM per file)")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)
    layers = None
    if a.layers:
        layers = [l for l in parse_layers(a.layers) if l != AVG_LAYER]
    t0 = time.time()
    written = C.compute(a.cache, a.out, a.n_steps, a.seed, a.pool, layers, not a.no_avg, a.read, log)
    for k, p in written.items():
        log(f"{k}: {p}")
    if not a.no_plot:
        for p in C.plot_matrices(written["npz"], a.out,
                                 caption=f"Steps sampled with seed {a.seed}, stratified by episode (train + seen_val); "
                                         f"{a.pool} pooling; debiased = unbiased HSIC. raw = as stored; trainnorm = "
                                         "z-scored with train-split statistics."):
            log(f"plot: {p}")
    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
