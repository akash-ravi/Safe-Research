"""Linear CKA between layers of the cached features (W3 analysis 4). numpy, float64, features centered.

    standard  CKA(X, Y) = <Kc, Lc>_F / (||Kc||_F ||Lc||_F),  Kc = Xc Xc^T, Xc = X - column means
              (Kornblith et al. 2019, linear kernel; = ||Xc^T Yc||_F^2 / (||Xc^T Xc||_F ||Yc^T Yc||_F))
    debiased  the same ratio with the unbiased HSIC estimator (Song et al. 2012) in place of <Kc, Lc>
              (Nguyen et al. 2021 / Kornblith's reference code `debiased=True`, applied to the centered Grams).
              Standard linear CKA is biased upward when the number of samples is not much larger than the feature
              dimension (here n ~ 4000 steps, d = 4096), so read the debiased matrix as the main one.

Steps are sampled (seeded) from train + seen_val episodes, stratified by episode (equal share per episode, the
remainder to randomly chosen episodes, uniformly over each episode's steps). For each layer only the sampled rows are
read (np.load(mmap_mode="r"), one layer at a time) and kept as float16 (the cache's own values); Grams are float64.
Memory ~ L * n^2 * 8 bytes for the Grams (35 x 4000^2 x 8 = 4.5 GB) + L * n * d * 2 bytes for the rows (1.1 GB).
unseen_test is never touched: only the train / seen_val files are opened (SeenOnlyCache's split check).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from failure_prob.analysis.common import TEXT, TEXT2, layer_label, require_matplotlib
from failure_prob.engine.depth_sweep import (ALLOWED_SPLITS, AVG_LAYER, SeenOnlyCache, _check_split,
                                             avg_layer_members, read_npy_sequential)

LATE_LAYERS = tuple(range(27, 34))


# ------------------------------------------------------------------------------------------------------ math
def center(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x - x.mean(axis=0, keepdims=True)


def centered_gram(x: np.ndarray) -> np.ndarray:
    xc = center(x)
    return xc @ xc.T


def _hsic_terms(grams: np.ndarray):
    """grams [m, n, n] centered Grams -> (biased inner products [m, m], unbiased HSIC [m, m])."""
    m, n, _ = grams.shape
    flat = grams.reshape(m, n * n)
    inner = flat @ flat.T                                   # <Kc, Lc>_F
    if n < 4:
        return inner, np.full_like(inner, np.nan)
    d = np.einsum("aii->ai", grams)                          # diagonals
    rows = grams.sum(axis=2) - d                             # K~ 1  (K~ = Kc with zero diagonal)
    tot = grams.sum(axis=(1, 2)) - d.sum(axis=1)             # 1^T K~ 1
    hsic_u = (inner - d @ d.T + np.outer(tot, tot) / ((n - 1) * (n - 2)) - 2.0 / (n - 2) * (rows @ rows.T)) \
        / (n * (n - 3))
    return inner, hsic_u


def cka_from_grams(grams: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(standard CKA [m, m], debiased CKA [m, m]) from stacked centered Grams."""
    inner, hsic_u = _hsic_terms(np.asarray(grams, dtype=np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        std = inner / np.sqrt(np.outer(np.diag(inner), np.diag(inner)))
        deb = hsic_u / np.sqrt(np.outer(np.diag(hsic_u), np.diag(hsic_u)))
    return std, deb


def linear_cka(x: np.ndarray, y: np.ndarray, debiased: bool = False) -> float:
    std, deb = cka_from_grams(np.stack([centered_gram(x), centered_gram(y)]))
    return float((deb if debiased else std)[0, 1])


# ------------------------------------------------------------------------------------------------------ sampling
def sample_steps(episodes: pd.DataFrame, n_steps: int, seed: int = 0, splits=ALLOWED_SPLITS) -> pd.DataFrame:
    """Seeded, episode-stratified sample of steps from the given (seen) splits.

    Each episode gets n_steps // n_episodes steps; the remainder goes one each to randomly chosen episodes. Steps are
    drawn without replacement, uniformly over the whole episode [0, length); an episode shorter than its share gives
    all its steps (so the total can fall short of n_steps; it is reported). Sorted by split, then file row."""
    for s in splits:
        _check_split(s)
    ep = episodes[episodes.split.isin(splits)].reset_index(drop=True)
    if not len(ep):
        raise ValueError(f"no episodes in splits {splits}")
    rng = np.random.default_rng(seed)
    quota = np.full(len(ep), n_steps // len(ep), dtype=int)
    quota[rng.choice(len(ep), n_steps % len(ep), replace=False)] += 1
    rows = []
    for q, e in zip(quota, ep.itertuples()):
        steps = np.sort(rng.choice(int(e.length), min(int(q), int(e.length)), replace=False))
        rows += [{"split": e.split, "trajectory_id": e.trajectory_id, "task_id": int(e.task_id),
                  "failure": int(e.failure), "step": int(t), "row": int(e.row_start + t)} for t in steps]
    out = pd.DataFrame(rows)
    out["_s"] = out.split.map({s: i for i, s in enumerate(splits)})
    return out.sort_values(["_s", "row"]).drop(columns="_s").reset_index(drop=True)


def read_rows(root: Path, pool: str, layer: int, sample: pd.DataFrame, splits=ALLOWED_SPLITS, read: str = "mmap",
              log=print) -> np.ndarray:
    """The sampled rows of one layer, in sample order, as stored (float16)."""
    parts = []
    for split in splits:
        _check_split(split)
        idx = sample.loc[sample.split == split, "row"].to_numpy()
        if not len(idx):
            continue
        path = Path(root) / "features" / pool / split / f"L{layer:02d}.npy"
        arr = np.load(path, mmap_mode="r") if read == "mmap" else read_npy_sequential(path, log=log)
        parts.append(np.array(arr[idx]))
        del arr
    return np.concatenate(parts)


# ------------------------------------------------------------------------------------------------------ driver
def compute(cache_dir: Path, out_dir: Path, n_steps: int = 4000, seed: int = 0, pool: str = "mean",
            layers=None, include_avg: bool = True, read: str = "mmap", log=print) -> dict:
    """Sample, read, and write CKA matrices (raw and train-normalized; standard and debiased). Returns paths."""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = SeenOnlyCache(Path(cache_dir), log=log)
    root = Path(cache._cache.root)
    names = cache.layer_names()
    layers = list(range(len(names))) if layers is None else [int(l) for l in layers]
    sample = sample_steps(cache.episodes, n_steps, seed)
    sample.to_csv(out_dir / "sample_index.csv", index=False)
    n = len(sample)
    log(f"sampled {n} steps from {sample.trajectory_id.nunique()} episodes "
        f"({', '.join(f'{s}: {int((sample.split == s).sum())}' for s in ALLOWED_SPLITS)}), seed {seed}")
    members = avg_layer_members(names) if include_avg else []
    need = sorted(set(layers) | set(members))
    mean, std = cache._cache.norm_stats(pool, need)          # train-split statistics, floor 1e-6 (the loader's)
    stat = {l: (mean[i].astype(np.float64), std[i].astype(np.float64)) for i, l in enumerate(need)}
    feats, avg = {}, None
    for l in need:
        x = read_rows(root, pool, l, sample, read=read, log=log)
        if l in layers:
            feats[l] = x
        if l in members:
            z = (x.astype(np.float64) - stat[l][0]) / stat[l][1]
            avg = z if avg is None else avg + z
        log(f"read layer {l} ({names[l]}): {x.shape} ({time.time() - t0:.0f} s)")
    order = list(layers) + ([AVG_LAYER] if include_avg else [])
    labels = [layer_label(l) for l in order]
    if include_avg:
        avg /= len(members)
    result = {"layers": np.array(order), "labels": np.array(labels), "n_steps": n, "seed": seed, "pool": pool}
    for variant in ("raw", "trainnorm"):
        grams = np.empty((len(order), n, n), dtype=np.float64)
        for i, l in enumerate(order):
            if l == AVG_LAYER:
                x = avg                                        # z-scored by definition in both variants
            else:
                x = feats[l].astype(np.float64)
                if variant == "trainnorm":
                    x = (x - stat[l][0]) / stat[l][1]
            xc = center(x)
            np.matmul(xc, xc.T, out=grams[i])
            del x, xc
        std_m, deb_m = cka_from_grams(grams)
        del grams
        result[f"standard_{variant}"], result[f"debiased_{variant}"] = std_m, deb_m
        log(f"{variant}: CKA matrices done ({time.time() - t0:.0f} s)")
    written = {"npz": out_dir / "cka.npz", "sample": out_dir / "sample_index.csv"}
    np.savez(written["npz"], **result)
    for variant in ("raw", "trainnorm"):
        for kind in ("standard", "debiased"):
            m = pd.DataFrame(result[f"{kind}_{variant}"], index=labels, columns=labels)
            m.index.name = "layer"
            p = out_dir / f"cka_{kind}_{variant}.csv"
            m.to_csv(p)
            written[f"{kind}_{variant}"] = p
            late = [layer_label(l) for l in LATE_LAYERS if l in layers]
            if late:
                p = out_dir / f"cka_late27-33_{kind}_{variant}.csv"
                m.loc[late, late].to_csv(p)
                written[f"late_{kind}_{variant}"] = p
    meta = {"n_steps": n, "n_steps_requested": n_steps, "seed": seed, "pool": pool, "splits": list(ALLOWED_SPLITS),
            "n_episodes": int(sample.trajectory_id.nunique()), "layers": labels,
            "avg_members": members, "read": read, "dtype": "float64 (features read as stored float16)",
            "variants": {"raw": "features as stored, centered",
                         "trainnorm": "z-scored with norm_stats (train split only; no seen_val episode is in train), "
                                      "then centered; avg is z-scored in both"},
            "cka": {"standard": "Kornblith 2019 linear CKA on centered Grams",
                    "debiased": "unbiased HSIC (Song 2012) on centered Grams, as Kornblith's debiased=True"},
            "cache": cache.identity(), "seconds": round(time.time() - t0, 1)}
    (out_dir / "cka_config.json").write_text(json.dumps(meta, indent=2) + "\n")
    written["config"] = out_dir / "cka_config.json"
    return written


# ------------------------------------------------------------------------------------------------------ plots
def _seq_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])


def plot_matrices(npz: Path, out_dir: Path, caption: str = "") -> list[Path]:
    """cka_<variant>.png (standard | debiased, all layers) and cka_late27-33.png (annotated, 2 x 2)."""
    plt = require_matplotlib()
    z = np.load(npz)
    labels, layers = [str(x) for x in z["labels"]], [int(x) for x in z["layers"]]
    n = int(z["n_steps"])
    paths = []
    for variant in ("raw", "trainnorm"):
        fig, axes = plt.subplots(1, 2, figsize=(15, 7))
        for ax, kind in zip(axes, ("standard", "debiased")):
            m = z[f"{kind}_{variant}"]
            im = ax.imshow(m, cmap=_seq_cmap(), vmin=min(0.0, float(np.nanmin(m))), vmax=1.0)
            ax.set_xticks(range(len(labels)), labels, fontsize=6, rotation=90)
            ax.set_yticks(range(len(labels)), labels, fontsize=6)
            ax.set_title(f"{kind} linear CKA, {variant} features", fontsize=9, loc="left", color=TEXT)
            ax.tick_params(length=0)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).ax.tick_params(labelsize=7)
        fig.suptitle(f"Linear CKA between layers ({n} train + seen_val steps, mean pooling)", fontsize=10,
                     x=0.01, ha="left")
        fig.text(0.01, 0.01, caption, fontsize=7, color=TEXT2, ha="left", va="bottom")
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        p = Path(out_dir) / f"cka_{variant}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)
    late = [i for i, l in enumerate(layers) if l in LATE_LAYERS]
    if late:
        fig, axes = plt.subplots(2, 2, figsize=(10, 9))
        for ax, (variant, kind) in zip(axes.ravel(), [(v, k) for v in ("raw", "trainnorm")
                                                     for k in ("standard", "debiased")]):
            m = z[f"{kind}_{variant}"][np.ix_(late, late)]
            ax.imshow(m, cmap=_seq_cmap(), vmin=min(0.0, float(np.nanmin(m))), vmax=1.0)
            for i in range(len(late)):
                for j in range(len(late)):
                    ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if m[i, j] > 0.75 else TEXT)
            ll = [labels[i] for i in late]
            ax.set_xticks(range(len(ll)), ll, fontsize=8)
            ax.set_yticks(range(len(ll)), ll, fontsize=8)
            ax.set_title(f"{kind}, {variant}", fontsize=9, loc="left", color=TEXT)
            ax.tick_params(length=0)
        fig.suptitle(f"Linear CKA, late layers 27-33 ({n} train + seen_val steps)", fontsize=10, x=0.01, ha="left")
        fig.text(0.01, 0.01, caption, fontsize=7, color=TEXT2, ha="left", va="bottom")
        fig.tight_layout(rect=(0, 0.03, 1, 0.95))
        p = Path(out_dir) / "cka_late27-33.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)
    return paths
