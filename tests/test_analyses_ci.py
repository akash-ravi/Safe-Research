"""W3 follow-up: per-task bootstrap CIs, task pattern check, SAFE MLP comparison, W1 LOTO reader. Synthetic only.

The LOTO reader is tested twice: on files written in W1's layout by hand (always), and on a real LOTO output made by
W1's own code (failure_prob/engine/loto.py on branch akash/loto, loaded by file path from the sibling `loto` worktree
or $W1_LOTO_PY; skipped when neither exists). Loading it never writes bytecode there."""
import importlib.util
import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from failure_prob.analysis import early as E
from failure_prob.analysis import heatmap as H
from failure_prob.analysis import task4 as T
from failure_prob.analysis import task_ci as TC
from failure_prob.analysis.loto_io import load_loto_oof_scores
from failure_prob.engine import depth_sweep as ds
from failure_prob.engine.episode_metrics import episode_scores
from failure_prob.engine.sweep_plugins import EvalInput
from synthetic_cache import make_synthetic_cache

REPO = Path(__file__).resolve().parents[1]
NAMES = ["emb", "block01", "block02", "block03_postnorm", "block03_prenorm"]
SEEN = [1, 2, 4, 6, 7, 8, 9]


def _script(name):
    spec = importlib.util.spec_from_file_location(f"analysis_ci_{name}", REPO / "scripts" / "analyses" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _w1_loto_module():
    path = Path(os.environ.get("W1_LOTO_PY", REPO.parent / "loto" / "failure_prob" / "engine" / "loto.py"))
    if not path.exists():
        return None
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True                     # never write __pycache__ into the other worktree
    try:
        spec = importlib.util.spec_from_file_location("w1_loto", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["w1_loto"] = mod                   # its dataclasses look their module up here
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    root = make_synthetic_cache(tmp_path_factory.mktemp("cache") / "v1", n_layers=5, dim=10, signal_layer=2,
                                layer_names=NAMES, episodes_per_task=10, pools=("mean",))
    locked = sorted((root / "features").glob("*/unseen_test"))
    for d in locked:
        d.chmod(0)
    yield root
    for d in locked:
        d.chmod(stat.S_IRWXU)


@pytest.fixture(scope="module")
def sweep(cache, tmp_path_factory):
    out = tmp_path_factory.mktemp("sweep") / "run"
    cfg = ds.SweepConfig(cache_dir=str(cache), probe="temporary_mlp", seeds=(0, 1, 2), normalize=True)
    for layer in (1, 2, 3, 4, ds.AVG_LAYER):
        ds.run_layer(cfg, layer, out, log=lambda m: None)
    ds.aggregate(out, plot=False, bootstrap=0, log=lambda m: None)
    return out


@pytest.fixture(scope="module")
def w1_loto(cache, tmp_path_factory):
    L = _w1_loto_module()
    if L is None:
        pytest.skip("W1's loto.py is not available (sibling worktree `loto` or $W1_LOTO_PY)")
    out = tmp_path_factory.mktemp("loto_out")
    for det in ("L02", "L04", "avg"):
        L.run_detector(L.LotoConfig(cache_dir=str(cache), seeds=(0, 1)), det, out, log=lambda m: None,
                       probe_overrides={"epochs": 6})
    L.aggregate(out, bootstrap=40, plot=False, log=lambda m: None)
    return out


# ------------------------------------------------------------------------------------------------- AUC + resamples
def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = np.r_[np.ones(rng.integers(1, 9)), np.zeros(rng.integers(1, 9))].astype(int)
        s = rng.integers(0, 4, len(y)).astype(float)                 # many ties
        assert TC.auc_pos_neg(s[y == 1][None], s[y == 0][None])[0] == pytest.approx(roc_auc_score(y, s))
    assert np.isnan(TC.auc_pos_neg(np.zeros((1, 0)), np.ones((1, 3)))[0])


def test_resamples_keep_class_counts_and_are_seeded():
    y = np.array([1, 0, 1, 1, 0, 0, 0, 1, 1])
    p, n = TC.task_resamples(y, 200, seed=3, task=4)
    assert p.shape == (200, 5) and n.shape == (200, 4)
    assert (y[p] == 1).all() and (y[n] == 0).all()
    p2, n2 = TC.task_resamples(y, 200, seed=3, task=4)
    assert np.array_equal(p, p2) and np.array_equal(n, n2)
    assert not np.array_equal(p, TC.task_resamples(y, 200, seed=3, task=6)[0])


# ------------------------------------------------------------------------------------------------- per-task CIs
def test_task_cis_reproduce_the_sweep_per_task_table(sweep):
    sets = E.load_score_sets(sweep, "sweep")
    table, draws = TC.task_cis(sets, n_boot=200, seed=0)
    ref = pd.read_csv(sweep / "per_task.csv")
    cells = table[table.task_id != "mean"]
    m = cells.merge(ref.assign(task_id=ref.task_id.astype(str)), on=["layer", "task_id"])
    assert len(m) == len(cells) == 5 * 7
    ok = m.val_roc_auc_mean.notna()
    assert np.allclose(m.roc_auc[ok], m.val_roc_auc_mean[ok], atol=1e-12, rtol=0)
    assert (m.n_failures_x == m.n_failures_y).all()
    fin = cells.dropna(subset=["ci_low"])
    assert (fin.ci_low <= fin.ci_high).all()
    assert draws["draws"].shape == (5, 7, 200) and list(draws["layers"]) == [1, 2, 3, 4, -1]
    mean_rows = table[table.task_id == "mean"].set_index("layer").roc_auc
    s = pd.read_csv(sweep / "summary.csv").set_index("layer").val_roc_auc_taskmean_mean
    assert np.allclose(mean_rows.sort_index(), s.reindex(mean_rows.sort_index().index), atol=1e-12)
    again, _ = TC.task_cis(sets, n_boot=200, seed=0)
    pd.testing.assert_frame_equal(table, again)                      # deterministic


def test_bootstrap_averages_seeds_inside_each_resample():
    rng = np.random.default_rng(1)
    ids = [f"t{i}" for i in range(12)]
    y = np.array([1] * 5 + [0] * 7, float)
    sets = {}
    for seed in (0, 1):
        sc = rng.standard_normal(12)
        sets[(7, seed)] = EvalInput([np.array([v]) for v in sc], y, np.ones(12, int), np.full(12, 2), ids)
    table, draws = TC.task_cis(sets, n_boot=50, seed=5)
    order = np.argsort(ids)                                          # canonical order = sorted ids: t0, t1, t10, ...
    yy = y[order].astype(int)
    p, n = TC.task_resamples(yy, 50, 5, 2)
    per = []
    for seed in (0, 1):
        s = np.array([sets[(7, seed)].step_scores[i][0] for i in order])
        per.append(TC.auc_pos_neg(s[p], s[n]))
    assert np.allclose(draws["draws"][0, 0], np.mean(per, axis=0))


def test_pattern_check_picks_best_layers_and_pairs_the_draws(sweep):
    table, draws = TC.task_cis(E.load_score_sets(sweep, "sweep"), n_boot=100)
    pc = TC.pattern_check(draws, tasks=(8, 9), early=(1, 2), late=(3, 4), ref=4,
                          counts=table[table.task_id != "mean"])
    assert set(pc.task_id) <= {8, 9} and len(pc)
    li = {l: i for i, l in enumerate(draws["layers"])}
    for r in pc.itertuples():
        ti = list(draws["tasks"]).index(r.task_id)
        pts = {l: draws["point"][li[l], ti] for l in (1, 2, 3, 4)}
        assert r.best_early_middle_layer == max((1, 2), key=pts.get)
        assert r.best_late_layer == max((3, 4), key=pts.get)
        d = draws["draws"][li[r.best_early_middle_layer], ti] - draws["draws"][li[4], ti]
        assert r.em_minus_ref_ci_low == pytest.approx(np.percentile(d, 2.5))
        assert r.em_minus_ref == pytest.approx(pts[r.best_early_middle_layer] - pts[4])
        assert r.n_successes == r.n_episodes - r.n_failures and "optimistic" in r.selection_note
    same = TC.paired_diff(draws, 8, 2, 2)
    assert same["diff"] == 0 and same["ci_low"] == same["ci_high"] == 0


def test_task_ci_and_pattern_scripts(sweep, tmp_path):
    out = tmp_path / "ci"
    with pytest.raises(SystemExit) as e:
        _script("task_ci").main(["--scores", str(sweep), "--name", "S", "--out", str(out), "--n-boot", "100",
                                 "--reference", str(sweep / "per_task.csv")])
    assert e.value.code == 0
    t = pd.read_csv(out / "task_ci_S.csv", dtype={"task_id": str})
    assert {"roc_auc", "ci_low", "ci_high", "n_episodes", "n_failures", "ci_excludes_chance"} <= set(t.columns)
    assert set(t.split) == {"seen_val"} and (out / "task_ci_S_boot.npz").exists()
    assert (out / "pattern_check_S.csv").exists()
    try:
        import matplotlib  # noqa: F401
        assert (out / "heatmap_ci_S.png").stat().st_size > 0
    except ImportError:
        pass
    _script("task_pattern_check").main(["--ci-dir", str(out), "--name", "S", "--early", "1-2", "--late", "3-4",
                                        "--ref", "4"])
    pc = pd.read_csv(out / "pattern_check_S.csv")
    assert pc.ref_layer.eq(4).all() and set(pc.run) == {"S"}
    bad = tmp_path / "bad.csv"
    r = pd.read_csv(sweep / "per_task.csv")
    r.loc[r.val_roc_auc_mean.first_valid_index(), "val_roc_auc_mean"] += 0.1
    r.to_csv(bad, index=False)
    with pytest.raises(SystemExit) as e:
        _script("task_ci").main(["--scores", str(sweep), "--name", "S2", "--out", str(out), "--n-boot", "20",
                                 "--reference", str(bad), "--no-plot", "--no-pattern"])
    assert e.value.code == 5


def test_heatmap_marks_cells_by_ci(tmp_path):
    t = pd.DataFrame({"layer": [1, 1, 2, 2], "task_id": [4, 8, 4, 8], "roc_auc": [0.7, 0.45, 0.9, 0.3],
                      "roc_auc_std": 0.01, "ci_low": [0.45, 0.2, 0.6, 0.1], "ci_high": [0.9, 0.7, 1.0, 0.45],
                      "n_episodes": 20, "n_failures": [13, 16, 13, 16]})
    t.to_csv(tmp_path / "t.csv", index=False)
    r = H.read_per_task(tmp_path / "t.csv", fmt="task_ci")
    assert r.ci_excludes_chance.tolist() == [False, False, True, True]
    _script("heatmap").main(["--per-task", str(tmp_path / "t.csv"), "--format", "task_ci", "--name", "x",
                             "--out", str(tmp_path / "o"), "--no-plot"])
    o = pd.read_csv(tmp_path / "o" / "heatmap_x.csv")
    assert {"ci_low", "ci_high", "ci_excludes_chance"} <= set(o.columns)


# ------------------------------------------------------------------------------------------------- SAFE MLP vs B6
def _safe_csvs(sweep, cache, tmp_path, layer=2):
    """SAFE-format CSVs (C1 layout) holding the sweep's own layer-`layer` episode scores."""
    eps = pd.read_csv(cache / "episodes.csv").set_index("trajectory_id")
    paths = []
    for seed in (0, 1, 2):
        d = ds.load_eval_input(sweep / "rows" / f"L{layer:02d}_seed{seed}.scores.npz")
        sc = episode_scores(d.step_scores, d.horizons)
        df = pd.DataFrame({"trajectory_id": d.trajectory_ids, "task_id": d.task_ids, "failure": d.labels.astype(int),
                           "task_min_step": eps.loc[d.trajectory_ids, "task_min_step"].to_numpy(),
                           "length": eps.loc[d.trajectory_ids, "length"].to_numpy(), "score_max_by_tms": sc,
                           "score_at_tms": sc})
        p = tmp_path / f"scores_seen_val_s{seed}.csv"
        df.to_csv(p, index=False)
        paths.append(p)
    return paths


def test_safe_scores_are_read_and_compared_with_b6(sweep, cache, tmp_path):
    paths = _safe_csvs(sweep, cache, tmp_path)
    ep = T.seen_episodes(cache)
    safe = T.read_safe_scores("SAFE", paths, ep, layer=2)
    assert set(safe.seed) == {0, 1, 2} and (safe.horizon <= safe.length).all()
    long = pd.concat([T.episode_scores_long(sweep, ep, [2]), safe], ignore_index=True)
    c = T.compare_detectors(long, "B6 L2", "SAFE", n_boot=100)
    assert np.allclose(c.diff_a_minus_b.fillna(0), 0) and np.allclose(c.diff_ci_low.fillna(0), 0)
    per_task = pd.read_csv(sweep / "per_task.csv")
    for r in c[c.task_id != "mean"].itertuples():
        ref = per_task[(per_task.layer == 2) & (per_task.task_id == int(r.task_id))].val_roc_auc_mean.item()
        assert r.a_roc_auc == pytest.approx(ref, nan_ok=True) and r.b_roc_auc == pytest.approx(ref, nan_ok=True)
    bad = pd.read_csv(paths[0])
    bad.loc[0, "trajectory_id"] = ep[ep.split == "train"].trajectory_id.iloc[0]
    bad.to_csv(tmp_path / "bad_s0.csv", index=False)
    with pytest.raises(ValueError, match="not seen_val"):
        T.read_safe_scores("SAFE", [tmp_path / "bad_s0.csv"], ep)
    with pytest.raises(ValueError, match="seed"):
        T.read_safe_scores("SAFE", [tmp_path / "bad.csv"])


def test_task4_script_with_safe_scores(sweep, cache, tmp_path):
    paths = _safe_csvs(sweep, cache, tmp_path)
    _script("task4_diagnosis").main(["--cache", str(cache), "--scores", str(sweep), "--out", str(tmp_path / "o"),
                                     "--layers", "2", "--compare-layer", "2", "--n-boot", "50", "--no-plot",
                                     "--safe", "SAFE MLP raw=" + ",".join(map(str, paths))])
    c = pd.read_csv(tmp_path / "o" / "compare_B6_L2_vs_SAFE_MLP_raw.csv", dtype={"task_id": str})
    assert set(c.split) == {"seen_val"} and "mean" in set(c.task_id)
    summ = pd.read_csv(tmp_path / "o" / "score_summary.csv")
    assert {"B6 L2", "SAFE MLP raw"} <= set(summ.detector)


# ------------------------------------------------------------------------------------------------- W1 LOTO format
def _write_loto_by_hand(root: Path, detector: str, layer, data: dict, seeds=(0, 1), complete=True):
    """W1's layout (docs/loto.md): <root>/<detector>/config.json and rows/task{T}_seed{S}.{json,scores.npz}."""
    det = root / detector
    folds = [{"held_out": t, "train_tasks": [u for u in data if u != t],
              "test_trajectory_ids": list(data[t][0].trajectory_ids)} for t in data]
    det.mkdir(parents=True)
    (det / "config.json").write_text(json.dumps({"detector": detector, "layer": layer, "layer_name": detector,
                                                 "seeds": list(seeds), "folds": folds}))
    for seed in seeds:
        for t in data:
            d = data[t][0]                                   # the same toy scores for every seed
            stem = det / "rows" / f"task{t}_seed{seed}"
            ds._write_npz_atomic(stem.with_suffix(".scores.npz"),
                                 step_scores=np.concatenate([np.asarray(x, np.float32) for x in d.step_scores]),
                                 offsets=np.concatenate([[0], np.cumsum([len(x) for x in d.step_scores])]),
                                 labels=np.asarray(d.labels, np.float32), horizons=np.asarray(d.horizons, np.int64),
                                 task_ids=np.asarray(d.task_ids, np.int64),
                                 trajectory_ids=np.asarray(d.trajectory_ids, dtype=str),
                                 episode_scores=episode_scores(d.step_scores, d.horizons))
            ok = complete or not (seed == seeds[-1] and t == list(data)[-1])
            stem.with_suffix(".json").write_text(json.dumps({"detector": detector, "held_out_task": t, "seed": seed,
                                                             "completed": ok}))


def _toy_fold(task, n=6, seed=0):
    rng = np.random.default_rng([seed, task])
    ids = [f"t{task}--ep{i}" for i in range(n)]
    lengths = rng.integers(4, 12, n)
    return EvalInput([rng.standard_normal(L) for L in lengths], np.r_[np.ones(n // 2), np.zeros(n - n // 2)],
                     np.minimum(lengths, 5), np.full(n, task), ids)


def test_loto_reader_on_files_in_w1_layout(tmp_path):
    data = {t: [_toy_fold(t)] for t in (1, 2, 4)}
    _write_loto_by_hand(tmp_path, "L07", 7, data)
    _write_loto_by_hand(tmp_path, "avg", None, data)
    _write_loto_by_hand(tmp_path, "F3", None, data, complete=False)      # seed 1's last fold not completed
    msgs = []
    from failure_prob.analysis.loto_io import load_loto_oof_scores as load
    sets = load(tmp_path, log=msgs.append)
    assert sorted(sets) == [(-3, 0), (-1, 0), (-1, 1), (7, 0), (7, 1)]
    assert any("F3 seed 1" in m for m in msgs)
    d = sets[(7, 0)]
    assert d.trajectory_ids == [t for f in data.values() for t in f[0].trajectory_ids]
    assert E.early_metrics(d, 1.0)["roc_auc"] == pytest.approx(
        roc_auc_score(d.labels, episode_scores(d.step_scores, d.horizons)))
    assert E.load_score_sets(tmp_path, "loto").keys() == sets.keys()
    bad = tmp_path / "bad"
    _write_loto_by_hand(bad, "L01", 1, {1: [_toy_fold(1)], 2: [_toy_fold(1)]})   # one episode set in two folds
    with pytest.raises(ValueError, match="two folds"):
        load(bad)
    unseen = tmp_path / "unseen"
    _write_loto_by_hand(unseen, "L01", 1, {3: [_toy_fold(3)]})
    with pytest.raises(ValueError, match="unseen tasks"):
        load(unseen)


def test_loto_reader_matches_w1s_own_tables(w1_loto, tmp_path):
    sets = load_loto_oof_scores(w1_loto)
    assert {l for l, _ in sets} == {2, 4, -1} and {s for _, s in sets} == {0, 1}
    assert all(len(d.labels) == 70 and set(d.task_ids) == set(SEEN) for d in sets.values())
    # per-task point estimates and per-seed pooled metrics equal W1's aggregate
    table, _ = TC.task_cis(sets, n_boot=50)
    ref = H.read_per_task(w1_loto / "per_task.csv", fmt="loto")
    m = table[table.task_id != "mean"].merge(ref.assign(task_id=ref.task_id.astype(str)), on=["layer", "task_id"])
    assert len(m) == 3 * 7 and np.allclose(m.roc_auc, m.value, atol=1e-12, equal_nan=True)
    summ = pd.read_csv(w1_loto / "summary.csv")
    early = E.early_table(sets, (1.0,))
    for r in early.itertuples():
        det = {-1: "avg"}.get(r.layer, f"L{r.layer:02d}")
        row = summ[summ.detector == det].iloc[0]
        assert r.roc_auc == pytest.approx(row[f"roc_auc_seed{r.seed}"], abs=1e-12)
        assert r.roc_auc_taskmean == pytest.approx(row[f"roc_auc_taskmean_seed{r.seed}"], abs=1e-12)
    # W1's per_task.csv through the heatmap reader (with its CIs) and the scripts
    assert ref.ci_low.notna().all() and set(ref.layer) == {2, 4, -1}
    _script("heatmap").main(["--per-task", str(w1_loto / "per_task.csv"), "--format", "loto", "--name", "LOTO",
                             "--split", "loto_oof", "--out", str(tmp_path / "h"), "--no-plot"])
    with pytest.raises(SystemExit) as e:
        _script("task_ci").main(["--scores", str(w1_loto), "--kind", "loto", "--name", "LOTO", "--split", "loto_oof",
                                 "--out", str(tmp_path / "ci"), "--n-boot", "50", "--no-plot",
                                 "--reference", str(w1_loto / "per_task.csv")])
    assert e.value.code == 0
    with pytest.raises(SystemExit) as e:
        _script("early_detection").main(["--scores", str(w1_loto), "--kind", "loto", "--split", "loto_oof",
                                         "--out", str(tmp_path / "early"), "--no-plot"])
    assert e.value.code == 0
