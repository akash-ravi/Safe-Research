"""W3 analyses (heatmap, early detection, task diagnosis, CKA) on synthetic data only. CPU, no real cache.

Every end-to-end test runs on a synthetic cache whose unseen_test folders are chmod 000 AND under a guard that makes
np.load / open / os.open raise for any path containing "unseen_test", so touching them fails the test."""
import builtins
import importlib.util
import os
import stat
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from failure_prob.analysis import cka as C
from failure_prob.analysis import early as E
from failure_prob.analysis import heatmap as H
from failure_prob.analysis import task4 as T
from failure_prob.engine import depth_sweep as ds
from failure_prob.engine.episode_metrics import episode_metrics, episode_scores
from failure_prob.engine.sweep_plugins import EvalInput
from synthetic_cache import make_synthetic_cache

REPO = Path(__file__).resolve().parents[1]
NAMES = ["emb", "block01", "block02", "block03_postnorm", "block03_prenorm"]   # like v1: 0, 1.., 32, 33
needs_lock = pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0,
                                reason="permission locks do not apply to root")


def _script(name):
    spec = importlib.util.spec_from_file_location(f"analysis_{name}", REPO / "scripts" / "analyses" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def no_unseen(monkeypatch):
    """Any attempt to open a path containing 'unseen_test' raises (and is recorded)."""
    hits = []
    real_load, real_open, real_os_open = np.load, builtins.open, os.open

    def guard(fn):
        def wrapped(p, *a, **k):
            if "unseen_test" in str(p):
                hits.append(str(p))
                raise PermissionError(f"test guard: {p}")
            return fn(p, *a, **k)
        return wrapped
    monkeypatch.setattr(np, "load", guard(real_load))
    monkeypatch.setattr(builtins, "open", guard(real_open))
    monkeypatch.setattr(os, "open", guard(real_os_open))
    yield hits
    assert not hits, f"unseen_test was touched: {hits}"


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    root = make_synthetic_cache(tmp_path_factory.mktemp("cache") / "v1", n_layers=5, dim=12, signal_layer=2,
                                layer_names=NAMES, episodes_per_task=8, pools=("mean",))
    locked = sorted((root / "features").glob("*/unseen_test"))
    assert locked
    for d in locked:
        d.chmod(0)
    yield root
    for d in locked:
        d.chmod(stat.S_IRWXU)


@pytest.fixture(scope="module")
def sweep(cache, tmp_path_factory):
    """A depth-sweep folder with saved scores (cheap placeholder probe; mechanics only, never a result)."""
    out = tmp_path_factory.mktemp("sweep") / "run"
    cfg = ds.SweepConfig(cache_dir=str(cache), probe="temporary_mlp", seeds=(0, 1), normalize=True)
    for layer in (2, 3, ds.AVG_LAYER):
        ds.run_layer(cfg, layer, out, log=lambda m: None)
    ds.aggregate(out, plot=False, bootstrap=0, log=lambda m: None)
    return out


def _toy_eval(n=30, seed=0):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(3, 40, n)
    horizons = np.minimum(lengths, rng.integers(2, 30, n))
    labels = np.r_[np.ones(n // 2), np.zeros(n - n // 2)]
    return EvalInput([rng.standard_normal(L) for L in lengths], labels, horizons, rng.integers(1, 4, n),
                     [f"t{i}" for i in range(n)])


# ------------------------------------------------------------------------------------------------- early detection
def test_rounding_rule_is_ceil_with_at_least_one_step():
    assert [E.steps_scored(10, f) for f in E.FRACTIONS] == [3, 5, 8, 10]
    assert [E.steps_scored(4, f) for f in E.FRACTIONS] == [1, 2, 3, 4]
    assert [E.steps_scored(1, f) for f in E.FRACTIONS] == [1, 1, 1, 1]
    assert E.steps_scored(3, 0.25) == 1 and E.steps_scored(3, 0.5) == 2 and E.steps_scored(3, 0.75) == 3
    assert E.steps_scored(10, 0.3) == 3          # exact: float 0.3 * 10 = 3.0000000000000004 would give 4
    assert E.steps_scored(7, 1) == 7
    for h in range(1, 200):
        for f in E.FRACTIONS:
            k = E.steps_scored(h, f)
            assert 1 <= k <= h and k == max(1, -(-Fraction(str(f)) * h // 1))
    for bad in (0, -0.1, 1.5):
        with pytest.raises(ValueError):
            E.steps_scored(10, bad)
    with pytest.raises(ValueError):
        E.steps_scored(0, 0.5)


def test_full_fraction_is_the_b4_score_and_fractions_are_monotone():
    d = _toy_eval()
    assert np.array_equal(E.early_episode_scores(d, 1.0), episode_scores(d.step_scores, d.horizons))
    assert E.early_metrics(d, 1.0) == episode_metrics(d.step_scores, d.labels, d.horizons, d.task_ids)
    by_f = np.stack([E.early_episode_scores(d, f) for f in E.FRACTIONS])
    assert (np.diff(by_f, axis=0) >= 0).all()                       # per episode: 25% <= 50% <= 75% <= 100%
    assert (by_f[0] < by_f[-1]).any()                               # and the fractions do differ


def test_early_detection_reproduces_the_sweep_at_100_percent(sweep, tmp_path, no_unseen):
    out = tmp_path / "early"
    with pytest.raises(SystemExit) as e:
        _script("early_detection").main(["--scores", str(sweep), "--out", str(out), "--reference", str(sweep),
                                         "--plot-layers", "2,3,avg"] + (["--no-plot"] if not _has_mpl() else []))
    assert e.value.code == 0
    check = pd.read_csv(out / "reproduction_check.csv")
    assert set(check.layer) == {2, 3, ds.AVG_LAYER}
    diffs = check.filter(like="absdiff")
    assert diffs.shape[1] == 4 and float(diffs.max().max()) < 1e-12
    assert (check.n_seeds_without_reference == 0).all()
    summ = pd.read_csv(out / "early_detection.csv")
    assert set(summ.fraction) == set(E.FRACTIONS) and set(summ.split) == {"seen_val"} and (summ.n_seeds == 2).all()
    per_seed = pd.read_csv(out / "early_detection_per_seed.csv")
    steps = per_seed.pivot_table(index=["layer", "seed"], columns="fraction", values="mean_steps_scored")
    assert (steps.diff(axis=1).iloc[:, 1:] >= 0).all().all()
    if _has_mpl():
        assert (out / "early_detection_lines.png").stat().st_size > 0
        assert (out / "early_detection_heatmap.png").stat().st_size > 0


def test_reproduction_check_flags_a_mismatch(sweep, tmp_path):
    ref = tmp_path / "ref"
    ref.mkdir()
    r = pd.read_csv(sweep / "results.csv")
    r.loc[0, "val_roc_auc"] += 0.01
    r.to_csv(ref / "results.csv", index=False)
    with pytest.raises(SystemExit) as e:
        _script("early_detection").main(["--scores", str(sweep), "--out", str(tmp_path / "o"), "--reference",
                                         str(ref), "--no-plot"])
    assert e.value.code == 5


def test_loto_adapter_concatenates_folds_and_refuses_duplicates(sweep, tmp_path):
    d = ds.load_eval_input(sweep / "rows" / "L02_seed0.scores.npz")
    loto = tmp_path / "loto"
    for task in np.unique(d.task_ids):                               # one "fold" file per held-out task
        idx = np.flatnonzero(d.task_ids == task)
        part = EvalInput([d.step_scores[i] for i in idx], d.labels[idx], d.horizons[idx], d.task_ids[idx],
                         [d.trajectory_ids[i] for i in idx])
        ds._save_eval_input(loto / f"fold_task{task}" / f"L02_seed0_task{task}.scores.npz", part)
    sets = E.load_score_sets(loto, "loto")
    assert list(sets) == [(2, 0)]
    got = sets[(2, 0)]
    assert sorted(got.trajectory_ids) == sorted(d.trajectory_ids)
    order = [got.trajectory_ids.index(t) for t in d.trajectory_ids]
    assert E.early_metrics(EvalInput([got.step_scores[i] for i in order], got.labels[order], got.horizons[order],
                                     got.task_ids[order], d.trajectory_ids), 0.5) == E.early_metrics(d, 0.5)
    ds._save_eval_input(loto / "dup" / "L02_seed0_again.scores.npz", d)
    with pytest.raises(ValueError, match="more than one"):
        E.load_score_sets(loto, "loto")


def test_scores_of_unseen_tasks_are_refused(tmp_path):
    d = _toy_eval()
    bad = EvalInput(d.step_scores, d.labels, d.horizons, np.full(len(d.labels), 3), d.trajectory_ids)
    ds._save_eval_input(tmp_path / "rows" / "L01_seed0.scores.npz", bad)
    with pytest.raises(ValueError, match="unseen tasks"):
        E.load_score_sets(tmp_path, "sweep")


# ------------------------------------------------------------------------------------------------- heatmap
def _toy_per_task(path):
    rows = []
    for layer, name in ((0, "emb"), (1, "block01"), (-1, "avg_z(L1-31,L33)")):
        for task, v in ((1, 0.8), (4, 0.45 + 0.1 * layer), (6, 0.6)):
            rows.append({"layer": layer, "layer_name": name, "task_id": task, "n_episodes": 20, "n_failures": 7,
                         "val_roc_auc_mean": v, "val_roc_auc_std": 0.01})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_heatmap_reader_on_a_toy_per_task_csv(tmp_path):
    p = tmp_path / "per_task.csv"
    _toy_per_task(p)
    t = H.read_per_task(p)
    assert list(t.layer.unique()) == [0, 1, -1] and list(t.layer_label.unique()) == ["0", "1", "avg"]
    below = t[t.below_chance]
    assert list(zip(below.layer, below.task_id)) == [(0, 4), (-1, 4)]   # 0.45 and 0.35
    assert (t.value_std == 0.01).all()
    m = H.with_task_mean(t)
    mean0 = m[(m.layer == 0) & (m.task_id == "mean")].value.item()
    assert mean0 == pytest.approx((0.8 + 0.45 + 0.6) / 3)
    assert list(H.wide(m).index) == ["1", "4", "6", "mean"] and list(H.wide(m).columns) == [0, 1, -1]


def test_heatmap_reader_with_loto_style_columns(tmp_path):
    p = tmp_path / "loto.csv"
    pd.DataFrame({"lyr": ["avg", "avg", "31", "31"], "task": [4, 4, 4, 4], "auc": [0.4, 0.6, 0.7, 0.9],
                  "fold_seed": [0, 1, 0, 1]}).to_csv(p, index=False)
    t = H.read_per_task(p, value_col="auc", layer_col="lyr", task_col="task")
    assert list(t.layer) == [31, -1]
    assert t.value.tolist() == pytest.approx([0.8, 0.5]) and t.value_std.tolist() == pytest.approx([0.1414, 0.1414], abs=1e-3)
    assert not t.below_chance.any()


def test_heatmap_reader_refuses_unseen_tasks_and_missing_columns(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"layer": [1], "task_id": [3], "val_roc_auc_mean": [0.7]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="unseen tasks"):
        H.read_per_task(p)
    with pytest.raises(ValueError, match="missing column"):
        H.read_per_task(p, value_col="nope")


def test_heatmap_script_writes_csv_and_png(tmp_path):
    p = tmp_path / "per_task.csv"
    _toy_per_task(p)
    _script("heatmap").main(["--per-task", str(p), "--name", "toy", "--out", str(tmp_path / "o")]
                            + ([] if _has_mpl() else ["--no-plot"]))
    out = pd.read_csv(tmp_path / "o" / "heatmap_toy.csv")
    assert set(out.split) == {"seen_val"} and out.source.str.endswith("per_task.csv").all()
    assert len(out) == 3 * 4 and out.below_chance.sum() == 2
    if _has_mpl():
        assert (tmp_path / "o" / "heatmap_toy.png").stat().st_size > 0


# ------------------------------------------------------------------------------------------------- task diagnosis
def test_task_diagnosis_on_seen_data(cache, sweep, tmp_path, no_unseen):
    _script("task4_diagnosis").main(["--cache", str(cache), "--scores", str(sweep), "--out", str(tmp_path / "t"),
                                     "--layers", "2", "3", "--focus-task", "4"] + ([] if _has_mpl() else ["--no-plot"]))
    tab = pd.read_csv(tmp_path / "t" / "task_episodes.csv")
    assert set(tab.split) == {"train", "seen_val", "train+seen_val"} and not set(tab.task_id) & {0, 3, 5}
    both = tab[tab.split == "train+seen_val"]
    assert (both.n_success + both.n_failure == both.n_episodes).all()
    for o in ("success", "failure"):
        assert (both[f"{o}_n_truncated"] + both[f"{o}_n_within_horizon"] == both[f"n_{o}"]).all()
    long = pd.read_csv(tmp_path / "t" / "episode_scores.csv")
    assert set(long.layer) == {2, 3} and set(long.seed) == {0, 1} and (long.peak_step < long.horizon).all()
    summ = pd.read_csv(tmp_path / "t" / "score_summary.csv")
    per_task = pd.read_csv(sweep / "per_task.csv")                  # the sweep's own per-task ROC-AUC
    for (layer, task), g in summ[summ.task_id != "all"].groupby(["layer", "task_id"]):
        ref = per_task[(per_task.layer == layer) & (per_task.task_id == int(task))].val_roc_auc_mean.item()
        assert g.roc_auc.iloc[0] == pytest.approx(ref, nan_ok=True)
    if _has_mpl():
        assert (tmp_path / "t" / "task_scores.png").stat().st_size > 0


# ------------------------------------------------------------------------------------------------- CKA
def test_cka_of_x_with_itself_is_one_and_invariances_hold():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((60, 8)) @ rng.standard_normal((8, 8))
    y = x[:, :5] + 0.5 * rng.standard_normal((60, 5))
    q, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    for deb in (False, True):
        assert C.linear_cka(x, x, deb) == pytest.approx(1.0)
        ref = C.linear_cka(x, y, deb)
        assert C.linear_cka(3.7 * x, y, deb) == pytest.approx(ref)                     # isotropic scaling
        assert C.linear_cka(x @ q, y, deb) == pytest.approx(ref)                       # orthogonal rotation
        assert C.linear_cka(x + 5.0, y - 2.0, deb) == pytest.approx(ref)               # translation (centering)
        assert C.linear_cka(x, y, deb) == pytest.approx(C.linear_cka(y, x, deb))       # symmetric


def test_cka_hand_computed_example():
    x = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = x ** 2
    # centered: x -> [-1.5, -0.5, 0.5, 1.5], y -> [-6.5, -3.5, 1.5, 8.5]; <x, y> = 25, |x|^2 = 5, |y|^2 = 129
    assert C.linear_cka(x, y) == pytest.approx(625 / (5 * 129))
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal((20, 6)), rng.standard_normal((20, 3))
    ac, bc = a - a.mean(0), b - b.mean(0)                                             # feature-space form
    feat = np.linalg.norm(ac.T @ bc) ** 2 / (np.linalg.norm(ac.T @ ac) * np.linalg.norm(bc.T @ bc))
    assert C.linear_cka(a, b) == pytest.approx(feat)


def _hsic_unbiased_direct(k, l):
    """Song et al. (2012) unbiased HSIC, written out on Grams with zeroed diagonals."""
    n = len(k)
    k, l = k.copy(), l.copy()
    np.fill_diagonal(k, 0)
    np.fill_diagonal(l, 0)
    one = np.ones(n)
    return (np.trace(k @ l) + (one @ k @ one) * (one @ l @ one) / ((n - 1) * (n - 2))
            - 2 / (n - 2) * (one @ k @ l @ one)) / (n * (n - 3))


def test_debiased_cka_matches_the_direct_unbiased_hsic():
    rng = np.random.default_rng(2)
    x, y = rng.standard_normal((15, 4)), rng.standard_normal((15, 7))
    kx, ky = C.centered_gram(x), C.centered_gram(y)
    direct = _hsic_unbiased_direct(kx, ky) / np.sqrt(_hsic_unbiased_direct(kx, kx) * _hsic_unbiased_direct(ky, ky))
    assert C.linear_cka(x, y, debiased=True) == pytest.approx(direct)
    raw = [x @ x.T, y @ y.T]                                                          # uncentered features too
    direct_raw = _hsic_unbiased_direct(*raw) / np.sqrt(_hsic_unbiased_direct(raw[0], raw[0])
                                                       * _hsic_unbiased_direct(raw[1], raw[1]))
    assert direct_raw == pytest.approx(direct)


def test_cka_of_independent_features_is_small():
    rng = np.random.default_rng(3)
    x, y = rng.standard_normal((2000, 10)), rng.standard_normal((2000, 10))
    assert C.linear_cka(x, y) < 0.02                       # standard: bias ~ d / n
    assert abs(C.linear_cka(x, y, debiased=True)) < 0.01
    hi_d = rng.standard_normal((100, 400)), rng.standard_normal((100, 400))           # n < d: standard is biased
    assert C.linear_cka(*hi_d) > 0.5 and abs(C.linear_cka(*hi_d, debiased=True)) < 0.05


def test_sampling_is_seeded_and_stratified_by_episode(cache):
    ep = pd.read_csv(cache / "episodes.csv")
    a, b = C.sample_steps(ep, 300, seed=0), C.sample_steps(ep, 300, seed=0)
    pd.testing.assert_frame_equal(a, b)
    assert not C.sample_steps(ep, 300, seed=1).equals(a)
    assert set(a.split) == {"train", "seen_val"} and not set(a.task_id) & {0, 3, 5}
    counts = a.groupby("trajectory_id").size()
    n_ep = int(ep.split.isin(["train", "seen_val"]).sum())
    assert len(counts) == n_ep and len(a) == 300 and counts.max() - counts.min() <= 1
    assert not a.duplicated(["trajectory_id", "step"]).any()
    with pytest.raises(PermissionError):
        C.sample_steps(ep, 10, splits=("train", "unseen_test"))


def test_cka_end_to_end_on_a_locked_cache(cache, tmp_path, no_unseen):
    out = tmp_path / "cka"
    _script("cka").main(["--cache", str(cache), "--out", str(out), "--n-steps", "200"]
                        + ([] if _has_mpl() else ["--no-plot"]))
    z = np.load(out / "cka.npz")
    assert list(z["labels"]) == ["0", "1", "2", "3", "4", "avg"] and int(z["n_steps"]) == 200
    for key in ("standard_raw", "debiased_raw", "standard_trainnorm", "debiased_trainnorm"):
        m = z[key]
        assert m.shape == (6, 6) and np.allclose(m, m.T) and np.allclose(np.diag(m), 1)
    # one entry recomputed directly from the sampled rows
    sample = pd.read_csv(out / "sample_index.csv")
    x2 = C.read_rows(cache, "mean", 2, sample)
    x4 = C.read_rows(cache, "mean", 4, sample)
    assert z["standard_raw"][2, 4] == pytest.approx(C.linear_cka(x2, x4))
    mean, std = ds.SeenOnlyCache(cache)._cache.norm_stats("mean", [2, 4])
    assert z["debiased_trainnorm"][2, 4] == pytest.approx(
        C.linear_cka((x2 - mean[0]) / std[0], (x4 - mean[1]) / std[1], debiased=True))
    assert z["standard_raw"][5, 5] == z["standard_trainnorm"][5, 5] == pytest.approx(1)
    m = pd.read_csv(out / "cka_debiased_raw.csv", index_col=0)
    assert list(m.columns) == ["0", "1", "2", "3", "4", "avg"]
    assert not list(out.glob("cka_late27-33_*.csv"))                 # the toy cache has no layers 27-33
    if _has_mpl():
        assert (out / "cka_raw.png").exists() and (out / "cka_trainnorm.png").exists()


def _has_mpl():
    try:
        import matplotlib  # noqa: F401
        return True
    except ImportError:
        return False


# ------------------------------------------------------------------------------------------------- Slurm wrappers
SLURM = {name: REPO / "scripts" / "carc" / f"analysis_{name}.slurm" for name in ("early", "task4", "cka")}


def test_slurm_scripts_are_public_safe_and_parse():
    import subprocess
    for path in [*SLURM.values(), REPO / "scripts" / "carc" / "analysis_common.sh"]:
        text = path.read_text()
        assert subprocess.run(["bash", "-n", str(path)]).returncode == 0
        assert "--account" not in "\n".join(l for l in text.splitlines() if l.startswith("#SBATCH"))
        assert "/scratch1/" not in text and "/project2/" not in text and "$USER" not in text
    for path in SLURM.values():
        text = path.read_text()
        assert "%2" in text and "analysis_common.sh" in text


@pytest.mark.parametrize("name", ["early", "task4", "cka"])
def test_slurm_wrappers_run_end_to_end_with_a_fake_slurm_env(name, cache, sweep, tmp_path):
    import subprocess
    import sys
    env = {**os.environ, "SLURM_JOB_ID": "1", "SLURM_SUBMIT_DIR": str(REPO), "TMPDIR": str(tmp_path),
           "ANALYSIS_PYTHON": sys.executable, "ANALYSIS_OUT_ROOT": str(tmp_path / "out"), "CACHE_DIR": str(cache),
           "ANALYSIS_SWEEP_DIR": str(sweep), "EARLY_REFERENCE": str(sweep), "TASK4_LAYERS": "2 3",
           "CKA_N_STEPS": "100", "PYTHONPATH": str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    r = subprocess.run(["bash", str(SLURM[name])], cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "exit code 0" in r.stdout
    produced = {"early": "reproduction_check.csv", "task4": "score_summary.csv", "cka": "cka.npz"}[name]
    assert (tmp_path / "out" / name / produced).exists()
    env.pop("ANALYSIS_PYTHON")
    r = subprocess.run(["bash", str(SLURM[name])], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "ANALYSIS_PYTHON" in r.stdout + r.stderr
