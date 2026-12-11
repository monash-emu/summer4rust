"""Card N3 (``py`` env): native ``BayesianModel.sample`` smoke, errors, GIL, seed."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
import summer4rust as s4
from p7_calibration import build


def test_numpyro_prior_native_error_text():
    p = s4.epi.NumpyroPrior("rw_z", object())
    with pytest.raises(
        NotImplementedError,
        match=(
            r"BayesianModel\.sample supports Uniform, NormalPrior, LogNormal, "
            r"TruncatedNormal, Beta and Gamma priors; site 'rw_z' is a NumpyroPrior\. "
            r"Use numpyro NUTS with bm\.numpyro_model\(\) instead\."
        ),
    ):
        p._native()


def test_sample_requires_rust_likelihood(refs):
    _, arrays = refs("P7")
    bm = build(s4, arrays, likelihood="numpyro")
    with pytest.raises(ValueError, match="likelihood='rust'"):
        bm.sample(num_warmup=2, num_samples=2, num_chains=1)


def test_p7_smoke_sample(refs):
    _, arrays = refs("P7")
    bm = build(s4, arrays)
    res = bm.sample(num_warmup=50, num_samples=50, num_chains=1, seed=0)
    assert set(res.draws) == {"contact_rate"}
    assert res.draws["contact_rate"].shape == (1, 50)
    assert np.all(np.isfinite(res.draws["contact_rate"]))
    for key in ("diverging", "tree_depth", "num_steps", "step_size", "log_density"):
        assert key in res.stats
        assert res.stats[key].shape == (1, 50)
        assert key in res.warmup_stats
        assert res.warmup_stats[key].shape == (1, 50)
    assert res.wall_seconds > 0
    assert res.gradient_evals.shape == (1,)
    flat = res.get_samples(group_by_chain=False)
    assert flat["contact_rate"].shape == (50,)
    by_chain = res.get_samples(group_by_chain=True)
    assert by_chain["contact_rate"].shape == (1, 50)


def test_sample_releases_gil(refs):
    """A second thread must keep running *during* the native call, not just after it."""
    _, arrays = refs("P7")
    bm = build(s4, arrays)
    stamps: list[float] = []
    stop = threading.Event()

    def bump():
        n = 0
        while not stop.is_set():
            n += 1
            if n % 1000 == 0:
                stamps.append(time.monotonic())

    t = threading.Thread(target=bump, daemon=True)
    t.start()
    time.sleep(0.05)
    t0 = time.monotonic()
    bm.sample(num_warmup=4000, num_samples=4000, num_chains=1, seed=1)
    t1 = time.monotonic()
    stop.set()
    t.join(timeout=2)
    window = t1 - t0
    assert window > 0.3, f"native call too short to test the GIL ({window:.3f} s)"
    inside = [x for x in stamps if t0 + 0.05 < x < t1 - 0.05]
    buckets = {int((x - t0) / 0.010) for x in inside}
    print(f"GIL test: window {window:.3f} s, {len(inside)} stamps, {len(buckets)} 10 ms buckets")
    assert len(buckets) >= 5, f"GIL held: only {len(buckets)} buckets in a {window:.3f} s call"


def test_sample_seed_reproducible(refs):
    _, arrays = refs("P7")
    bm = build(s4, arrays)
    a = bm.sample(num_warmup=30, num_samples=30, num_chains=1, seed=7)
    b = bm.sample(num_warmup=30, num_samples=30, num_chains=1, seed=7)
    np.testing.assert_array_equal(a.draws["contact_rate"], b.draws["contact_rate"])


def _in_support(prior, x: float) -> bool:
    name = type(prior).__name__
    if name == "Uniform":
        return prior.lo <= x <= prior.hi
    if name == "NormalPrior":
        return np.isfinite(x)
    if name in ("LogNormal", "Gamma"):
        return x > 0
    if name == "Beta":
        return 0 < x < 1
    if name == "TruncatedNormal":
        lo = -np.inf if prior.low is None else prior.low
        hi = np.inf if prior.high is None else prior.high
        return lo <= x <= hi
    raise AssertionError(name)


@pytest.fixture(scope="module")
def p9_runs(refs_module):
    from p9_calibration import build as build_p9

    _, arrays = refs_module("P9_linear_jumps")
    bm = build_p9(s4, arrays, "linear_jumps")
    a = bm.sample(num_warmup=3, num_samples=3, num_chains=2, seed=0)
    b = bm.sample(num_warmup=3, num_samples=3, num_chains=2, seed=1)
    return bm, a, b


@pytest.fixture(scope="module")
def refs_module():
    import conftest

    def load(case):
        import json

        folder = conftest.REFS / case
        if not (folder / "arrays.npz").exists():
            pytest.skip(f"no parity reference for {case}")
        return json.loads((folder / "meta.json").read_text()), dict(np.load(folder / "arrays.npz"))

    return load


def test_p9_multichain_shapes_and_support(p9_runs):
    bm, res, _ = p9_runs
    priors = bm.site_priors()
    assert len({type(p).__name__ for p in priors}) >= 2
    assert set(res.draws) == {p.name for p in priors}
    assert "nb_phi" in res.draws and np.all(res.draws["nb_phi"] > 0)
    for p in priors:
        d = res.draws[p.name]
        assert d.shape == (2, 3)
        assert all(_in_support(p, float(x)) for x in d.ravel()), p.name
    expected = {
        "diverging": np.bool_,
        "tree_depth": np.int64,
        "num_steps": np.int64,
        "step_size": np.float64,
        "log_density": np.float64,
    }
    for stats in (res.stats, res.warmup_stats):
        assert set(stats) == set(expected)
        for k, dt in expected.items():
            assert stats[k].shape == (2, 3), k
            assert stats[k].dtype == dt, (k, stats[k].dtype)
    assert res.gradient_evals.shape == (2,)
    assert res.get_samples(group_by_chain=False)["nb_phi"].shape == (6,)
    flat = res.get_samples()
    flat["nb_phi"][0] = -1.0  # copies are writable
    assert res.draws["nb_phi"][0, 0] > 0


def test_p9_different_seeds_differ(p9_runs):
    _, a, b = p9_runs
    assert not np.array_equal(a.draws["nb_phi"], b.draws["nb_phi"])


def test_sample_low_rank_options(refs):
    _, arrays = refs("P7")
    bm = build(s4, arrays)
    res = bm.sample(
        num_warmup=30,
        num_samples=20,
        num_chains=1,
        seed=0,
        low_rank_gamma=1e-3,
        low_rank_eigval_cutoff=1.2,
    )
    assert res.draws["contact_rate"].shape == (1, 20)
    for kw in ({"low_rank_eigval_cutoff": 0.5}, {"low_rank_gamma": 0.0}):
        with pytest.raises(ValueError, match=next(iter(kw))):
            bm.sample(num_warmup=2, num_samples=2, num_chains=1, **kw)


def test_sample_min_tree_depth(refs):
    _, arrays = refs("P7")
    bm = build(s4, arrays)
    res = bm.sample(num_warmup=30, num_samples=20, num_chains=1, seed=0, min_tree_depth=2)
    assert res.draws["contact_rate"].shape == (1, 20)
    with pytest.raises(ValueError, match="min_tree_depth"):
        bm.sample(num_warmup=2, num_samples=2, num_chains=1, max_tree_depth=3, min_tree_depth=4)


def test_sample_argument_validation(refs):
    _, arrays = refs("P7")
    bm = build(s4, arrays)
    for kw in (
        {"num_warmup": -1},
        {"num_samples": 0},
        {"num_chains": 0},
        {"max_tree_depth": 0},
        {"target_accept_prob": 1.0},
        {"target_accept_prob": 0.0},
        {"seed": -1},
        {"seed": 2**64},
    ):
        with pytest.raises(ValueError, match=next(iter(kw))):
            bm.sample(**{"num_warmup": 2, "num_samples": 2, "num_chains": 1, **kw})


def test_posterior_log_density_rejects_wrong_length_and_unknown_option(refs):
    from summer4rust._native import posterior_log_density, sample_nuts

    _, arrays = refs("P7")
    bm = build(s4, arrays)
    sites = [(p.name, p._native()) for p in bm.site_priors()]
    with pytest.raises(ValueError, match="length"):
        posterior_log_density(bm.problem, sites, np.zeros(3))
    with pytest.raises(ValueError, match="unknown option 'bogus'"):
        sample_nuts(bm.problem, sites, {"bogus": 1})


def test_result_is_read_only(refs):
    _, arrays = refs("P7")
    bm = build(s4, arrays)
    res = bm.sample(num_warmup=3, num_samples=3, num_chains=1)
    with pytest.raises(TypeError):
        res.draws["x"] = np.zeros(1)
    with pytest.raises(ValueError):
        res.draws["contact_rate"][0, 0] = 1.0


def test_sample_does_not_import_jax_or_numpyro():
    import subprocess
    import sys
    from pathlib import Path

    import conftest

    tests_dir = str(Path(__file__).resolve().parent)
    arrays_path = str(conftest.REFS / "P7" / "arrays.npz")
    if not Path(arrays_path).exists():
        pytest.skip("no parity reference for P7")
    code = (
        "import sys, numpy as np\n"
        f"sys.path.insert(0, {tests_dir!r})\n"
        "import summer4rust as s4\n"
        "from p7_calibration import build\n"
        f"arrays = dict(np.load({arrays_path!r}))\n"
        "bm = build(s4, arrays)\n"
        "bm.sample(num_warmup=5, num_samples=5, num_chains=1)\n"
        "bad = [m for m in ('jax', 'numpyro') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
