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
    _, arrays = refs("P7")
    bm = build(s4, arrays)
    counter = {"n": 0}
    stop = threading.Event()

    def bump():
        while not stop.is_set():
            counter["n"] += 1

    t = threading.Thread(target=bump, daemon=True)
    t.start()
    time.sleep(0.01)
    before = counter["n"]
    bm.sample(num_warmup=200, num_samples=200, num_chains=1, seed=1)
    after = counter["n"]
    stop.set()
    t.join(timeout=2)
    # Sampler holds the GIL only around Python bookkeeping; the counter must advance a lot.
    assert after - before > 100, f"GIL not released: counter advanced by {after - before}"


def test_sample_seed_reproducible(refs):
    _, arrays = refs("P7")
    bm = build(s4, arrays)
    a = bm.sample(num_warmup=30, num_samples=30, num_chains=1, seed=7)
    b = bm.sample(num_warmup=30, num_samples=30, num_chains=1, seed=7)
    np.testing.assert_array_equal(a.draws["contact_rate"], b.draws["contact_rate"])
