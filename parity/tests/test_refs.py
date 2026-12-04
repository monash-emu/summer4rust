"""Sanity tests for the parity references (run with `pixi run -e parity parity-check`).

They check schemas, that the solver references reproduce exactly, that stored gradients agree
with finite differences, and that the model exports are well formed and path-free.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

PARITY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARITY))
sys.path.insert(0, str(PARITY.parent / "tools"))

import solver_refs as sr  # noqa: E402

SOLVER_DIR = PARITY / "refs" / "solver"
MODEL_DIR = PARITY / "refs" / "models"
SOLVER_CASES = [c["case"] for c in sr.CASES]
SCHEMA_KEYS = {
    "case", "system", "y0", "t0", "t1", "dt0", "method", "controller", "rtol", "atol",
    "save_ts", "ys", "accepted_ts", "n_accepted", "n_rejected", "w", "loss", "grad_y0",
    "grad_params", "truth",
}


def _load(case):
    return json.loads((SOLVER_DIR / f"{case}.json").read_text())


@pytest.mark.parametrize("case", SOLVER_CASES)
def test_solver_schema(case):
    ref = _load(case)
    assert set(ref) - {"jump_ts"} == SCHEMA_KEYS
    if "jump_ts" in ref:
        assert ref["controller"] == "pid" and len(ref["jump_ts"]) > 0
    n = len(ref["y0"])
    assert ref["method"] in ("tsit5", "euler")
    assert ref["controller"] in ("pid", "constant")
    assert np.asarray(ref["ys"]).shape == (101, n)
    assert np.asarray(ref["w"]).shape == (101, n)
    assert len(ref["save_ts"]) == 101
    assert len(ref["accepted_ts"]) == ref["n_accepted"] + 1
    assert ref["accepted_ts"][0] == ref["t0"]
    assert abs(ref["accepted_ts"][-1] - ref["t1"]) < 1e-9
    assert np.all(np.diff(ref["accepted_ts"]) > 0)
    assert len(ref["grad_y0"]) == n
    assert set(ref["grad_params"]) == set(ref["system"]["params"])
    assert np.isclose(ref["loss"], np.sum(np.asarray(ref["w"]) * np.asarray(ref["ys"])), rtol=1e-13)
    assert np.all(np.isfinite(ref["ys"]))
    if ref["controller"] == "constant":
        assert ref["n_rejected"] == 0


@pytest.mark.parametrize("case", SOLVER_CASES)
def test_solver_reproducible(case):
    cfg = next(c for c in sr.CASES if c["case"] == case)
    again = sr.generate_case(cfg)
    stored = _load(case)
    for key in ("n_accepted", "n_rejected"):
        assert again[key] == stored[key]
    # Two processes give the same numbers only to rounding level: XLA's CPU reductions are not
    # bitwise reproducible across runs, and the PID controller amplifies a 1e-16 change in an
    # error estimate into step times that differ by up to ~2e-9 (see parity/README.md).
    np.testing.assert_allclose(again["accepted_ts"], stored["accepted_ts"], rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(again["ys"], stored["ys"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(again["loss"], stored["loss"], rtol=1e-12)
    np.testing.assert_allclose(again["grad_y0"], stored["grad_y0"], rtol=1e-11)
    for k, v in stored["grad_params"].items():
        np.testing.assert_allclose(again["grad_params"][k], v, rtol=1e-11)


@pytest.mark.parametrize("case", SOLVER_CASES)
def test_solver_gradients_finite_difference(case):
    """Stored (frozen-step) gradients vs central differences of a tight solve.

    For the adaptive cases the FD uses rtol 1e-12 so step-size changes do not pollute it; the
    stored gradient differs from the exact one by the solver error (~1e-6 relative).
    The Euler case is differenced through the Euler map itself.
    """
    cfg = next(c for c in sr.CASES if c["case"] == case)
    ref = _load(case)
    loss = sr.make_loss(cfg, tight=True)
    y0, params = sr._as_inputs(cfg)

    # Frozen-step gradient vs exact: error ~ solver tolerance amplified over the window (lotka at
    # rtol 1e-6 reaches ~2e-4 relative).
    rel = 1e-5 if cfg["method"] == "euler" else 1e-3

    def scale_of(g):
        return max(abs(g), 1e-3)

    for j in range(len(y0)):
        h = 1e-6 * max(abs(float(y0[j])), 1.0)
        e = jnp.zeros_like(y0).at[j].set(h)
        fd = (float(loss(y0 + e, params)) - float(loss(y0 - e, params))) / (2 * h)
        g = ref["grad_y0"][j]
        assert abs(fd - g) <= rel * scale_of(g) + 1e-6, (case, "y0", j, fd, g)
    for name, val in params.items():
        h = 1e-6 * max(abs(float(val)), 1.0)
        pp = {**params, name: val + h}
        pm = {**params, name: val - h}
        fd = (float(loss(y0, pp)) - float(loss(y0, pm))) / (2 * h)
        g = ref["grad_params"][name]
        assert abs(fd - g) <= rel * scale_of(g) + 1e-6, (case, name, fd, g)


def _model_dirs():
    return sorted(p for p in MODEL_DIR.glob("*") if (p / "meta.json").exists())


def test_models_present():
    names = {p.name for p in _model_dirs()}
    expected = {"P1", "P2", "P3", "P5a", "P5b", "P5b_adjust", "P6_proportionate",
                "P6_assortative", "P7"}
    assert expected <= names


@pytest.mark.parametrize("path", _model_dirs(), ids=lambda p: p.name)
def test_model_export_wellformed(path):
    meta = json.loads((path / "meta.json").read_text())
    arrays = np.load(path / "arrays.npz")
    assert meta["summer4"]["pin_tag"] == "v0.3.0a6"
    assert meta["summer4"]["commit_matches_pin"], meta["summer4"]
    assert meta["env"]["x64"] is True
    n = len(meta["compartments"])
    assert arrays["L0.pmap.codes"].shape[0] == n
    for flow in meta["flows"]:
        pre = f"L0.flow.{flow['name']}."
        assert arrays[pre + "weight"].shape == (flow["n_edges"],)
        assert arrays[pre + "scale"].shape == (flow["n_edges"],)
        for side in ("src_idx", "dest_idx"):
            if pre + side in arrays:
                idx = arrays[pre + side]
                assert idx.shape == (flow["n_edges"],) and idx.min() >= 0 and idx.max() < n
    for run in meta["runs"]:
        pre = run["name"] + "."
        assert arrays[f"L1.{pre}y0"].shape == (n,)
        dy = arrays[f"L2.{pre}dy"]
        assert dy.shape == arrays[f"L2.{pre}y"].shape == (10, n)
        # Closed systems conserve population unless entry/exit flows exist.
        kinds = {f["kind"] for f in meta["flows"]}
        if kinds <= {"transition"}:
            np.testing.assert_allclose(dy.sum(axis=1), 0.0, atol=1e-9)
        for o in run["outputs"]:
            a = arrays[f"{o['level']}.{pre}{o['key']}"]
            assert list(a.shape) == o["shape"]
            assert _finite_after_warmup(a)
        if run["accepted_ts"].get("key"):
            assert run["accepted_ts"]["verified_same_step_sequence"] is True
            bounds = arrays[run["accepted_ts"]["key"]]
            assert len(bounds) == run["stats"]["accepted"] + 1
    for name in arrays.files:
        assert arrays[name].dtype != object
    text = (path / "meta.json").read_text()
    for bad in ("/Users/", "/home/", "/private/", ".pixi", "C:\\"):
        assert bad not in text


def test_p7_likelihood_gradient_is_finite_difference_consistent():
    p = MODEL_DIR / "P7"
    if not (p / "arrays.npz").exists():
        pytest.skip("P7 not generated")
    a = np.load(p / "arrays.npz")
    theta, ll, grad = a["L5.theta"][:, 0], a["L5.log_likelihood"], a["L5.grad"][:, 0]
    assert np.all(np.isfinite(ll)) and np.all(np.isfinite(grad))
    # The three points bracket the maximum near the true value 0.5, so the gradient changes sign
    # from positive at 0.3 to negative at 0.9.
    assert grad[0] > 0 > grad[2], (theta, grad)


# ---- card X1: save / output gradients, special functions, posterior ---------------------------

import export_summer4 as es  # noqa: E402
from scipy.special import gammaln as sp_gammaln  # noqa: E402

REFS = PARITY / "refs"
GRAD_RUNS = {
    "P2": ("main", ["contact_rate", "recovery_rate"], False),
    "P5a": ("main", ["beta", "gamma"], True),
    "P6_proportionate": ("main", ["contact_rate"], False),
    "P6_assortative": ("main", ["contact_rate"], False),
    "P7": ("truth", ["contact_rate"], True),
}


@pytest.mark.parametrize("case", sorted(GRAD_RUNS))
def test_save_gradient_keys(case):
    run, params, has_outputs = GRAD_RUNS[case]
    path = MODEL_DIR / case / "arrays.npz"
    if not path.exists():
        pytest.skip(f"{case} not generated")
    a = np.load(path)
    pre = f"L5.{run}."
    assert np.isfinite(a[pre + "saves_loss"]) and a[pre + "saves_loss"].shape == ()
    for p in params:
        assert np.isfinite(a[pre + f"saves_grad.{p}"])
        assert (pre + f"outputs_grad.{p}" in a.files) == has_outputs
    # the loss is the weighted sum of the exported saves
    total = sum(
        np.sum(es.loss_weights(a[k].shape) * a[k])
        for k in a.files
        if k.startswith(f"L3.{run}.") and not k.endswith((".times", ".accepted_ts", ".final_state"))
    )
    assert np.isclose(float(a[pre + "saves_loss"]), total, rtol=1e-10)
    meta = json.loads((MODEL_DIR / case / "meta.json").read_text())
    codes = meta["diffrax_result_codes"]
    assert codes["max_steps_reached"] != codes["successful"]


def test_p2_save_gradient_matches_finite_difference():
    path = MODEL_DIR / "P2" / "arrays.npz"
    if not path.exists():
        pytest.skip("P2 not generated")
    a = np.load(path)
    case = es.build_p2()
    rs = case.runs[0]

    def loss(cr):
        res = case.cm.run(
            {**rs.params, "contact_rate": cr}, None, t0=rs.t0, t1=rs.t1, dt=rs.dt, save=rs.plan
        )
        return sum(
            float(np.sum(es.loss_weights(np.shape(res[k].values.data)) * np.asarray(res[k].values.data)))
            for k in res.keys()
        )

    h = 1e-6
    fd = (loss(0.5 + h) - loss(0.5 - h)) / (2 * h)
    g = float(a["L5.main.saves_grad.contact_rate"])
    assert abs(fd - g) <= 1e-3 * max(abs(g), 1.0), (fd, g)
    assert np.isclose(loss(0.5), float(a["L5.main.saves_loss"]), rtol=1e-12)


def test_special_refs():
    path = REFS / "special.npz"
    if not path.exists():
        pytest.skip("special.npz not generated")
    a = np.load(path)
    x = a["x"]
    assert x.shape == (207,) and np.all(np.isin([0.5, 1.0, 2.0, 7.999, 8.0, 8.001, 1e5], x))
    np.testing.assert_allclose(a["gammaln"], sp_gammaln(x), rtol=1e-12, atol=1e-13)
    assert a["gammaln"][list(x).index(1.0)] == pytest.approx(0.0, abs=1e-15)
    assert a["digamma"][list(x).index(1.0)] == pytest.approx(-0.5772156649015329, rel=1e-14)
    A, B = np.meshgrid(a["betaln.a"], a["betaln.b"], indexing="ij")
    assert a["betaln.value"].shape == a["betaln.da"].shape == a["betaln.db"].shape == (30, 30)
    exact = sp_gammaln(A) + sp_gammaln(B) - sp_gammaln(A + B)
    small = np.maximum(A, B) < 8
    assert small.any() and (~small).any()
    # b < 8: JAX evaluates lgamma(a) + (lgamma(b) - lgamma(a + b)), exact to rounding.
    np.testing.assert_allclose(a["betaln.value"][small], exact[small], rtol=1e-10, atol=1e-12)
    # b >= 8: JAX's algdiv series is only ~1e-6 accurate (up to 1.2e-6 absolute here), so the
    # Rust port must copy JAX's formula to match it; it will not match the exact value.
    np.testing.assert_allclose(a["betaln.value"][~small], exact[~small], rtol=1e-3, atol=1e-5)
    np.testing.assert_allclose(a["betaln.da"], a["betaln.db"].T, rtol=1e-6, atol=1e-9)
    for lik, scale in (("normal", True), ("poisson", False), ("negbin", True)):
        n = len(a[f"{lik}.y"])
        assert n == 50 and a[f"{lik}.y"][0] == 0.0
        assert a[f"{lik}.logp"].shape == a[f"{lik}.dmu"].shape == (n,)
        assert np.all(np.isfinite(a[f"{lik}.logp"])) and np.all(np.isfinite(a[f"{lik}.dmu"]))
        assert (f"{lik}.dscale" in a.files) == scale
    z = (a["normal.y"] - a["normal.mu"]) / a["normal.scale"]
    ref = -0.5 * z * z - np.log(np.sqrt(2 * np.pi) * a["normal.scale"])
    np.testing.assert_allclose(a["normal.logp"], ref, rtol=1e-12)
    np.testing.assert_allclose(a["normal.dmu"], z / a["normal.scale"], rtol=1e-10, atol=1e-14)
    y, mu = a["poisson.y"], a["poisson.mu"]
    np.testing.assert_allclose(
        a["poisson.logp"], np.log(mu) * y - sp_gammaln(y + 1) - mu, rtol=1e-12, atol=1e-13
    )
    np.testing.assert_allclose(a["poisson.dmu"], y / mu - 1, rtol=1e-10, atol=1e-13)


def test_posterior_p7():
    path = REFS / "posterior" / "P7.json"
    if not path.exists():
        pytest.skip("posterior/P7.json not generated")
    text = path.read_text()
    ref = json.loads(text)
    s = ref["sites"]["contact_rate"]
    assert set(s) == {"mean", "sd", "q05", "q50", "q95", "ess", "mcse_mean", "r_hat"}
    assert s["q05"] < s["q50"] < s["q95"] and s["sd"] > 0 and s["mcse_mean"] > 0
    assert abs(s["mean"] - ref["true_params"]["contact_rate"]) < 4 * s["sd"]
    assert s["r_hat"] < 1.01
    assert s["ess"] > 400
    assert ref["divergences"] == 0
    assert ref["settings"]["num_chains"] * ref["settings"]["num_samples"] == ref["num_draws"]
    for bad in ("/Users/", "/home/", "/private/", ".pixi", "C:\\"):
        assert bad not in text



def _finite_after_warmup(a) -> bool:
    """All finite, except a leading block of all-NaN rows (the warm-up of a `rolling` output)."""
    a = np.asarray(a)
    if a.ndim == 0:
        return bool(np.isfinite(a))
    rows = np.isnan(a).reshape(a.shape[0], -1).all(axis=1)
    k = int(np.argmin(rows)) if not rows.all() else a.shape[0]
    return k < a.shape[0] and not rows[k:].any() and bool(np.all(np.isfinite(a[k:])))

# ---- card X2: high-accuracy truth, arbitrary-precision special functions, P7 draws -------------
# Decision 0005: both implementations are scored against these, not against each other.

ADAPTIVE_ENVELOPE = 1e4  # global error / (atol + rtol |y|); local-error control lets it accumulate


@pytest.mark.parametrize("case", SOLVER_CASES)
def test_solver_truth(case):
    ref = _load(case)
    t = ref["truth"]
    ys, truth = np.asarray(ref["ys"]), np.asarray(t["ys"])
    assert truth.shape == ys.shape and np.all(np.isfinite(truth))
    assert (t["rtol"], t["atol"]) == (1e-12, 1e-14)
    kind, p = ref["system"]["kind"], ref["system"]["params"]
    ts = np.asarray(ref["save_ts"])
    if kind in ("exp_decay", "logistic", "forced_linear", "forced_step"):
        assert t["source"] == "closed_form"
        cf = sr.closed_form(kind, p, ref["y0"], ts)
        np.testing.assert_allclose(truth, cf, rtol=1e-15, atol=0)
        # the tight diffrax solve agrees with the closed form to its own tolerance
        assert t["diffrax_vs_closed_form_max_abs"] < 1e-12
    else:
        assert t["source"] == "diffrax" and t["diffrax_vs_closed_form_max_abs"] is None
        # independent check: a tight Tsit5 solve lands on the same truth
        cfg = next(c for c in sr.CASES if c["case"] == case)
        y0, params = sr._as_inputs(cfg)
        sol = sr._solve(cfg, y0, params, sr.diffrax.SaveAt(ts=jnp.asarray(ts)), tight=True)
        sol_ys = np.asarray(sol.ys) if cfg["method"] == "tsit5" else None
        if sol_ys is not None:
            np.testing.assert_allclose(truth, sol_ys, rtol=1e-8, atol=1e-9)
    # stored error baselines are what they say, finite, and nonzero (the solvers are not exact)
    st = sr.error_stats(ys, truth, ref["rtol"], ref["atol"])
    e = t["err_summer4"]
    for k in ("max_abs", "max_rel"):
        np.testing.assert_allclose(e[k], st[k], rtol=1e-9)
        assert np.all(np.isfinite(e[k])) and np.all(np.asarray(e[k]) >= 0)
    if ref["controller"] == "pid":
        ratio = np.asarray(e["max_envelope_ratio"])
        assert np.all(np.isfinite(ratio)) and ratio.max() < ADAPTIVE_ENVELOPE, ratio
        # tighter tolerances give smaller errors (lotka_tsit5_tight vs lotka_tsit5)
    else:
        assert e["max_envelope_ratio"] is None
        assert max(e["max_abs"]) > 0


def test_solver_truth_tighter_tolerance_is_more_accurate():
    a, b = _load("lotka_tsit5")["truth"], _load("lotka_tsit5_tight")["truth"]
    assert max(b["err_summer4"]["max_abs"]) < max(a["err_summer4"]["max_abs"])


@pytest.mark.parametrize("path", _model_dirs(), ids=lambda p: p.name)
def test_model_truth(path):
    meta = json.loads((path / "meta.json").read_text())
    a = np.load(path / "arrays.npz")
    for run in meta["runs"]:
        name, tr = run["name"], run["truth"]
        assert tr["rtol"] == 1e-12 and tr["atol"] == 1e-14
        assert a[f"TRUTH.{name}.final_state"].shape == a[f"L3.{name}.final_state"].shape
        for kind, level in (("saves", "L3"), ("outputs", "L4")):
            for key, stats in tr[kind].items():
                truth = a[f"TRUTH.{name}.{kind}.{key}"]
                val = a[f"{level}.{name}.{key}"]
                assert truth.shape == val.shape and _finite_after_warmup(truth)
                timed = f"{level}.{name}.{key}.times" in a.files
                st = es.err_stats(
                    val, truth, timed,
                    tr["summer4_rtol"] if kind == "saves" else None,
                    tr["summer4_atol"] if kind == "saves" else None,
                )
                for stat, v in st.items():
                    np.testing.assert_allclose(a[f"TRUTH.{name}.err.{kind}.{key}.{stat}"], v)
                    assert np.all(np.isfinite(v)) and np.all(v >= 0)
                if "env_ratio" in st:
                    assert st["env_ratio"].max() < ADAPTIVE_ENVELOPE, (name, key)


def test_p7_truth_likelihood():
    a = np.load(MODEL_DIR / "P7" / "arrays.npz")
    ll, tl = a["L5.log_likelihood"], a["TRUTH.L5.log_likelihood"]
    assert ll.shape == tl.shape == (3,) and np.all(np.isfinite(tl))
    np.testing.assert_allclose(a["TRUTH.L5.err_log_likelihood"], np.abs(ll - tl))
    assert np.all(a["TRUTH.L5.err_log_likelihood"] < 0.1)  # default tolerances are good enough
    assert a["TRUTH.L5.grad"].shape == a["L5.grad"].shape


MP_KEYS = [
    "gammaln", "digamma", "betaln.value", "betaln.da", "betaln.db",
    "normal.logp", "normal.dmu", "normal.dscale", "poisson.logp", "poisson.dmu",
    "negbin.logp", "negbin.dmu", "negbin.dscale",
]


def test_special_mp_references():
    import mpmath as mpm

    a = np.load(REFS / "special.npz")
    for k in MP_KEYS:
        assert a[f"mp.{k}"].shape == a[k].shape and np.all(np.isfinite(a[f"mp.{k}"])), k
        assert np.all(np.isfinite(a[f"jaxerr.abs.{k}"])) and np.all(a[f"jaxerr.abs.{k}"] >= 0)
        np.testing.assert_allclose(
            a[f"jaxerr.abs.{k}"], np.abs(a[k] - a[f"mp.{k}"]), rtol=1e-12, atol=1e-300
        )
    assert a["mp.trigamma"].shape == a["x"].shape and np.all(a["mp.trigamma"] > 0)
    mpm.mp.dps = 50
    # independent spot checks at 50 digits (a different code path from the exporter)
    for i in (0, 57, 123, 206):
        x = mpm.mpf(float(a["x"][i]))
        assert float(mpm.log(mpm.gamma(x))) == pytest.approx(a["mp.gammaln"][i], rel=1e-15, abs=1e-300)
        assert float(mpm.diff(mpm.loggamma, x)) == pytest.approx(a["mp.digamma"][i], rel=1e-12)
        assert float(mpm.diff(mpm.digamma, x)) == pytest.approx(a["mp.trigamma"][i], rel=1e-12)
    for lik, args in (("normal", ("y", "mu", "scale")), ("negbin", ("y", "mu", "scale"))):
        i = 9
        y, m, c = (mpm.mpf(float(a[f"{lik}.{n}"][i])) for n in args)
        if lik == "normal":
            f = lambda y, m, s: mpm.log(mpm.npdf(y, m, s))  # noqa: E731
        else:
            f = lambda y, m, c: mpm.log(  # noqa: E731
                mpm.binomial(y + c - 1, y) * (c / (c + m)) ** c * (m / (c + m)) ** y
            )
        assert float(f(y, m, c)) == pytest.approx(a[f"mp.{lik}.logp"][i], rel=1e-13)
        assert float(mpm.diff(f, (y, m, c), (0, 1, 0))) == pytest.approx(
            a[f"mp.{lik}.dmu"][i], rel=1e-10
        )
        assert float(mpm.diff(f, (y, m, c), (0, 0, 1))) == pytest.approx(
            a[f"mp.{lik}.dscale"][i], rel=1e-10
        )
    # JAX's baseline: accurate to rounding except betaln for max(a, b) >= 8
    assert a["jaxerr.rel.gammaln"].max() < 1e-12 and a["jaxerr.rel.digamma"].max() < 1e-12
    A, B = np.meshgrid(a["betaln.a"], a["betaln.b"], indexing="ij")
    small = np.maximum(A, B) < 8
    assert a["jaxerr.rel.betaln.value"][small].max() < 1e-10
    assert a["jaxerr.rel.betaln.value"][~small].max() < 1e-3
    for k in MP_KEYS:
        bound = 1e-5 if k.startswith(("betaln", "negbin")) else 1e-9
        assert a[f"jaxerr.abs.{k}"].max() < bound, k


def test_p7_draws():
    path = REFS / "posterior" / "P7_draws.npz"
    a = np.load(path)
    n = len(a["chain"])
    assert 0 < n <= 1000
    for k in ("contact_rate", "draw", "logp_prior", "logp_lik", "logp_jax", "logp_lik_truth"):
        assert a[k].shape == (n,) and np.all(np.isfinite(a[k])), k
    np.testing.assert_allclose(a["logp_jax"], a["logp_prior"] + a["logp_lik"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(a["logp_prior"], -np.log(1.4), rtol=1e-12)  # Uniform(0.1, 1.5)
    assert np.all((a["contact_rate"] > 0.1) & (a["contact_rate"] < 1.5))
    assert "logp" in str(a["definition"]) and "Jacobian" in str(a["definition"])
    # the tight-solver likelihood differs from the default by far less than 1 nat
    assert np.abs(a["logp_lik"] - a["logp_lik_truth"]).max() < 1e-3
    ref = json.loads((REFS / "posterior" / "P7.json").read_text())["sites"]["contact_rate"]
    assert abs(a["contact_rate"].mean() - ref["mean"]) < 0.2 * ref["sd"]


# ---- card X3b: P9 posteriors (summer4 NUTS) -------------------------------------------------

P9_CASES = ("P9_linear", "P9_smooth")
P9_SITES = ["beta0", "rw_sigma"] + [f"rw_z_{k:02d}" for k in range(1, 16)] + [
    "rho", "susc_young", "nb_phi"
]


@pytest.mark.parametrize("case", P9_CASES)
def test_posterior_p9(case):
    path = REFS / "posterior" / f"{case}.json"
    if not path.exists():
        pytest.skip(f"posterior/{case}.json not generated")
    text = path.read_text()
    ref = json.loads(text)
    assert ref["case"] == case
    st = ref["settings"]
    assert st["dense_mass"] is True and st["rng_key"] == "PRNGKey(0)"
    assert st["num_chains"] == 4 and st["max_tree_depth"] == 8
    assert ref["num_draws"] == st["num_chains"] * st["num_samples"]
    assert list(ref["sites"]) == P9_SITES and list(ref["true_params"]) == P9_SITES
    for name, s in ref["sites"].items():
        assert set(s) == {"mean", "sd", "q05", "q50", "q95", "ess", "mcse_mean", "r_hat"}, name
        assert s["q05"] < s["q50"] < s["q95"] and s["sd"] > 0 and s["mcse_mean"] > 0, name
        assert s["ess"] > 0 and np.isfinite(s["r_hat"]), name
    # the global parameters sit inside the posterior
    for name in ("beta0", "rho", "susc_young"):
        s = ref["sites"][name]
        assert s["q05"] - 3 * s["sd"] < ref["true_params"][name] < s["q95"] + 3 * s["sd"], name
    assert ref["divergences"] == sum(ref["divergences_per_chain"])
    assert 1 <= ref["mean_num_steps"] <= 2 ** st["max_tree_depth"] - 1
    assert 0 <= ref["max_tree_depth_hits"] <= ref["num_draws"]
    assert ref["wall_time_s"] > 0 and ref["ms_per_gradient"] > 0 and ref["ms_per_gradient_sampling"] > 0
    m = ref["mixing"]
    assert m["worst_r_hat"] == max(s["r_hat"] for s in ref["sites"].values())
    assert m["worst_ess"] == min(s["ess"] for s in ref["sites"].values())
    assert m["ok"] == (
        m["worst_r_hat"] < 1.02 and m["worst_ess"] > 200 and ref["divergences"] <= 0.01 * ref["num_draws"]
    )
    for bad in ("/Users/", "/home/", "/private/", ".pixi", "C:\\"):
        assert bad not in text


@pytest.mark.parametrize("case", P9_CASES)
def test_p9_draws(case):
    path = REFS / "posterior" / f"{case}_draws.npz"
    if not path.exists():
        pytest.skip(f"posterior/{case}_draws.npz not generated")
    a = np.load(path)
    n = len(a["chain"])
    assert 0 < n <= 1000
    for k in (*P9_SITES, "draw", "logp_prior", "logp_lik", "logp_jax", "logp_lik_truth"):
        assert a[k].shape == (n,) and np.all(np.isfinite(a[k])), k
    np.testing.assert_allclose(a["logp_jax"], a["logp_prior"] + a["logp_lik"], rtol=0, atol=1e-9)
    assert "Jacobian" in str(a["definition"])
    assert np.all(a["rw_sigma"] > 0) and np.all((a["rho"] > 0) & (a["rho"] < 1))
    assert np.all(a["beta0"] > 0) and np.all(a["susc_young"] > 0) and np.all(a["nb_phi"] > 0)
    # the tight-solver likelihood differs from the default by far less than a nat
    assert np.abs(a["logp_lik"] - a["logp_lik_truth"]).max() < 0.5
    ref = json.loads((REFS / "posterior" / f"{case}.json").read_text())["sites"]
    for name in ("beta0", "rho", "susc_young"):
        assert abs(a[name].mean() - ref[name]["mean"]) < 0.3 * ref[name]["sd"], name
