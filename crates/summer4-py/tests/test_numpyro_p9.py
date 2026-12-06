"""Card Y9 (``pyparity``, marker ``e2e``): numpyro NUTS on P9 (linear and smooth) through
summer4rust, compared with summer4's own runs in ``parity/refs/posterior/P9_<variant>.json``
(decision 0005 item 5; spec section 4.2).

The run settings are the final X3b settings (600 warmup, 800 draws, target_accept 0.95, 4
vectorized chains, dense mass, max tree depth 8, ``init_to_median(15)``, ``PRNGKey(0)``). The test
also asserts that the reference JSON's settings are the same, so it fails while the reference is an
earlier run with other settings. All assertion failures are collected and raised together after
the tables are printed. ``P9_SMOKE=1`` runs 1 chain x 20 + 20 draws and asserts nothing.

Card D1c (``docs/specs/perf-phase-d.md`` section 5.6 E4): ``P9_SPLIT=1`` runs warmup then sampling
as two calls; ``P9_GRID=1`` implies the split and freezes a step grid between them (scale
``P9_GRID_SCALE``, default 1.0) at the mean of the chains' final warmup positions.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("numpyro")
import numpyro.infer.util as infer_util  # noqa: E402
import summer4rust as s4  # noqa: E402
import summer4rust.jax  # noqa: E402,F401  (enables x64)
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin  # noqa: E402
from numpyro.infer import MCMC, NUTS, init_to_median  # noqa: E402
from p9_calibration import SITES, TRUTH_SITES, VARIANTS, build  # noqa: E402

pytestmark = [pytest.mark.jax, pytest.mark.e2e]

POSTERIOR = Path(__file__).resolve().parents[3] / "parity" / "refs" / "posterior"
SMOKE = bool(os.environ.get("P9_SMOKE"))
#: Diagnostic overrides (card SJ6): ``P9_SEED`` picks the PRNG key, ``P9_JUMPS=off`` runs summer4rust
#: without jump times. The defaults are the reference settings.
SEED = int(os.environ.get("P9_SEED", "0"))
JUMPS = os.environ.get("P9_JUMPS", "auto")
#: Card D1c: split warmup/sampling; ``P9_GRID`` implies the split and freezes a step grid.
GRID = bool(os.environ.get("P9_GRID"))
PROFILE = bool(os.environ.get("SUMMER4_PROFILE"))
SPLIT = bool(os.environ.get("P9_SPLIT")) or GRID or PROFILE
#: Card N0: ``P9_WARMUP``/``P9_SAMPLES`` shorten the run; ``SUMMER4_PROFILE=1`` (read when the JAX bridge
#: is built) prints a ``NUTS_PROFILE`` line and splits warmup from sampling.
GRID_SCALE = float(os.environ.get("P9_GRID_SCALE", "1.0"))

#: The final settings of summer4's reference run (card X3b rerun), as in the JSON's ``settings``.
SETTINGS = {
    "sampler": "numpyro NUTS",
    "num_chains": 4,
    "chain_method": "vectorized",
    "num_warmup": 600,
    "num_samples": 800,
    "max_tree_depth": 8,
    "rng_key": "PRNGKey(0)",
    "model": "bm.numpyro_model()",
    "dense_mass": True,
    "target_accept_prob": 0.95,
    "init_strategy": "init_to_median(num_samples=15)",
}


def _freeze_grid_after_warmup(bm, mcmc, n_chains: int) -> int:
    """Record a step grid at the mean of the chains' final warmup positions (spec 5.6 E4)."""
    model = bm.numpyro_model()
    z = mcmc.post_warmup_state.z
    leaves = jax.tree_util.tree_leaves(z)
    if not leaves:
        raise RuntimeError("post_warmup_state.z is empty")
    # Ensure a leading chain axis for vmap (smoke runs may omit it when num_chains == 1).
    if leaves[0].ndim == 0 or leaves[0].shape[0] != n_chains:
        z = jax.tree_util.tree_map(lambda x: x[None, ...], z)

    def constrain_one(zc):
        return infer_util.constrain_fn(model, (), {}, zc)

    constrained = jax.vmap(constrain_one)(z)
    names = bm.prior_names()
    means = {}
    for k in names:
        v = np.asarray(constrained[k], dtype=np.float64)
        means[k] = float(v.mean(axis=0)) if v.ndim >= 1 else float(v)
    theta_c = np.ascontiguousarray(bm._theta(bm.merge_params(means), np), dtype=np.float64)
    n = bm.problem.freeze_step_grid(theta_c, GRID_SCALE)
    print(f"freeze_step_grid: {n} steps at scale {GRID_SCALE}")
    return int(n)


def run_nuts(bm, st):
    mcmc = MCMC(
        NUTS(
            bm.numpyro_model(),
            max_tree_depth=st["max_tree_depth"],
            dense_mass=st["dense_mass"],
            target_accept_prob=st["target_accept_prob"],
            init_strategy=init_to_median(num_samples=15),
        ),
        num_warmup=st["num_warmup"],
        num_samples=st["num_samples"],
        num_chains=st["num_chains"],
        chain_method=st["chain_method"],
        progress_bar=False,
    )
    key = jax.random.PRNGKey(SEED)
    extra = ("diverging", "num_steps")
    t0 = time.perf_counter()
    grid_steps = None
    if SPLIT:
        mcmc.warmup(key, extra_fields=extra)
        t1 = time.perf_counter()
        if GRID:
            grid_steps = _freeze_grid_after_warmup(bm, mcmc, st["num_chains"])
        mcmc.run(mcmc.post_warmup_state.rng_key, extra_fields=extra)
        if PROFILE:
            t2 = time.perf_counter()
            s4.jax.profile_report(bm.problem, t2 - t0, t1 - t0, t2 - t1)
    else:
        mcmc.run(key, extra_fields=extra)
    return mcmc, time.perf_counter() - t0, grid_steps


def site_stats(by_chain):
    out = {}
    for name in SITES:
        x = np.asarray(by_chain[name], dtype=np.float64)
        flat = x.reshape(-1)
        ess = float(effective_sample_size(x))
        sd = float(flat.std(ddof=1))
        out[name] = dict(
            mean=float(flat.mean()), sd=sd, ess=ess, mcse=sd / np.sqrt(ess),
            rhat=float(split_gelman_rubin(x)),
        )
    return out


def solver_and_beta(bm, variant, by_chain):
    """Informational: solver steps at the posterior mean and over 50 draws, and the 5/50/95% bands
    of beta(t) from 200 draws (a ``SavedExpr`` run)."""
    import p9_model

    cm = bm.compiled
    flat = {n: np.asarray(by_chain[n]).reshape(-1) for n in SITES}
    n = len(flat["beta0"])
    grid = np.arange(0.0, 211.0)
    plan = s4.SavePlan(requests={"beta_t": s4.SaveRequest(
        s4.SavedExpr(p9_model.beta_expr(s4, variant)), ts=grid)})
    kw = dict(p9_model.RUN_KWARGS)

    def run(i=None, **extra):
        params = {k: (float(v.mean()) if i is None else float(v[i])) for k, v in flat.items()}
        return cm.run(params, save=plan, **kw, **extra)

    print("jumps: auto")
    res = run()
    mean_steps = (res.solver.num_accepted_steps, res.solver.num_rejected_steps)
    off = run(jumps="off")
    print(f"solver steps with jumps off at the posterior mean: "
          f"({off.solver.num_accepted_steps}, {off.solver.num_rejected_steps})")
    idx50 = np.linspace(0, n - 1, 50).astype(int)
    st = np.array([[r.solver.num_accepted_steps, r.solver.num_rejected_steps]
                   for r in (run(i) for i in idx50)])
    idx200 = np.linspace(0, n - 1, 200).astype(int)
    beta = np.stack([np.asarray(run(i)["beta_t"].values).reshape(-1) for i in idx200])
    q = np.percentile(beta, [5, 50, 95], axis=0)
    return mean_steps, st.mean(axis=0), q


@pytest.mark.parametrize("variant", VARIANTS)
def test_numpyro_p9(refs, variant):
    case = f"P9_{variant}"
    ref_path = POSTERIOR / f"{case}.json"
    if not ref_path.exists():
        pytest.skip(f"no {ref_path.name}")
    ref = json.loads(ref_path.read_text())
    _, arrays = refs(case)
    # Card SJ6: summer4rust runs with its default jump times (``jumps="auto"``) for both variants;
    # the reference posterior is summer4's jumps-off run (inference must not change).
    bm = build(s4, arrays, variant, jumps=JUMPS)
    st = dict(SETTINGS)
    if SMOKE:
        st.update(num_chains=1, num_warmup=20, num_samples=20)
    st["num_warmup"] = int(os.environ.get("P9_WARMUP", st["num_warmup"]))
    st["num_samples"] = int(os.environ.get("P9_SAMPLES", st["num_samples"]))

    failures: list[str] = []

    def check(ok, msg):
        if not ok:
            failures.append(msg)

    mcmc, wall, grid_steps = run_nuts(bm, st)
    by_chain = mcmc.get_samples(group_by_chain=True)
    extra = mcmc.get_extra_fields(group_by_chain=True)
    div = int(np.asarray(extra["diverging"]).sum())
    steps = np.asarray(extra["num_steps"], dtype=np.float64)
    n_draws = st["num_chains"] * st["num_samples"]
    depth_hits = int((steps >= 2 ** st["max_tree_depth"] - 1).sum())
    stats = site_stats(by_chain)

    mism = {k: (st[k], ref["settings"].get(k)) for k in st if k in ref["settings"]
            and ref["settings"][k] != st[k]}
    check(SMOKE or not mism, f"reference settings differ from the run's (run, reference): {mism}")

    print(f"\n{case} NUTS wall time: summer4rust {wall:.1f} s, summer4 {ref['wall_time_s']:.1f} s "
          f"(compile included; indicative, not a strict bench)")
    print(f"reference settings {ref['settings']['num_warmup']}+{ref['settings']['num_samples']}; "
          f"run {st['num_warmup']}+{st['num_samples']}")
    print(f"{'site':11s} {'mean rs':>9s} {'mean s4':>9s} {'|d|':>8s} {'bound':>8s} {'sd rs':>8s} "
          f"{'sd s4':>8s} {'ratio':>6s} {'sdbnd':>6s} {'rhat rs':>7s} {'rhat s4':>7s} {'ess rs':>6s} "
          f"{'ess s4':>6s}")
    for name in SITES:
        r, s = stats[name], ref["sites"][name]
        bound = 4.0 * np.hypot(r["mcse"], s["mcse_mean"])
        diff = abs(r["mean"] - s["mean"])
        ratio = r["sd"] / s["sd"]
        sd_bound = max(0.15, 4.0 * np.sqrt(0.5 / r["ess"] + 0.5 / s["ess"]))
        print(f"{name:11s} {r['mean']:9.5f} {s['mean']:9.5f} {diff:8.1e} {bound:8.1e} "
              f"{r['sd']:8.5f} {s['sd']:8.5f} {ratio:6.3f} {1 + sd_bound:6.3f} "
              f"{r['rhat']:7.4f} {s['r_hat']:7.4f} {r['ess']:6.0f} {s['ess']:6.0f}")
        check(diff <= bound, f"{name}: mean differs by {diff:.3e} > {bound:.3e}")
        check(abs(ratio - 1.0) <= sd_bound, f"{name}: sd ratio {ratio:.3f} (bound {sd_bound:.3f})")
        check(r["rhat"] < 1.02, f"{name}: r_hat {r['rhat']:.4f}")
        check(r["ess"] > 200, f"{name}: ESS {r['ess']:.0f}")
        if name in TRUTH_SITES:
            z = abs(r["mean"] - ref["true_params"][name]) / r["sd"]
            print(f"  truth {ref['true_params'][name]:.5f} is {z:.2f} posterior sds from the mean")
            check(z <= 4.0, f"{name}: truth {z:.2f} sds away")
    # P9-linear: 2% (maintainer decision). summer4 itself misses 1% on this model (1.25%): the 14
    # interior kinks make the log-density non-smooth at the 1e-5 level, which triggers divergences.
    div_bound = 0.02 if variant == "linear" else 0.01
    print(f"seed {SEED}, jumps {JUMPS}, split: {int(SPLIT)}, grid: {int(GRID)}, "
          f"grid steps: {grid_steps}")
    print("divergences per chain:", np.asarray(extra["diverging"]).sum(axis=1).tolist())
    print("max-depth hits per chain:",
          (steps >= 2 ** st["max_tree_depth"] - 1).sum(axis=1).tolist())
    try:
        print("final step size per chain:",
              np.asarray(mcmc.last_state.adapt_state.step_size).reshape(-1).tolist())
    except Exception as e:  # informational only
        print("step sizes unavailable:", e)
    print(f"divergence rate: summer4rust {div}/{n_draws} = {div / n_draws:.2%}, summer4 "
          f"{ref['divergences']}/{ref['num_draws']} = {ref['divergences'] / ref['num_draws']:.2%}")
    check(div <= div_bound * n_draws, f"{div} divergences of {n_draws} (bound {div_bound:.0%})")

    if GRID:
        gs = bm.problem.step_grid_stats()
        print(f"step_grid_stats: {gs}")
        calls = gs["calls"]
        frac = (gs["calls_over_tol"] / calls) if calls else float("nan")
        print(f"calls_over_tol / calls = {frac}")
        bm.problem.clear_step_grid()

    ess = np.array([stats[n]["ess"] for n in SITES])
    comp = dict(
        variant=variant, wall_s=wall, ms_per_draw=1e3 * wall / (st["num_warmup"] + st["num_samples"]),
        ess_min=float(ess.min()), ess_median=float(np.median(ess)),
        ess_per_s=float(ess.min() / wall), divergences=div, n_draws=n_draws, depth_hits=depth_hits,
        mean_steps=float(steps.mean()), max_rhat=max(stats[n]["rhat"] for n in SITES),
        s4_wall_s=ref["wall_time_s"], s4_mean_steps=ref["mean_num_steps"],
        s4_divergences=ref["divergences"], s4_depth_hits=ref["max_tree_depth_hits"],
        s4_ess_min=min(v["ess"] for v in ref["sites"].values()),
        s4_max_rhat=max(v["r_hat"] for v in ref["sites"].values()),
    )
    # mean_steps counts sampling draws only (warmup steps are not extra fields)
    comp["ms_per_gradient_sampling"] = 1e3 * wall / max(1.0, (st["num_warmup"] + st["num_samples"]) * comp["mean_steps"])
    print("COMPARISON " + json.dumps(comp))

    npz = POSTERIOR / f"{case}_draws.npz"
    if npz.exists():
        d = np.load(npz)
        stride = int(d["stride"])
        mine = np.asarray(by_chain["beta0"])[:, ::stride].reshape(-1)
        if mine.shape == d["beta0"].shape:
            dmax = max(np.abs(np.asarray(by_chain[n])[:, ::stride].reshape(-1) - d[n]).max()
                       for n in SITES)
            print(f"max |draw_rs - draw_s4| over {len(mine)} thinned draws: {dmax:.3e}")
        else:
            print(f"thinned draws not comparable (rs {mine.shape}, s4 {d['beta0'].shape}); skipped")

    try:
        mean_steps, avg_steps, q = solver_and_beta(bm, variant, by_chain)
        print(f"solver steps (accepted, rejected): posterior mean {mean_steps}, "
              f"mean over 50 draws ({avg_steps[0]:.1f}, {avg_steps[1]:.1f})")
        print("BETA_BANDS " + json.dumps({"variant": variant, "t": [float(x) for x in range(q.shape[1])],
              "q05": q[0].tolist(), "q50": q[1].tolist(), "q95": q[2].tolist()}))
    except Exception:  # informational only
        print("solver/beta(t) summary failed (not asserted):")
        traceback.print_exc()

    if not SMOKE:
        assert not failures, f"{case}: {len(failures)} failures:\n  " + "\n  ".join(failures)
