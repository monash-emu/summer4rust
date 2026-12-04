#!/usr/bin/env python
"""Export summer4's own numpyro NUTS posterior on P7 (card X1, consumed by card Y5).

Runs ``MCMC(NUTS(bm.numpyro_model()), num_warmup, num_samples, num_chains, chain_method=
"vectorized")`` with ``PRNGKey(seed)`` on the P7 ``BayesianModel`` built by
``tools/export_summer4.py`` (docs/guide/08-calibration.ipynb cells 2-6). Defaults are the
settings of docs/specs/python-bindings.md section 8.3: 4 chains, 500 warmup, 1000 draws,
default max tree depth, seed 0 (about 2 minutes). Writes ``parity/refs/posterior/P7.json``:

* ``settings``: what was run (``max_tree_depth`` is numpyro's default, 10, unless overridden).
* ``true_params``: the data-generating values.
* ``sites.<name>``: ``mean``, ``sd``, ``q05``, ``q50``, ``q95``, ``mcse_mean`` (= sd / sqrt(ESS),
  numpyro ``effective_sample_size``), ``ess``, ``r_hat`` (split R-hat over chains).
* ``divergences`` (total) and ``divergences_per_chain``, ``num_draws`` (chains x samples),
  ``wall_time_s`` (sampling and warmup, compile included, one run).

Decision 0005, item 5 (the inference check): the same run also writes
``parity/refs/posterior/P7_draws.npz``, the draws thinned to at most 1,000 (every ``k``-th draw of
each chain, ``k = ceil(draws / 250)`` for 4 chains x 1000), with, at each draw:

* ``contact_rate`` (draws,), ``chain`` (int), ``draw`` (index in the full chain);
* ``logp_prior`` = sum of the prior ``log_prob`` terms (here ``Uniform(0.1, 1.5)``: constant
  ``-log 1.4``), ``logp_lik`` = ``BayesianModel.log_likelihood(draws, strict=True)`` (the
  ``numpyro.factor("likelihood", ...)`` term, default solver), and
  ``logp_jax = logp_prior + logp_lik``: the unnormalised log joint of ``bm.numpyro_model()`` in
  the constrained space (numpyro ``log_density`` with no transform Jacobian), checked equal to
  ``numpyro.infer.util.log_density`` to 1e-9.
* ``logp_lik_truth``: the same likelihood with a tight Dopri8 solve (rtol 1e-12, atol 1e-14, stepping onto every integer day).

P9 (card X3b, docs/specs/p9-age16-random-walk.md section 2.4): ``--case P9_linear`` or ``--case P9_smooth``
(the latter needs ``$SMOOTH_PY`` or ``$SUMMER4_REPO``, see parity/README.md) writes
``parity/refs/posterior/<case>.json`` and ``<case>_draws.npz`` in the same schema, from
``NUTS(bm.numpyro_model(), max_tree_depth=8, dense_mass=True, target_accept_prob=0.85,
init_strategy=init_to_median(num_samples=15))``, 4 vectorized chains, 400 warmup, 500 draws,
``PRNGKey(0)``. The JSON adds ``mean_num_steps``, ``max_tree_depth_hits``, ``ms_per_gradient``
(one warm jitted ``value_and_grad`` of the log-likelihood at the true parameters, one point),
``ms_per_gradient_sampling`` (wall time over all vectorized leapfrog steps, warmup included, so an
upper bound) and ``mixing`` (the spec's bounds and whether they hold). The draws are scored jitted
in chunks of 100; ``logp_jax`` is checked against ``log_density`` on the first 20 draws only.
``--smoke`` is 1 chain x 20 warmup x 20 draws, writes nothing and extrapolates the full run time.

Usage: ``pixi run -e parity python tools/export_posterior.py [--case P7|P9_linear|P9_smooth] [--chains N ...]``
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import numpyro  # noqa: E402
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin  # noqa: E402
from numpyro.infer import MCMC, NUTS, init_to_median  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import export_summer4 as es  # noqa: E402

POST_DIR = REPO_ROOT / "parity" / "refs" / "posterior"

# per-case defaults (P7: spec python-bindings section 8.3; P9: spec p9-age16-random-walk section 2.4)
CASES = {
    "P7": dict(chains=4, warmup=500, draws=1000, max_tree_depth=10, seed=0, dense_mass=False,
               target_accept=None, init_median=False),
    "P9_linear": dict(chains=4, warmup=400, draws=500, max_tree_depth=8, seed=0, dense_mass=True,
                      target_accept=0.85, init_median=True),
    "P9_smooth": dict(chains=4, warmup=400, draws=500, max_tree_depth=8, seed=0, dense_mass=True,
                      target_accept=0.85, init_median=True),
}
MIXING_BOUNDS = {"r_hat_max": 1.02, "ess_min": 200.0, "divergence_fraction_max": 0.01}


def thinned_draws(case, by_chain: dict, max_draws: int = 1000, check_n: int | None = None) -> dict:
    """Thin each chain by a constant stride and score every kept draw (see module docstring)."""
    import math

    from numpyro.infer.util import log_density

    bm = case.bm
    names = list(bm.prior_names())
    n_chain, n_draw = np.asarray(by_chain[names[0]]).shape[:2]
    stride = max(1, math.ceil(n_chain * n_draw / max_draws))
    idx = np.arange(0, n_draw, stride)
    cols = {n: np.asarray(by_chain[n], dtype=np.float64)[:, idx].reshape(-1) for n in names}
    chain = np.repeat(np.arange(n_chain), len(idx)).astype(np.int32)
    draw = np.tile(idx, n_chain).astype(np.int32)
    priors = dict(zip(names, bm.site_priors(), strict=True))

    def prior_lp(d):
        return sum(priors[n].to_numpyro().log_prob(d[n]) for n in names)

    lik = jax.jit(jax.vmap(lambda d: bm.log_likelihood(d, strict=True)))
    lik_t = jax.jit(jax.vmap(lambda d: case.bm_truth.log_likelihood(d, strict=True)))
    prior = jax.jit(jax.vmap(prior_lp))

    def chunked(f, chunk=100):
        parts = []
        for i in range(0, len(chain), chunk):
            part = f({n: jnp.asarray(v[i : i + chunk]) for n, v in cols.items()})
            parts.append(np.asarray(part, dtype=np.float64))
        return np.concatenate(parts)

    lp_prior, lp_lik, lp_truth = (chunked(f) for f in (prior, lik, lik_t))
    model = bm.numpyro_model()
    n_check = len(chain) if check_n is None else min(check_n, len(chain))
    joint = np.asarray(
        [
            float(log_density(model, (), {}, {n: jnp.asarray(cols[n][i]) for n in names})[0])
            for i in range(n_check)
        ]
    )
    logp = lp_prior + lp_lik
    # P7 is checked to 1e-9; P9 (check_n set) compares a vmapped jitted solve with an eager one,
    # whose accepted steps differ slightly (7e-4 absolute was seen), so the bound is 1e-5 relative.
    rel = 1e-5 if check_n is not None else 1e-9
    diff = float(np.abs(logp[:n_check] - joint).max())
    print(f"logp_jax vs log_density: max |diff| = {diff:.3e} over {n_check} draws")
    if diff > rel * max(1.0, np.abs(joint).max()):
        raise RuntimeError(f"prior + likelihood differs from numpyro log_density (max diff {diff:.3e})")
    out = {n: v for n, v in cols.items()}
    out.update(
        chain=chain, draw=draw, logp_prior=lp_prior, logp_lik=lp_lik, logp_jax=logp,
        logp_lik_truth=lp_truth, stride=np.asarray(stride),
        definition=np.asarray(
            "logp_jax = logp_prior + logp_lik: numpyro's unnormalised log joint of "
            "bm.numpyro_model() at the constrained draw (no transform Jacobian); logp_prior sums "
            "the prior log_prob terms, logp_lik is BayesianModel.log_likelihood(strict=True) "
            "with summer4's default solver; logp_lik_truth uses Dopri8 at rtol 1e-12 / atol 1e-14"
        ),
    )
    if check_n is not None:
        out["logp_check_max_abs_diff"] = np.asarray(diff)
    return out


def measure_ms_per_gradient(bm, theta: dict, reps: int = 20) -> float:
    """Warm, jitted ``value_and_grad`` of ``bm.log_likelihood`` at ``theta`` (one point), in ms."""
    f = jax.jit(jax.value_and_grad(lambda d: bm.log_likelihood(d, strict=True)))
    d = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in theta.items()}
    jax.block_until_ready(f(d))
    t0 = time.perf_counter()
    for _ in range(reps):
        jax.block_until_ready(f(d))
    return 1e3 * (time.perf_counter() - t0) / reps


def run(name: str, chains: int, warmup: int, draws: int, max_tree_depth: int, seed: int,
        draws_out: Path | None = None, dense_mass: bool = False, target_accept: float | None = None,
        init_median: bool = False) -> dict:
    p9 = name.startswith("P9")
    case = es.BUILDERS[name]()
    bm = case.bm
    kw = {}
    if target_accept is not None:
        kw["target_accept_prob"] = target_accept
    if init_median:
        kw["init_strategy"] = init_to_median(num_samples=15)
    kernel = NUTS(bm.numpyro_model(), max_tree_depth=max_tree_depth, dense_mass=dense_mass, **kw)
    mcmc = MCMC(
        kernel,
        num_warmup=warmup,
        num_samples=draws,
        num_chains=chains,
        chain_method="vectorized",
        progress_bar=False,
    )
    t0 = time.perf_counter()
    mcmc.run(jax.random.PRNGKey(seed), extra_fields=("diverging", "num_steps"))
    wall = time.perf_counter() - t0

    by_chain = mcmc.get_samples(group_by_chain=True)
    extra = mcmc.get_extra_fields(group_by_chain=True)
    div = np.asarray(extra["diverging"])
    steps = np.asarray(extra["num_steps"])  # (chains, draws)
    td = thinned_draws(case, by_chain, check_n=20 if p9 else None)
    if draws_out is not None:
        draws_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(draws_out, **td)
        print(f"draws: {len(td['chain'])} thinned draws -> {draws_out.name}")
    sites = {}
    for n_ in bm.prior_names():
        x = np.asarray(by_chain[n_], dtype=np.float64)  # (chains, draws)
        flat = x.reshape(-1)
        ess = float(effective_sample_size(x[None] if x.ndim == 1 else x))
        sd = float(flat.std(ddof=1))
        sites[n_] = {
            "mean": float(flat.mean()),
            "sd": sd,
            "q05": float(np.quantile(flat, 0.05)),
            "q50": float(np.quantile(flat, 0.50)),
            "q95": float(np.quantile(flat, 0.95)),
            "ess": ess,
            "mcse_mean": sd / np.sqrt(ess),
            "r_hat": float(split_gelman_rubin(x)),
        }
    settings = {
        "sampler": "numpyro NUTS",
        "num_chains": chains,
        "chain_method": "vectorized",
        "num_warmup": warmup,
        "num_samples": draws,
        "max_tree_depth": max_tree_depth,
        "rng_key": f"PRNGKey({seed})",
        "model": "bm.numpyro_model()",
    }
    ref = {
        "case": name,
        "source": f"summer4 BayesianModel.numpyro_model() on the {name} model of tools/export_summer4.py",
        "summer4": {"tag": es.PIN_TAG, "commit": es.PIN_COMMIT},
        "env": es.env_info(),
        "settings": settings,
    }
    if not p9:
        ref.update(
            true_params={"contact_rate": 0.5}, sites=sites, num_draws=int(chains * draws),
            divergences=int(div.sum()), divergences_per_chain=[int(d) for d in div.sum(axis=1)],
            wall_time_s=wall,
        )
        return ref
    import p9_model as p9m

    settings.update(
        dense_mass=dense_mass, target_accept_prob=target_accept,
        init_strategy="init_to_median(num_samples=15)" if init_median else "default",
    )
    msg = measure_ms_per_gradient(bm, p9m.true_params())
    # vectorized chains advance together: one gradient evaluation per leapfrog step of the slowest chain
    sampling_steps = float(steps.max(axis=0).sum())
    total_steps_est = sampling_steps * (warmup + draws) / max(draws, 1)
    worst_r = max(s_["r_hat"] for s_ in sites.values())
    worst_e = min(s_["ess"] for s_ in sites.values())
    n_div = int(div.sum())
    mixing = {
        **MIXING_BOUNDS,
        "worst_r_hat": worst_r,
        "worst_ess": worst_e,
        "divergence_fraction": n_div / (chains * draws),
        "ok": bool(
            worst_r < MIXING_BOUNDS["r_hat_max"] and worst_e > MIXING_BOUNDS["ess_min"]
            and n_div <= MIXING_BOUNDS["divergence_fraction_max"] * chains * draws
        ),
    }
    ref.update(
        true_params=p9m.true_params(), sites=sites, num_draws=int(chains * draws),
        divergences=n_div, divergences_per_chain=[int(d) for d in div.sum(axis=1)],
        mean_num_steps=float(steps.mean()),
        max_tree_depth_hits=int((steps == 2**max_tree_depth - 1).sum()),
        wall_time_s=wall, ms_per_gradient=msg,
        ms_per_gradient_sampling=1e3 * wall / total_steps_est,
        mixing=mixing,
    )
    return ref


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case", choices=list(CASES), default="P7")
    for k in ("chains", "warmup", "draws", "seed"):
        ap.add_argument(f"--{k}", type=int, default=None)
    ap.add_argument("--max-tree-depth", type=int, default=None)
    ap.add_argument("--target-accept", type=float, default=None)
    ap.add_argument("--smoke", action="store_true", help="1 chain x 20 x 20, writes nothing")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--draws-out", type=Path, default=None)
    a = ap.parse_args()
    cfg = dict(CASES[a.case])
    for k in ("chains", "warmup", "draws", "seed", "max_tree_depth", "target_accept"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if a.smoke:
        cfg.update(chains=1, warmup=20, draws=20)
    out = a.out or POST_DIR / f"{a.case}.json"
    draws_out = a.draws_out or POST_DIR / f"{a.case}_draws.npz"
    numpyro.set_host_device_count(1)
    ref = run(a.case, draws_out=None if a.smoke else draws_out, **cfg)
    for n, s in ref["sites"].items():
        print(f"{n}: mean={s['mean']:.4f} sd={s['sd']:.4f} q05/95=({s['q05']:.3f},{s['q95']:.3f}) "
              f"ess={s['ess']:.0f} r_hat={s['r_hat']:.4f}")
    print(f"divergences={ref['divergences']} wall={ref['wall_time_s']:.1f}s")
    if "ms_per_gradient" in ref:
        print(f"ms_per_gradient={ref['ms_per_gradient']:.2f} (1 point), "
              f"{ref['ms_per_gradient_sampling']:.2f} (sampling, per vectorized step), "
              f"mean_num_steps={ref['mean_num_steps']:.1f}, depth hits={ref['max_tree_depth_hits']}")
        print(f"mixing: {ref['mixing']}")
    if a.smoke:
        full = CASES[a.case]
        per_iter = ref["wall_time_s"] / (cfg["warmup"] + cfg["draws"])
        print(f"smoke wall includes compile; per-iteration {per_iter:.2f}s -> naive full-run "
              f"extrapolation {per_iter * (full['warmup'] + full['draws']) / 60:.1f} min "
              f"(4 vectorized chains cost more per step; early-warmup steps/iter differ)")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ref, indent=1) + "\n", encoding="utf-8")
    print(f"-> {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
