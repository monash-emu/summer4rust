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

Usage: ``pixi run -e parity python tools/export_posterior.py [--chains N ...]``
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

import numpyro  # noqa: E402
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin  # noqa: E402
from numpyro.infer import MCMC, NUTS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import export_summer4 as es  # noqa: E402

OUT = REPO_ROOT / "parity" / "refs" / "posterior" / "P7.json"


def run(chains: int, warmup: int, draws: int, max_tree_depth: int, seed: int) -> dict:
    case = es.build_p7()
    bm = case.bm
    kernel = NUTS(bm.numpyro_model(), max_tree_depth=max_tree_depth)
    mcmc = MCMC(
        kernel,
        num_warmup=warmup,
        num_samples=draws,
        num_chains=chains,
        chain_method="vectorized",
        progress_bar=False,
    )
    t0 = time.perf_counter()
    mcmc.run(jax.random.PRNGKey(seed), extra_fields=("diverging",))
    wall = time.perf_counter() - t0

    by_chain = mcmc.get_samples(group_by_chain=True)
    div = np.asarray(mcmc.get_extra_fields(group_by_chain=True)["diverging"])
    sites = {}
    for name in bm.prior_names():
        x = np.asarray(by_chain[name], dtype=np.float64)  # (chains, draws)
        flat = x.reshape(-1)
        ess = float(effective_sample_size(x[None] if x.ndim == 1 else x))
        sd = float(flat.std(ddof=1))
        sites[name] = {
            "mean": float(flat.mean()),
            "sd": sd,
            "q05": float(np.quantile(flat, 0.05)),
            "q50": float(np.quantile(flat, 0.50)),
            "q95": float(np.quantile(flat, 0.95)),
            "ess": ess,
            "mcse_mean": sd / np.sqrt(ess),
            "r_hat": float(split_gelman_rubin(x)),
        }
    return {
        "case": "P7",
        "source": "summer4 BayesianModel.numpyro_model() on the P7 model of tools/export_summer4.py",
        "summer4": {"tag": es.PIN_TAG, "commit": es.PIN_COMMIT},
        "env": es.env_info(),
        "settings": {
            "sampler": "numpyro NUTS",
            "num_chains": chains,
            "chain_method": "vectorized",
            "num_warmup": warmup,
            "num_samples": draws,
            "max_tree_depth": max_tree_depth,
            "rng_key": f"PRNGKey({seed})",
            "model": "bm.numpyro_model()",
        },
        "true_params": {"contact_rate": 0.5},
        "sites": sites,
        "num_draws": int(chains * draws),
        "divergences": int(div.sum()),
        "divergences_per_chain": [int(d) for d in div.sum(axis=1)],
        "wall_time_s": wall,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--max-tree-depth", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    numpyro.set_host_device_count(1)
    ref = run(a.chains, a.warmup, a.draws, a.max_tree_depth, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(ref, indent=1) + "\n", encoding="utf-8")
    for n, s in ref["sites"].items():
        print(f"{n}: mean={s['mean']:.4f} sd={s['sd']:.4f} q05/95=({s['q05']:.3f},{s['q95']:.3f}) "
              f"ess={s['ess']:.0f} r_hat={s['r_hat']:.4f}")
    print(f"divergences={ref['divergences']} wall={ref['wall_time_s']:.1f}s -> {a.out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
