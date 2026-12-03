"""Card Y5 (spec section 8.4): P7 speed, summer4rust against summer4 (JAX).

Times, after a warm-up call each, the median of repeats of
  (a) ``Problem.log_likelihood_and_grad`` native,
  (b) ``jax.jit(jax.value_and_grad(bm.log_likelihood))`` through the bridge (summer4rust),
  (c) summer4's jitted ``value_and_grad`` of its ``BayesianModel.log_likelihood``,
and the wall time of the NUTS run in both (4 chains, vectorized, 500/1000 by default).
Writes ``crates/summer4-py/bench/results-p7.json`` (no machine name). Run with
``LAPTOP_BENCH=1 scripts/laptop.sh -e pyparity bench-p7`` after ``develop``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import summer4  # noqa: E402
import summer4rust as s4  # noqa: E402
import summer4rust.jax  # noqa: E402,F401
from numpyro.infer import MCMC, NUTS  # noqa: E402
from p7_calibration import build  # noqa: E402

ROOT = HERE.parents[2]


def median_time(fn, repeats, warm=2):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), min(ts), max(ts)


def nuts_wall(bm, chains, warmup, draws):
    mcmc = MCMC(NUTS(bm.numpyro_model()), num_warmup=warmup, num_samples=draws,
                num_chains=chains, chain_method="vectorized", progress_bar=False)
    t0 = time.perf_counter()
    mcmc.run(jax.random.PRNGKey(0))
    samples = jax.block_until_ready(mcmc.get_samples())
    return time.perf_counter() - t0, float(np.mean(np.asarray(samples["contact_rate"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=HERE / "results-p7.json")
    a = ap.parse_args()

    arrays = dict(np.load(ROOT / "parity/refs/models/P7/arrays.npz"))
    bm_rs, bm_s4 = build(s4, arrays), build(summer4, arrays)
    x = 0.5
    d = {"contact_rate": jnp.asarray(x, dtype=jnp.float64)}

    def native():
        return bm_rs.problem.log_likelihood_and_grad(np.array([x]))

    vg_rs = jax.jit(jax.value_and_grad(lambda dd: bm_rs.log_likelihood(dd)))
    vg_s4 = jax.jit(jax.value_and_grad(lambda dd: bm_s4.log_likelihood(dd)))

    def bridged():
        return jax.block_until_ready(vg_rs(d))

    def jaxed():
        return jax.block_until_ready(vg_s4(d))

    res = {"settings": {"repeats": a.repeats, "point": x, "chains": a.chains,
                        "warmup": a.warmup, "draws": a.draws, "chain_method": "vectorized",
                        "rng_key": "PRNGKey(0)"}, "per_call_s": {}, "nuts": {}}
    for label, fn in (("rust_native", native), ("rust_bridge_jit", bridged), ("summer4_jit", jaxed)):
        med, lo, hi = median_time(fn, a.repeats)
        res["per_call_s"][label] = {"median": med, "min": lo, "max": hi}
        print(f"per call {label:16s} median {med * 1e6:10.1f} us (min {lo * 1e6:.1f}, max {hi * 1e6:.1f})")
    pc = res["per_call_s"]
    res["speedup_per_call"] = {
        "native_vs_summer4": pc["summer4_jit"]["median"] / pc["rust_native"]["median"],
        "bridge_vs_summer4": pc["summer4_jit"]["median"] / pc["rust_bridge_jit"]["median"],
    }

    for label, bm in (("summer4rust", bm_rs), ("summer4", bm_s4)):
        wall, mean = nuts_wall(bm, a.chains, a.warmup, a.draws)
        res["nuts"][label] = {"wall_s": wall, "mean": mean}
        print(f"NUTS {label:12s} wall {wall:7.2f} s (compile included), mean {mean:.5f}")
    res["speedup_nuts"] = res["nuts"]["summer4"]["wall_s"] / res["nuts"]["summer4rust"]["wall_s"]
    print(f"speed-up per call: native {res['speedup_per_call']['native_vs_summer4']:.2f}x, "
          f"bridge {res['speedup_per_call']['bridge_vs_summer4']:.2f}x; NUTS {res['speedup_nuts']:.2f}x")
    a.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
