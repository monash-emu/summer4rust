"""Card Y5 (``pyparity``, marker ``e2e``): numpyro NUTS on P7 through summer4rust, compared with
summer4's own run in ``parity/refs/posterior/P7.json`` (decision 0005 item 5; spec section 8.3).

Same settings as ``tools/export_posterior.py``: 4 chains, vectorized, 500 warmup, 1000 draws,
``PRNGKey(0)``, default max tree depth 10; same model (``p7_calibration.build``).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("numpyro")
import summer4rust as s4  # noqa: E402
import summer4rust.jax  # noqa: E402,F401  (enables x64)
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin  # noqa: E402
from numpyro.infer import MCMC, NUTS  # noqa: E402
from p7_calibration import build  # noqa: E402

pytestmark = [pytest.mark.jax, pytest.mark.e2e]

POSTERIOR = Path(__file__).resolve().parents[3] / "parity" / "refs" / "posterior"


def run_nuts(bm, *, chains=4, warmup=500, draws=1000, method="vectorized", seed=0):
    mcmc = MCMC(
        NUTS(bm.numpyro_model(), max_tree_depth=10),
        num_warmup=warmup,
        num_samples=draws,
        num_chains=chains,
        chain_method=method,
        progress_bar=False,
    )
    t0 = time.perf_counter()
    if os.environ.get("SUMMER4_PROFILE"):  # card N0: warmup and sampling timed separately
        key = jax.random.PRNGKey(seed)
        mcmc.warmup(key, extra_fields=("diverging",))
        t1 = time.perf_counter()
        mcmc.run(mcmc.post_warmup_state.rng_key, extra_fields=("diverging",))
        t2 = time.perf_counter()
        s4.jax.profile_report(bm.problem, t2 - t0, t1 - t0, t2 - t1)
    else:
        mcmc.run(jax.random.PRNGKey(seed), extra_fields=("diverging",))
    wall = time.perf_counter() - t0
    return mcmc, wall


def test_numpyro_p7_matches_summer4(refs):
    ref_path = POSTERIOR / "P7.json"
    if not ref_path.exists():
        pytest.skip("no parity/refs/posterior/P7.json")
    ref = json.loads(ref_path.read_text())
    st = ref["settings"]
    _, arrays = refs("P7")
    bm = build(s4, arrays)

    mcmc, wall = run_nuts(
        bm,
        chains=st["num_chains"],
        warmup=int(os.environ.get("P7_WARMUP", st["num_warmup"])),
        draws=int(os.environ.get("P7_SAMPLES", st["num_samples"])),
    )
    by_chain = mcmc.get_samples(group_by_chain=True)
    div = int(np.asarray(mcmc.get_extra_fields(group_by_chain=True)["diverging"]).sum())
    n_draws = st["num_chains"] * st["num_samples"]

    print(f"\nP7 NUTS wall time: summer4rust {wall:.1f} s, summer4 {ref['wall_time_s']:.1f} s "
          f"(speed-up {ref['wall_time_s'] / wall:.2f}x; compile included, not a strict bench)")
    print(f"{'site':14s} {'mean rs':>10s} {'mean s4':>10s} {'|d|':>9s} {'bound':>9s} "
          f"{'sd rs':>9s} {'sd s4':>9s} {'sd ratio':>8s} {'rhat':>6s} {'ess':>6s}")
    rows = []
    for name, s4ref in ref["sites"].items():
        x = np.asarray(by_chain[name], dtype=np.float64)
        flat = x.reshape(-1)
        ess = float(effective_sample_size(x))
        sd = float(flat.std(ddof=1))
        mean = float(flat.mean())
        mcse = sd / np.sqrt(ess)
        rhat = float(split_gelman_rubin(x))
        bound = 4.0 * np.hypot(mcse, s4ref["mcse_mean"])
        diff = abs(mean - s4ref["mean"])
        ratio = sd / s4ref["sd"]
        print(f"{name:14s} {mean:10.6f} {s4ref['mean']:10.6f} {diff:9.2e} {bound:9.2e} "
              f"{sd:9.6f} {s4ref['sd']:9.6f} {ratio:8.3f} {rhat:6.4f} {ess:6.0f}")
        rows.append((name, mean, sd, diff, bound, ratio, rhat, ess))
    print(f"divergences: {div} of {n_draws}")

    # informational: distance between the two runs' draws (thinned reference draws)
    npz = POSTERIOR / "P7_draws.npz"
    if npz.exists():
        d = np.load(npz)
        stride = int(d["stride"])
        mine = np.asarray(by_chain["contact_rate"])[:, ::stride].reshape(-1)
        theirs = d["contact_rate"]
        if mine.shape == theirs.shape:
            print(f"max |draw_rs - draw_s4| over {len(mine)} thinned draws: "
                  f"{np.abs(mine - theirs).max():.3e}")

    # informational: sequential (unbatched) 50-draw repeat vs the vectorized run's first 50
    mcmc_seq, wall_seq = run_nuts(bm, chains=1, warmup=500, draws=50, method="sequential")
    a = np.asarray(mcmc_seq.get_samples()["contact_rate"])
    b = np.asarray(by_chain["contact_rate"])[0, :50]
    print(f"sequential 50-draw repeat ({wall_seq:.1f} s): max |seq - vectorized chain 0| = "
          f"{np.abs(a - b).max():.3e} (not asserted)")

    for name, mean, sd, diff, bound, ratio, rhat, ess in rows:
        assert diff <= bound, f"{name}: mean differs by {diff:.3e} > {bound:.3e}"
        assert abs(ratio - 1.0) <= 0.15, f"{name}: sd ratio {ratio:.3f}"
        assert rhat < 1.01, f"{name}: r_hat {rhat:.4f}"
        assert ess > 400, f"{name}: ESS {ess:.0f}"
        if name in ref["true_params"]:
            z = abs(mean - ref["true_params"][name]) / sd
            print(f"{name}: truth {ref['true_params'][name]} is {z:.2f} posterior sds from the mean")
            assert z <= 4.0, f"{name}: truth {z:.2f} sds away"
    assert div <= 0.01 * n_draws, f"{div} divergences"
