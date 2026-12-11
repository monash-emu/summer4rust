"""Card Y5 (``pyparity``, marker ``e2e``): numpyro NUTS on P7 through summer4rust, compared with
summer4's own run in ``parity/refs/posterior/P7.json`` (decision 0005 item 5; spec section 8.3).

Same settings as ``tools/export_posterior.py``: 4 chains, vectorized, 500 warmup, 1000 draws,
``PRNGKey(0)``, default max tree depth 10; same model (``p7_calibration.build``).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("numpyro")
import summer4rust as s4  # noqa: E402
import summer4rust.jax  # noqa: E402,F401  (enables x64)
from numpyro.infer import MCMC, NUTS  # noqa: E402
from p7_calibration import build  # noqa: E402
from posterior_checks import check_p7_sites, site_stats  # noqa: E402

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
        bm, chains=st["num_chains"], warmup=st["num_warmup"], draws=st["num_samples"]
    )
    by_chain = mcmc.get_samples(group_by_chain=True)
    div = int(np.asarray(mcmc.get_extra_fields(group_by_chain=True)["diverging"]).sum())
    n_draws = st["num_chains"] * st["num_samples"]

    print(f"\nP7 NUTS wall time: summer4rust {wall:.1f} s, summer4 {ref['wall_time_s']:.1f} s "
          f"(speed-up {ref['wall_time_s'] / wall:.2f}x; compile included, not a strict bench)")
    failures = check_p7_sites(site_stats(by_chain, list(ref["sites"])), ref)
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

    assert not failures, "; ".join(failures)
    assert div <= 0.01 * n_draws, f"{div} divergences"
