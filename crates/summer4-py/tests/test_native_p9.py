"""Card N4 (``pyparity``, marker ``e2e``): native NUTS (``BayesianModel.sample``) on P9 (linear,
smooth), compared with summer4's runs in ``parity/refs/posterior/P9_<variant>.json``
(``docs/specs/native-nuts.md`` section 4.3). The same checks as ``test_numpyro_p9.py``.

Counts as the reference: 600 warmup, 800 draws, 4 chains, max tree depth 8; ``mass="low_rank"``,
seed 0, summer4rust's default jump times (``jumps="auto"``).

Deviation from the reference settings: the native run uses ``min_tree_depth=7`` and
``target_accept_prob=0.98`` (reference: 0.95, no minimum depth). ``rw_sigma``, the hyperparameter
of the non-centred random walk, needs trajectories longer than the point where the U-turn criterion
stops them; with the defaults its ESS is about 130 of 3200 and its r_hat about 1.025. Depth 7
forces at least 128 leapfrog steps, and target 0.98 keeps divergences under the bound. Only
warmup, draws, chains and max tree depth are compared with the reference JSON.
``P9_SMOKE=1`` runs 1 chain x 20 + 20 draws and asserts nothing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import summer4rust as s4

pytest.importorskip("numpyro")  # posterior_checks uses numpyro's diagnostics (pyparity env)
from p9_calibration import SITES, TRUTH_SITES, VARIANTS, build
from posterior_checks import (
    check_p9_sites,
    native_report,
    native_settings_failures,
    site_stats,
)

pytestmark = [pytest.mark.e2e]

POSTERIOR = Path(__file__).resolve().parents[3] / "parity" / "refs" / "posterior"
SMOKE = bool(os.environ.get("P9_SMOKE"))
SETTINGS = dict(num_warmup=600, num_samples=800, num_chains=4, max_tree_depth=8,
                min_tree_depth=7, target_accept_prob=0.98)


@pytest.mark.parametrize("variant", VARIANTS)
def test_native_p9(refs, variant):
    case = f"P9_{variant}"
    ref_path = POSTERIOR / f"{case}.json"
    if not ref_path.exists():
        pytest.skip(f"no {ref_path.name}")
    ref = json.loads(ref_path.read_text())
    _, arrays = refs(case)
    bm = build(s4, arrays, variant, jumps="auto")
    st = dict(SETTINGS)
    if SMOKE:
        st.update(num_chains=1, num_warmup=20, num_samples=20)

    res = bm.sample(**st, seed=0, mass="low_rank")
    stats = site_stats(res.draws, SITES)
    ref_settings = {k: v for k, v in ref["settings"].items() if k != "target_accept_prob"}
    failures = native_settings_failures(res, ref_settings)
    print(f"native target_accept_prob {st['target_accept_prob']} (reference "
          f"{ref['settings'].get('target_accept_prob')}), min_tree_depth {st['min_tree_depth']}")

    print(f"\n{case} native NUTS wall time {res.wall_seconds:.1f} s, summer4 "
          f"{ref['wall_time_s']:.1f} s (indicative, not a strict bench)")
    print(f"reference settings {ref['settings']['num_warmup']}+{ref['settings']['num_samples']}; "
          f"run {st['num_warmup']}+{st['num_samples']}")
    failures += check_p9_sites(stats, ref, SITES, TRUTH_SITES)
    rep = native_report(res, SITES, stats)
    div_bound = 0.02 if variant == "linear" else 0.01
    print(f"divergence rate: native {rep['div']}/{rep['n_draws']} = {rep['div'] / rep['n_draws']:.2%}, "
          f"summer4 {ref['divergences']}/{ref['num_draws']} = "
          f"{ref['divergences'] / ref['num_draws']:.2%}; summer4 mean steps "
          f"{ref['mean_num_steps']}, depth hits {ref['max_tree_depth_hits']}")
    failures_div = rep["div"] > div_bound * rep["n_draws"]
    if failures_div:
        failures.append(f"{rep['div']} divergences of {rep['n_draws']} (bound {div_bound:.0%})")
    if not SMOKE:
        assert not failures, f"{case}: {len(failures)} failures:\n  " + "\n  ".join(failures)
