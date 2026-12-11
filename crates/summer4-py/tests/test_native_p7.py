"""Card N4 (``pyparity``, marker ``e2e``): native NUTS (``BayesianModel.sample``) on P7, compared
with summer4's run in ``parity/refs/posterior/P7.json`` (``docs/specs/native-nuts.md`` section 4.3).

Counts as ``test_numpyro_p7.py`` (the reference JSON's: 4 chains, 500 warmup, 1000 draws, max tree
depth 10; target accept 0.8, the default), ``mass="low_rank"``, seed 0. The same checks.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import summer4rust as s4

pytest.importorskip("numpyro")  # posterior_checks uses numpyro's diagnostics (pyparity env)
from p7_calibration import build
from posterior_checks import (
    check_p7_sites,
    native_report,
    native_settings_failures,
    site_stats,
)

pytestmark = [pytest.mark.e2e]

POSTERIOR = Path(__file__).resolve().parents[3] / "parity" / "refs" / "posterior"


def test_native_p7_matches_summer4(refs):
    ref_path = POSTERIOR / "P7.json"
    if not ref_path.exists():
        pytest.skip("no parity/refs/posterior/P7.json")
    ref = json.loads(ref_path.read_text())
    rs = ref["settings"]
    _, arrays = refs("P7")
    bm = build(s4, arrays)

    res = bm.sample(
        num_warmup=rs["num_warmup"], num_samples=rs["num_samples"], num_chains=rs["num_chains"],
        max_tree_depth=rs["max_tree_depth"], target_accept_prob=0.8, seed=0, mass="low_rank",
    )
    sites = list(ref["sites"])
    stats = site_stats(res.draws, sites)
    failures = native_settings_failures(res, rs)

    print(f"\nP7 native NUTS wall time {res.wall_seconds:.1f} s, summer4 {ref['wall_time_s']:.1f} s "
          f"(indicative, not a strict bench)")
    failures += check_p7_sites(stats, ref)
    rep = native_report(res, sites, stats)
    print(f"divergences: {rep['div']} of {rep['n_draws']}")
    if rep["div"] > 0.01 * rep["n_draws"]:
        failures.append(f"{rep['div']} divergences")
    assert not failures, "; ".join(failures)
