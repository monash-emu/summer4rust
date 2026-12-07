"""The P9 calibration problem (spec ``docs/specs/p9-age16-random-walk.md``), written once in
summer4's spelling by ``tools/p9_model.py`` and built here from the exported data.

``build(s4, arrays, variant)`` takes the package (``summer4rust``, or ``summer4`` with a
``smooth_mod`` for the smooth variant), the exported ``arrays.npz`` of ``P9_<variant>`` and returns
the ``BayesianModel`` with 20 sites (19 priors and the nested NB ``nb_phi``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parents[3] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import p9_model  # noqa: E402

POINTS = ("truth", "near", "prior_median")
VARIANTS = ("linear", "smooth")
#: Variants with their jumps setting (the parity rule): the last is the linear model against the
#: reference summer4 ran with jump times.
JUMP_VARIANTS = (("linear", "off"), ("smooth", "auto"), ("linear_jumps", "auto"))
GROUP_NAMES = p9_model.GROUP_NAMES
SITES = tuple(p9_model.site_names())
#: Sites whose truth is checked against the posterior (the scalar, well-identified ones).
TRUTH_SITES = ("beta0", "rw_sigma", "rho", "susc_young", "nb_phi")


def observations(arrays) -> dict[str, np.ndarray]:
    """The exported weekly counts per reporting group."""
    return {g: np.asarray(arrays[f"L5.obs.{g}.values"], dtype=np.float64) for g in GROUP_NAMES}


def build(s4, arrays, variant: str, *, n_age: int = 16, likelihood=None, smooth_mod=None, **run_kwargs):
    """The P9 ``BayesianModel`` of package ``s4`` (``likelihood=`` only for summer4rust).

    ``variant`` is ``"linear"``, ``"smooth"`` or ``"linear_jumps"`` (the linear model against the
    reference summer4 ran with jump times). For summer4rust ``jumps=`` follows the parity rule
    (``docs/specs/jump-times.md`` 4.4): ``"off"`` for a reference summer4 ran without jump times
    (``linear``), ``"auto"`` for the others; pass ``jumps=`` to override.
    """
    if s4.__name__ == "summer4rust":
        run_kwargs.setdefault("jumps", "off" if variant == "linear" else "auto")
        # Parity runs compare with summer4's trapezoid: docs/specs/cumulative-outputs.md 5.1.
        run_kwargs.setdefault("observation", "trapezoid")
    cm = p9_model.build_model(s4, variant.removesuffix("_jumps"), n_age, smooth_mod).compile()
    assert np.array_equal(np.asarray(arrays["L5.obs_times"]), np.asarray(p9_model.OBS_TIMES))
    kw = {} if likelihood is None else {"likelihood": likelihood}
    return p9_model.bayesian_model(
        s4,
        cm,
        observations(arrays),
        outputs=p9_model.output_set(s4, cm.pmap, n_age),
        run_extra=run_kwargs,
        **kw,
    )


def envelope(meta):
    """``(rtol, atol, k)`` of the P9 run (the solver's own tolerances)."""
    c = meta["runs"][0]["solver"]["controller"]
    return c["rtol"], c["atol"], 10.0


def _eff(x, gmax):
    return np.maximum(np.abs(x), 1e-3 * gmax)


def kinked(variant: str) -> bool:
    """P9-linear has 14 interior kinks in beta(t): its gradient agreement is reported only."""
    return variant == "linear"


def check_against_reference(value, grad, i, arrays, meta, label, variant):
    """Decision 0005 items 2 to 4 at L5 point ``i`` (mirrors ``p9_likelihood.rs``).

    Value: agreement with summer4 within ``k`` x the envelope, error against truth at most
    ``max(1.5 err_jax, floor)``. Gradient (20 components, effective scale
    ``max(|g_i|, 1e-3 ||g||_inf)``): accuracy against ``TRUTH.L5.grad`` always asserted (floor
    doubled for P9-linear); agreement asserted except for P9-linear (reported) and components where
    summer4's own error against truth exceeds the envelope (reported; the suspected error in
    P9-smooth's ``TRUTH.L5.grad`` is card X3c's). Returns the number of unasserted components.
    """
    rtol, atol, k = envelope(meta)
    jl = arrays["L5.log_likelihood"][i]
    tl = arrays["TRUTH.L5.log_likelihood"][i]
    el = arrays["TRUTH.L5.err_log_likelihood"][i]
    agree = abs(value - jl) / (atol + rtol * abs(jl))
    err = abs(value - tl)
    floor = atol + rtol * abs(tl)
    print(
        f"{label} loglik: rust {value:.12e} summer4 {jl:.12e} truth {tl:.12e} "
        f"agree {agree:.2f}x env, err {err:.2e} vs summer4 {el:.2e}"
    )
    assert agree <= k, f"{label} loglik: {agree:.2f} x the envelope"
    assert err <= max(1.5 * el, floor), f"{label} loglik: error {err:.3e} vs {el:.3e}"

    g = np.asarray(grad, dtype=np.float64)
    jg, tg, eg = (arrays[n][i] for n in ("L5.grad", "TRUTH.L5.grad", "TRUTH.L5.err_grad"))
    gmax = float(np.max(np.abs(tg)))
    ratio = np.abs(g - jg) / (atol + rtol * _eff(jg, gmax))
    envl = k * (atol + rtol * _eff(jg, gmax))
    e_r = np.abs(g - tg)
    slack = 2.0 if kinked(variant) else 1.0
    allowed = np.maximum(1.5 * eg, slack * k * (atol + rtol * _eff(tg, gmax)))
    unasserted, worst = 0, 0.0
    for j, site in enumerate(SITES):
        if kinked(variant):
            unasserted += 1
        elif eg[j] > envl[j]:
            unasserted += 1
            print(
                f"  NOTE {label}: d/d {site}: agreement not asserted, summer4's own error "
                f"{eg[j]:.2e} exceeds the envelope {envl[j]:.2e}"
            )
        else:
            worst = max(worst, float(ratio[j]))
            assert ratio[j] <= k, (
                f"{label}: d/d {site}: rust {g[j]} vs summer4 {jg[j]} is {ratio[j]:.2f} x the envelope"
            )
        assert e_r[j] <= allowed[j], (
            f"{label}: d/d {site}: rust error {e_r[j]:.3e} vs truth exceeds {allowed[j]:.3e} "
            f"(summer4 {eg[j]:.3e})"
        )
    print(
        f"{label} gradient: worst agreement ratio {float(ratio.max()):.2f} "
        f"(worst asserted {worst:.2f}); not asserted: {unasserted}/{len(SITES)}; "
        f"worst error vs truth / allowed {float(np.max(e_r / allowed)):.2f}"
    )
    return unasserted
