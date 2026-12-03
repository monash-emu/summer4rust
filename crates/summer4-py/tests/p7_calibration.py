"""The P7 calibration problem, written once in summer4's spelling (``tools/export_summer4.py``).

``build(s4, arrays)`` takes the package (``summer4rust`` or ``summer4``) and the exported
``arrays.npz`` of P7 and returns the ``BayesianModel`` with ``Uniform(0.1, 1.5)`` on
``contact_rate`` and ``Poisson('sum')`` on the at-times ``new_infections`` of the run.
"""

from __future__ import annotations

import importlib

from ladder_runs import output_set
from models import LADDER

RUN_KWARGS = dict(t0=0.0, t1=60.0, dt=1.0)
POINTS = (0.3, 0.5, 0.9)


def build(s4, arrays, *, likelihood=None, **extra_run_kwargs):
    """The P7 ``BayesianModel`` of package ``s4`` (``likelihood=`` only for summer4rust)."""
    epi = importlib.import_module(s4.__name__ + ".epi")
    cm = LADDER["P7"](s4).compile()
    outputs = output_set(s4, "P7", cm.pmap)
    target = s4.Target(
        key="new_infections",
        times=arrays["L5.obs_times"],
        values=arrays["L5.obs_values"],
        likelihood=epi.Poisson("sum"),
    )
    return epi.BayesianModel(
        cm,
        {},
        [epi.Uniform("contact_rate", 0.1, 1.5)],
        s4.TargetSet((target,)),
        outputs=outputs,
        run_kwargs={**RUN_KWARGS, **extra_run_kwargs},
        **({} if likelihood is None else {"likelihood": likelihood}),
    )


def envelope(meta):
    """``(rtol, atol, k)`` of the P7 run (the solver's own tolerances)."""
    c = meta["runs"][0]["solver"]["controller"]
    return c["rtol"], c["atol"], 10.0


def check_against_reference(value, grad, i, arrays, meta, label):
    """Decision 0005 items 2 to 4 at point ``i``: agreement with summer4 within the envelope and
    accuracy against the truth no worse than summer4's (``err_rust <= max(1.5 err_jax, floor)``)."""
    rtol, atol, k = envelope(meta)
    jax_ll, jax_g = arrays["L5.log_likelihood"][i], arrays["L5.grad"][i, 0]
    t_ll, t_g = arrays["TRUTH.L5.log_likelihood"][i], arrays["TRUTH.L5.grad"][i, 0]
    e_ll, e_g = arrays["TRUTH.L5.err_log_likelihood"][i], arrays["TRUTH.L5.err_grad"][i, 0]
    for name, rs, js, tr, ej in (
        ("loglik", value, jax_ll, t_ll, e_ll),
        ("grad", grad, jax_g, t_g, e_g),
    ):
        env = atol + rtol * abs(js)
        agree = abs(rs - js) / env
        floor = atol + rtol * abs(tr)
        err = abs(rs - tr)
        print(
            f"{label} {name}: rust {rs:.12e} summer4 {js:.12e} truth {tr:.12e} "
            f"agree {agree:.2f}x env, err {err:.2e} vs summer4 {ej:.2e}"
        )
        assert agree <= k, f"{label} {name}: {agree:.2f} x the envelope"
        assert err <= max(1.5 * ej, floor), f"{label} {name}: error {err:.3e} vs {ej:.3e}"
