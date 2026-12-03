"""Card Y4b (``pyparity``, markers ``summer4`` and ``jax``): calibration errors, summer4 against
summer4rust.

Fifteen calibration error cases (``Target``, likelihoods, ``BayesianModel``, parameters) run with
``import summer4`` and ``import summer4rust``; each must raise the same class with the same
message. A difference found is listed in ``KNOWN_DIFFERENCES`` with the reason (the class must
still agree unless the reason says otherwise); one not listed fails.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

summer4 = pytest.importorskip("summer4")
pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402
import summer4rust as rust  # noqa: E402
import summer4rust.jax  # noqa: E402,F401  (float64)
from ladder_runs import output_set  # noqa: E402
from models import LADDER  # noqa: E402

pytestmark = [pytest.mark.summer4, pytest.mark.jax]

OBS_T = np.array([5.0, 10.0, 20.0, 40.0])
OBS_V = np.array([3.0, 8.0, 20.0, 41.0])
RUN = dict(t0=0.0, t1=60.0, dt=1.0)


def _setup(m, **kw):
    """``(epi, compiled, outputs)`` of P7 in package ``m``."""
    epi = importlib.import_module(m.__name__ + ".epi")
    cm = LADDER["P7"](m).compile()
    return epi, cm, output_set(m, "P7", cm.pmap)


def _model(m, *, target=None, priors=None, fixed=None, run_kwargs=None, bm_kwargs=None, outputs=True):
    epi, cm, outs = _setup(m)
    t = target or m.Target(
        key="new_infections", times=OBS_T, values=OBS_V, likelihood=epi.Poisson("sum")
    )
    priors = priors if priors is not None else [epi.Uniform("contact_rate", 0.1, 1.5)]
    return epi.BayesianModel(
        cm,
        {} if fixed is None else fixed,
        priors,
        m.TargetSet((t,)),
        outputs=outs if outputs else None,
        run_kwargs={**RUN, **(run_kwargs or {})},
        **(bm_kwargs or {}),
    )


def _ll(m, draws=None, **kw):
    bm = _model(m, **kw)
    return bm.log_likelihood(draws or {"contact_rate": jnp.asarray(0.5)}, strict=True)


def _c_preprocess(m):
    _ll(m, bm_kwargs={"preprocess": lambda p: p})


def _c_save_in_run_kwargs(m):
    _ll(m, run_kwargs={"save": m.SavePlan()})


def _c_duplicate_prior(m):
    epi = importlib.import_module(m.__name__ + ".epi")
    _ll(m, priors=[epi.Uniform("contact_rate", 0.1, 1.5), epi.Uniform("contact_rate", 0.2, 1.0)])


def _c_normal_missing_sd(m):
    importlib.import_module(m.__name__ + ".epi").NormalLikelihood()


def _c_target_key_unknown(m):
    epi = importlib.import_module(m.__name__ + ".epi")
    _model(m, target=m.Target(key="nope", times=OBS_T, values=OBS_V, likelihood=epi.Poisson()))


def _c_from_tolerance_zero(m):
    importlib.import_module(m.__name__ + ".epi").NormalLikelihood.from_tolerance(np.zeros(3), 10.0)


def _c_target_no_likelihood(m):
    _ll(m, target=m.Target(key="new_infections", times=OBS_T, values=OBS_V))


def _c_times_values_mismatch(m):
    m.Target(key="new_infections", times=OBS_T, values=OBS_V[:3])


def _c_bad_aggregate(m):
    importlib.import_module(m.__name__ + ".epi").Poisson("max")


def _c_bad_reduce(m):
    epi = importlib.import_module(m.__name__ + ".epi")
    m.Target(key="new_infections", times=OBS_T, values=OBS_V, reduce="max", likelihood=epi.Poisson())


def _c_from_tolerance_empty(m):
    importlib.import_module(m.__name__ + ".epi").NormalLikelihood.from_tolerance(np.array([]), 10.0)


def _c_missing_param(m):
    bm = _model(m)
    bm.log_likelihood({}, strict=True)


def _c_target_time_free(m):
    epi = importlib.import_module(m.__name__ + ".epi")
    _, cm, outs = _setup(m)
    outs["total"] = outs.ref("new_infections").sum_over_time() if hasattr(
        outs.ref("new_infections"), "sum_over_time"
    ) else outs.ref("new_infections").cumsum().at_times([60.0])
    _ll(m, target=m.Target(key="total", times=OBS_T, values=OBS_V, likelihood=epi.Poisson()))


def _c_missing_fixed_param(m):
    epi = importlib.import_module(m.__name__ + ".epi")
    bm = _model(m, priors=[], fixed={})
    bm.log_likelihood({}, strict=True)


def _c_negbin_bad_scale(m):
    epi = importlib.import_module(m.__name__ + ".epi")
    t = m.Target(
        key="new_infections", times=OBS_T, values=OBS_V, likelihood=epi.NegativeBinomial("x")
    )
    _ll(m, target=t)


CASES = {
    "preprocess": _c_preprocess,
    "save_in_run_kwargs": _c_save_in_run_kwargs,
    "duplicate_prior": _c_duplicate_prior,
    "normal_missing_sd": _c_normal_missing_sd,
    "target_key_unknown": _c_target_key_unknown,
    "from_tolerance_zero": _c_from_tolerance_zero,
    "target_no_likelihood": _c_target_no_likelihood,
    "times_values_mismatch": _c_times_values_mismatch,
    "bad_aggregate": _c_bad_aggregate,
    "bad_reduce": _c_bad_reduce,
    "from_tolerance_empty": _c_from_tolerance_empty,
    "missing_param": _c_missing_param,
    "target_time_free": _c_target_time_free,
    "missing_fixed_param": _c_missing_fixed_param,
    "negbin_bad_scale": _c_negbin_bad_scale,
}

# Differences found by this comparison, each with the reason (filled in from the live run).
KNOWN_DIFFERENCES: dict[str, str] = {
    "preprocess": "both refuse preprocess= with a TypeError; summer4 points to "
    "FlowModel.compile(prepare_fn=...), summer4rust says the model runs without Python callbacks",
    "normal_missing_sd": "Python's own message names the class: Normal (summer4) against "
    "NormalLikelihood (summer4rust, decision of Y4)",
    "negbin_bad_scale": "summer4's message is Python's own unsupported-operand error from "
    "dividing a str by an array; summer4rust names the accepted scale types. Both raise TypeError",
}
# Cases whose class must agree even though the message is a known difference.
CLASS_ONLY = {"negbin_bad_scale", "preprocess", "normal_missing_sd"}


def _outcome(fn, m):
    try:
        fn(m)
    except Exception as e:  # noqa: BLE001 - the comparison is of any raised error
        return type(e).__name__, str(e)
    return "ok", ""


@pytest.mark.parametrize("name", list(CASES))
def test_calibration_errors_match_summer4(name):
    a, b = _outcome(CASES[name], summer4), _outcome(CASES[name], rust)
    print(f"{name}:\n  summer4:     {a}\n  summer4rust: {b}")
    if name in KNOWN_DIFFERENCES:
        if name in CLASS_ONLY:
            assert a[0] == b[0], f"{name}: class differs: {a[0]} vs {b[0]}"
        else:
            assert a[0] == "ok" and b[0] != "ok", f"{name}: {a} vs {b}"
        return
    assert a == b, f"{name}:\n  summer4:     {a}\n  summer4rust: {b}"
    assert a[0] != "ok", f"{name}: the case no longer raises in either package"


def test_there_are_fifteen_cases():
    assert len(CASES) == 15
