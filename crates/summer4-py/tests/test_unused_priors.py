"""A prior read only by an ``OutputSet`` (like P9's ``rho``) is a free parameter; a prior nothing
reads is dropped from the free list (``drop_unused_free``), as in summer4 where it is an unused
sample site. No JAX."""

from __future__ import annotations

import numpy as np
import summer4rust as s4
from models import LADDER


def _bm():
    epi = s4.epi
    cm = LADDER["P2"](s4).compile()
    out = s4.OutputSet()
    out["inc"] = s4.FlowMass("infection").sum_by() * s4.Param("rho")
    target = s4.Target(
        key="inc",
        times=np.array([5.0, 10.0, 20.0]),
        values=np.array([30.0, 80.0, 120.0]),
        likelihood=epi.Poisson("sum"),
    )
    return epi.BayesianModel(
        cm,
        {},
        [
            epi.Uniform("contact_rate", 0.1, 1.5),
            epi.Uniform("recovery_rate", 0.05, 0.5),
            epi.Uniform("rho", 0.1, 1.0),
            epi.Uniform("spare", 0.0, 1.0),
        ],
        s4.TargetSet((target,)),
        outputs=out,
        run_kwargs=dict(t0=0.0, t1=30.0, dt=1.0),
    )


def test_output_only_prior_is_free_and_unused_prior_is_dropped():
    bm = _bm()
    assert bm.prior_names() == ("contact_rate", "recovery_rate", "rho", "spare")
    paths = [p for p, _ in bm.problem.param_paths()]
    assert ("rho",) in paths and ("contact_rate",) in paths
    assert ("spare",) not in paths
    value, grads = bm.log_likelihood_and_grad({"contact_rate": 0.4, "recovery_rate": 0.1, "rho": 0.5, "spare": 0.3})
    assert np.isfinite(value) and set(grads) == {"contact_rate", "recovery_rate", "rho"}
    assert grads["rho"] != 0.0
