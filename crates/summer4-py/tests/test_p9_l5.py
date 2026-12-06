"""Card Y9 (``pyparity``, marker ``jax``): P9 log-likelihood and gradient through summer4rust's
Python layer at the 3 L5 points, both variants, ``likelihood="rust"`` and ``"numpyro"``, against
``L5.*`` and ``TRUTH.L5.*`` (decision 0005; mirrors ``p9_likelihood.rs``)."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("numpyro")
import jax.numpy as jnp  # noqa: E402
import summer4rust as s4  # noqa: E402
import summer4rust.jax  # noqa: E402,F401  (enables x64)
from p9_calibration import JUMP_VARIANTS, POINTS, SITES, build, check_against_reference  # noqa: E402

pytestmark = pytest.mark.jax


def _theta(arrays, i):
    return {n: float(arrays["L5.theta"][i, j]) for j, n in enumerate(SITES)}


@pytest.mark.parametrize("variant,jumps", JUMP_VARIANTS)
def test_l5_native(refs, variant, jumps):
    meta, arrays = refs(f"P9_{variant}")
    bm = build(s4, arrays, variant, jumps=jumps)
    assert bm.prior_names() == SITES
    for i, pt in enumerate(POINTS):
        value, grads = bm.log_likelihood_and_grad(_theta(arrays, i))
        assert set(grads) == set(SITES)
        g = np.array([float(grads[n]) for n in SITES])
        check_against_reference(value, g, i, arrays, meta, f"{variant}/{pt} native", variant)


@pytest.mark.parametrize("variant,jumps", JUMP_VARIANTS)
@pytest.mark.parametrize("likelihood", ["rust", "numpyro"])
def test_l5_jax_bridge(refs, variant, jumps, likelihood):
    meta, arrays = refs(f"P9_{variant}")
    bm = build(s4, arrays, variant, likelihood=likelihood, jumps=jumps)
    vg = jax.jit(jax.value_and_grad(lambda d: bm.log_likelihood(d, strict=True)))
    for i, pt in enumerate(POINTS):
        v, g = vg({n: jnp.asarray(x) for n, x in _theta(arrays, i).items()})
        gv = np.array([float(g[n]) for n in SITES])
        check_against_reference(
            float(v), gv, i, arrays, meta, f"{variant}/{pt} bridge-{likelihood}", variant
        )
