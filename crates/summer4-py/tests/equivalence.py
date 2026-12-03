"""The equivalence check of decision 0005, in NumPy (a port of ``summer4-parity``'s
``equivalence.rs``; items 2 and 3 of the decision).

* **Accuracy.** Per column ``c`` of an array (trailing axis; one column per state or edge), with
  ``M_c = max_t |truth|``: ``err_rust <= max(1.5 * err_jax, floor)`` for the maximum absolute
  error and for the maximum relative error (``|err| / max(|truth|, REL_FLOOR * M_c)``, the
  exporter's definition). The floors are the run's own envelope: ``atol + rtol * M_c`` (absolute)
  and ``rtol + atol / (REL_FLOOR * M_c)`` (relative).
* **Agreement.** summer4rust against summer4, element by element:
  ``|rust - jax| <= k * (atol + rtol * |jax|)`` with ``k = 10``.

Step counts and step times are never inputs: callers report them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REL_FLOOR = 1e-6
ACCURACY_SLACK = 1.5


@dataclass(frozen=True)
class Envelope:
    """The run's own tolerances and the agreement factor."""

    rtol: float
    atol: float
    k: float = 10.0

    @staticmethod
    def solver(rtol: float, atol: float) -> Envelope:
        """The envelope of an adaptive run at its controller's tolerances."""
        return Envelope(rtol, atol, 10.0)


def euler_envelope() -> Envelope:
    """No controller: both implementations run the same fixed-step map (L3's Euler tolerance)."""
    return Envelope(1e-10, 1e-12, 10.0)


def column_errors(values: np.ndarray, truth: np.ndarray, width: int):
    """Maximum absolute and relative error per column of ``values`` against ``truth``."""
    v = np.asarray(values, dtype=np.float64).reshape(-1, width)
    t = np.asarray(truth, dtype=np.float64).reshape(-1, width)
    assert v.shape == t.shape, f"shapes differ: {v.shape} vs {t.shape}"
    scale = np.abs(t).max(axis=0)
    err = np.abs(v - t)
    rel = err / np.maximum(np.abs(t), REL_FLOOR * scale)
    rel = np.where((scale == 0.0) & (err == 0.0), 0.0, rel)
    # A NaN error must not vanish in the maximum.
    max_abs = np.where(np.isnan(err).any(axis=0), np.nan, err.max(axis=0))
    max_rel = np.where(np.isnan(rel).any(axis=0), np.nan, rel.max(axis=0))
    return max_abs, max_rel


def assert_equivalent(
    label: str,
    rust,
    jax,
    truth,
    width: int,
    jax_err: tuple[np.ndarray, np.ndarray] | None,
    env: Envelope,
) -> dict[str, float]:
    """Check one saved array (flattened ``n x width``) as the module docstring says.

    ``jax_err`` is summer4's stored error baseline ``(max_abs, max_rel)`` per column; when
    ``None`` it is computed from ``jax`` and ``truth``. Returns the numbers for the report.
    """
    rust = np.asarray(rust, dtype=np.float64).reshape(-1)
    jax = np.asarray(jax, dtype=np.float64).reshape(-1)
    truth = np.asarray(truth, dtype=np.float64).reshape(-1)
    assert rust.shape == truth.shape, f"{label}: rust and truth lengths differ"
    assert jax.shape == truth.shape, f"{label}: summer4 and truth lengths differ"
    assert np.isfinite(rust).all(), f"{label}: summer4rust values are not all finite"
    if jax_err is None:
        jax_err = column_errors(jax, truth, width)
    jax_abs, jax_rel = (np.asarray(x, dtype=np.float64).reshape(-1) for x in jax_err)
    assert jax_abs.shape == (width,), f"{label}: baseline width"
    err_abs, err_rel = column_errors(rust, truth, width)
    scale = np.abs(truth.reshape(-1, width)).max(axis=0)
    for c in range(width):
        floor_abs = env.atol + env.rtol * scale[c]
        limit = max(ACCURACY_SLACK * jax_abs[c], floor_abs)
        assert err_abs[c] <= limit, (
            f"{label} column {c}: abs error {err_abs[c]:e} against the truth exceeds "
            f"max(1.5 x summer4's {jax_abs[c]:e}, floor {floor_abs:e})"
        )
        if scale[c] > 0.0:
            floor_rel = env.rtol + env.atol / (REL_FLOOR * scale[c])
            limit = max(ACCURACY_SLACK * jax_rel[c], floor_rel)
            assert err_rel[c] <= limit, (
                f"{label} column {c}: rel error {err_rel[c]:e} against the truth exceeds "
                f"max(1.5 x summer4's {jax_rel[c]:e}, floor {floor_rel:e})"
            )
    ratio = np.abs(rust - jax) / (env.atol + env.rtol * np.abs(jax))
    worst = int(np.argmax(ratio)) if ratio.size else 0
    assert ratio.size == 0 or ratio[worst] <= env.k, (
        f"{label} element {worst} (column {worst % width}): rust {rust[worst]:e} vs summer4 "
        f"{jax[worst]:e} is {ratio[worst]:.2f} x the envelope (limit {env.k})"
    )
    rust_env = np.abs(rust - truth) / (env.atol + env.rtol * np.abs(truth))
    return {
        "rust_max_abs": float(err_abs.max()),
        "rust_max_rel": float(err_rel.max()),
        "jax_max_abs": float(jax_abs.max()),
        "jax_max_rel": float(jax_rel.max()),
        "rust_env_ratio": float(rust_env.max()) if rust_env.size else 0.0,
        "agree_ratio": float(ratio.max()) if ratio.size else 0.0,
    }


def jax_error_of(arrays, run: str, kind: str, key: str):
    """summer4's stored error baseline ``(max_abs, max_rel)``, or ``None`` when not exported.

    ``kind`` is ``"saves"`` or ``"outputs"`` (``TRUTH.<run>.err.<kind>.<key>.max_abs``).
    """
    p = f"TRUTH.{run}.err.{kind}.{key}"
    if f"{p}.max_abs" in arrays and f"{p}.max_rel" in arrays:
        return arrays[f"{p}.max_abs"], arrays[f"{p}.max_rel"]
    return None
