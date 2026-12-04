"""Solver reference generator: plain diffrax, no summer4.

Writes ``parity/refs/solver/<case>.json`` (schema in ``parity/README.md``). The Rust solver
crate compares its Tsit5 / Euler, PID controller, step counts and discrete-adjoint gradients
against these files.

Run through pixi on the build laptop:  ``pixi run -e parity parity-ref``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

REFS_DIR = Path(__file__).resolve().parent / "refs" / "solver"

# --- systems (exactly as specified) -------------------------------------------------------------


def _exp_decay(t, y, p):
    return -p["k"] * y


def _logistic(t, y, p):
    return p["r"] * y * (1.0 - y / p["K"])


def _sir(t, y, p):
    s, i, _r = y[0], y[1], y[2]
    inf = p["beta"] * s * i / p["N"]
    rec = p["gamma"] * i
    return jnp.stack([-inf, inf - rec, rec])


def _lotka(t, y, p):
    x, z = y[0], y[1]
    return jnp.stack([p["a"] * x - p["b"] * x * z, p["c"] * x * z - p["d"] * z])


# Forced linear system dy/dt = -k y + u(t), u piecewise linear (forced_linear) or right-continuous
# piecewise constant (forced_step) through the knots 0, 2, ..., 20 (docs/specs/jump-times.md 6.1).
FORCED_KNOTS = [2.0 * j for j in range(11)]
FORCED_VALUES = [0.0, 1.0, 0.2, 1.5, 0.3, 1.2, 0.0, 0.8, 0.1, 1.0, 0.5]
FORCED_STEP_VALUES = FORCED_VALUES + [0.5]
FORCED_JUMPS = FORCED_KNOTS[1:-1]


def _forced_linear(t, y, p):
    u = jnp.interp(t, jnp.asarray(FORCED_KNOTS), jnp.asarray(FORCED_VALUES))
    return -p["k"] * y + u


def _forced_step(t, y, p):
    idx = jnp.searchsorted(jnp.asarray(FORCED_KNOTS), t, side="right")
    return -p["k"] * y + jnp.asarray(FORCED_STEP_VALUES)[idx]


RHS = {
    "exp_decay": _exp_decay,
    "logistic": _logistic,
    "sir": _sir,
    "lotka": _lotka,
    "forced_linear": _forced_linear,
    "forced_step": _forced_step,
}

SYSTEMS = {
    "exp_decay": dict(params={"k": 0.7}, y0=[1.0], t0=0.0, t1=10.0),
    "logistic": dict(params={"r": 1.3, "K": 10.0}, y0=[0.1], t0=0.0, t1=20.0),
    "sir": dict(
        params={"beta": 0.4, "gamma": 0.1, "N": 1000.0}, y0=[990.0, 10.0, 0.0], t0=0.0, t1=100.0
    ),
    "lotka": dict(
        params={"a": 1.1, "b": 0.4, "c": 0.1, "d": 0.4}, y0=[10.0, 10.0], t0=0.0, t1=50.0
    ),
    "forced_linear": dict(params={"k": 0.5}, y0=[0.0], t0=0.0, t1=20.0),
    "forced_step": dict(params={"k": 0.5}, y0=[0.0], t0=0.0, t1=20.0),
}

# summer4 defaults: Tsit5 + PIDController(rtol=1e-6, atol=1e-9)
# (summer4 src/summer4/solvers/resolve.py:16-17, :26); dt0 = dt = 0.1 for these cases.
CASES = [
    dict(case="exp_decay_tsit5", system="exp_decay", method="tsit5", rtol=1e-6, atol=1e-9, dt0=0.1),
    dict(case="logistic_tsit5", system="logistic", method="tsit5", rtol=1e-6, atol=1e-9, dt0=0.1),
    dict(case="sir_tsit5", system="sir", method="tsit5", rtol=1e-6, atol=1e-9, dt0=0.1),
    dict(case="lotka_tsit5", system="lotka", method="tsit5", rtol=1e-6, atol=1e-9, dt0=0.1),
    dict(case="sir_euler", system="sir", method="euler", rtol=None, atol=None, dt0=0.01),
    dict(
        case="lotka_tsit5_tight", system="lotka", method="tsit5", rtol=1e-8, atol=1e-10, dt0=0.1
    ),
    # Forced systems: the forcing has kinks (linear) or jumps (step) at the knots; the "jumps"
    # cases pass them to the controller (PIDController(jump_ts=...), a ClipStepSizeController).
    dict(case="forced_linear_tsit5", system="forced_linear", method="tsit5", rtol=1e-6,
         atol=1e-9, dt0=0.1),
    dict(case="forced_linear_tsit5_jumps", system="forced_linear", method="tsit5", rtol=1e-6,
         atol=1e-9, dt0=0.1, jump_ts=FORCED_JUMPS),
    dict(case="forced_step_tsit5", system="forced_step", method="tsit5", rtol=1e-6, atol=1e-9,
         dt0=0.1),
    dict(case="forced_step_tsit5_jumps", system="forced_step", method="tsit5", rtol=1e-6,
         atol=1e-9, dt0=0.1, jump_ts=FORCED_JUMPS),
]

N_SAVES = 101
# Euler runs at constant dt; its step budget is the step count plus slack (not summer4's
# 64x headroom, which would make the reverse pass needlessly large).
EULER_SLACK = 64


def max_steps_for(cfg, t0, t1):
    """summer4's rule (src/summer4/solvers/base.py:16-19) for adaptive cases."""
    span = abs(t1 - t0)
    nominal = max(1, math.ceil(span / cfg["dt0"]))
    if cfg["method"] == "euler":
        return nominal + EULER_SLACK
    return max(4096, nominal * 64)


def _solver_and_controller(cfg, tight=False):
    if cfg["method"] == "tsit5":
        rtol, atol = (1e-12, 1e-14) if tight else (cfg["rtol"], cfg["atol"])
        jumps = cfg.get("jump_ts")
        kw = {} if not jumps else {"jump_ts": jnp.asarray(jumps, dtype=jnp.float64)}
        return diffrax.Tsit5(), diffrax.PIDController(rtol=rtol, atol=atol, **kw)
    return diffrax.Euler(), diffrax.ConstantStepSize()


def _system(cfg):
    sysd = SYSTEMS[cfg["system"]]
    return RHS[cfg["system"]], sysd


def save_ts_for(sysd):
    return np.linspace(sysd["t0"], sysd["t1"], N_SAVES)


def weights(n_states):
    i = np.arange(N_SAVES)[:, None]
    j = np.arange(n_states)[None, :]
    return 1.0 + 0.01 * i + 0.1 * j


def _solve(cfg, y0, params, saveat, tight=False):
    rhs, sysd = _system(cfg)
    solver, ctrl = _solver_and_controller(cfg, tight)
    return diffrax.diffeqsolve(
        diffrax.ODETerm(rhs),
        solver,
        t0=sysd["t0"],
        t1=sysd["t1"],
        dt0=cfg["dt0"],
        y0=y0,
        args=params,
        saveat=saveat,
        stepsize_controller=ctrl,
        max_steps=max_steps_for(cfg, sysd["t0"], sysd["t1"]),
        throw=True,
    )


def make_loss(cfg, tight=False):
    """``loss(y0, params) = sum(w * ys)`` on the 101-point save grid."""
    _rhs, sysd = _system(cfg)
    ts = jnp.asarray(save_ts_for(sysd))
    w = jnp.asarray(weights(len(sysd["y0"])))

    def loss(y0, params):
        sol = _solve(cfg, y0, params, diffrax.SaveAt(ts=ts), tight=tight)
        return jnp.sum(w * sol.ys)

    return loss


def _as_inputs(cfg):
    _rhs, sysd = _system(cfg)
    y0 = jnp.asarray(sysd["y0"], dtype=jnp.float64)
    params = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in sysd["params"].items()}
    return y0, params


# --- high-accuracy truth (decision 0005) ---------------------------------------------------------

TRUTH_RTOL = 1e-12
TRUTH_ATOL = 1e-14
TRUTH_MAX_STEPS = 200_000
# Relative error is |err| / max(|truth|, REL_FLOOR * max_t |truth|), per state, so a state that
# passes through zero does not make the figure meaningless.
REL_FLOOR = 1e-6


def closed_form(kind, params, y0, ts):
    """Exact solution on ``ts`` for the systems that have one (float64, ulp-accurate); else None."""
    ts = np.asarray(ts, dtype=np.float64)
    if kind == "exp_decay":
        return (y0[0] * np.exp(-params["k"] * ts))[:, None]
    if kind == "logistic":
        r, k_cap = params["r"], params["K"]
        return (k_cap / (1.0 + (k_cap / y0[0] - 1.0) * np.exp(-r * ts)))[:, None]
    if kind in ("forced_linear", "forced_step"):
        return _forced_closed_form(kind, params["k"], y0[0], ts)
    return None


def _forced_closed_form(kind, k, y0, ts):
    """Exact solution of ``dy = -k y + u(t)``, chained over the segments ``[2j, 2j + 2)``.

    On a segment with ``u = alpha + beta (t - a)``:
    ``y(t) = (y(a) - c0) exp(-k (t - a)) + c0 + (beta / k) (t - a)``, ``c0 = (alpha - beta / k) / k``
    (``beta = 0`` for the step forcing, whose value on ``[2j, 2j + 2)`` is ``W[j + 1]``: the
    number of knots ``<= t`` is ``j + 1``).
    """
    knots, n_seg = FORCED_KNOTS, len(FORCED_KNOTS) - 1

    def advance(y_a, j, dt):
        if kind == "forced_linear":
            alpha = FORCED_VALUES[j]
            beta = (FORCED_VALUES[j + 1] - FORCED_VALUES[j]) / (knots[j + 1] - knots[j])
        else:
            alpha, beta = FORCED_STEP_VALUES[j + 1], 0.0  # searchsorted(side=right) counts knot j
        c0 = (alpha - beta / k) / k
        return (y_a - c0) * math.exp(-k * dt) + c0 + (beta / k) * dt

    starts = [y0]
    for j in range(n_seg):
        starts.append(advance(starts[j], j, knots[j + 1] - knots[j]))
    out = []
    for t in np.asarray(ts, dtype=np.float64):
        j = min(int(math.floor(t / 2.0)), n_seg - 1)
        out.append(advance(starts[j], j, float(t) - knots[j]))
    return np.asarray(out, dtype=np.float64)[:, None]


def diffrax_truth(cfg, y0, params, ts):
    """Dopri8 + PID(1e-12, 1e-14) stepping exactly onto the case's save times (x64)."""
    rhs, sysd = _system(cfg)
    jumps = np.asarray(cfg.get("jump_ts") or [], dtype=np.float64)
    step_ts = ts[1:-1]
    ctrl_kw = {}
    if len(jumps):
        # Jump times are passed as jump_ts; only the remaining save times need step_ts.
        step_ts = step_ts[~np.isin(step_ts, jumps)]
        ctrl_kw["jump_ts"] = jnp.asarray(jumps)
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(rhs),
        diffrax.Dopri8(),
        t0=sysd["t0"],
        t1=sysd["t1"],
        dt0=cfg["dt0"],
        y0=y0,
        args=params,
        saveat=diffrax.SaveAt(ts=jnp.asarray(ts)),
        # diffrax's Dopri8 saves between steps with a cubic Hermite interpolant (~1e-10 error), so
        # the controller is made to step exactly onto every save time instead.
        stepsize_controller=diffrax.PIDController(
            rtol=TRUTH_RTOL, atol=TRUTH_ATOL, step_ts=jnp.asarray(step_ts), **ctrl_kw
        ),
        max_steps=TRUTH_MAX_STEPS,
        throw=True,
    )
    return np.asarray(sol.ys), int(sol.stats["num_accepted_steps"])


def error_stats(ys, truth, rtol, atol):
    """Per-state max abs error, max relative error and (adaptive runs) max error / envelope."""
    ys, truth = np.asarray(ys), np.asarray(truth)
    err = np.abs(ys - truth)
    scale = np.max(np.abs(truth), axis=0)
    rel = err / np.maximum(np.abs(truth), REL_FLOOR * scale[None, :] + 1e-300)
    out = {"max_abs": err.max(axis=0).tolist(), "max_rel": rel.max(axis=0).tolist()}
    if rtol is None:
        out["max_envelope_ratio"] = None
    else:
        out["max_envelope_ratio"] = (err / (atol + rtol * np.abs(truth))).max(axis=0).tolist()
    return out


def make_truth(cfg, y0, params, ts, ys):
    sysd = SYSTEMS[cfg["system"]]
    dx, n_acc = diffrax_truth(cfg, y0, params, ts)
    cf = closed_form(cfg["system"], sysd["params"], sysd["y0"], ts)
    if cf is not None:
        truth, source = cf, "closed_form"
        diff = float(np.max(np.abs(dx - cf)))
    else:
        truth, source, diff = dx, "diffrax", None
    return {
        "source": source,
        "method": "dopri8 + PIDController",
        "rtol": TRUTH_RTOL,
        "atol": TRUTH_ATOL,
        "rel_floor": REL_FLOOR,
        "ys": np.asarray(truth).tolist(),
        "diffrax_n_accepted": n_acc,
        "diffrax_vs_closed_form_max_abs": diff,
        "err_summer4": error_stats(ys, truth, cfg["rtol"], cfg["atol"]),
    }


def generate_case(cfg):
    """Return the reference dict for one case (deterministic)."""
    _rhs, sysd = _system(cfg)
    y0, params = _as_inputs(cfg)
    ts = save_ts_for(sysd)
    sol = _solve(cfg, y0, params, diffrax.SaveAt(ts=jnp.asarray(ts)))
    ys = np.asarray(sol.ys)
    n_acc = int(sol.stats["num_accepted_steps"])
    n_rej = int(sol.stats["num_rejected_steps"])

    # Second solve: accepted step boundaries. Must not perturb the step sequence.
    sol2 = _solve(cfg, y0, params, diffrax.SaveAt(steps=True))
    all_ts = np.asarray(sol2.ts)
    steps_t = all_ts[np.isfinite(all_ts)]
    n_acc2 = int(sol2.stats["num_accepted_steps"])
    n_rej2 = int(sol2.stats["num_rejected_steps"])
    if (n_acc2, n_rej2) != (n_acc, n_rej) or len(steps_t) != n_acc:
        raise RuntimeError(
            f"{cfg['case']}: steps=True solve disagrees "
            f"({n_acc2},{n_rej2},{len(steps_t)}) vs ({n_acc},{n_rej})"
        )
    if not np.isclose(steps_t[-1], sysd["t1"], rtol=0, atol=1e-9):
        raise RuntimeError(f"{cfg['case']}: last accepted step {steps_t[-1]} != t1")
    accepted_ts = np.concatenate([[sysd["t0"]], steps_t])

    w = weights(len(sysd["y0"]))
    loss_fn = make_loss(cfg)
    loss = float(loss_fn(y0, params))
    g_y0, g_p = jax.grad(loss_fn, argnums=(0, 1))(y0, params)
    if not np.isclose(loss, float(np.sum(w * ys)), rtol=1e-14):
        raise RuntimeError(f"{cfg['case']}: loss mismatch")

    is_pid = cfg["method"] == "tsit5"
    ref = {
        "case": cfg["case"],
        "system": {"kind": cfg["system"], "params": dict(sysd["params"])},
        "y0": list(sysd["y0"]),
        "t0": sysd["t0"],
        "t1": sysd["t1"],
        "dt0": cfg["dt0"],
        "method": cfg["method"],
        "controller": "pid" if is_pid else "constant",
        "rtol": cfg["rtol"],
        "atol": cfg["atol"],
        "save_ts": ts.tolist(),
        "ys": ys.tolist(),
        # Step boundaries: t0 first, then the end of every accepted step (n_accepted + 1 values).
        "accepted_ts": accepted_ts.tolist(),
        "n_accepted": n_acc,
        "n_rejected": n_rej,
        "w": w.tolist(),
        "loss": loss,
        "grad_y0": np.asarray(g_y0).tolist(),
        "grad_params": {k: float(v) for k, v in g_p.items()},
        "truth": make_truth(cfg, y0, params, ts, ys),
    }
    if cfg.get("jump_ts"):
        # Absent = none. accepted_ts keeps SaveAt(steps=True)'s values, which hold
        # nextafter(J) after a jump.
        ref["jump_ts"] = [float(j) for j in cfg["jump_ts"]]
    return ref


def main():
    ap = argparse.ArgumentParser(description="Write the diffrax solver references")
    ap.add_argument("--case", action="append", default=[], help="case name (repeatable); default all")
    args = ap.parse_args()
    unknown = set(args.case) - {c["case"] for c in CASES}
    if unknown:
        ap.error(f"unknown case(s): {sorted(unknown)}")
    REFS_DIR.mkdir(parents=True, exist_ok=True)
    for cfg in CASES:
        if args.case and cfg["case"] not in args.case:
            continue
        ref = generate_case(cfg)
        path = REFS_DIR / f"{cfg['case']}.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(ref, fh, indent=None, separators=(",", ":"))
            fh.write("\n")
        print(
            f"{cfg['case']}: accepted={ref['n_accepted']} rejected={ref['n_rejected']} "
            f"loss={ref['loss']:.12g} -> {path.name}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
