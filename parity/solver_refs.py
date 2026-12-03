"""Solver reference generator: plain diffrax, no summer4.

Writes ``parity/refs/solver/<case>.json`` (schema in ``parity/README.md``). The Rust solver
crate compares its Tsit5 / Euler, PID controller, step counts and discrete-adjoint gradients
against these files.

Run through pixi on the build laptop:  ``pixi run -e parity parity-ref``.
"""

from __future__ import annotations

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


RHS = {"exp_decay": _exp_decay, "logistic": _logistic, "sir": _sir, "lotka": _lotka}

SYSTEMS = {
    "exp_decay": dict(params={"k": 0.7}, y0=[1.0], t0=0.0, t1=10.0),
    "logistic": dict(params={"r": 1.3, "K": 10.0}, y0=[0.1], t0=0.0, t1=20.0),
    "sir": dict(
        params={"beta": 0.4, "gamma": 0.1, "N": 1000.0}, y0=[990.0, 10.0, 0.0], t0=0.0, t1=100.0
    ),
    "lotka": dict(
        params={"a": 1.1, "b": 0.4, "c": 0.1, "d": 0.4}, y0=[10.0, 10.0], t0=0.0, t1=50.0
    ),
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
        return diffrax.Tsit5(), diffrax.PIDController(rtol=rtol, atol=atol)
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
    return {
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
    }


def main():
    REFS_DIR.mkdir(parents=True, exist_ok=True)
    for cfg in CASES:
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
