#!/usr/bin/env python
"""Export parity references from summer4 (pinned v0.3.0a6, commit 95b4015).

One directory per ladder case under ``parity/refs/models/<case>/``:

* ``meta.json``  : what was exported, how the model was built, solver settings actually used.
* ``arrays.npz`` : float64 / int arrays for levels L0..L5 (key scheme in ``parity/README.md``).

The exporter uses summer4's public API only (``FlowModel``, ``CompiledModel.run`` /
``prepare`` / ``observe`` / ``vector_field`` / ``flows`` / ``hoist_table`` / ``init_plan``,
``OutputSet``, ``BayesianModel``). Nothing private is touched. Model-building code is copied
from the cited notebook cell or test helper.

Usage (on the build laptop):  ``pixi run -e parity python tools/export_summer4.py --all``
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import diffrax
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p9_model as p9m  # noqa: E402
import summer4  # noqa: E402
from summer4 import (  # noqa: E402
    Compartments,
    Dest,
    EntryFlow,
    ExitFlow,
    FlowMass,
    FlowModel,
    FlowRef,
    Multiply,
    OutputSet,
    Param,
    Property,
    PropertyData,
    PropertyMap,
    Reduce,
    SavePlan,
    SaveRequest,
    Split,
    Target,
    TargetSet,
    TraitChain,
    TransitionFlow,
)
from summer4.epi import (  # noqa: E402
    BayesianModel,
    ForceOfInfection,
    MixingMatrix,
    Poisson,
    Uniform,
)
from summer4.solvers import Diffrax  # noqa: E402
from summer4.solvers.base import SolveSpec, default_max_steps  # noqa: E402
from summer4.solvers.resolve import resolve_solver  # noqa: E402

PIN_TAG = "v0.3.0a6"
PIN_COMMIT = "95b4015"
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO_ROOT / "parity" / "refs" / "models"
SCHEMA_VERSION = 1


# --------------------------------------------------------------------------------------------
# Description of a case
# --------------------------------------------------------------------------------------------


@dataclass
class RunSpec:
    """One solve of a compiled model."""

    name: str
    params: dict[str, Any]
    t0: float
    dt: float
    t1: float | None = None
    steps: int | None = None
    solver: Any = None  # None = summer4's default; or a name; or a backend object
    rtol: float | None = None
    atol: float | None = None
    plan: SavePlan | None = None  # None = EVERYTHING
    outputs: OutputSet | None = None  # evaluated after the run (L4)
    post: Callable[[Any], dict[str, Any]] | None = None  # extra named Outputs from the Result
    y0: PropertyData | None = None  # None = the model's initial population
    grads: bool = False  # also export L5 loss/gradient keys over the saves (and outputs)


@dataclass
class Case:
    name: str
    source: str
    description: str
    cm: Any
    runs: list[RunSpec]
    extra: Callable[[Any, dict, dict], None] | None = None  # (case, arrays, meta) -> None
    notes: list[str] = field(default_factory=list)
    bm: Any = None  # P7 only: the BayesianModel
    bm_truth: Any = None  # P7 only: the same model with a tight Dopri8 solve


# --------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------


def _arr(value: Any) -> np.ndarray:
    """Host float64 array from a PropertyData / jax array / Output.values."""
    value = getattr(value, "data", value)
    return np.asarray(value, dtype=np.float64)


def _json(value: Any) -> Any:
    """Make a value JSON-safe without ever embedding addresses or paths."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, (np.ndarray, jax.Array)):
        return np.asarray(value).tolist()
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if callable(value):
        return f"{getattr(value, '__module__', '?')}.{getattr(value, '__qualname__', type(value).__name__)}"
    return f"<{type(value).__name__}>"


def _short(obj: Any, n: int = 600) -> str:
    text = repr(obj)
    return text if len(text) <= n else text[: n - 3] + "..."


def _dataclass_fields(obj: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"class": type(obj).__name__}
    if dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            out[f.name] = _json(getattr(obj, f.name, None))
    return out


def summer4_provenance() -> dict[str, Any]:
    commit = None
    try:
        text = metadata.distribution("summer4").read_text("direct_url.json")
        if text:
            commit = json.loads(text).get("vcs_info", {}).get("commit_id")
    except Exception:  # noqa: BLE001 - provenance is best effort
        pass
    return {
        "version": metadata.version("summer4"),
        "pin_tag": PIN_TAG,
        "pin_commit": PIN_COMMIT,
        "installed_commit": commit,
        "commit_matches_pin": bool(commit and commit.startswith(PIN_COMMIT)),
    }


def env_info() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "jax": jax.__version__,
        "jaxlib": metadata.version("jaxlib"),
        "diffrax": metadata.version("diffrax"),
        "numpy": np.__version__,
        "x64": bool(jax.config.read("jax_enable_x64")),
        "platform": jax.default_backend(),
    }


# --------------------------------------------------------------------------------------------
# L0: compiled structure
# --------------------------------------------------------------------------------------------


def export_structure(cm: Any, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    pmap = cm.pmap
    meta["properties"] = [{"name": p.name, "traits": list(p.traits)} for p in pmap.properties]
    meta["compartments"] = list(pmap.labels())
    arrays["L0.pmap.codes"] = np.asarray(pmap.codes, dtype=np.int16)
    if pmap.parent_row is not None:
        arrays["L0.pmap.parent_row"] = np.asarray(pmap.parent_row, dtype=np.int32)
    meta["flow_order"] = list(cm.order)

    flows_meta = []
    for name in cm.order:
        flow = cm.flows[name]
        kind = type(flow).__name__.removesuffix("Edges").lower()
        pre = f"L0.flow.{name}."
        info: dict[str, Any] = {
            "name": name,
            "kind": kind,
            "n_edges": int(flow.n_edges),
            "absolute": bool(flow.absolute),
            "rate": _short(flow.rate),
            "adjustments": [_short(a) for a in flow.adjust],
        }
        if hasattr(flow, "src_idx"):
            arrays[pre + "src_idx"] = np.asarray(flow.src_idx, dtype=np.int32)
        if hasattr(flow, "dest_idx"):
            arrays[pre + "dest_idx"] = np.asarray(flow.dest_idx, dtype=np.int32)
        arrays[pre + "weight"] = np.asarray(flow.weight, dtype=np.float64)
        arrays[pre + "scale"] = np.asarray(flow.scale, dtype=np.float64)
        masks = []
        for k, mask in enumerate(flow.adjust_masks):
            if mask is None:
                masks.append(None)
            else:
                arrays[pre + f"adjust_mask.{k}"] = np.asarray(mask, dtype=np.uint8)
                masks.append(f"adjust_mask.{k}")
        info["adjust_masks"] = masks
        pair_src = getattr(flow, "pair_src_codes", None)
        if pair_src is not None:
            arrays[pre + "pair_src_codes"] = np.asarray(pair_src, dtype=np.int32)
            arrays[pre + "pair_dest_codes"] = np.asarray(flow.pair_dest_codes, dtype=np.int32)
            info["pair_n_traits"] = int(flow.pair_n_traits)
        dyn = getattr(flow, "dynamic_split", None)
        if dyn is not None:
            arrays[pre + "dynsplit.codes"] = np.asarray(dyn.codes, dtype=np.int32)
            arrays[pre + "dynsplit.group"] = np.asarray(dyn.group, dtype=np.int32)
            arrays[pre + "dynsplit.singleton"] = np.asarray(dyn.singleton, dtype=np.uint8)
            info["dynamic_split"] = {
                "names": list(dyn.names),
                "traits": [list(t) for t in dyn.traits],
                "values": [[_short(v, 200) for v in vs] for vs in dyn.values],
                "n_groups": int(dyn.n_groups),
            }
        flows_meta.append(info)
    meta["flows"] = flows_meta

    hoist = []
    if cm.hoist_table is not None:
        for i, entry in enumerate(cm.hoist_table.entries):
            hoist.append({"slot": i, "part": entry.part, "node": _short(entry.node, 300)})
    meta["hoist_table"] = hoist

    ip = cm.init_plan
    if ip is not None:
        arrays["L0.init.member"] = np.asarray(ip.member, dtype=np.uint8)
        arrays["L0.init.free"] = np.asarray(ip.free, dtype=np.uint8)
        meta["init_plan"] = {
            "prop_names": list(ip.prop_names),
            "base_selectors": list(ip.base_sel_repr),
            "n_splits": len(ip.splits),
        }
    meta["l0_coverage"] = {
        "obtained": [
            "pmap codes and parent_row",
            "per-flow src_idx / dest_idx / weight / scale / adjustment masks",
            "pairing codes (TraitChain) and dynamic-split code/group/singleton arrays",
            "flow order (topological), hoist-table slots, initial-population member/free masks",
            "rate and adjustment expressions as repr strings (informational, not parsed)",
        ],
        "not_obtained": [
            "adjustment multiplier values: not exposed as arrays; their effect is checked "
            "through L2 (vector field) and L1 hoisted values",
            "initial-population split plan internals (private _SplitPlan); the evaluated y0 "
            "(L1) is exported instead",
            "expression trees as structured data; only repr strings",
        ],
    }


# --------------------------------------------------------------------------------------------
# Solver configuration and the step-time reconstruction
# --------------------------------------------------------------------------------------------


def _controller_fields(ctrl: Any) -> dict[str, Any]:
    """Serialise a step-size controller. ``PIDController(..., jump_ts=...)`` is diffrax's
    ``ClipStepSizeController`` wrapping a PID controller; it is recorded as the PID controller's
    fields plus ``jump_ts`` (and ``step_ts`` when given), with ``class`` still ``PIDController``."""
    if isinstance(ctrl, diffrax.ClipStepSizeController):
        out = _dataclass_fields(ctrl.controller)
        out["jump_ts"] = None if ctrl.jump_ts is None else _json(ctrl.jump_ts)
        if ctrl.step_ts is not None:
            out["step_ts"] = _json(ctrl.step_ts)
        return out
    return _dataclass_fields(ctrl)


def solver_config(backend: Any, spec: SolveSpec, max_steps: int | None) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "backend": type(backend).__name__,
        "name": getattr(backend, "name", None),
        "t0": spec.t0,
        "t1": spec.end,
        "dt": spec.dt,
        "steps": spec.steps,
        "max_steps": max_steps,
        "throw": False,
    }
    if isinstance(backend, Diffrax):
        cfg["method"] = type(backend.solver).__name__.lower()
        ctrl = backend.stepsize_controller
        cfg["controller"] = (
            _controller_fields(ctrl) if ctrl is not None else {"class": "ConstantStepSize"}
        )
        cfg["adjoint"] = "diffrax default (RecursiveCheckpointAdjoint)"
    else:
        cfg["method"] = "euler"
        cfg["controller"] = {"class": "fixed step", "dt": spec.dt}
    return cfg


def accepted_step_times(
    cm: Any, prepared: Any, y0_arr: Any, backend: Any, spec: SolveSpec, t_end: float
) -> tuple[np.ndarray, dict[str, int], np.ndarray]:
    """Re-solve with the same diffrax objects and ``SaveAt(steps=True)`` (public API only).

    Returns (step boundaries incl. t0, stats, final state). The caller checks stats and the
    final state against the real run, which proves the step sequence was not perturbed.
    """
    term = diffrax.ODETerm(lambda t, y, args: cm.vector_field(t, y, args))
    ctrl = backend.stepsize_controller
    max_steps = default_max_steps(spec.t0, t_end, spec.dt)
    sol = diffrax.diffeqsolve(
        term,
        backend.solver,
        t0=spec.t0,
        t1=t_end,
        dt0=spec.dt,
        y0=y0_arr,
        args=prepared,
        saveat=diffrax.SaveAt(steps=True),
        stepsize_controller=diffrax.ConstantStepSize() if ctrl is None else ctrl,
        max_steps=max_steps,
        throw=False,
    )
    ts = np.asarray(sol.ts)
    finite = np.isfinite(ts)
    n = int(sol.stats["num_accepted_steps"])
    ys = np.asarray(sol.ys)
    stats = {
        "accepted": n,
        "rejected": int(sol.stats["num_rejected_steps"]),
        "n_finite_ts": int(finite.sum()),
    }
    boundaries = np.concatenate([[spec.t0], ts[finite]])
    return boundaries, stats, ys[finite][-1]


# --------------------------------------------------------------------------------------------
# L2: vector field samples
# --------------------------------------------------------------------------------------------


def l2_samples(
    cm: Any,
    prepared: Any,
    y0: np.ndarray,
    traj_t: np.ndarray | None,
    traj_y: np.ndarray | None,
    t0: float,
    t1: float,
    n_points: int = 10,
    seed: int = 20260101,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """~10 (t, y) points: up to 6 along the saved trajectory, the rest random on the simplex."""
    rng = np.random.default_rng(seed)
    pts_t: list[float] = []
    pts_y: list[np.ndarray] = []
    if traj_t is not None and traj_y is not None and len(traj_t) > 1:
        idx = np.unique(np.round(np.linspace(0, len(traj_t) - 1, 6)).astype(int))
        for i in idx:
            pts_t.append(float(traj_t[i]))
            pts_y.append(np.asarray(traj_y[i], dtype=np.float64))
    total = float(np.sum(y0))
    while len(pts_t) < n_points:
        pts_t.append(float(rng.uniform(t0, t1)))
        pts_y.append(total * rng.dirichlet(np.ones(len(y0))))
    ts = np.asarray(pts_t)
    ys = np.stack(pts_y)
    dys = []
    flows: dict[str, list[np.ndarray]] = {}
    for t, y in zip(ts, ys, strict=True):
        ctx = cm.observe(jnp.asarray(t), jnp.asarray(y), prepared)
        dys.append(np.asarray(ctx.dy, dtype=np.float64))
        for name, mass in ctx.flows.items():
            flows.setdefault(name, []).append(np.asarray(mass, dtype=np.float64))
    return ts, ys, np.stack(dys), {k: np.stack(v) for k, v in flows.items()}


# --------------------------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------------------------


def loss_weights(shape: tuple[int, ...]) -> np.ndarray:
    """``w[i][j] = 1 + 0.01 i + 0.1 j``; ``i`` the leading (time) index, ``j`` the row-major
    flat index over the remaining axes (0 for a 1-d array)."""
    t = shape[0]
    d = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    w = 1.0 + 0.01 * np.arange(t)[:, None] + 0.1 * np.arange(d)[None, :]
    return w.reshape(shape)


def _weighted_sum(values: Any) -> Any:
    v = getattr(values, "data", values)
    return jnp.sum(jnp.asarray(loss_weights(tuple(np.shape(v)))) * v)


def plan_for(rs: RunSpec) -> Any:
    return rs.plan if rs.plan is not None else summer4.EVERYTHING


def export_gradients(case: Case, rs: RunSpec, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """``jax.grad`` of ``sum_key sum(w * saves[key])`` (and over named outputs) w.r.t. params.

    Keys: ``L5.<run>.saves_loss``, ``L5.<run>.saves_grad.<param>`` and, with an OutputSet,
    ``L5.<run>.outputs_loss``, ``L5.<run>.outputs_grad.<param>`` (0-d float64).
    """
    cm = case.cm
    pre = f"L5.{rs.name}."
    p0 = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in rs.params.items()}

    def run(p: dict[str, Any]) -> Any:
        return cm.run(
            p, rs.y0, t0=rs.t0, t1=rs.t1, dt=rs.dt, steps=rs.steps, save=plan_for(rs),
            solver=rs.solver, rtol=rs.rtol, atol=rs.atol,
        )

    def saves_loss(p: dict[str, Any]) -> Any:
        res = run(p)
        return sum(_weighted_sum(res[k].values) for k in res.keys())

    info: dict[str, Any] = {"weights": "w[i][j] = 1 + 0.01 i + 0.1 j (j flat over trailing axes)"}
    val, g = jax.value_and_grad(saves_loss)(p0)
    check = sum(
        float(np.sum(loss_weights(a.shape) * a))
        for k, a in arrays.items()
        if k.startswith(f"L3.{rs.name}.")
        and not k.endswith((".times", ".accepted_ts", ".final_state"))
    )
    if not np.isclose(float(val), check, rtol=1e-10):
        raise RuntimeError(f"{case.name}/{rs.name}: saves loss {float(val)} != L3 sum {check}")
    arrays[pre + "saves_loss"] = np.asarray(float(val))
    for k in p0:
        arrays[pre + f"saves_grad.{k}"] = np.asarray(float(g[k]))
    info["saves"] = {"loss": float(val), "grad": {k: float(g[k]) for k in p0}}

    if rs.outputs is not None:

        def outputs_loss(p: dict[str, Any]) -> Any:
            res = run(p)
            ev = rs.outputs.evaluate(res, p, names=rs.outputs.keys())
            return sum(_weighted_sum(ev[k].values) for k in ev.keys())

        val, g = jax.value_and_grad(outputs_loss)(p0)
        arrays[pre + "outputs_loss"] = np.asarray(float(val))
        for k in p0:
            arrays[pre + f"outputs_grad.{k}"] = np.asarray(float(g[k]))
        info["outputs"] = {
            "loss": float(val),
            "grad": {k: float(g[k]) for k in p0},
            "keys": list(rs.outputs.keys()),
        }
    return info


# --------------------------------------------------------------------------------------------
# Truth: the same run with a tight high-order solver (decision 0005)
# --------------------------------------------------------------------------------------------

TRUTH_RTOL = 1e-12
TRUTH_ATOL = 1e-14
REL_FLOOR = 1e-6


def truth_backend(save_times: np.ndarray, t0: float, t1: float, *, for_grad: bool = False) -> Any:
    """Dopri8 + PID(1e-12, 1e-14) that steps exactly onto every save time. (diffrax's Dopri8
    saves between steps with a cubic Hermite interpolant, about 1e-10 accurate, which would
    otherwise be the limit of the truth.)

    ``for_grad=True`` differentiates with ``DirectAdjoint`` (backprop through the accepted
    steps) instead of diffrax's default ``RecursiveCheckpointAdjoint``. Under the default, the
    gradient through this PID solve is wrong by about 1% (P9_smooth d/d beta0 -736.26 against
    -729.25 from central differences; the same model without ``step_ts`` gives -767.8), while
    DirectAdjoint agrees with central differences to 1e-9 (card X3c). The values are unchanged.
    """
    ts = np.unique(np.asarray(save_times, dtype=np.float64))
    ts = ts[(ts > t0) & (ts < t1)]
    ctrl = diffrax.PIDController(
        rtol=TRUTH_RTOL, atol=TRUTH_ATOL, step_ts=jnp.asarray(ts) if len(ts) else None
    )
    adjoint = diffrax.DirectAdjoint() if for_grad else None
    return Diffrax(diffrax.Dopri8(), stepsize_controller=ctrl, adjoint=adjoint)


def _cols(a: np.ndarray, timed: bool) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    if not timed:
        return a.reshape(1, -1)
    return a.reshape(a.shape[0], -1)


def err_stats(
    val: np.ndarray, truth: np.ndarray, timed: bool, rtol: float | None, atol: float | None
) -> dict[str, np.ndarray]:
    """Per flattened column (trailing axes row-major): max abs error, max relative error
    ``|err| / max(|truth|, REL_FLOOR * max_t |truth|)`` and, when ``rtol`` is given, the max of
    ``|err| / (atol + rtol * |truth|)``. Rows that are NaN in both (rolling warm-up) are skipped."""
    v, t = _cols(val, timed), _cols(truth, timed)
    # NaN rows (the warm-up of a `rolling` output) must coincide and are left out.
    if not np.array_equal(np.isnan(v), np.isnan(t)):
        raise ValueError("value and truth have NaN in different places")
    err = np.abs(v - t)
    scale = np.nanmax(np.abs(t), axis=0)
    rel = err / np.maximum(np.abs(t), REL_FLOOR * scale[None, :] + 1e-300)
    out = {"max_abs": np.nanmax(err, axis=0), "max_rel": np.nanmax(rel, axis=0)}
    if rtol is not None:
        out["env_ratio"] = np.nanmax(err / (atol + rtol * np.abs(t)), axis=0)
    return out


def _named_outputs(rs: RunSpec, res: Any) -> dict[str, Any]:
    named: dict[str, Any] = {}
    if rs.outputs is not None:
        ev = rs.outputs.evaluate(res, rs.params, names=rs.outputs.keys())
        for k in ev.keys():
            named[k] = ev[k]
    if rs.post is not None:
        named.update(rs.post(res))
    return named


def export_truth(
    case: Case,
    rs: RunSpec,
    y0: Any,
    plan: Any,
    backend: Any,
    res: Any,
    named: dict[str, Any],
    arrays: dict[str, np.ndarray],
    t_end: float,
) -> dict[str, Any]:
    """Re-run ``rs`` with ``diffrax.Dopri8`` at rtol 1e-12 / atol 1e-14 through summer4's own
    ``run(solver=..., rtol=..., atol=...)`` sugar, and score summer4's run against it."""
    pre = f"TRUTH.{rs.name}."
    tres = case.cm.run(
        rs.params, y0, t0=rs.t0, t1=t_end, dt=rs.dt, save=plan,
        solver=truth_backend(np.concatenate([np.asarray(res[k].times.values) for k in res.keys()]),
                             rs.t0, t_end),
    )
    info = tres.solver
    if info is not None and not info.ok:
        raise RuntimeError(f"{case.name}/{rs.name}: truth solve failed (result {info.result_code})")
    rtol = atol = None
    ctrl = getattr(backend, "stepsize_controller", None)
    if isinstance(backend, Diffrax) and ctrl is not None and hasattr(ctrl, "rtol"):
        rtol, atol = float(ctrl.rtol), float(ctrl.atol)
    arrays[f"{pre}final_state"] = np.asarray(tres.final_state.data, dtype=np.float64)
    summary: dict[str, Any] = {
        "solver": "diffrax.Dopri8 + PIDController stepping exactly onto the save times",
        "rtol": TRUTH_RTOL,
        "atol": TRUTH_ATOL,
        "rel_floor": REL_FLOOR,
        "num_accepted": None if info is None else int(info.num_accepted_steps),
        "summer4_rtol": rtol,
        "summer4_atol": atol,
        "saves": {},
        "outputs": {},
    }

    def record(kind: str, key: str, val: np.ndarray, truth: np.ndarray, timed: bool, env: bool):
        arrays[f"{pre}{kind}.{key}"] = truth
        st = err_stats(val, truth, timed, rtol if env else None, atol if env else None)
        for name, a in st.items():
            arrays[f"{pre}err.{kind}.{key}.{name}"] = a
        summary[kind][key] = {n: a.tolist() for n, a in st.items()}

    for key in res.keys():
        out, tout = res[key], tres[key]
        times, ttimes = np.asarray(out.times.values), np.asarray(tout.times.values)
        if times.shape != ttimes.shape or not np.allclose(times, ttimes, rtol=1e-12, atol=1e-12):
            raise RuntimeError(f"{case.name}/{rs.name}/{key}: truth save times differ")
        record("saves", key, _arr(out.values), _arr(tout.values), True, True)
    tnamed = _named_outputs(rs, tres)
    for key, out in named.items():
        tout = tnamed[key]
        timed = hasattr(out, "times") and hasattr(out, "values")
        v = _arr(out.values) if timed else _arr(out)
        tv = _arr(tout.values) if timed else _arr(tout)
        record("outputs", key, v, tv, timed, False)
    return summary


def export_run(
    case: Case, rs: RunSpec, arrays: dict[str, np.ndarray], meta: dict[str, Any]
) -> dict[str, Any]:
    cm = case.cm
    pre = f"{rs.name}."
    prepared = cm.prepare(rs.params)
    y0 = rs.y0 if rs.y0 is not None else cm.initial_state(prepared)
    y0_arr = np.asarray(y0.data, dtype=np.float64)
    arrays[f"L1.{pre}y0"] = y0_arr
    for i, h in enumerate(prepared.hoisted):
        arrays[f"L1.{pre}hoisted.{i}"] = np.asarray(h, dtype=np.float64)

    backend = resolve_solver(rs.solver, rtol=rs.rtol, atol=rs.atol)
    plan = cm.expand(rs.plan if rs.plan is not None else summer4.EVERYTHING)
    spec = SolveSpec.window(
        t0=rs.t0, t1=rs.t1, dt=rs.dt, steps=rs.steps, max_steps=None, throw=None,
        dense=bool(plan.dense),
    )
    res = cm.run(
        rs.params, y0, t0=rs.t0, t1=rs.t1, dt=rs.dt, steps=rs.steps, save=plan, solver=backend
    )
    info = res.solver
    stats = {
        "num_steps": None if info is None or info.num_steps is None else int(info.num_steps),
        "accepted": None if info is None or info.num_accepted_steps is None
        else int(info.num_accepted_steps),
        "rejected": None if info is None or info.num_rejected_steps is None
        else int(info.num_rejected_steps),
        "result_code": None if info is None or info.result_code is None
        else int(info.result_code),
        "ok": True if info is None else bool(info.ok),
    }
    if info is not None and info.max_steps is not None:
        max_steps: int | None = int(info.max_steps)
    elif isinstance(backend, Diffrax):
        ts_last = max(float(np.asarray(res[k].times.values)[-1]) for k in res.keys())
        max_steps = default_max_steps(spec.t0, max(spec.end, ts_last), spec.dt)
    else:
        max_steps = None
    run_meta: dict[str, Any] = {
        "name": rs.name,
        "params": _json(rs.params),
        "solver": solver_config(backend, spec, max_steps),
        "stats": stats,
        "outputs": [],
    }

    # L3: saved quantities
    traj_t = traj_y = None
    for key in res.keys():
        out = res[key]
        times = np.asarray(out.times.values, dtype=np.float64)
        vals = _arr(out.values)
        arrays[f"L3.{pre}{key}"] = vals
        arrays[f"L3.{pre}{key}.times"] = times
        run_meta["outputs"].append(
            {"level": "L3", "key": key, "dims": list(out.dims), "shape": list(vals.shape)}
        )
        if key == "compartments":
            traj_t, traj_y = times, vals

    # Accepted step times (adaptive diffrax runs)
    if isinstance(backend, Diffrax):
        t_end = max(spec.end, max(float(np.asarray(res[k].times.values)[-1]) for k in res.keys()))
        bounds, st2, y_last = accepted_step_times(cm, prepared, jnp.asarray(y0_arr), backend, spec, t_end)
        verified = bool(
            st2["accepted"] == stats["accepted"]
            and st2["rejected"] == stats["rejected"]
            and st2["n_finite_ts"] == stats["accepted"]
            and np.allclose(y_last, np.asarray(res.final_state.data), rtol=1e-13, atol=1e-13)
        )
        arrays[f"L3.{pre}accepted_ts"] = bounds
        run_meta["accepted_ts"] = {
            "key": f"L3.{pre}accepted_ts",
            "note": "t0 then the end of each accepted step (accepted + 1 values), from a second "
            "solve with SaveAt(steps=True) on the same solver/controller",
            "verified_same_step_sequence": verified,
        }
    else:
        run_meta["accepted_ts"] = {
            "note": "fixed step: boundaries are t0 + k*dt, k = 0..steps",
        }
    arrays[f"L3.{pre}final_state"] = np.asarray(res.final_state.data, dtype=np.float64)
    if rs.grads:
        run_meta["l5_gradients"] = export_gradients(case, rs, arrays)

    # L2: vector field samples (use the first run that saved compartments' trajectory)
    t1_eff = spec.end
    ts2, ys2, dys2, flow2 = l2_samples(cm, prepared, y0_arr, traj_t, traj_y, rs.t0, t1_eff)
    arrays[f"L2.{pre}t"] = ts2
    arrays[f"L2.{pre}y"] = ys2
    arrays[f"L2.{pre}dy"] = dys2
    for name, mass in flow2.items():
        arrays[f"L2.{pre}flow.{name}"] = mass

    # L4: evaluated outputs
    named: dict[str, Any] = {}
    if rs.outputs is not None:
        ev = rs.outputs.evaluate(res, rs.params, names=rs.outputs.keys())
        for k in ev.keys():
            named[k] = ev[k]
        run_meta["output_set"] = {
            k: _short(rs.outputs[k], 300) for k in rs.outputs.keys()
        }
    if rs.post is not None:
        named.update(rs.post(res))
    for key, out in named.items():
        if hasattr(out, "times") and hasattr(out, "values"):
            vals = _arr(out.values)
            arrays[f"L4.{pre}{key}"] = vals
            arrays[f"L4.{pre}{key}.times"] = np.asarray(out.times.values, dtype=np.float64)
            dims = list(out.dims)
        else:
            vals = _arr(out)
            arrays[f"L4.{pre}{key}"] = vals
            dims = []
        labels = None
        try:
            labels = list(out.values.pmap.labels())
        except Exception:  # noqa: BLE001
            pass
        run_meta["outputs"].append(
            {"level": "L4", "key": key, "dims": dims, "shape": list(vals.shape), "labels": labels}
        )
    run_meta["truth"] = export_truth(case, rs, y0, plan, backend, res, named, arrays, spec.end)
    return run_meta


# --------------------------------------------------------------------------------------------
# Case builders (copied from the cited summer4 sources)
# --------------------------------------------------------------------------------------------

TS_P1 = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
TARGET_P1 = np.asarray([200.0, 180.0, 160.0, 140.0, 120.0], dtype=np.float64)


def build_p1() -> Case:
    """tests/helpers/loss.py::analytic_sir_model (summer4 v0.3.0a6)."""
    state = Property("state", ("S", "I", "R"))
    pmap = PropertyMap.from_property(state)
    model = FlowModel(pmap)
    model.add_flow(TransitionFlow("infection", state["S"], state["I"], 0.3))
    model.add_flow(TransitionFlow("recovery", state["I"], state["R"], 0.1))
    cm = model.compile()
    y0 = PropertyData.wrap(pmap, np.array([999.0, 1.0, 0.0], dtype=np.float64))
    plan = SavePlan(
        requests={
            "compartments": SaveRequest(Compartments()),
            "infected": SaveRequest(Compartments(where=state["I"])),
        },
        ts=TS_P1,
    )
    runs = [
        # tests/test_solvers.py::test_euler_dopri5_agree_on_analytic_sir
        RunSpec("euler", {}, 0.0, 1e-4, steps=10_000, solver="euler", plan=plan, y0=y0),
        RunSpec(
            "dopri5", {}, 0.0, 0.1, t1=1.0, solver="dopri5", rtol=1e-8, atol=1e-10, plan=plan,
            y0=y0,
        ),
    ]

    def extra(case: Case, arrays: dict, meta: dict) -> None:
        """y0-scale gradient: tests/helpers/loss.py::infected_loss at scale = 1."""
        cm_ = case.cm
        grads = {}
        for rs in case.runs:
            backend = resolve_solver(rs.solver, rtol=rs.rtol, atol=rs.atol)

            def loss(scale: Any, rs=rs, backend=backend) -> Any:
                y = PropertyData.wrap(cm_.pmap, y0.data * jnp.array([1.0, scale, 1.0]))
                res = cm_.run(
                    {}, y, t0=rs.t0, t1=rs.t1, steps=rs.steps, dt=rs.dt, save=plan, solver=backend
                )
                pred = jnp.sum(jnp.asarray(res["infected"].at_times(TS_P1).values.data), axis=-1)
                return jnp.mean((pred - TARGET_P1) ** 2)

            val, g = jax.value_and_grad(loss)(1.0)
            arrays[f"L5.{rs.name}.loss"] = np.asarray(float(val))
            arrays[f"L5.{rs.name}.grad_scale"] = np.asarray(float(g))
            grads[rs.name] = {"scale": 1.0}
        meta["l5_gradient"] = {
            "description": "loss(scale) = mean((sum_I(at_times(TS)) - TARGET)^2) with y0_I scaled "
            "by `scale`; value and d loss / d scale at scale = 1 (L5.<run>.loss, "
            "L5.<run>.grad_scale)",
            "target": TARGET_P1.tolist(),
            "times": TS_P1.tolist(),
            "runs": grads,
        }

    return Case(
        "P1",
        "tests/helpers/loss.py::analytic_sir_model; tests/test_solvers.py",
        "Linear S->I->R (rates 0.3, 0.1), constant rates, analytic S = 999 exp(-0.3 t); "
        "Euler dt=1e-4 x 10000 steps and dopri5 rtol 1e-8 / atol 1e-10.",
        cm,
        runs,
        extra,
    )


def _sir_basic() -> tuple[Any, Any, Property]:
    """docs/guide/01-basic-model.ipynb cells 4, 6, 8, 10."""
    state = Property("state", ("S", "I", "R"))
    pmap = PropertyMap.from_property(state)
    model = FlowModel(pmap)
    model.add_flow(
        TransitionFlow(
            "infection",
            state["S"],
            state["I"],
            ForceOfInfection(
                "infection", infectious=state["I"], contact_rate=Param("contact_rate")
            ),
        )
    )
    model.add_flow(TransitionFlow("recovery", state["I"], state["R"], Param("recovery_rate")))
    model.set_initial_population({state["S"]: 990.0, state["I"]: 10.0})
    return model.compile(), pmap, state


def build_p2() -> Case:
    cm, _pmap, _state = _sir_basic()
    plan = SavePlan(
        requests={"compartments": SaveRequest(Compartments())}, ts=np.linspace(0.0, 100.0, 101)
    )
    runs = [
        RunSpec("main", {"contact_rate": 0.5, "recovery_rate": 0.2}, 0.0, 0.1, t1=100.0, plan=plan,
                grads=True)
    ]
    for cr in (0.3, 0.8):  # cell 14: contact-rate sweep
        runs.append(
            RunSpec(
                f"sweep_{cr}", {"contact_rate": cr, "recovery_rate": 0.2}, 0.0, 0.1, t1=100.0,
                plan=plan,
            )
        )
    return Case(
        "P2",
        "docs/guide/01-basic-model.ipynb (cells 4-14)",
        "SIR with whole-population frequency-dependent FOI, Params, initial population 990/10, "
        "default Tsit5 + PID(1e-6, 1e-9), dt 0.1, 101 saves on [0, 100], contact-rate sweep.",
        cm,
        runs,
    )


def build_p3() -> Case:
    """docs/guide/09-predator-prey.ipynb cells 4, 7, 9, 11, 17."""
    species = Property("species", ("prey", "predator"))
    pmap = PropertyMap.from_property(species)
    model = FlowModel(pmap)
    model.add_flow(
        EntryFlow("prey_birth", species["prey"], Param("alpha") * Reduce(where=species["prey"]))
    )
    model.add_flow(ExitFlow("prey_death", species["prey"], Param("mu")))
    model.add_flow(
        ExitFlow("predation", species["prey"], Param("a") * Reduce(where=species["predator"]))
    )
    model.add_flow(
        EntryFlow(
            "predator_birth", species["predator"], Param("e") * FlowRef("predation").sum_by()
        )
    )
    model.add_flow(ExitFlow("predator_death", species["predator"], Param("d")))
    model.set_initial_population({species["prey"]: 40.0, species["predator"]: 15.0})
    cm = model.compile()
    params = {"alpha": 0.6, "mu": 0.1, "a": 0.02, "e": 0.5, "d": 0.25}
    ts = np.linspace(0.0, 100.0, 401)
    plan = SavePlan(requests={"compartments": SaveRequest(Compartments())}, ts=ts)
    outputs = OutputSet()
    for flow in ("prey_birth", "prey_death", "predation", "predator_birth", "predator_death"):
        outputs[flow] = FlowMass(flow).sum_by()
    runs = [
        RunSpec("main", params, 0.0, 0.1, t1=100.0, plan=plan),
        RunSpec("flows", params, 0.0, 0.1, t1=100.0, plan=outputs.plan(SavePlan(ts=ts)),
                outputs=outputs),
    ]
    return Case(
        "P3",
        "docs/guide/09-predator-prey.ipynb (cells 4-17)",
        "Lotka-Volterra as Entry/Exit flows; Reduce(where), FlowRef('predation').sum_by(), "
        "FlowMass outputs; 401 saves on [0, 100]; the lumped variant is not exported.",
        cm,
        runs,
    )


def _p5a_model() -> tuple[Any, dict, OutputSet]:
    """docs/guide/05-stratification.ipynb cells 2, 4, 6, 8, 10, 12."""
    state = Property("state", ("S", "I", "R"))
    age = Property("age", ("young", "old"))
    model = FlowModel(PropertyMap.from_property(state))
    model.add_flow(
        TransitionFlow(
            "infection",
            state["S"],
            state["I"],
            ForceOfInfection("foi", infectious=state["I"], contact_rate=Param("beta")),
        )
    )
    model.add_flow(TransitionFlow("recovery", state["I"], state["R"], Param("gamma")))
    model.stratify(age)
    model.adjust_flow("infection", Multiply(0.5, where=age["young"]))
    model.adjust_flow("recovery", Multiply(0.5, where=age["old"]))
    model.set_initial_population(
        {age["young"]: 700.0, age["old"]: 300.0},
        [Split(state, {"S": 0.99, "I": 0.01, "R": 0.0})],
    )
    cm = model.compile()
    outputs = OutputSet()
    outputs["infectious"] = Compartments(where=state["I"])
    outputs["infectious_by_age"] = outputs.ref("infectious").sum_by(age)
    outputs["infectious_total"] = outputs.ref("infectious").sum_by()
    outputs["population_by_age"] = Compartments().sum_by(age)
    outputs["prevalence_by_age"] = outputs.ref("infectious_by_age") / outputs.ref(
        "population_by_age"
    )
    outputs["incidence_by_age"] = FlowMass("infection").sum_by(age, side="dest")
    outputs["infected_so_far"] = outputs.ref("incidence_by_age").cumulative_integral()
    return cm, {"beta": 0.5, "gamma": 0.2}, outputs


def build_p5a() -> Case:
    cm, params, outputs = _p5a_model()
    plan = outputs.plan(
        SavePlan(requests={"compartments": SaveRequest(Compartments())})
    )
    return Case(
        "P5a",
        "docs/guide/05-stratification.ipynb (cells 2-12)",
        "SIR x age(2) = 6 compartments, Multiply(where=age) adjustments, Split initial "
        "population, OutputSet with sum_by(age), ratio, FlowMass(side='dest') and "
        "cumulative_integral. Default Tsit5/PID, dt 1.0, t in [0, 100].",
        cm,
        [RunSpec("main", params, 0.0, 1.0, t1=100.0, plan=plan, outputs=outputs,
                 grads=True)],
    )


def _p5b_models() -> tuple[Any, Any, dict, OutputSet]:
    """docs/guide/05-stratification.ipynb cells 14, 16, 18."""
    stage = Property("stage", ("incipient", "active", "cleared"))
    focus = Property("focus", ("low", "high"))
    tb = FlowModel(PropertyMap.from_property(stage).stratify(focus, where=stage["active"]))
    p = Param("prop_infectious")
    tb.add_flow(
        TransitionFlow(
            "progression",
            stage["incipient"],
            stage["active"],
            Param("progression_rate"),
            split={focus: {"low": 1 - p, "high": p}},
        )
    )
    tb.add_flow(
        TransitionFlow(
            "clearance",
            stage["active"],
            stage["cleared"],
            Param("clearance_rate"),
            adjust=[Multiply(Param("high_focus_clearance"), where=focus["high"])],
        )
    )
    tb.set_initial_population({stage["incipient"]: 1000.0})
    tb_params = {
        "progression_rate": 0.1,
        "prop_infectious": 0.3,
        "clearance_rate": 0.2,
        "high_focus_clearance": 0.5,
    }
    outs = OutputSet()
    outs["progression_by_focus"] = FlowMass("progression").sum_by(focus, side="dest")
    outs["active_by_focus"] = Compartments(where=stage["active"]).sum_by(focus)

    tb_adjusted = FlowModel(tb.pmap)
    tb_adjusted.add_flow(
        TransitionFlow(
            "progression",
            stage["incipient"],
            stage["active"],
            Param("progression_rate"),
            adjust=[
                Multiply(2 * (1 - p), where=Dest(focus["low"])),
                Multiply(2 * p, where=Dest(focus["high"])),
            ],
        )
    )
    tb_adjusted.add_flow(tb.flows[1])
    tb_adjusted.set_initial_population({stage["incipient"]: 1000.0})
    return tb.compile(), tb_adjusted.compile(), tb_params, outs


def build_p5b() -> Case:
    cm, _adj, params, outs = _p5b_models()
    plan = outs.plan(SavePlan(requests={"compartments": SaveRequest(Compartments())}))
    return Case(
        "P5b",
        "docs/guide/05-stratification.ipynb (cells 14-16)",
        "Ragged stratification (stage x focus on 'active') = 4 compartments, dynamic split "
        "{low: 1-p, high: p}, Multiply(where=focus['high']) with a Param. Default Tsit5/PID, "
        "dt 1.0, t in [0, 60].",
        cm,
        [RunSpec("main", params, 0.0, 1.0, t1=60.0, plan=plan, outputs=outs)],
    )


def build_p5b_adjust() -> Case:
    _cm, adj, params, outs = _p5b_models()
    plan = outs.plan(SavePlan(requests={"compartments": SaveRequest(Compartments())}))
    return Case(
        "P5b_adjust",
        "docs/guide/05-stratification.ipynb (cell 18)",
        "Same as P5b but the split is written as Multiply(2*(1-p), where=Dest(focus['low'])) / "
        "Dest(focus['high']) adjustments. Should agree with P5b's active_by_focus.",
        adj,
        [RunSpec("main", params, 0.0, 1.0, t1=60.0, plan=plan, outputs=outs)],
    )


def _p6_case(label: str, matrix: np.ndarray) -> Case:
    """docs/guide/06-mixing.ipynb cells 2, 4, 6, 8."""
    state = Property("state", ("S", "I", "R"))
    age = Property("age", ("child", "adult", "elder"))
    pmap = PropertyMap.from_property(state).stratify(age)
    model = FlowModel(pmap)
    model.add_flow(
        TransitionFlow(
            "infection",
            state["S"],
            state["I"],
            ForceOfInfection(
                "foi",
                infectious=state["I"],
                group_by=age,
                mixing=MixingMatrix(age, matrix),
                contact_rate=Param("contact_rate"),
            ),
        )
    )
    model.add_flow(TransitionFlow("recovery", state["I"], state["R"], 0.2))
    model.add_flow(
        TransitionFlow(
            "ageing",
            age.present(),
            age.present(),
            1.0,
            pairing=TraitChain(
                age,
                (("child", "adult"), ("adult", "elder")),
                rates=(1.0 / 15.0, 1.0 / 45.0),
            ),
        )
    )
    model.set_initial_population(
        {
            state["S"] & age["child"]: 2990.0,
            state["I"] & age["child"]: 10.0,
            state["S"] & age["adult"]: 5000.0,
            state["S"] & age["elder"]: 2000.0,
        }
    )
    cm = model.compile()

    def post(res: Any) -> dict[str, Any]:
        return {"infection_by_age_source": res["infection"].sum_by(age, side="source")}

    return Case(
        f"P6_{label}",
        "docs/guide/06-mixing.ipynb (cells 2-8)",
        f"SIR x age(3) = 9 compartments; FOI group_by=age with a static row-normalised "
        f"MixingMatrix ({label}); TraitChain ageing (rates 1/15, 1/45); default EVERYTHING "
        "plan on the dt=1 grid (201 saves); default Tsit5/PID; t in [0, 200].",
        cm,
        [RunSpec("main", {"contact_rate": 0.6}, 0.0, 1.0, t1=200.0, plan=None, post=post,
                  grads=True)],
    )


def build_p6_proportionate() -> Case:
    return _p6_case("proportionate", np.ones((3, 3)))


def build_p6_assortative() -> Case:
    return _p6_case(
        "assortative",
        np.array([[0.8, 0.15, 0.05], [0.1, 0.8, 0.1], [0.05, 0.15, 0.8]]),
    )


def build_p7() -> Case:
    """docs/guide/08-calibration.ipynb cells 2, 4, 6 (find_map omitted)."""
    state = Property("state", ("S", "I", "R"))
    model = FlowModel(PropertyMap.from_property(state))
    model.add_flow(
        TransitionFlow(
            "infection",
            state["S"],
            state["I"],
            ForceOfInfection("foi", infectious=state["I"], contact_rate=Param("contact_rate")),
        )
    )
    model.add_flow(TransitionFlow("recovery", state["I"], state["R"], 0.2))
    model.set_initial_population({state["S"]: 9990.0, state["I"]: 10.0})
    cm = model.compile()

    run_kwargs = dict(t0=0.0, t1=60.0, dt=1.0)
    outputs = OutputSet()
    outputs["new_infections"] = FlowMass("infection").sum_by()
    true_params = {"contact_rate": 0.5}
    truth = outputs.evaluate(
        cm.run(true_params, save=outputs.plan(), **run_kwargs), true_params
    )["new_infections"]
    obs_days = np.arange(5.0, 41.0, 5.0)
    expected = np.asarray(truth.at_times(obs_days).values).reshape(-1)
    observed = np.random.default_rng(1).poisson(expected).astype(float)
    target = Target(key="new_infections", times=obs_days, values=observed, likelihood=Poisson("sum"))
    def make_bm(**extra_run_kwargs: Any) -> BayesianModel:
        return BayesianModel(
            cm,
            {},
            [Uniform("contact_rate", 0.1, 1.5)],
            TargetSet((target,)),
            outputs=outputs,
            run_kwargs={**run_kwargs, **extra_run_kwargs},
        )

    bm = make_bm()
    # Same model with a tight Dopri8 solve: the truth for the likelihood and its gradient.
    bm_truth = make_bm(solver=truth_backend(np.arange(1.0, 60.0), 0.0, 60.0, for_grad=True))

    def extra(case: Case, arrays: dict, meta: dict) -> None:
        names = list(bm.prior_names())
        points = [0.3, 0.5, 0.9]
        lls, grads = [], []
        for x in points:
            draws = {n: jnp.asarray(x, dtype=jnp.float64) for n in names}
            ll = bm.log_likelihood(draws, strict=True)
            g = jax.grad(lambda d: bm.log_likelihood(d, strict=True))(draws)
            lls.append(float(ll))
            grads.append([float(g[n]) for n in names])
        arrays["L5.theta"] = np.asarray([[x] * len(names) for x in points], dtype=np.float64)
        arrays["L5.log_likelihood"] = np.asarray(lls, dtype=np.float64)
        arrays["L5.grad"] = np.asarray(grads, dtype=np.float64)
        t_lls, t_grads = [], []
        for x in points:
            draws = {n: jnp.asarray(x, dtype=jnp.float64) for n in names}
            t_lls.append(float(bm_truth.log_likelihood(draws, strict=True)))
            g = jax.grad(lambda d: bm_truth.log_likelihood(d, strict=True))(draws)
            t_grads.append([float(g[n]) for n in names])
        arrays["TRUTH.L5.log_likelihood"] = np.asarray(t_lls, dtype=np.float64)
        arrays["TRUTH.L5.grad"] = np.asarray(t_grads, dtype=np.float64)
        arrays["TRUTH.L5.err_log_likelihood"] = np.abs(np.asarray(lls) - np.asarray(t_lls))
        arrays["TRUTH.L5.err_grad"] = np.abs(np.asarray(grads) - np.asarray(t_grads))
        arrays["L5.obs_times"] = obs_days
        arrays["L5.obs_values"] = observed
        arrays["L5.expected_at_true"] = expected
        meta["l5"] = {
            "sites": names,
            "priors": [_short(p) for p in bm.site_priors()],
            "target": {
                "key": "new_infections",
                "output": "FlowMass('infection').sum_by()",
                "times": obs_days.tolist(),
                "likelihood": "Poisson('sum') on at_times(obs_days) of the output",
                "data": "np.random.default_rng(1).poisson(expected at contact_rate = 0.5)",
            },
            "run_kwargs": run_kwargs,
            "solver": "summer4 default (Tsit5, PID rtol 1e-6, atol 1e-9)",
            "keys": {
                "theta": "L5.theta (points x sites)",
                "log_likelihood": "L5.log_likelihood (points)",
                "grad": "L5.grad (points x sites): jax.grad of BayesianModel.log_likelihood "
                "w.r.t. the draws",
                "truth": "TRUTH.L5.{log_likelihood,grad}: the same at the same points with "
                "run_kwargs solver=Dopri8, rtol 1e-12, atol 1e-14, adjoint=DirectAdjoint; "
                "TRUTH.L5.err_* are the absolute differences from the default-tolerance values",
            },
        }

    plan = outputs.plan()
    case = Case(
        "P7",
        "docs/guide/08-calibration.ipynb (cells 2-6)",
        "SIR N=10000, FlowMass('infection') target with Poisson('sum'), Uniform(0.1, 1.5) "
        "prior on contact_rate; BayesianModel.log_likelihood and its gradient.",
        cm,
        [RunSpec("truth", true_params, 0.0, 1.0, t1=60.0, plan=plan, outputs=outputs,
                 grads=True)],
        extra,
    )
    case.bm = bm  # the BayesianModel, for tools/export_posterior.py
    case.bm_truth = bm_truth
    return case


# --------------------------------------------------------------------------------------------
# P9: SEIR x age(16), heterogeneous mixing, random-walk beta(t) (docs/specs/p9-age16-random-walk.md)
# --------------------------------------------------------------------------------------------

_P9_CACHE: dict[str, Any] = {}


def _p9_smooth_module() -> Any:
    """ref `smooth.py` at the pinned commit (not vendored): $SMOOTH_PY, else $SUMMER4_REPO, else
    downloaded."""
    if "smooth" not in _P9_CACHE:
        import os
        import tempfile

        import export_smooth

        tmp = Path(tempfile.mkdtemp(prefix="p9smooth"))
        path = export_smooth.fetch_smooth(
            tmp, os.environ.get("SMOOTH_PY"), os.environ.get("SUMMER4_REPO")
        )
        _P9_CACHE["smooth"] = export_smooth.load_module(path)
    return _P9_CACHE["smooth"]


def _p9_attack(cm: Any, res: Any) -> float:
    """Final R_total / N from the saved compartments."""
    y = _arr(res["compartments"].values)[-1]
    names = [p.name for p in cm.pmap.properties]
    state = cm.pmap.properties[names.index("state")]
    r_code = list(state.traits).index("R")
    mask = np.asarray(cm.pmap.codes)[:, names.index("state")] == r_code
    return float(y[mask].sum() / y.sum())


def _p9_data() -> dict[str, Any]:
    """Synthetic data from summer4 P9-linear at true_params() with the default solver."""
    if "data" in _P9_CACHE:
        return _P9_CACHE["data"]
    cm = p9m.build_model(summer4, "linear").compile()
    outputs = p9m.output_set(summer4)
    plan = p9m.save_plan(summer4, outputs, "linear")
    tp = p9m.true_params()
    res = cm.run(tp, save=plan, **p9m.RUN_KWARGS)
    ev = outputs.evaluate(res, tp)
    obs_t = np.asarray(p9m.OBS_TIMES)
    expected = {
        g: np.asarray(ev[f"cases_{g}"].at_times(obs_t).values, dtype=np.float64).reshape(-1)
        for g in p9m.GROUP_NAMES
    }
    obs = p9m.synth_data(expected)
    attack = _p9_attack(cm, res)
    mx = {g: float(expected[g].max()) for g in expected}
    print(f"P9 data: attack fraction {attack:.4f}, max weekly cases {mx}")
    if not (0.2 <= attack <= 0.9) or min(mx.values()) < 200.0:
        raise RuntimeError(f"P9 data implausible: attack {attack}, max weekly cases {mx}")
    _P9_CACHE["data"] = {"expected": expected, "obs": obs, "attack": attack, "max_weekly": mx}
    return _P9_CACHE["data"]


def _p9_beta_reference(variant: str, theta: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Plain-JAX beta(t) on t = 0, 0.25, ..., 210; no summer4 involved."""
    t = np.arange(841) * 0.25
    zs = [theta[f"rw_z_{k:02d}"] for k in range(1, p9m.N_KNOTS)]
    xs = np.concatenate([[0.0], theta["rw_sigma"] * np.cumsum(zs)])
    kt = jnp.asarray(p9m.KNOT_TIMES)
    if variant == "linear":
        x = jnp.interp(jnp.asarray(t), kt, jnp.asarray(xs))
    else:
        sm = _p9_smooth_module()
        H = sm.Hermite(order=2, derivs=sm.centred)
        ys = jnp.asarray(xs)
        D = H.knot_derivatives(kt, ys)
        x = jax.vmap(lambda tt: H(tt, kt, ys, D))(jnp.asarray(t))
    return t, np.asarray(theta["beta0"] * jnp.exp(x), dtype=np.float64)


def _l5_extra(points: dict[str, dict[str, float]], bm: Any, bm_truth: Any,
              arrays: dict) -> list[str]:
    """L5 log-likelihood and gradient at ``points`` (all sites scalar), default and truth solve."""
    names = list(bm.prior_names())
    lls, grads, t_lls, t_grads = [], [], [], []
    for p in points.values():
        draws = {n: jnp.asarray(p[n], dtype=jnp.float64) for n in names}
        for model, ll_list, g_list in ((bm, lls, grads), (bm_truth, t_lls, t_grads)):
            ll_list.append(float(model.log_likelihood(draws, strict=True)))
            g = jax.grad(lambda d: model.log_likelihood(d, strict=True))(draws)
            g_list.append([float(g[n]) for n in names])
    arrays["L5.theta"] = np.asarray([[p[n] for n in names] for p in points.values()])
    arrays["L5.log_likelihood"] = np.asarray(lls)
    arrays["L5.grad"] = np.asarray(grads)
    arrays["TRUTH.L5.log_likelihood"] = np.asarray(t_lls)
    arrays["TRUTH.L5.grad"] = np.asarray(t_grads)
    arrays["TRUTH.L5.err_log_likelihood"] = np.abs(np.asarray(lls) - np.asarray(t_lls))
    arrays["TRUTH.L5.err_grad"] = np.abs(np.asarray(grads) - np.asarray(t_grads))
    return names


def _p9_array_spelling_check(points: dict, data: dict, lls: np.ndarray, grads: np.ndarray,
                             names: list[str], run_extra: dict | None = None) -> dict[str, Any]:
    """Self-check 4: one array site `rw_z` (Item spelling) equals the 15 scalar sites."""
    cm = p9m.build_model(summer4, "linear", array=True).compile()
    bm = p9m.bayesian_model(summer4, cm, data["obs"], array=True, run_extra=run_extra)
    zn = [f"rw_z_{k:02d}" for k in range(1, p9m.N_KNOTS)]
    zi = [names.index(n) for n in zn]
    rep: dict[str, Any] = {"points": []}
    other = 0.0
    for i, p in enumerate(points.values()):
        draws = {n: jnp.asarray(p[n], dtype=jnp.float64) for n in bm.prior_names() if n != "rw_z"}
        draws["rw_z"] = jnp.asarray([p[n] for n in zn], dtype=jnp.float64)
        ll = float(bm.log_likelihood(draws, strict=True))
        g = jax.grad(lambda d: bm.log_likelihood(d, strict=True))(draws)
        ref_g = grads[i]
        gz = np.asarray(g["rw_z"]).reshape(-1)
        scale = float(np.max(np.abs(ref_g)))
        if not np.isclose(ll, lls[i], rtol=1e-12, atol=0.0):
            raise RuntimeError(f"array spelling: ll {ll} != {lls[i]}")
        if not np.allclose(gz, ref_g[zi], rtol=1e-10, atol=1e-12 * scale):
            raise RuntimeError(f"array spelling: grad rw_z differs: {gz} vs {ref_g[zi]}")
        for n in names:
            if n in zn:
                continue
            a, b = float(g[n]), ref_g[names.index(n)]
            other = max(other, abs(a - b) / max(abs(b), 1e-12 * scale))
            if not np.isclose(a, b, rtol=1e-10, atol=1e-12 * scale):
                raise RuntimeError(f"array spelling: grad {n} differs: {a!r} vs {b!r} (point {i})")
        rel = np.abs(gz - ref_g[zi]) / np.maximum(np.abs(ref_g[zi]), 1e-12 * scale)
        rep["points"].append(
            {"ll_rel_diff": abs(ll - lls[i]) / abs(lls[i]), "grad_rw_z_max_rel": float(rel.max()),
             "grad_other_max_rel_so_far": other}
        )
    rep["passed"] = True
    return rep


_P9_CONSTANTS = (
    "T0", "T1", "DT", "N_AGE", "SEED_TOTAL", "INCUBATION_RATE", "RECOVERY_RATE", "AGEING_RATE",
    "SUSC_OLD", "N_KNOTS", "KNOT_TIMES", "OBS_TIMES", "R0_TRUE", "SIGMA_TRUE", "Z_TRUE",
    "RHO_TRUE", "PHI_TRUE", "SUSC_YOUNG_TRUE", "DATA_SEED", "C_BG", "C_DIAG", "C_PC", "C_SCHOOL",
    "INFECTIOUS_PERIOD",
)


def p9_jump_backend() -> Any:
    """summer4's default solver for P9 (Tsit5, PID 1e-6 / 1e-9) with ``jump_ts`` at the 14
    interior knots (``KNOT_TIMES[1:-1]``); summer4 v0.3.0a6 accepts it unchanged."""
    from summer4.solvers.resolve import DEFAULT_ATOL, DEFAULT_RTOL

    jumps = jnp.asarray(p9m.KNOT_TIMES[1:-1], dtype=jnp.float64)
    return Diffrax(
        diffrax.Tsit5(),
        stepsize_controller=diffrax.PIDController(
            rtol=DEFAULT_RTOL, atol=DEFAULT_ATOL, jump_ts=jumps
        ),
    )


def _p9_jump_checks(arrays: dict, meta: dict, bm_truth: Any) -> dict[str, Any]:
    """P9_linear_jumps self-checks (docs/specs/jump-times.md 6.4); raises on failure.

    (1) the recorded controller carries ``jump_ts`` = the 14 interior knots; (2) summer4's L5
    gradient error against ``TRUTH.L5.grad`` is at most 1e-4 at all three points on the effective
    scale ``|g_i|_eff = max(|truth_i|, 1e-3 max|truth|)``; (3) the run's step counts are reported
    (expected about 124 accepted / 17 rejected), as is the number of jumps crossed."""
    run = meta["runs"][0]
    ctrl = run["solver"]["controller"]
    want = [float(t) for t in p9m.KNOT_TIMES[1:-1]]
    if ctrl.get("class") != "PIDController" or ctrl.get("jump_ts") != want:
        raise RuntimeError(f"P9_linear_jumps: controller jump_ts not recorded: {ctrl}")
    grad, truth = arrays["L5.grad"], arrays["TRUTH.L5.grad"]
    eff = np.maximum(np.abs(truth), 1e-3 * np.abs(truth).max(axis=1, keepdims=True))
    err = np.abs(grad - truth) / eff
    per_point = err.max(axis=1).tolist()
    if max(per_point) > 1e-4:
        raise RuntimeError(f"P9_linear_jumps: L5 gradient error {per_point} exceeds 1e-4")
    steps = run["accepted_ts"]
    bounds = np.asarray(arrays[steps["key"]])
    # A jump J is crossed when a step ends at prevbefore(J) and the next starts at nextafter(J).
    crossed = sum(
        1 for j in want if np.any(bounds == np.nextafter(j, np.inf))
    )
    if crossed != len(want):
        raise RuntimeError(f"P9_linear_jumps: only {crossed} of {len(want)} jumps crossed")
    stats = run["stats"]
    print(
        f"P9_linear_jumps: accepted {stats['accepted']} rejected {stats['rejected']} "
        f"jumps crossed {crossed}; L5 grad eff-scale error per point {per_point}"
    )
    return {
        "accepted": stats["accepted"],
        "rejected": stats["rejected"],
        "jumps_crossed": crossed,
        "l5_grad_eff_err_max_per_point": per_point,
        "expected_steps_note": "about 124 accepted / 17 rejected (docs/specs/jump-times.md 6.4)",
    }


def _p9_case(variant: str, jumps: bool = False) -> Case:
    name = f"P9_{variant}_jumps" if jumps else f"P9_{variant}"
    backend = p9_jump_backend() if jumps else None
    smooth_mod = _p9_smooth_module() if variant == "smooth" else None
    data = _p9_data()
    cm = p9m.build_model(summer4, variant, smooth_mod=smooth_mod).compile()
    outputs = p9m.output_set(summer4)
    plan = p9m.save_plan(summer4, outputs, variant, smooth_mod)
    tp = p9m.true_params()
    bm = p9m.bayesian_model(
        summer4, cm, data["obs"], outputs=outputs,
        run_extra={"solver": backend} if jumps else None,
    )
    bm_truth = p9m.bayesian_model(
        summer4, cm, data["obs"], outputs=outputs,
        run_extra={"solver": truth_backend(np.arange(1.0, 210.0), 0.0, 210.0, for_grad=True)},
    )

    def extra(case: Case, arrays: dict, meta: dict) -> None:
        points = p9m.L5_POINTS()
        n = p9m.population(16)
        C = p9m.contact_matrix(16)
        MixingMatrix.validate(C, n)  # self-check 2
        if not np.all(C.sum(axis=1) > 0):
            raise RuntimeError("P9: non-positive contact row sum")
        arrays["P9.mixing"] = C
        arrays["P9.population"] = n
        arrays["P9.knot_times"] = np.asarray(p9m.KNOT_TIMES)
        names = _l5_extra(points, bm, bm_truth, arrays)
        for g in p9m.GROUP_NAMES:
            arrays[f"L5.obs.{g}.values"] = data["obs"][g]
            arrays[f"L5.expected_at_true.{g}"] = data["expected"][g]
        arrays["L5.obs_times"] = np.asarray(p9m.OBS_TIMES)
        for pn, p in points.items():
            t, v = _p9_beta_reference(variant, p)
            arrays[f"BETA.{pn}.t"] = t
            arrays[f"BETA.{pn}.values"] = v
        # self-check 1
        saved = arrays["L3.main.beta_t"].reshape(-1)
        ref = arrays["BETA.truth.values"][::4]
        beta_rel = float(np.max(np.abs(saved - ref) / np.abs(ref))) if saved.shape == ref.shape else np.inf
        if beta_rel > 1e-13:
            raise RuntimeError(f"{name}: beta_t saves differ from BETA reference (max rel {beta_rel})")
        # self-check 3 ran while building the data (_p9_data)
        spelling = None
        if variant == "linear":  # self-check 4
            spelling = _p9_array_spelling_check(
                points, data, arrays["L5.log_likelihood"], arrays["L5.grad"], names,
                run_extra={"solver": backend} if jumps else None,
            )
        jump_report = None
        if jumps:
            jump_report = _p9_jump_checks(arrays, meta, bm_truth)
        meta["p9"] = {
            "variant": variant,
            "jump_ts": list(p9m.KNOT_TIMES[1:-1]) if jumps else None,
            "jump_run": jump_report,
            "constants": {k: _json(getattr(p9m, k)) for k in _P9_CONSTANTS},
            "BETA0_TRUE": p9m.beta0_for_r0(p9m.R0_TRUE),
            "R0_TRUE": p9m.R0_TRUE,
            "attack_fraction": data["attack"],
            "max_weekly_cases": data["max_weekly"],
            "beta_t_vs_BETA_max_rel": beta_rel,
            "generator": "tools/p9_model.py: contact_matrix (spec 1.3), population, beta0_for_r0",
            "sites": names,
            "L5_points": list(points),
            "array_spelling_check": spelling,
            "smooth_reference": None if variant == "linear" else
            "summer4 + defer around smooth.py Hermite(order=2, derivs=centred) at fab4fa8",
            "data": "np.random.default_rng(9): gamma(20, mu/20) -> poisson, per group in order; "
            "expected = P9_linear cases_<g> at true_params, default solver",
        }

    return Case(
        name,
        "docs/specs/p9-age16-random-walk.md",
        f"SEIR x age(16), 16x16 mixing (normalize none), random-walk beta(t), {variant} "
        "interpolation of the log-rate between 16 knots; 3 NB2 targets by broad age group.",
        cm,
        [RunSpec("main", tp, 0.0, 1.0, t1=210.0, solver=backend, plan=plan, outputs=outputs,
                 grads=True)],
        extra,
        bm=bm,
        bm_truth=bm_truth,
    )


def build_p9_linear() -> Case:
    return _p9_case("linear")


def build_p9_smooth() -> Case:
    return _p9_case("smooth")


def build_p9_linear_jumps() -> Case:
    return _p9_case("linear", jumps=True)


BUILDERS: dict[str, Callable[[], Case]] = {
    "P1": build_p1,
    "P2": build_p2,
    "P3": build_p3,
    "P5a": build_p5a,
    "P5b": build_p5b,
    "P5b_adjust": build_p5b_adjust,
    "P6_proportionate": build_p6_proportionate,
    "P6_assortative": build_p6_assortative,
    "P7": build_p7,
    "P9_linear": build_p9_linear,
    "P9_smooth": build_p9_smooth,
    "P9_linear_jumps": build_p9_linear_jumps,
}


# --------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------


def export_case(name: str, out_root: Path) -> Path:
    case = BUILDERS[name]()
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "case": case.name,
        "source": case.source,
        "description": case.description,
        "summer4": summer4_provenance(),
        "env": env_info(),
        "key_scheme": "arrays.npz keys: L0.* structure, L1.<run>.* y0/hoisted, L2.<run>.* "
        "vector-field samples, L3.<run>.* saves/steps, L4.<run>.* outputs, L5.* likelihood "
        "(see parity/README.md)",
    }
    export_structure(case.cm, arrays, meta)
    meta["diffrax_result_codes"] = {
        "successful": int(diffrax.RESULTS.successful._value),
        "max_steps_reached": int(diffrax.RESULTS.max_steps_reached._value),
    }
    meta["runs"] = [export_run(case, rs, arrays, meta) for rs in case.runs]
    if case.extra is not None:
        case.extra(case, arrays, meta)
    meta["notes"] = case.notes

    out = out_root / case.name
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "arrays.npz", **arrays)
    with open(out / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
        fh.write("\n")
    size = (out / "arrays.npz").stat().st_size
    print(f"{case.name}: {len(arrays)} arrays, npz {size / 1024:.1f} KiB -> {out.name}/")
    return out


TRUTH_L5_NOTE = (
    "TRUTH.L5.{log_likelihood,grad}: the same model at the same points with run_kwargs "
    "solver=Dopri8 (PID rtol 1e-12, atol 1e-14, step_ts at the save times) and "
    "adjoint=DirectAdjoint. diffrax's default RecursiveCheckpointAdjoint gives a gradient wrong by "
    "about 1% through this solve (card X3c); DirectAdjoint matches central differences of the "
    "same log-likelihood to 1e-9. TRUTH.L5.err_* are the absolute differences from the "
    "default-tolerance values."
)


def _l5_draws(name: str, bm: Any) -> list[dict[str, Any]]:
    names = list(bm.prior_names())
    if name == "P7":
        return [{n: jnp.asarray(x, dtype=jnp.float64) for n in names} for x in (0.3, 0.5, 0.9)]
    return [
        {n: jnp.asarray(p[n], dtype=jnp.float64) for n in names}
        for p in p9m.L5_POINTS().values()
    ]


def refresh_truth_l5(name: str, out_root: Path) -> None:
    """Recompute only the ``TRUTH.L5.*`` arrays (and the meta notes that describe them) of an
    existing export, leaving every other array and meta field as it is."""
    case = BUILDERS[name]()
    out = out_root / name
    with np.load(out / "arrays.npz") as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    t_lls, t_grads = [], []
    names = list(case.bm.prior_names())
    for d in _l5_draws(name, case.bm):
        t_lls.append(float(case.bm_truth.log_likelihood(d, strict=True)))
        g = jax.grad(lambda x: case.bm_truth.log_likelihood(x, strict=True))(d)
        t_grads.append([float(g[n]) for n in names])
    old = arrays["TRUTH.L5.grad"]
    arrays["TRUTH.L5.log_likelihood"] = np.asarray(t_lls, dtype=np.float64)
    arrays["TRUTH.L5.grad"] = np.asarray(t_grads, dtype=np.float64)
    arrays["TRUTH.L5.err_log_likelihood"] = np.abs(arrays["L5.log_likelihood"] - np.asarray(t_lls))
    arrays["TRUTH.L5.err_grad"] = np.abs(arrays["L5.grad"] - np.asarray(t_grads))
    if name == "P7":
        meta["l5"]["keys"]["truth"] = TRUTH_L5_NOTE
    else:
        meta["p9"]["truth_l5"] = TRUTH_L5_NOTE
    np.savez(out / "arrays.npz", **arrays)
    with open(out / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
        fh.write("\n")
    print(f"{name}: TRUTH.L5 refreshed; max |new - old| grad "
          f"{np.abs(arrays['TRUTH.L5.grad'] - old).max():.4g}")
    print(f"{name}: old grad {old.tolist()}\n{name}: new grad {arrays['TRUTH.L5.grad'].tolist()}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--all", action="store_true", help="export every case")
    ap.add_argument("--case", action="append", default=[], help="case name (repeatable)")
    ap.add_argument("--out", type=Path, default=OUT_ROOT, help="output root")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--truth-l5", action="store_true",
                    help="only recompute TRUTH.L5.* of the --case cases (P7, P9_*) in place")
    args = ap.parse_args()
    if args.list:
        print("\n".join(BUILDERS))
        return 0
    names = list(BUILDERS) if args.all else args.case
    if not names:
        ap.error("give --all or --case NAME")
    for n in names:
        if args.truth_l5:
            refresh_truth_l5(n, args.out)
        else:
            export_case(n, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
