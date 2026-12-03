"""Card Y3: L3 (saves) and L4 (named outputs) for the parity ladder, run from Python.

For every exported run of P1 (Euler), P2, P3, P5a, P5b, P5b_adjust, P6 (both) and P7 the model is
run through ``cm.run(...)`` at the export's settings, and the result is judged by decision 0005
(``equivalence.py``):

* accuracy: ``err_rust <= max(1.5 * err_summer4, floor)`` against the high-accuracy truth;
* agreement: ``|rust - summer4| <= 10 * (atol + rtol * |y|)``.

Step counts are reported (``-s``), never asserted. P1's dopri5 run is skipped: dopri5 is not in the
MVP (D20); ``cm.run(solver="dopri5")`` raises, which ``test_dopri5_is_refused`` checks.
"""

from __future__ import annotations

import numpy as np
import pytest
import summer4rust as s4
from equivalence import Envelope, assert_equivalent, euler_envelope, jax_error_of
from ladder_runs import (
    CASES,
    as_array,
    l3_keys,
    l4_keys,
    run_outputs,
    run_saves,
    solver_kwargs,
    tolerances,
)
from models import LADDER


def _runs(meta):
    return [r for r in meta["runs"] if solver_kwargs(r) is not None]


def _envelope(run) -> Envelope:
    rtol, atol, euler = tolerances(run)
    return euler_envelope() if euler else Envelope.solver(rtol, atol)


def _flat(arrays, key):
    return np.asarray(arrays[key], dtype=np.float64).reshape(-1)


@pytest.mark.parametrize("case", CASES)
def test_l3_saves(case, refs, capsys):
    meta, arrays = refs(case)
    cm = LADDER[case](s4).compile()
    rows = []
    for run in _runs(meta):
        name = run["name"]
        res = run_saves(s4, cm, case, run, arrays)
        assert isinstance(res.solver, s4.SolverInfo)
        assert res.solver.ok, f"{case}/{name}: {res.solver.message}"
        assert res.solver.result_code == 0
        sv = run["solver"]
        if sv.get("max_steps") is not None:
            assert res.solver.max_steps == sv["max_steps"], f"{case}/{name}: max_steps"
        assert list(res.keys()) == l3_keys(run)
        env = _envelope(run)
        checks = []
        for key in l3_keys(run):
            out = res[key]
            np.testing.assert_array_equal(
                out.times.values, arrays[f"L3.{name}.{key}.times"], err_msg=f"{case}/{name}/{key}"
            )
            width = out.array().shape[-1] if out.array().ndim > 1 else 1
            checks.append(
                (
                    key,
                    as_array(out),
                    width,
                    _flat(arrays, f"L3.{name}.{key}"),
                    _flat(arrays, f"TRUTH.{name}.saves.{key}"),
                    jax_error_of(arrays, name, "saves", key),
                )
            )
        final = np.asarray(res.final_state.data)
        checks.append(
            (
                "final_state",
                final,
                final.size,
                _flat(arrays, f"L3.{name}.final_state"),
                _flat(arrays, f"TRUTH.{name}.final_state"),
                None,
            )
        )
        for key, rust, width, jax, truth, jax_err in checks:
            label = f"{case}/{name}/{key}"
            r = assert_equivalent(label, rust, jax, truth, width, jax_err, env)
            steps = f"{res.solver.num_accepted_steps}/{res.solver.num_rejected_steps}"
            jst = f"{run['stats']['accepted']}/{run['stats']['rejected']}"
            rows.append(
                f"{label:<46} abs {r['rust_max_abs']:9.2e} / {r['jax_max_abs']:9.2e}  "
                f"rel {r['rust_max_rel']:9.2e} / {r['jax_max_rel']:9.2e}  "
                f"env {r['rust_env_ratio']:6.2f} / agree {r['agree_ratio']:8.2e}  "
                f"steps {steps} vs {jst}"
            )
    with capsys.disabled():
        print(f"\nL3 {case}: error against truth (rust / summer4), envelope ratios, steps")
        for r in rows:
            print("  " + r)


L4_CASES = [c for c in CASES if c not in ("P1", "P2")]


@pytest.mark.parametrize("case", L4_CASES)
def test_l4_outputs(case, refs, capsys):
    meta, arrays = refs(case)
    cm = LADDER[case](s4).compile()
    rows = []
    for run in _runs(meta):
        names = l4_keys(run)
        if not names:
            continue
        name = run["name"]
        res = run_outputs(s4, cm, case, run, arrays)
        assert res.solver.ok
        env = _envelope(run)
        for out_name in names:
            out = res[out_name]
            np.testing.assert_array_equal(
                out.times.values, arrays[f"L4.{name}.{out_name}.times"], err_msg=out_name
            )
            values = as_array(out)
            width = values.shape[-1] if values.ndim > 1 else 1
            label = f"{case}/{name}/{out_name}"
            r = assert_equivalent(
                label,
                values,
                _flat(arrays, f"L4.{name}.{out_name}"),
                _flat(arrays, f"TRUTH.{name}.outputs.{out_name}"),
                width,
                jax_error_of(arrays, name, "outputs", out_name),
                env,
            )
            rows.append(
                f"{label:<46} abs {r['rust_max_abs']:9.2e} / {r['jax_max_abs']:9.2e}  "
                f"rel {r['rust_max_rel']:9.2e} / {r['jax_max_rel']:9.2e}  "
                f"env {r['rust_env_ratio']:6.2f} / agree {r['agree_ratio']:8.2e}  "
                f"labels {out.labels()[:2]}"
            )
    with capsys.disabled():
        print(f"\nL4 {case}: error against truth (rust / summer4), envelope ratios")
        for r in rows:
            print("  " + r)


def test_p6_default_plan_saves_everything(refs):
    meta, arrays = refs("P6_assortative")
    cm = LADDER["P6_assortative"](s4).compile()
    run = meta["runs"][0]
    kw = solver_kwargs(run)
    res = cm.run(run["params"], save=None, **kw)
    assert list(res.keys()) == ["compartments", *meta["flow_order"], "foi"]
    for key in l3_keys(run):
        np.testing.assert_array_equal(
            res[key].times.values, arrays[f"L3.{run['name']}.{key}.times"]
        )
    assert res.times.values.shape == (201,)


def test_dopri5_is_refused(refs):
    meta, _ = refs("P1")
    cm = LADDER["P1"](s4).compile()
    with pytest.raises(ValueError, match="dopri5"):
        cm.run({}, t0=0.0, t1=1.0, dt=0.1, solver="dopri5")
