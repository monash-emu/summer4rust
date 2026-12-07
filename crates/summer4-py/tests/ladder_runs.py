"""Running the parity ladder through the Python API, written once in summer4's spelling.

Every function takes the package (``summer4rust``, or ``summer4`` in the live comparison) so the
same code drives both. The save plans and ``OutputSet`` definitions equal the ones of
``summer4-parity`` (``plans.rs``) and ``tests/parity_l4.rs``, which equal ``tools/export_summer4.py``.
"""

from __future__ import annotations

import numpy as np
from models import LADDER

# Cases with exported L3 saves, in ladder order; P5b / P6 each have two variants.
CASES = list(LADDER)

P3_FLOWS = ("prey_birth", "prey_death", "predation", "predator_birth", "predator_death")


def solver_kwargs(run: dict) -> dict | None:
    """The ``run`` keyword arguments of an exported run, or ``None`` for one not supported
    (P1's dopri5 run: D20). ``jumps`` follows the parity rule (``docs/specs/jump-times.md`` 4.4):
    ``"auto"`` iff summer4's controller had ``jump_ts``, else ``"off"``. ``observation`` is
    ``"trapezoid"``: summer4 has only the trapezoid rule (``docs/specs/cumulative-outputs.md`` 5.1)."""
    sv = run["solver"]
    if sv["name"] == "euler":
        return {"t0": sv["t0"], "steps": sv["steps"], "dt": sv["dt"], "solver": "euler", "jumps": "off", "observation": "trapezoid"}
    if sv["name"] == "tsit5":
        c = sv["controller"]
        return {
            "t0": sv["t0"],
            "t1": sv["t1"],
            "dt": sv["dt"],
            "rtol": c["rtol"],
            "atol": c["atol"],
            "jumps": "auto" if "jump_ts" in c else "off",
            "observation": "trapezoid",
        }
    return None


def package_kwargs(s4, run: dict) -> dict:
    """``solver_kwargs(run)`` for package ``s4``: summer4's ``run`` has no ``jumps`` or ``observation`` keyword."""
    kw = solver_kwargs(run)
    if s4.__name__ != "summer4rust":
        kw = {k: v for k, v in kw.items() if k not in ("jumps", "observation")}
    return kw


def tolerances(run: dict) -> tuple[float, float, bool]:
    """``(rtol, atol, is_euler)`` of the run's agreement envelope."""
    sv = run["solver"]
    if sv["name"] == "euler":
        return 1e-10, 1e-12, True
    return sv["controller"]["rtol"], sv["controller"]["atol"], False


def quantities(s4, case: str, pmap) -> dict:
    """The L3 save keys of ``case`` and their quantities."""
    comp = s4.Compartments()
    if case in ("P1", "P5a"):
        state = pmap.get_property("state")
    if case == "P1":
        return {"compartments": comp, "infected": s4.Compartments(where=state["I"])}
    if case == "P2":
        return {"compartments": comp}
    if case == "P3":
        out = {"compartments": comp}
        out.update({f: s4.FlowMass(f) for f in P3_FLOWS})
        return out
    if case == "P5a":
        return {
            "compartments": comp,
            "infectious": s4.Compartments(where=state["I"]),
            "population_by_age": comp,
            "incidence_by_age": s4.FlowMass("infection"),
        }
    if case in ("P5b", "P5b_adjust"):
        stage = pmap.get_property("stage")
        return {
            "compartments": comp,
            "progression_by_focus": s4.FlowMass("progression"),
            "active_by_focus": s4.Compartments(where=stage["active"]),
        }
    if case.startswith("P6"):
        return {
            "compartments": comp,
            "ageing": s4.FlowMass("ageing"),
            "infection": s4.FlowMass("infection"),
            "recovery": s4.FlowMass("recovery"),
            "foi": s4.GroupedOutput("foi"),
        }
    if case == "P7":
        return {"new_infections": s4.FlowMass("infection")}
    raise KeyError(case)


def output_set(s4, case: str, pmap):
    """The ``OutputSet`` of ``case`` (the L4 outputs)."""
    o = s4.OutputSet()
    if case == "P3":
        for f in P3_FLOWS:
            o[f] = s4.FlowMass(f).sum_by()
    elif case == "P5a":
        state = pmap.get_property("state")
        o["infectious"] = s4.Compartments(where=state["I"])
        o["infectious_by_age"] = o.ref("infectious").sum_by("age")
        o["infectious_total"] = o.ref("infectious").sum_by()
        o["population_by_age"] = s4.Compartments().sum_by("age")
        o["prevalence_by_age"] = o.ref("infectious_by_age") / o.ref("population_by_age")
        o["incidence_by_age"] = s4.FlowMass("infection").sum_by("age", side="dest")
        o["infected_so_far"] = o.ref("incidence_by_age").cumulative_integral()
    elif case in ("P5b", "P5b_adjust"):
        stage = pmap.get_property("stage")
        o["progression_by_focus"] = s4.FlowMass("progression").sum_by("focus", side="dest")
        o["active_by_focus"] = s4.Compartments(where=stage["active"]).sum_by("focus")
    elif case.startswith("P6"):
        o["infection_by_age_source"] = s4.FlowMass("infection").sum_by("age", side="source")
    elif case == "P7":
        o["new_infections"] = s4.FlowMass("infection").sum_by()
    else:
        raise KeyError(case)
    return o


def l3_keys(run: dict) -> list[str]:
    """The L3 save keys exported for ``run``."""
    return [o["key"] for o in run["outputs"] if o["level"] == "L3"]


def l4_keys(run: dict) -> list[str]:
    """The L4 output names exported for ``run``."""
    return [o["key"] for o in run["outputs"] if o["level"] == "L4"]


def y0_of(case: str, run: dict, arrays) -> np.ndarray | None:
    """P3 is exported from an explicit initial state; every other case has a population."""
    if case == "P3":
        return arrays[f"L1.{run['name']}.y0"]
    return None


def run_saves(s4, cm, case: str, run: dict, arrays):
    """Run ``run`` of ``case`` saving the exported L3 keys at the exported times."""
    kw = package_kwargs(s4, run)
    quants = quantities(s4, case, cm.pmap)
    requests = {}
    for key in l3_keys(run):
        ts = arrays[f"L3.{run['name']}.{key}.times"]
        requests[key] = s4.SaveRequest(quants[key], ts=ts)
    plan = s4.SavePlan(requests=requests)
    return cm.run(run["params"], y0_of(case, run, arrays), save=plan, **kw)


def run_outputs(s4, cm, case: str, run: dict, arrays):
    """Run ``run`` of ``case`` through its ``OutputSet`` on the exported time grid."""
    kw = package_kwargs(s4, run)
    names = l4_keys(run)
    times = arrays[f"L4.{run['name']}.{names[0]}.times"]
    outputs = output_set(s4, case, cm.pmap)
    return cm.run(
        run["params"],
        y0_of(case, run, arrays),
        save=s4.SavePlan(ts=times),
        outputs=outputs,
        **kw,
    )


def as_array(out) -> np.ndarray:
    """An ``Output``'s values as a plain array (both packages have ``.array()``)."""
    return np.asarray(out.array())
