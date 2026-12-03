"""Export reference values for the smooth Hermite interpolators (card H1) and the ramp family (E2).

Runs summer4's plain-JAX reference module ``smooth.py`` from the pinned commit of the
``docs/smooth-interpolators`` branch (not on summer4 ``main``) and writes
``parity/refs/smooth/*.json``. The module is **not** vendored: it is read with ``git show`` into a
temporary directory (or taken from ``--smooth`` / ``$SMOOTH_PY``) and imported from there.

    scripts/laptop.sh -e parity smooth-ref                  # pixi task, reads $SUMMER4_REPO
    python tools/export_smooth.py --summer4-repo PATH       # a summer4 clone that has the commit
    python tools/export_smooth.py --smooth PATH/smooth.py   # an already extracted copy

Without either, the module is fetched from GitHub at the pinned commit. No absolute path or
machine name is written to the JSON files.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

COMMIT = "fab4fa8a12fd019db085bb8ffa50ac4b504d41ba"
SHORT = COMMIT[:7]
BRANCH = "docs/smooth-interpolators"
REL = "futureplans/smooth-interpolators/smooth.py"
SOURCE = f"summer4 {BRANCH}@{SHORT} {REL.rsplit('/', 1)[1]}"
OUT = Path(__file__).resolve().parents[1] / "parity" / "refs" / "smooth"


def fetch_smooth(tmp: Path, smooth: str | None, repo: str | None) -> Path:
    """Put ``smooth.py`` at the pinned commit into ``tmp`` and return its path."""
    dst = tmp / "smooth.py"
    if smooth:
        dst.write_bytes(Path(smooth).read_bytes())
    elif repo:
        out = subprocess.run(
            ["git", "-C", repo, "show", f"{COMMIT}:{REL}"], check=True, capture_output=True
        ).stdout
        dst.write_bytes(out)
    else:
        url = f"https://raw.githubusercontent.com/monash-emu/summer4/{COMMIT}/{REL}"
        with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (fixed https URL)
            dst.write_bytes(r.read())
    return dst


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("smooth_ref", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["smooth_ref"] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- knot sets

NONUNI = [0.0, 0.5, 2.0, 2.2, 5.0, 9.0]
KNOTS = {
    "uniform": ([0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 0.5, 2.0, 2.0]),
    "nonuniform": (NONUNI, [1.0, 3.0, 2.0, 2.0, -1.0, 0.5]),
    "monotone_data": (NONUNI, [0.0, 0.1, 0.15, 0.9, 1.0, 1.0]),
    "two_knots": ([0.0, 1.0], [0.0, 1.0]),
    "columns": (
        NONUNI,
        [[1.0, 0.0, -2.0], [3.0, 0.5, -1.0], [2.0, 2.0, -1.5], [2.0, 1.0, 0.0], [-1.0, 1.5, 2.0], [0.5, -1.0, 3.0]],
    ),
}
# (rule name, order, eps_rel) combinations of the spec (section 5.2), plus order 0 once.
COMBOS = [
    ("flat", 1, None),
    ("flat", 2, None),
    ("centred", 1, None),
    ("centred", 2, None),
    ("spline", 1, None),
    ("monotone", 1, 1e-9),
    ("centred", 0, None),
]


def sample_points(xs: np.ndarray, n: int = 41) -> np.ndarray:
    """41 points from xs[0]-1 to xs[-1]+1 that avoid every knot (offset 1e-3 min h)."""
    h = float(np.min(np.diff(xs)))
    pts = np.linspace(xs[0] - 1.0, xs[-1] + 1.0, n)
    for k in xs:
        near = np.abs(pts - k) < 1e-9
        pts[near] += 1e-3 * h
    assert not any(np.any(pts == k) for k in xs)
    return pts


def make_rule(sm, name: str, eps_rel):
    if name == "monotone":
        return lambda xs, ys, order: sm.monotone(xs, ys, order, eps_rel=eps_rel)
    return getattr(sm, name)


def export_knots(sm, case: str, xs_l, ys_l) -> dict:
    xs = jnp.asarray(xs_l, dtype=float)
    ys = jnp.asarray(ys_l, dtype=float)
    two_d = ys.ndim == 2
    pts = sample_points(np.asarray(xs))
    x = jnp.asarray(pts)
    k = ys.shape[1] if two_d else 1
    rng = np.random.default_rng(0)
    w = jnp.asarray(rng.standard_normal((len(pts), k)))
    runs = []
    for rule_name, order, eps_rel in COMBOS:
        h = sm.Hermite(order=order, derivs=make_rule(sm, rule_name, eps_rel))

        def f(t, xs_, ys_, h=h):
            return h(t, xs_, ys_)

        def col(arr):  # (n,) or (n,K) -> (.., K)
            a = np.asarray(arr)
            return a.reshape(a.shape[0], -1)

        y = jax.vmap(lambda t: f(t, xs, ys))(x)
        def comp(t, c, f=f):
            return f(t, xs, ys).reshape(-1)[c]

        d1 = jnp.stack([jax.vmap(jax.grad(lambda t, c=c: comp(t, c)))(x) for c in range(k)], axis=1)
        d2 = jnp.stack(
            [jax.vmap(jax.grad(jax.grad(lambda t, c=c: comp(t, c))))(x) for c in range(k)], axis=1
        )
        D = h.knot_derivatives(xs, ys)
        D = np.asarray(D).reshape(order, xs.shape[0], k)

        def obj(xs_, ys_, h=h):
            return jnp.sum(w * jax.vmap(lambda t: h(t, xs_, ys_).reshape(-1))(x))

        gxs, gys = jax.grad(obj, argnums=(0, 1))(xs, ys)
        runs.append(
            {
                "rule": rule_name,
                "order": order,
                "eps_rel": eps_rel,
                "D": D.tolist(),
                "y": np.asarray(y).reshape(len(pts), k).tolist(),
                "dydx": np.asarray(d1).tolist(),
                "d2ydx2": np.asarray(d2).tolist(),
                "vjp_xs": np.asarray(gxs).tolist(),
                "vjp_ys": col(gys).tolist(),
            }
        )
    return {
        "source": SOURCE,
        "commit": COMMIT,
        "jax": jax.__version__,
        "case": case,
        "xs": list(map(float, xs_l)),
        "ys": col_list(ys),
        "x": pts.tolist(),
        "w": np.asarray(w).tolist(),
        "runs": runs,
    }


def col_list(ys) -> list:
    a = np.asarray(ys)
    return a.reshape(a.shape[0], -1).tolist()


# --------------------------------------------------------------------------- ramps and friends


def grads(fn, args: dict[str, float], t: np.ndarray, names: list[str]) -> dict:
    """Value and jax.grad of ``fn(t, **args)`` w.r.t. t and each name in ``names``, on a grid."""
    out = {"t": t.tolist(), "args": args}
    out["y"] = np.asarray(jax.vmap(lambda tt: fn(tt, **args))(jnp.asarray(t))).tolist()
    for nm in ["t"] + names:
        if nm == "t":
            g = jax.vmap(jax.grad(lambda tt: fn(tt, **args)))(jnp.asarray(t))
        else:
            def one(tt, v, nm=nm):
                return fn(tt, **{**args, nm: v})

            g = jax.vmap(jax.grad(one, argnums=1), in_axes=(0, None))(jnp.asarray(t), args[nm])
        out[f"d_{nm}"] = np.asarray(g).tolist()
    return out


def export_ramps(sm) -> dict:
    cases = []
    tt = np.linspace(0.0, 6.0, 49) + 0.0137  # off the exact band edges
    for order in (1, 2):
        c = grads(
            lambda t, at, width, order=order: sm.ramp(t, at, width, order),
            {"at": 3.0, "width": 2.0},
            tt,
            ["at", "width"],
        )
        cases.append({"kind": "ramp", "order": order, **c})
    tw = np.linspace(0.0, 8.0, 65) + 0.0137
    for start, end in ((2.0, 6.0), (6.0, 2.0)):
        for order in (1, 2):
            c = grads(
                lambda t, start, end, width, order=order: sm.window(t, start, end, width, order),
                {"start": start, "end": end, "width": 1.5},
                tw,
                ["start", "end", "width"],
            )
            cases.append({"kind": "window", "order": order, **c})
    ts = np.linspace(-1.0, 7.0, 81) + 0.0137
    for order in (1, 2):
        c = grads(
            lambda t, width, order=order: sm.staircase(
                t, jnp.asarray([5.0, 1.0, 3.0]), jnp.asarray([0.0, 1.0, 0.5, 2.0]), width, order
            ),
            {"width": 1.0},
            ts,
            ["width"],
        )
        c["args"].update({"times": [5.0, 1.0, 3.0], "levels": [0.0, 1.0, 0.5, 2.0]})
        cases.append({"kind": "staircase", "order": order, **c})
    # A long staircase, to see whether the reference sum order differs from a left-to-right sum.
    rng = np.random.default_rng(1)
    times = np.sort(rng.uniform(0.0, 20.0, 24))
    levels = rng.uniform(-3.0, 3.0, 25)
    tl = np.linspace(-1.0, 21.0, 161) + 0.0137
    for order in (1, 2):
        c = grads(
            lambda t, width, order=order: sm.staircase(
                t, jnp.asarray(times), jnp.asarray(levels), width, order
            ),
            {"width": 1.3},
            tl,
            ["width"],
        )
        c["args"].update({"times": times.tolist(), "levels": levels.tolist()})
        cases.append({"kind": "staircase", "order": order, "tag": "long", **c})
    return {
        "source": SOURCE,
        "commit": COMMIT,
        "jax": jax.__version__,
        "cases": cases,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smooth", default=os.environ.get("SMOOTH_PY"), help="path of smooth.py")
    ap.add_argument(
        "--summer4-repo",
        default=os.environ.get("SUMMER4_REPO"),
        help="a summer4 clone containing the pinned commit",
    )
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        sm = load_module(fetch_smooth(Path(tmp), args.smooth, args.summer4_repo))
        for case, (xs, ys) in KNOTS.items():
            (OUT / f"{case}.json").write_text(json.dumps(export_knots(sm, case, xs, ys)) + "\n")
        (OUT / "ramps.json").write_text(json.dumps(export_ramps(sm)) + "\n")
    print(f"wrote {len(KNOTS) + 1} files to parity/refs/smooth")


if __name__ == "__main__":
    main()
