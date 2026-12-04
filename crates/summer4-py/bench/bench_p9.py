"""Card B9 (spec docs/specs/p9-age16-random-walk.md section 4.3): P9 speed and scaling.

For P7 (3 states), P9-linear with n_age 4, 8, 16 (16, 32, 64 states) and P9-smooth (64), times the
median/min/max over repeats (after warm-up calls) of
  value        summer4rust native (``Problem.forward_batch``) | ``jax.jit(bm.log_likelihood)`` both libraries
  value + grad summer4rust native (``log_likelihood_and_grad``), bridge ``jax.jit(value_and_grad)``,
               summer4 ``jax.jit(value_and_grad)``
  vmap of 4    ``jax.jit(jax.vmap(value_and_grad))``, bridge and summer4 (as vectorized NUTS calls)
Fits the log-log slope of ms per gradient against state count (P7 and P9-linear points), writes
``results-p9.json`` (no machine name) and an SVG plot. ``--out PATH`` writes the JSON somewhere
other than the committed results file (card A5; default unchanged). Run with
``LAPTOP_BENCH=1 scripts/laptop.sh -e pyparity bench-p9`` after ``develop``; ``... bench-p9 --smoke`` (or
``P9_BENCH_SMOKE=1`` where the environment reaches the process) is a quick non-bench check that writes ``results-p9-smoke.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "tests"))
sys.path.insert(0, str(ROOT / "tools"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import summer4  # noqa: E402
import summer4rust as s4  # noqa: E402
import summer4rust.jax  # noqa: E402,F401
from p7_calibration import build as build_p7  # noqa: E402
from p9_calibration import SITES  # noqa: E402
from p9_calibration import build as build_p9  # noqa: E402

BATCH = 4


def stats(fn, repeats, warm):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return {"median": statistics.median(ts), "min": min(ts), "max": max(ts)}


def smooth_module():
    import export_smooth

    tmp = Path(tempfile.mkdtemp(prefix="p9smooth"))
    path = export_smooth.fetch_smooth(tmp, os.environ.get("SMOOTH_PY"), os.environ.get("SUMMER4_REPO"))
    return export_smooth.load_module(path)


def cases():
    """(label, states, builder(pkg, smooth_mod) -> bm, theta dict of floats, site order)."""
    p7 = dict(np.load(ROOT / "parity/refs/models/P7/arrays.npz"))
    out = [("P7", 3, lambda pkg, sm: build_p7(pkg, p7), {"contact_rate": 0.5}, ("contact_rate",))]
    for variant, n_age in (("linear", 4), ("linear", 8), ("linear", 16), ("smooth", 16)):
        arrays = dict(np.load(ROOT / f"parity/refs/models/P9_{variant}/arrays.npz"))
        theta = {n: float(arrays["L5.theta"][0, j]) for j, n in enumerate(SITES)}  # the "truth" point
        out.append((
            f"P9-{variant}-{n_age}", 4 * n_age,
            lambda pkg, sm, a=arrays, v=variant, n=n_age: build_p9(pkg, a, v, n_age=n, smooth_mod=sm),
            theta, SITES,
        ))
    return out


def time_model(label, bm_rs, bm_s4, theta, sites, repeats, warm):
    d = {n: jnp.asarray(x, dtype=jnp.float64) for n, x in theta.items()}
    th = np.array([theta[n] for n in sites])
    db = {n: jnp.stack([v * (1 + 0.01 * k) for k in range(BATCH)]) for n, v in d.items()}

    def vg(bm):
        return jax.jit(jax.value_and_grad(lambda dd: bm.log_likelihood(dd)))

    f_rs, f_s4 = vg(bm_rs), vg(bm_s4)
    l_rs = jax.jit(lambda dd: bm_rs.log_likelihood(dd))
    l_s4 = jax.jit(lambda dd: bm_s4.log_likelihood(dd))
    v_rs, v_s4 = jax.jit(jax.vmap(f_rs)), jax.jit(jax.vmap(f_s4))
    bj = jax.block_until_ready
    fns = {
        "value": {
            "rust_native": lambda: bm_rs.problem.forward_batch(th[None, :]),
            "rust_bridge_jit": lambda: bj(l_rs(d)),
            "summer4_jit": lambda: bj(l_s4(d)),
        },
        "grad": {
            "rust_native": lambda: bm_rs.problem.log_likelihood_and_grad(th),
            "rust_bridge_jit": lambda: bj(f_rs(d)),
            "summer4_jit": lambda: bj(f_s4(d)),
        },
        "vmap4": {
            "rust_bridge_jit": lambda: bj(v_rs(db)),
            "summer4_jit": lambda: bj(v_s4(db)),
        },
    }
    res = {}
    for kind, group in fns.items():
        res[kind] = {}
        for lib, fn in group.items():
            r = stats(fn, repeats, warm)
            res[kind][lib] = r
            print(f"{label:14s} {kind:6s} {lib:16s} median {r['median'] * 1e3:9.3f} ms "
                  f"(min {r['min'] * 1e3:.3f}, max {r['max'] * 1e3:.3f})", flush=True)
    return res


def slope(xs, ys):
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def svg_plot(models, path):
    """Log-log SVG: ms per gradient (median) against state count, one line per library."""
    series = {"summer4rust native": "rust_native", "summer4rust bridge": "rust_bridge_jit", "summer4": "summer4_jit"}
    colors = {"summer4rust native": "#1b7837", "summer4rust bridge": "#2166ac", "summer4": "#b2182b"}
    pts = {k: [(m["states"], m["results"]["grad"][lib]["median"] * 1e3) for m in models if m["label"] != "P9-smooth-16"]
           for k, lib in series.items()}
    allx = [x for v in pts.values() for x, _ in v]
    ally = [y for v in pts.values() for _, y in v]
    x0, x1 = math.log10(min(allx)) - 0.1, math.log10(max(allx)) + 0.1
    y0, y1 = math.floor(math.log10(min(ally)) - 0.1), math.ceil(math.log10(max(ally)) + 0.05)
    W, H, L, R, T, B = 640, 420, 70, 170, 20, 50

    def px(x):
        return L + (math.log10(x) - x0) / (x1 - x0) * (W - L - R)

    def py(y):
        return H - B - (math.log10(y) - y0) / (y1 - y0) * (H - T - B)

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<rect x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" fill="none" stroke="#888"/>']
    for e in range(y0, y1 + 1):
        y = py(10.0 ** e)
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" stroke="#ddd"/>'
                 f'<text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end">{10.0 ** e:g}</text>')
    for s in sorted(set(allx)):
        x = px(s)
        o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{H - B}" stroke="#eee"/>'
                 f'<text x="{x:.1f}" y="{H - B + 16}" text-anchor="middle">{s}</text>')
    o.append(f'<text x="{(L + W - R) / 2}" y="{H - 10}" text-anchor="middle">state count (compartments)</text>')
    o.append(f'<text transform="translate(16,{(T + H - B) / 2}) rotate(-90)" text-anchor="middle">ms per gradient (median)</text>')
    for i, (name, v) in enumerate(pts.items()):
        c = colors[name]
        o.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" points="'
                 + " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in v) + '"/>')
        for x, y in v:
            o.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="3.5" fill="{c}"/>')
        ly = T + 20 + 20 * i
        o.append(f'<line x1="{W - R + 10}" x2="{W - R + 34}" y1="{ly}" y2="{ly}" stroke="{c}" stroke-width="2"/>'
                 f'<text x="{W - R + 40}" y="{ly + 4}">{name}</text>')
    o.append("</svg>")
    path.write_text("\n".join(o) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--smoke", action="store_true", default=bool(os.environ.get("P9_BENCH_SMOKE")))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--plot", type=Path, default=None)
    a = ap.parse_args()
    if a.smoke:
        a.repeats, a.warm = 3, 1
    out = a.out or HERE / ("results-p9-smoke.json" if a.smoke else "results-p9.json")
    plot = a.plot or (Path(tempfile.gettempdir()) / "p9-scaling-smoke.svg" if a.smoke
                      else ROOT / "docs/results/p9-scaling.svg")

    sm = smooth_module()
    models = []
    for label, states, builder, theta, sites in cases():
        print(f"== {label} ({states} states)", flush=True)
        res = time_model(label, builder(s4, sm), builder(summer4, sm), theta, sites, a.repeats, a.warm)
        models.append({"label": label, "states": states, "results": res})

    fit = [m for m in models if m["label"] == "P7" or m["label"].startswith("P9-linear")]
    slopes = {lib: slope([m["states"] for m in fit], [m["results"]["grad"][lib]["median"] for m in fit])
              for lib in ("rust_native", "rust_bridge_jit", "summer4_jit")}

    def ratio(m, kind, num, den):
        return m["results"][kind][num]["median"] / m["results"][kind][den]["median"]

    speed = {m["label"]: {
        "grad_native_vs_summer4": ratio(m, "grad", "summer4_jit", "rust_native"),
        "grad_bridge_vs_summer4": ratio(m, "grad", "summer4_jit", "rust_bridge_jit"),
        "vmap4_bridge_vs_summer4": ratio(m, "vmap4", "summer4_jit", "rust_bridge_jit"),
    } for m in models}
    result = {"settings": {"repeats": a.repeats, "warmup_calls": a.warm, "batch": BATCH, "smoke": a.smoke,
                           "point": "L5 truth (P7: contact_rate 0.5)", "slope_fit": [m["label"] for m in fit]},
              "models": models, "log_log_slope": slopes, "speedup": speed}
    out.write_text(json.dumps(result, indent=1) + "\n")
    svg_plot(models, plot)
    print("slopes", {k: round(v, 3) for k, v in slopes.items()})
    print("wrote", out, plot)


if __name__ == "__main__":
    main()
