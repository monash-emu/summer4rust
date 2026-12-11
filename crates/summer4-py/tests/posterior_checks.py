"""Shared posterior checks for the numpyro and native NUTS tests (cards Y5, Y9, N4).

``site_stats`` takes by-chain arrays of shape ``(chains, draws)`` per site, so numpyro's
``get_samples(group_by_chain=True)`` and ``NutsResult.draws`` both feed it. The ``check_*``
functions print the comparison table against summer4's reference JSON and return the list of
failed checks (empty when all pass).
"""

from __future__ import annotations

import numpy as np
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin


def site_stats(by_chain, sites):
    out = {}
    for name in sites:
        x = np.asarray(by_chain[name], dtype=np.float64)
        flat = x.reshape(-1)
        ess = float(effective_sample_size(x))
        sd = float(flat.std(ddof=1))
        out[name] = dict(
            mean=float(flat.mean()), sd=sd, ess=ess, mcse=sd / np.sqrt(ess),
            rhat=float(split_gelman_rubin(x)),
        )
    return out


def check_p9_sites(stats, ref, sites, truth_sites):
    """P9 table and checks: mean within 4*hypot(mcse), sd ratio, r_hat < 1.02, ESS > 200, truth."""
    failures: list[str] = []

    def check(ok, msg):
        if not ok:
            failures.append(msg)

    print(f"{'site':11s} {'mean rs':>9s} {'mean s4':>9s} {'|d|':>8s} {'bound':>8s} {'sd rs':>8s} "
          f"{'sd s4':>8s} {'ratio':>6s} {'sdbnd':>6s} {'rhat rs':>7s} {'rhat s4':>7s} {'ess rs':>6s} "
          f"{'ess s4':>6s}")
    for name in sites:
        r, s = stats[name], ref["sites"][name]
        bound = 4.0 * np.hypot(r["mcse"], s["mcse_mean"])
        diff = abs(r["mean"] - s["mean"])
        ratio = r["sd"] / s["sd"]
        sd_bound = max(0.15, 4.0 * np.sqrt(0.5 / r["ess"] + 0.5 / s["ess"]))
        print(f"{name:11s} {r['mean']:9.5f} {s['mean']:9.5f} {diff:8.1e} {bound:8.1e} "
              f"{r['sd']:8.5f} {s['sd']:8.5f} {ratio:6.3f} {1 + sd_bound:6.3f} "
              f"{r['rhat']:7.4f} {s['r_hat']:7.4f} {r['ess']:6.0f} {s['ess']:6.0f}")
        check(diff <= bound, f"{name}: mean differs by {diff:.3e} > {bound:.3e}")
        check(abs(ratio - 1.0) <= sd_bound, f"{name}: sd ratio {ratio:.3f} (bound {sd_bound:.3f})")
        check(r["rhat"] < 1.02, f"{name}: r_hat {r['rhat']:.4f}")
        check(r["ess"] > 200, f"{name}: ESS {r['ess']:.0f}")
        if name in truth_sites:
            z = abs(r["mean"] - ref["true_params"][name]) / r["sd"]
            print(f"  truth {ref['true_params'][name]:.5f} is {z:.2f} posterior sds from the mean")
            check(z <= 4.0, f"{name}: truth {z:.2f} sds away")
    return failures


def check_p7_sites(stats, ref):
    """P7 table and checks: mean, sd ratio within 0.15, r_hat < 1.01, ESS > 400, truth."""
    failures: list[str] = []

    def check(ok, msg):
        if not ok:
            failures.append(msg)

    print(f"{'site':14s} {'mean rs':>10s} {'mean s4':>10s} {'|d|':>9s} {'bound':>9s} "
          f"{'sd rs':>9s} {'sd s4':>9s} {'sd ratio':>8s} {'rhat':>6s} {'ess':>6s}")
    for name, s4ref in ref["sites"].items():
        r = stats[name]
        bound = 4.0 * np.hypot(r["mcse"], s4ref["mcse_mean"])
        diff = abs(r["mean"] - s4ref["mean"])
        ratio = r["sd"] / s4ref["sd"]
        print(f"{name:14s} {r['mean']:10.6f} {s4ref['mean']:10.6f} {diff:9.2e} {bound:9.2e} "
              f"{r['sd']:9.6f} {s4ref['sd']:9.6f} {ratio:8.3f} {r['rhat']:6.4f} {r['ess']:6.0f}")
        check(diff <= bound, f"{name}: mean differs by {diff:.3e} > {bound:.3e}")
        check(abs(ratio - 1.0) <= 0.15, f"{name}: sd ratio {ratio:.3f}")
        check(r["rhat"] < 1.01, f"{name}: r_hat {r['rhat']:.4f}")
        check(r["ess"] > 400, f"{name}: ESS {r['ess']:.0f}")
        if name in ref["true_params"]:
            z = abs(r["mean"] - ref["true_params"][name]) / r["sd"]
            print(f"{name}: truth {ref['true_params'][name]} is {z:.2f} posterior sds from the mean")
            check(z <= 4.0, f"{name}: truth {z:.2f} sds away")
    return failures


def native_settings_failures(res, ref_settings):
    """Counts of a native run must equal the reference JSON's recorded settings (when recorded)."""
    run = res.settings
    out = []
    for k in ("num_warmup", "num_samples", "num_chains", "max_tree_depth", "target_accept_prob"):
        if k in ref_settings and ref_settings[k] != run[k]:
            out.append(f"setting {k}: run {run[k]}, reference {ref_settings[k]}")
    return out


def native_report(res, sites, stats):
    """Print the native run's cost and sampler diagnostics; return a dict of the key numbers.

    Depth hits: ``tree_depth >= max_tree_depth``. Mean steps: mean ``num_steps`` (sampling draws).
    """
    st = res.settings
    div = np.asarray(res.stats["diverging"])
    depth = np.asarray(res.stats["tree_depth"])
    steps = np.asarray(res.stats["num_steps"], dtype=np.float64)
    hits = (depth >= st["max_tree_depth"]).sum(axis=1)
    ess = np.array([stats[n]["ess"] for n in sites])
    wall = float(res.wall_seconds)
    grads = np.asarray(res.gradient_evals)
    print("divergences per chain:", div.sum(axis=1).tolist())
    print("max-depth hits per chain (tree_depth >= max_tree_depth):", hits.tolist())
    print(f"mean num_steps {steps.mean():.1f}")
    print(f"wall_seconds {wall:.1f}; gradient evaluations per chain {grads.reshape(-1).tolist()}")
    print(f"min ESS {ess.min():.0f}; min ESS/s {ess.min() / wall:.3f}")
    return dict(div=int(div.sum()), n_draws=int(div.size), depth_hits=int(hits.sum()),
                mean_steps=float(steps.mean()), wall=wall, min_ess=float(ess.min()))
