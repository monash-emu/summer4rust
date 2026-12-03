"""The P9 model (SEIR x age(16), heterogeneous mixing, random-walk transmission rate).

Written in summer4's spelling and taking the package as an argument (`summer4` or, later,
`summer4rust`), so one definition serves the exporter, the Python tests and the benchmarks.
Specification: ``docs/specs/p9-age16-random-walk.md`` section 1. Pure numpy at import; JAX only
inside the smooth branch for summer4.
"""

from __future__ import annotations

import importlib
import math

import numpy as np

# ------------------------------------------------------------------------------ constants

T0, T1, DT = 0.0, 210.0, 1.0
N_AGE = 16
POP_16 = (
    62000, 64000, 63000, 61000, 66000, 72000, 74000, 71000,
    66000, 65000, 64000, 62000, 58000, 52000, 44000, 56000,
)  # fmt: skip
SEED_TOTAL = 10.0
INCUBATION_RATE = 1.0 / 3.0
RECOVERY_RATE = 1.0 / 5.0
AGEING_RATE = 1.0 / (5.0 * 365.25)
SUSC_OLD = 1.25
N_KNOTS = 16
KNOT_TIMES = tuple(14.0 * k for k in range(N_KNOTS))
OBS_TIMES = tuple(7.0 * w for w in range(1, 31))
GROUP_NAMES = ("0_19", "20_59", "60p")
INFECTIOUS_PERIOD = 5.0
R0_TRUE = 2.0
SIGMA_TRUE = 0.2
Z_TRUE = (0.5, 0.25, -0.5, -1.25, -1.25, -0.75, 0.0, 0.5, 0.75, 0.5, 0.25, 0.0, -0.25, -0.25, 0.0)
RHO_TRUE, PHI_TRUE, SUSC_YOUNG_TRUE = 0.4, 20.0, 0.6
DATA_SEED = 9
C_BG, C_DIAG, C_PC, C_SCHOOL = 0.4, 2.0, 0.6, 3.0
RUN_KWARGS = dict(t0=T0, t1=T1, dt=DT)
OBS_GAMMA_SHAPE = 20.0


# ------------------------------------------------------------------------------ generators


def lower_ages(n_age: int = N_AGE) -> np.ndarray:
    w = 80 // n_age
    return np.asarray([i * w for i in range(n_age)], dtype=np.float64)


def age_traits(n_age: int = N_AGE) -> tuple[str, ...]:
    return tuple(f"a{int(x):02d}" for x in lower_ages(n_age))


def population(n_age: int = N_AGE) -> np.ndarray:
    n = np.asarray(POP_16, dtype=np.float64)
    return n.reshape(n_age, 16 // n_age).sum(axis=1)


def groups(n_age: int = N_AGE) -> dict[str, tuple[str, ...]]:
    lo, tr = lower_ages(n_age), age_traits(n_age)
    return {
        "0_19": tuple(t for t, a in zip(tr, lo) if a < 20),
        "20_59": tuple(t for t, a in zip(tr, lo) if 20 <= a < 60),
        "60p": tuple(t for t, a in zip(tr, lo) if a >= 60),
    }


def seed_bands(n_age: int = N_AGE) -> dict[str, float]:
    lo, tr = lower_ages(n_age), age_traits(n_age)
    sel = [t for t, a in zip(tr, lo) if 20 <= a < 45]
    return {t: SEED_TOTAL / len(sel) for t in sel}


def contact_matrix(n_age: int = N_AGE) -> np.ndarray:
    """Reciprocal POLYMOD-shaped matrix, population-weighted mean contacts = 1 (spec 1.3)."""
    n = population(n_age)
    w = 80.0 / n_age
    m = lower_ages(n_age) + w / 2.0
    d = m[:, None] - m[None, :]

    def g(x):
        return np.exp(-(x * x) / 50.0)

    school = ((m >= 5.0) & (m < 20.0)).astype(np.float64)
    k = (
        C_BG
        + C_DIAG * g(d)
        + C_PC * (g(d - 30.0) + g(d + 30.0))
        + C_SCHOOL * g(d) * school[:, None] * school[None, :]
    )
    c = k * (n[None, :] / np.mean(n))
    s = np.sum(n * np.sum(c, axis=1)) / np.sum(n)
    return c / s


def beta0_for_r0(r0: float, n_age: int = N_AGE, susc_young: float = SUSC_YOUNG_TRUE) -> float:
    n, c, lo = population(n_age), contact_matrix(n_age), lower_ages(n_age)
    sa = np.where(lo < 20, susc_young, np.where(lo >= 60, SUSC_OLD, 1.0))
    ngm = INFECTIOUS_PERIOD * sa[:, None] * c * n[:, None] / n[None, :]
    return float(r0 / np.max(np.real(np.linalg.eigvals(ngm))))


def site_names() -> list[str]:
    return ["beta0", "rw_sigma"] + [f"rw_z_{k:02d}" for k in range(1, N_KNOTS)] + [
        "rho", "susc_young", "nb_phi"
    ]


def true_params() -> dict[str, float]:
    p = {"beta0": beta0_for_r0(R0_TRUE), "rw_sigma": SIGMA_TRUE}
    p.update({f"rw_z_{k:02d}": float(Z_TRUE[k - 1]) for k in range(1, N_KNOTS)})
    p.update({"rho": RHO_TRUE, "susc_young": SUSC_YOUNG_TRUE, "nb_phi": PHI_TRUE})
    return p


def L5_POINTS() -> dict[str, dict[str, float]]:
    b0 = beta0_for_r0(R0_TRUE)
    truth = true_params()
    near = dict(truth)
    near.update(beta0=1.05 * b0, rw_sigma=0.25, rho=0.35, susc_young=0.7, nb_phi=15.0)
    for k in range(1, N_KNOTS):
        near[f"rw_z_{k:02d}"] = float(Z_TRUE[k - 1] + 0.3 * (-1.0) ** k)
    med = dict(truth)
    med.update(beta0=0.9 * b0, rw_sigma=0.2, rho=0.4, susc_young=0.75, nb_phi=20.0)
    for k in range(1, N_KNOTS):
        med[f"rw_z_{k:02d}"] = 0.0
    return {"truth": truth, "near": near, "prior_median": med}


def synth_data(expected: dict[str, np.ndarray], seed: int = DATA_SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    obs = {}
    for g in GROUP_NAMES:
        mu = np.asarray(expected[g], dtype=np.float64)
        obs[g] = rng.poisson(
            rng.gamma(shape=OBS_GAMMA_SHAPE, scale=mu / OBS_GAMMA_SHAPE)
        ).astype(np.float64)
    return obs


# ------------------------------------------------------------------------------ model


def knot_values(s4, array: bool = False) -> list:
    """``[0.0, x_1, ..., x_15]``; ``array=True`` reads one array site ``rw_z`` through ``Item``
    (summer4 only; the second spelling of spec 1.4)."""
    sigma, xs, acc = s4.Param("rw_sigma"), [0.0], None
    for k in range(1, N_KNOTS):
        z = s4.Item(s4.Param("rw_z"), k - 1) if array else s4.Param(f"rw_z_{k:02d}")
        acc = z if acc is None else acc + z
        xs.append(sigma * acc)
    return xs


def beta_expr(s4, variant: str, smooth_mod=None, array: bool = False):
    xs = knot_values(s4, array)
    if variant == "linear":
        tv = getattr(s4, "timevarying", None) or importlib.import_module(s4.__name__ + ".timevarying")
        xt = tv.linear(s4.Time(), KNOT_TIMES, xs)
    elif s4.__name__ == "summer4":
        import jax.numpy as jnp

        H = smooth_mod.Hermite(order=2, derivs=smooth_mod.centred)
        kt = jnp.asarray(KNOT_TIMES)
        xt = s4.defer(
            lambda t, *v: H(t, kt, jnp.stack([jnp.asarray(u, float) for u in v])),
            name="p9_smooth_x",
        )(s4.Time(), *xs)
    else:
        xt = s4.Hermite(2, "centred")(s4.Time(), list(KNOT_TIMES), xs)
    return s4.Param("beta0") * s4.exp(xt)


def build_model(s4, variant: str = "linear", n_age: int = N_AGE, smooth_mod=None, array=False):
    epi = importlib.import_module(s4.__name__ + ".epi")
    traits, n = age_traits(n_age), population(n_age)
    state = s4.Property("state", ("S", "E", "I", "R"))
    age = s4.Property("age", traits)
    m = s4.FlowModel(s4.PropertyMap.from_property(state).stratify(age))
    g = groups(n_age)
    foi = epi.ForceOfInfection(
        "foi",
        infectious=state["I"],
        group_by=age,
        mixing=epi.MixingMatrix(age, contact_matrix(n_age), normalize="none"),
        contact_rate=beta_expr(s4, variant, smooth_mod, array),
    )
    m.add_flow(
        s4.TransitionFlow(
            "infection", state["S"], state["E"], foi,
            adjust=[
                s4.Multiply(s4.Param("susc_young"), where=age.isin(g["0_19"])),
                s4.Multiply(SUSC_OLD, where=age.isin(g["60p"])),
            ],
        )
    )
    m.add_flow(s4.TransitionFlow("onset", state["E"], state["I"], INCUBATION_RATE))
    m.add_flow(s4.TransitionFlow("recovery", state["I"], state["R"], RECOVERY_RATE))
    m.add_flow(
        s4.TransitionFlow(
            "ageing", age.present(), age.present(), 1.0,
            pairing=s4.TraitChain(
                age, tuple(zip(traits[:-1], traits[1:])), rates=(AGEING_RATE,) * (n_age - 1)
            ),
        )
    )
    seeds = seed_bands(n_age)
    init = {}
    for t, nt in zip(traits, n):
        init[state["S"] & age[t]] = float(nt - seeds.get(t, 0.0))
    for t, v in seeds.items():
        init[state["I"] & age[t]] = float(v)
    m.set_initial_population(init)
    return m


def output_set(s4, pmap=None, n_age: int = N_AGE):
    age = s4.Property("age", age_traits(n_age))
    out = s4.OutputSet()
    out["onset"] = s4.FlowMass("onset")
    for gname, names in groups(n_age).items():
        daily = out.ref("onset").select(s4.Dest(age.isin(names))).sum_by()
        # rho is applied before the rolling sum (linear, so the same values): summer4 v0.3.0a6 gives
        # a NaN gradient w.r.t. a Param multiplied after rolling (NaN warm-up rows x zero cotangent).
        out[f"cases_{gname}"] = (daily.integrate_intervals() * s4.Param("rho")).rolling(7, how="sum")
    return out


def save_plan(s4, outputs, variant: str, smooth_mod=None, array: bool = False):
    return outputs.plan(
        s4.SavePlan(
            requests={
                "compartments": s4.SaveRequest(s4.Compartments()),
                "beta_t": s4.SaveRequest(s4.SavedExpr(beta_expr(s4, variant, smooth_mod, array))),
            }
        )
    )


def priors(s4, array: bool = False) -> list:
    epi = importlib.import_module(s4.__name__ + ".epi")
    b0 = beta0_for_r0(R0_TRUE)
    out = [
        epi.LogNormal("beta0", math.log(b0), 0.5),
        epi.TruncatedNormal("rw_sigma", 0.0, 0.3, low=0.0),
    ]
    if array:
        import numpyro.distributions as dist
        from summer4.epi.calibration import NumpyroPrior

        out.append(NumpyroPrior("rw_z", dist.Normal(0.0, 1.0).expand([N_KNOTS - 1]).to_event(1)))
    else:
        out += [epi.NormalPrior(f"rw_z_{k:02d}", 0.0, 1.0) for k in range(1, N_KNOTS)]
    out += [
        epi.Beta("rho", 4.0, 6.0),
        epi.LogNormal("susc_young", math.log(0.75), 0.3),
    ]
    return out


def targets(s4, obs: dict[str, np.ndarray]):
    epi = importlib.import_module(s4.__name__ + ".epi")
    phi = epi.LogNormal("nb_phi", math.log(PHI_TRUE), 0.75)
    ts = np.asarray(OBS_TIMES, dtype=np.float64)
    return s4.TargetSet(
        tuple(
            s4.Target(
                key=f"cases_{g}", times=ts, values=np.asarray(obs[g]),
                likelihood=epi.NegativeBinomial(phi, "sum"),
            )
            for g in GROUP_NAMES
        )
    )


def bayesian_model(s4, cm, obs, *, outputs=None, run_extra=None, array=False, n_age=N_AGE, **kw):
    epi = importlib.import_module(s4.__name__ + ".epi")
    return epi.BayesianModel(
        cm, {}, priors(s4, array), targets(s4, obs),
        outputs=outputs if outputs is not None else output_set(s4, None, n_age),
        run_kwargs={**RUN_KWARGS, **(run_extra or {})}, **kw,
    )
