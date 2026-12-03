# Spec: P9, SEIR × age(16) with heterogeneous mixing and a random-walk transmission rate

Status: implementation spec, 2026-12-04. Branch `phase2/p9-age16`. A new scale case after the MVP
(P1–P7 equivalent under decision 0005, numpyro calibrates P7 through Rust).

Sources:
- summer4 v0.3.0a6 (commit `95b4015`, the parity pin, decision D8). Every summer4 feature below is
  cited as `file:line` under `src/summer4/`.
- summer4's smooth-interpolator design note, branch `docs/smooth-interpolators` at `fab4fa8`:
  `futureplans/smooth-interpolators.md` ("note") and its plain-JAX module
  `futureplans/smooth-interpolators/smooth.py` ("ref"), the module card H1 used.
- Decisions 0003 (no Python inside a model), 0004 (smooth first, Hermite), 0005 (equivalence).

Two variants share everything except how `x(t)` is interpolated:

| Variant | `x(t)` between knots | Runs in | Reference |
|---|---|---|---|
| **P9-linear** (case `P9_linear`) | linear, `timevarying.linear` | summer4 and summer4rust | summer4 itself |
| **P9-smooth** (case `P9_smooth`) | Hermite order 2, rule `centred` | summer4rust natively; summer4 through `defer` of ref's `Hermite` | summer4 + ref `smooth.py` (§2.3) |

---

## 1. The model

### 1.1 Constants (module `tools/p9_model.py`, §1.6)

| Name | Value | Note |
|---|---|---|
| `T0, T1, DT` | `0.0, 210.0, 1.0` | days; 30 weeks; `dt` is the first step and the save-grid spacing |
| `N_AGE` | 16 | five-year bands; the generators take `n_age ∈ {4, 8, 16}` (bench only, §4.3) |
| `AGE_TRAITS` | `a00, a05, …, a70, a75` (`f"a{5*i:02d}"`) | for `n_age` bands of width `w = 80 / n_age`: `f"a{int(i*w):02d}"`; the last band is open (75+) |
| `POP_16` | `62000, 64000, 63000, 61000, 66000, 72000, 74000, 71000, 66000, 65000, 64000, 62000, 58000, 52000, 44000, 56000` | sum 1,000,000; coarser bands sum consecutive entries |
| `SEED_TOTAL` | 10.0 | initially infectious, split equally over the bands whose lower age is in [20, 45): 2.0 each in `a20 … a40` |
| `INCUBATION_RATE` | `1.0 / 3.0` | E → I, per day |
| `RECOVERY_RATE` | `1.0 / 5.0` | I → R, per day; infectious period `D = 5` |
| `AGEING_RATE` | `1.0 / (5.0 * 365.25)` | per day, every link of the chain |
| `SUSC_OLD` | 1.25 | fixed relative susceptibility of bands with lower age ≥ 60 |
| `N_KNOTS`, `KNOT_TIMES` | 16, `(0, 14, 28, …, 210)` | `14.0 * k`, `k = 0..15`; all on the daily grid |
| `OBS_TIMES` | `(7, 14, …, 210)` | `7.0 * w`, `w = 1..30` |
| `GROUPS` | `"0_19"`: lower < 20; `"20_59"`: 20 ≤ lower < 60; `"60p"`: lower ≥ 60 | in this order everywhere |
| `R0_TRUE` | 2.0 | defines `BETA0_TRUE` (§1.3) |
| `SIGMA_TRUE` | 0.2 | |
| `Z_TRUE` | `0.5, 0.25, -0.5, -1.25, -1.25, -0.75, 0.0, 0.5, 0.75, 0.5, 0.25, 0.0, -0.25, -0.25, 0.0` | `x = 0.2·cumsum(z)`: rise to 0.15 by day 28, dip to −0.6 by day 84–98, partial rebound to −0.3 |
| `RHO_TRUE, PHI_TRUE, SUSC_YOUNG_TRUE` | 0.4, 20.0, 0.6 | reporting fraction, NB2 concentration, susceptibility of bands with lower age < 20 |
| `DATA_SEED` | 9 | `np.random.default_rng(9)` |

Ageing is kept. Over 210 days it moves 11% of each band up one band (and empties 11% of `a00`,
since there are no births), which matters for the population structure; for transmission it is
negligible (under 0.3% of infectious people age before recovering). It stays because it is the
model's only TraitChain (15 links × 4 states = 60 edges) and costs nothing. Open question Q1.

### 1.2 Structure

`state = Property("state", ("S", "E", "I", "R"))`, `age = Property("age", AGE_TRAITS)`,
`pmap = PropertyMap.from_property(state).stratify(age)`: 64 compartments in summer4's row order.

| Flow | Kind | From → to | Rate | Adjustments | Edges |
|---|---|---|---|---|---|
| `infection` | Transition | `S` → `E` | `ForceOfInfection("foi", infectious=state["I"], group_by=age, mixing=MixingMatrix(age, C, normalize="none"), contact_rate=beta(t))` | `Multiply(Param("susc_young"), where=age.isin(young))`, `Multiply(1.25, where=age.isin(old))` | 16 |
| `onset` | Transition | `E` → `I` | `1/3` | | 16 |
| `recovery` | Transition | `I` → `R` | `1/5` | | 16 |
| `ageing` | Transition | `age.present()` → `age.present()` | `1.0` | `pairing=TraitChain(age, consecutive pairs, rates=(AGEING_RATE,)*(n_age-1))` | 60 |

Force of infection (summer4 `epi/infection.py:481-498`): per band `g`,
`FOI_g = beta(t) · Σ_h C[g,h] · I_h / N_h`, then the adjustments multiply the `S → E` edges by
`susc_young` (bands under 20) or 1.25 (bands 60+).

Initial population: `{state["S"] & age[t]: N_t − seed_t for every t} ∪ {state["I"] & age[t]: seed_t
for the seed bands}` (21 entries; E and R start at 0).

### 1.3 Contact matrix (generator `contact_matrix(n_age)`)

Deterministic, POLYMOD-shaped, reciprocal by construction. With band midpoints
`m_a = lower_a + w/2` (75+: 77.5) and `Δ = m_a − m_b` in years, `g(d) = exp(−d² / 50)` (a Gaussian
of sd 5 years):

```
K[a,b] = C_BG + C_DIAG·g(Δ) + C_PC·(g(Δ − 30) + g(Δ + 30)) + C_SCHOOL·g(Δ)·[5 ≤ m_a < 20]·[5 ≤ m_b < 20]
C_BG = 0.4, C_DIAG = 2.0, C_PC = 0.6, C_SCHOOL = 3.0       (background, same age, parent-child, school)
C[a,b] = K[a,b] · N_b / mean(N)                             (contacts of one person in a with people in b)
s = Σ_a N_a Σ_b C[a,b] / Σ_a N_a ;  C = C / s               (population-weighted mean contacts = 1)
```

`C[a,b]·N_a = K[a,b]·N_a·N_b / (mean(N)·s)` is symmetric, so `MixingMatrix.validate(C, N)`
(`epi/mixing.py:140-164`) passes. Evaluate in exactly this order (the Python and Rust ports must
agree to 4 ulp; numpy's pairwise sum makes bit equality accidental). `normalize="none"`: row
sums carry the age heterogeneity in contact intensity. Open question Q2.

`beta0_for_r0(r0, n_age, susc_young)`: next-generation matrix
`NGM[a,b] = D · s_a · C[a,b] · N_a / N_b` with `s_a` = `susc_young`, 1 or 1.25, `D = 5`;
`beta0 = r0 / max(real(eigvals(NGM)))` (`numpy.linalg.eigvals`). `BETA0_TRUE =
beta0_for_r0(2.0, 16, 0.6)`, a Python float written to `meta.json` (Rust tests read it from there).

### 1.4 The random process

Non-centred Gaussian random walk at the 16 knots, anchored at `x_0 = 0` (so `beta0` is the level):

```
acc_1 = z_01 ;  acc_k = acc_{k-1} + z_k          (k = 2..15, left to right)
x_0 = 0.0 ;     x_k = rw_sigma * acc_k            (k = 1..15)
beta(t) = beta0 * exp(xhat(t))                     xhat: linear (P9-linear) or Hermite(2, centred) (P9-smooth)
```

| Choice | Why |
|---|---|
| K = 16 knots, 14-day spacing | within 10–20; every segment holds two weekly observations per age group; knots fall on the daily save grid, so the truth solver (step_ts = save times) steps onto every kink |
| Scalar parameters `rw_z_01 … rw_z_15` in **both** libraries (the reference spelling) | summer4's `Interp` takes a tuple of scalar rate expressions (`flows/rates.py:186-209`, `timevarying.py:45-65`); each `x_k` is a run-stage `BinOp`, stacked and hoisted once per run (`flows/stages.py:144-157`, `flows/compiled.py:426-443`). It works in summer4rust today (`linear`, `Hermite::call`). Every site is a scalar, so posterior comparisons are per site |
| One array parameter `rw_z` (shape `[15]`) as a second spelling | summer4: `Item(Param("rw_z"), j)` (`flows/rates.py:262-272`, evaluated `flows/compiled.py:376-380`) inside the same sums. summer4rust has no `Item` (gap G1). Checked as an *equality* of the two spellings, not as a separate reference (§2.2 X3a, §5 G1) |
| P9-smooth: order 2, `centred` | `flat` pauses at every knot, "a hidden prior when knots are dense (random walks)" (note `smooth-interpolators.md:64-65`); centred order 2 mixed (note `:160-164`) and is C², which 0004 wants for smooth Hessians. Its overshoot is harmless on the log scale |
| No `jump_ts` | parity runs keep summer4's behaviour (0004, D14). The linear variant's 14 interior kinks cost rejected steps in both |

### 1.5 Solver, saves, outputs, targets, likelihood, priors

- **Solver:** summer4's default: Tsit5 + `PIDController(rtol=1e-6, atol=1e-9)`, `dt0 = dt = 1`,
  `max_steps = max(4096, ceil(210 / 1) · 64) = 13440` (`solvers/base.py:19-25`,
  `solvers/resolve.py:26-31`). `run_kwargs = dict(t0=0.0, t1=210.0, dt=1.0)`.
- **Outputs** (`OutputSet`):

  ```
  out["onset"] = FlowMass("onset")                                            # 16 edges, people/day
  for g in GROUPS:
      daily = out.ref("onset").select(Dest(age.isin(GROUPS[g]))).sum_by()     # people/day at saves
      out[f"cases_{g}"] = daily.integrate_intervals().rolling(7, how="sum") * Param("rho")
  ```

  `cases_g(t)` = `rho` × the trapezoid integral of onsets over `(t − 7, t]` on the daily grid
  (`results/output.py:792-` integrate_intervals, `:651-667` rolling, `time.py:29-37` `"sum"`;
  rows 1–6 are NaN and never read). `outputs.ref(...) * Param(...)` is summer4's documented form
  (`results/outputset.py:398`); `select(Dest(...))` is what `OutputSet.flow` builds
  (`results/outputset.py:585-595`). Naming the leaf `onset` fixes the save key.
- **Save plan of the exported run:** `out.plan(SavePlan(requests={"compartments":
  SaveRequest(Compartments()), "beta_t": SaveRequest(SavedExpr(beta))}))`, 211 daily saves.
  `SavedExpr` (`results/plan.py:166-191`) saves `beta(t)` itself, so the interpolant is compared
  at L3 without touching state.
- **Targets:** three, one per group: `Target(key=f"cases_{g}", times=OBS_TIMES, values=obs[g],
  likelihood=NegativeBinomial(phi, "sum"))`, all with **the same** prior object
  `phi = LogNormal("nb_phi", log(20), 0.75)` (summer4 dedupes nested scale sites by object,
  `epi/calibration/model.py:75-97`). summer4 targets are 1-D series (`results/targets.py:143-151`),
  hence one target per group. NB2: `epi/calibration/likelihoods.py:159-184`.
- **Why by broad age group, not total:** the same solves, a much better-identified `susc_young`,
  and it exercises grouped flow outputs, `select(Dest(...))` and three targets sharing a scale
  site in both bridges. Three groups, not 16: weekly counts per five-year band would be small and
  noisy at the epidemic's start and end.
- **Data:** `expected[g] = cases_g` at `OBS_TIMES` from summer4 P9-linear at `true_params()` with
  the default solver (as P7 did). Then, in group order:

  ```
  rng = np.random.default_rng(9)
  for g in GROUPS: obs[g] = rng.poisson(rng.gamma(shape=20.0, scale=expected[g] / 20.0)).astype(float)
  ```

  (NB2 as a gamma–Poisson mixture: mean `mu`, concentration 20.) The exporter asserts the epidemic
  is plausible: final `R_total / N` in [0.2, 0.9] and `max_w expected[g] ≥ 200` for every group;
  on failure X3a may change `R0_TRUE` only, and records it.
- **Priors and sites** (`BayesianModel.prior_names()` order: priors, then the nested scale; both
  libraries order sites the same way):

  | # | Site | Prior (both libraries' `epi` names) | Truth | Unconstrained transform (numpyro) |
  |---|---|---|---|---|
  | 1 | `beta0` | `LogNormal("beta0", log(BETA0_TRUE), 0.5)` | `BETA0_TRUE` | log |
  | 2 | `rw_sigma` | `TruncatedNormal("rw_sigma", 0.0, 0.3, low=0.0)` | 0.2 | log |
  | 3–17 | `rw_z_01 … rw_z_15` | `NormalPrior(name, 0.0, 1.0)` | `Z_TRUE` | identity |
  | 18 | `rho` | `Beta("rho", 4.0, 6.0)` | 0.4 | logit |
  | 19 | `susc_young` | `LogNormal("susc_young", log(0.75), 0.3)` | 0.6 | log |
  | 20 | `nb_phi` | `LogNormal("nb_phi", log(20.0), 0.75)` (nested in the targets only) | 20.0 | log |

  20 sites, all scalars, all near-Gaussian after numpyro's transforms: the parameterisation is
  already dense-mass friendly (non-centred walk, no bounded raw sites). `fixed_params = {}`.
  summer4: `epi/calibration/priors.py:116-260`, `NormalPrior` alias `epi/calibration/__init__.py:28`.
- **Failure rule:** a failed solve scores `-1e30` in both (`epi/calibration/model.py:280-283`;
  summer4rust `calibration.py` `_FAILURE`).
- **Sizes:** 64 states, 108 edges, 20 model parameters, 90 observations.

### 1.6 Code sketches

One Python module, `tools/p9_model.py`, written in summer4's spelling and taking the package as
an argument (the pattern of `crates/summer4-py/tests/models.py`), serves the exporter (summer4)
and the Python tests and benchmarks (summer4rust). Pure numpy at import; JAX only inside the
smooth branch for summer4.

```python
# tools/p9_model.py  (signatures; bodies as §1.1-1.5)
def age_traits(n_age: int = 16) -> tuple[str, ...]
def lower_ages(n_age: int = 16) -> np.ndarray
def population(n_age: int = 16) -> np.ndarray                    # (n_age,)
def contact_matrix(n_age: int = 16) -> np.ndarray                # (n_age, n_age), §1.3
def beta0_for_r0(r0: float, n_age: int = 16, susc_young: float = SUSC_YOUNG_TRUE) -> float
def groups(n_age: int = 16) -> dict[str, tuple[str, ...]]        # GROUPS -> trait names
def true_params() -> dict[str, float]                            # the 20 sites at truth
def L5_POINTS() -> dict[str, dict[str, float]]                   # §2.2
def knot_values(s4) -> list                                      # [0.0, x_1, ..., x_15]
def beta_expr(s4, variant: str, smooth_mod=None)                 # "linear" | "smooth"
def build_model(s4, variant="linear", n_age=16, smooth_mod=None) # FlowModel with initial population
def output_set(s4, pmap, n_age=16)
def priors(s4) -> list                                           # sites 1-19, in order
def targets(s4, obs: dict[str, np.ndarray]) -> "TargetSet"       # carries site 20
def bayesian_model(s4, cm, obs, **bm_kwargs)                     # run_kwargs = RUN_KWARGS
def synth_data(expected: dict[str, np.ndarray], seed=DATA_SEED) -> dict[str, np.ndarray]
```

Model build, the same text for both packages:

```python
def build_model(s4, variant="linear", n_age=16, smooth_mod=None):
    epi = importlib.import_module(s4.__name__ + ".epi")
    traits, n = age_traits(n_age), population(n_age)
    state = s4.Property("state", ("S", "E", "I", "R"))
    age = s4.Property("age", traits)
    m = s4.FlowModel(s4.PropertyMap.from_property(state).stratify(age))
    g = groups(n_age)
    foi = epi.ForceOfInfection(
        "foi", infectious=state["I"], group_by=age,
        mixing=epi.MixingMatrix(age, contact_matrix(n_age), normalize="none"),
        contact_rate=beta_expr(s4, variant, smooth_mod))
    m.add_flow(s4.TransitionFlow("infection", state["S"], state["E"], foi, adjust=[
        s4.Multiply(s4.Param("susc_young"), where=age.isin(g["0_19"])),
        s4.Multiply(SUSC_OLD, where=age.isin(g["60p"]))]))
    m.add_flow(s4.TransitionFlow("onset", state["E"], state["I"], INCUBATION_RATE))
    m.add_flow(s4.TransitionFlow("recovery", state["I"], state["R"], RECOVERY_RATE))
    m.add_flow(s4.TransitionFlow("ageing", age.present(), age.present(), 1.0,
        pairing=s4.TraitChain(age, tuple(zip(traits[:-1], traits[1:])),
                              rates=(AGEING_RATE,) * (n_age - 1))))
    m.set_initial_population({...})          # §1.2
    return m
```

`beta(t)`, where the libraries differ:

```python
def knot_values(s4):
    sigma, xs, acc = s4.Param("rw_sigma"), [0.0], None
    for k in range(1, N_KNOTS):
        z = s4.Param(f"rw_z_{k:02d}")
        acc = z if acc is None else acc + z
        xs.append(sigma * acc)
    return xs

def beta_expr(s4, variant, smooth_mod=None):
    xs = knot_values(s4)
    if variant == "linear":                                   # identical in both
        xt = s4.timevarying.linear(s4.Time(), KNOT_TIMES, xs)
    elif s4.__name__ == "summer4":                            # reference: ref's Hermite via defer
        import jax.numpy as jnp
        H, kt = smooth_mod.Hermite(order=2, derivs=smooth_mod.centred), jnp.asarray(KNOT_TIMES)
        xt = s4.defer(lambda t, *v: H(t, kt, jnp.stack([jnp.asarray(u, float) for u in v])),
                      name="p9_smooth_x")(s4.Time(), *xs)
    else:                                                     # summer4rust native (0004)
        xt = s4.Hermite(2, "centred")(s4.Time(), list(KNOT_TIMES), xs)
    return s4.Param("beta0") * s4.exp(xt)
```

Rust builder, new module `crates/summer4-parity/src/p9.rs` (summer4-parity does not depend on
summer4-outputs, so the `OutputSet` and targets live in `crates/summer4-outputs/tests/common/p9.rs`):

```rust
pub const N_KNOTS: usize = 16;
pub const KNOT_SPACING: f64 = 14.0;
pub enum BetaShape { Linear, Smooth }
pub fn age_traits(n_age: usize) -> Vec<String>;
pub fn population(n_age: usize) -> Vec<f64>;
pub fn contact_matrix(n_age: usize) -> Vec<f64>;            // row-major, §1.3, same op order
pub fn groups(n_age: usize) -> [(&'static str, Vec<String>); 3];
pub fn knot_values() -> Vec<Expr<Run>> {
    let sigma = param("rw_sigma");
    let mut xs = vec![constant(0.0)];
    let mut acc: Option<Expr<Run>> = None;
    for k in 1..N_KNOTS {
        let z = param(&format!("rw_z_{k:02}"));
        let a = match acc.take() { None => z, Some(a) => a + z };
        xs.push(&sigma * &a);
        acc = Some(a);
    }
    xs
}
pub fn beta(shape: BetaShape) -> Expr<Step> {
    let knots: Vec<Expr<Run>> = (0..N_KNOTS).map(|k| constant(KNOT_SPACING * k as f64)).collect();
    let xt = match shape {
        BetaShape::Linear => linear(time(), knots, knot_values()).unwrap(),
        BetaShape::Smooth => Hermite::new(2, rules::centred()).unwrap()
            .call(time(), knots, knot_values()).unwrap(),
    };
    param("beta0").up() * xt.exp()
}
pub fn p9(shape: BetaShape, n_age: usize) -> FlowModel;      // §1.2, as `models::mixing_model`:
//   MixingMatrix::from_array(age, NdArray::new(&[n, n], contact_matrix(n_age)), MixingNormalize::None, false)
//   ForceOfInfection::new("foi", sel(&state, "I"), FoiKind::Frequency, beta(shape).node().clone())
//     with group_by = Some(age), mixing = Some(..)
//   Adjustment::multiply(param("susc_young")).where_compartment(age.isin(&young)?)
//   Adjustment::multiply(1.25).where_compartment(age.isin(&old)?)
//   Pairing::Chain(TraitChain::new(age, pairs, Some(vec![ChainRate::Number(AGEING_RATE); n - 1])))
```

### 1.7 Where the APIs differ

| Place | summer4 v0.3.0a6 | summer4rust Python | summer4rust Rust |
|---|---|---|---|
| Smooth `xhat` | no Hermite on `main`; reference uses `defer` (`flows/rates.py:580-640`) around ref `Hermite` | `Hermite(2, "centred")(Time(), knots, xs)`; no `defer` (0003) | `Hermite::new(2, rules::centred())?.call(..)` |
| Knot derivatives | computed inside the deferred function at every step | hoisted `KnotDerivs` (run tape) | same |
| Array knot values | `Item(Param("rw_z"), j)` | none (G1); `Hermite(...)(t, knots, Param("x"))` takes one array param, which summer4 cannot | `Hermite::call_array` |
| Array parameter shapes | inferred at trace | declared: `compile(params={"rw_z": np.zeros(15)})` (N6) | `CompileOptions::param_shapes` |
| `MixingMatrix(age, C, normalize="none")` | static `ArrayConst` (`epi/mixing.py:62-76`) | same | `from_array(.., MixingNormalize::None, check_reciprocal=false)` |
| `FlowMass(..., where=)` | compartment or edge selector | edge selector only | `Quantity::FlowMass { where_, .. }` (edge) |
| Group selection (P9 avoids the row above) | `out.ref("onset").select(Dest(age.isin(..)))` | the same | `flow_mass("onset").select_edges(EdgeSelector::Dest(sel))` |
| `sum_by()` of an output | `sum_by()` | `sum_by()` | `.total()` |
| `rolling(7, how="sum")` | `ReduceHow.SUM` | `"sum"` | `.rolling(7, RollingHow::Sum, false, None)` |
| `BayesianModel` | — | extra `likelihood="rust"` (default) | `ProblemBuilder::new(&cm, spec).outputs(..).targets(..).free(sites)` |
| Prior-valued NB scale | nested site via the prior object | same | `Scale::Expr(param("nb_phi"))`, `nb_phi` free |
| Selectors | `age.isin(names)` / `age[(…)]` | `age.isin(names)` | `age.isin(&names)?` |

---

## 2. Reference generation (card X3, split X3a / X3b)

### 2.1 Files

| File | Change |
|---|---|
| `tools/p9_model.py` | new, §1.6 |
| `tools/export_summer4.py` | `build_p9_linear`, `build_p9_smooth`, both in `BUILDERS`; generalise P7's `extra` into `_l5_extra(case, points)` |
| `tools/export_posterior.py` | `--case {P7, P9_linear, P9_smooth}`; per-case settings (§2.4); jitted scoring |
| `parity/README.md` | P9 sections: keys, data rule, `BETA.*`, posterior settings |
| `pixi.toml` (feature `parity`) | `parity-ref-p9`, `posterior-p9`, `posterior-p9-smoke` |

The smooth builder loads ref with `export_smooth.fetch_smooth(tmp, $SMOOTH_PY, $SUMMER4_REPO)` and
`export_smooth.load_module` (pinned `fab4fa8`, not vendored), as `smooth-ref` does.

### 2.2 Model references (X3a): `parity/refs/models/P9_linear/`, `P9_smooth/`

One run `main` per case at `true_params()`, through the existing `export_run` (L0–L4, accepted step
times, `TRUTH.*` with Dopri8 at rtol 1e-12 / atol 1e-14 stepping onto every save time, so onto every
knot), `grads=True` (L5-like `saves_grad` / `outputs_grad` for all 20 parameters), plus:

| Key / meta | Content |
|---|---|
| `P9.mixing` (16×16), `P9.population` (16), `P9.knot_times` (16) | generator outputs, for the Rust generator check |
| `L5.sites` (meta), `L5.theta` (3×20) | site names in order; the points `truth`, `near`, `prior_median` |
| `L5.log_likelihood` (3), `L5.grad` (3×20) | `bm.log_likelihood(draws, strict=True)` and its `jax.grad`, default solver |
| `TRUTH.L5.log_likelihood`, `.grad`, `.err_log_likelihood`, `.err_grad` | the same with `run_kwargs solver=truth_backend(arange(1, 210), 0, 210)` |
| `L5.obs.<g>.values`, `L5.obs_times`, `L5.expected_at_true.<g>` | data (§1.5) |
| `BETA.<point>.t` (841), `BETA.<point>.values` | plain-JAX `beta(t)` on `t = 0, 0.25, …, 210` at each L5 point: `beta0·exp(jnp.interp(t, KNOTS, xs))` (linear) or `beta0·exp(ref.Hermite(2, centred)(t, KNOTS, xs))` (smooth), vmapped over `t`, no summer4 involved |
| meta `p9` | constants, `BETA0_TRUE`, `R0_TRUE`, attack fraction, `max_w expected[g]`, generator description, `array_spelling_check` |

L5 points (all 20 sites):

| Point | Values |
|---|---|
| `truth` | `true_params()` |
| `near` | `beta0 = 1.05·BETA0_TRUE`, `rw_sigma = 0.25`, `rw_z_k = Z_TRUE[k] + 0.3·(−1)^k`, `rho = 0.35`, `susc_young = 0.7`, `nb_phi = 15` |
| `prior_median` | `beta0 = 0.9·BETA0_TRUE`, `rw_sigma = 0.2`, `rw_z_k = 0`, `rho = 0.4`, `susc_young = 0.75`, `nb_phi = 20` |

Exporter self-checks (raise on failure):
1. `beta_t` saves (L3, daily) equal `BETA.truth.values` at integer `t` to rtol 1e-13: summer4's
   evaluation and the plain-JAX reference are the same function.
2. `MixingMatrix.validate(C, N)` passes; `C` row sums are positive.
3. Plausibility (§1.5).
4. **Array spelling** (P9_linear only): the same model with one array site `rw_z`
   (`NumpyroPrior("rw_z", dist.Normal(0, 1).expand([15]).to_event(1))`, knots
   `rw_sigma * (Item(Param("rw_z"), 0) + … )`) gives the same `log_likelihood` (rtol 1e-12) and
   gradient (`grad["rw_z"]` flattened against the 15 scalar components, rtol 1e-10) at the 3
   points. Recorded in meta; no arrays.

Sizes: about 0.8 MB per case (`np.savez`, as the other cases). ETA: 4–8 min for both cases on the
laptop (JAX compiles of the 64-state gradient and truth solves dominate). Task:
`scripts/laptop.sh -e parity parity-ref-p9`.

### 2.3 The P9-smooth reference

summer4 v0.3.0a6 has no Hermite, so the reference model is summer4 itself with `beta(t)` built by
`defer` around ref's `Hermite(order=2, derivs=centred)` (ref `smooth.py:45-52, 84-133`). All of
summer4's machinery (exports at L0–L5, truth solves, `BayesianModel`, NUTS) then applies unchanged,
and `BETA.*` checks the interpolant on its own in plain JAX. This uses Python inside the
*reference* model only; decision 0003 binds summer4rust, not the reference. Open question Q3.

### 2.4 Posterior references (X3b): `parity/refs/posterior/<case>.json`, `<case>_draws.npz`

`tools/export_posterior.py --case P9_linear` and `--case P9_smooth` (P7 keeps its defaults):

| Setting | P9 value |
|---|---|
| Sampler | `NUTS(bm.numpyro_model(), max_tree_depth=8, dense_mass=True, target_accept_prob=0.85, init_strategy=init_to_median(num_samples=15))` |
| Chains, method | 4, `"vectorized"` |
| Warmup, draws | 400, 500 |
| Key | `PRNGKey(0)` |
| Extra fields | `("diverging", "num_steps")` |

Dense mass: the note found that a diagonal mass matrix did not mix a random-walk Rt and
`dense_mass=True` fixed it (`smooth-interpolators.md:160-164`). `init_to_median` keeps chain
starts away from explosive `beta0` values that `init_to_uniform` can draw.

JSON adds to P7's schema: `true_params` (20 sites), `mean_num_steps` (leapfrog steps per draw),
`max_tree_depth_hits` (draws with `num_steps == 2^8 − 1`), per-site `ess` and `r_hat`.

Draws: every 2nd draw of each chain (stride `ceil(2000 / 1000)`), 1,000 draws: one key per site,
`chain`, `draw`, `stride`, `logp_prior`, `logp_lik`, `logp_jax`, `logp_lik_truth`, `definition`
(P7's text). Unlike P7, score everything jitted and vmapped in chunks of 100 draws; check
`logp_jax` against `numpyro.infer.util.log_density` (jitted) on the first 20 draws only.

Acceptance of the reference run itself: every site `r_hat < 1.02`, `ess > 200`, divergences
≤ 1% of draws. If it fails, rerun once at 600 warmup / 800 draws and record that.

ETA: smoke first, `posterior-p9-smoke` (1 chain, 20 warmup, 20 draws, prints ms per gradient and
the extrapolated full-run time): about 2 min. Full run: 10–25 min per case for summer4 on the
laptop (estimate: ~900 iterations × ~31 leapfrog steps × 20–50 ms per vectorized 4-chain
gradient). Stop and report if the smoke run extrapolates above 40 min per case.

---

## 3. Rust equivalence (card R9, split R9a / R9b)

All under decision 0005; tests skip with a message when `parity/refs` lacks the case.

### 3.1 Placement

| What | File |
|---|---|
| Builders and generators | `crates/summer4-parity/src/p9.rs` (new), `lib.rs` (`pub mod p9`) |
| `LadderCase` entries `P9_linear`, `P9_smooth`: plan `compartments` (`comp(None)`), `beta_t` (`Quantity::SavedExpr { expr: beta(shape).node().clone(), over: None }`), `onset` (`flow_mass("onset")`) | `crates/summer4-parity/src/plans.rs` |
| Generator vs export, L0, L1/L2, L3, saves-loss gradients | new `#[test]`s in `crates/summer4-model/tests/{parity_l0, parity_l1l2, equiv_l3, gradients}.rs` |
| `BETA.*` check | `crates/summer4-model/tests/equiv_l3.rs` |
| OutputSet, targets, `Problem` | `crates/summer4-outputs/tests/common/p9.rs` (new) |
| L4 | `crates/summer4-outputs/tests/parity_l4.rs` |
| L5 and inference | `crates/summer4-outputs/tests/p9_likelihood.rs`, `inference_p9.rs` (new) |

### 3.2 Checks

| Level | Check | Tolerance |
|---|---|---|
| Generator | `p9::contact_matrix(16)`, `population(16)`, knot times vs `P9.*` | ≤ 4 ulp per entry (`|a−b| ≤ 4·ε·max(|a|,|b|)`) |
| L0 | pmap codes, flow edges, weights, masks, order (`check` in `parity_l0.rs`) | exact |
| L1 | y0; every `L1.main.hoisted.<i>` found as a contiguous run of `H` | rtol 1e-14 (existing `L1_RTOL`) |
| L2 | `dy` and flow masses at the 10 samples | rtol 1e-12 (existing `L2_RTOL`) |
| `BETA` | run with saves at `BETA.<point>.t` (save plan `beta_t` only) at each L5 point; compare `beta_t` | rtol 1e-13; time-only, so no solver error enters |
| L3 | `compartments`, `beta_t`, `onset` with `assert_equivalent` | 0005 items 2–3 (accuracy vs `TRUTH`, `k = 10` envelope at rtol 1e-6 / atol 1e-9); step counts reported |
| L4 | `onset`, `cases_<g>` (NaN rows skipped) | as L3 against `TRUTH.main.outputs.*` |
| Saves-loss gradient | `L5.main.saves_grad.<p>` and `outputs_grad.<p>`, 20 params | 0005 item 4, gradient envelope below |
| L5 value | `Problem::log_likelihood` at the 3 points vs `L5.log_likelihood` and `TRUTH.L5.*` | agreement `|rs − jax| ≤ 10(atol + rtol|jax|)`; accuracy `|rs − truth| ≤ max(1.5·err_jax, atol + rtol|truth|)` |
| L5 gradient | `log_likelihood_and_grad` vs `L5.grad`, `TRUTH.L5.grad`; FD on Rust alone at rtol 1e-12 / atol 1e-14 with P7's 4-point Richardson stencil, `h = 1e-4·max(1, |θ_i|)`, all 20 components at `truth` and `near` | envelope below; FD rel ≤ 1e-6 of `max(|g_i|, 1e-3‖g‖∞)` |
| Inference | as `inference_p7.rs` over `<case>_draws.npz`, `logp_rust = logp_prior + ll_rust` | IS efficiency ≥ 0.99; every site's weighted mean shift ≤ 0.05 sd |

**Gradient envelope (per component).** A 20-component gradient has components that differ by
orders of magnitude (`∂/∂rw_z_15` sees only the last 14 days), and solver noise scales with the
log-likelihood, not with each component. Use `|g|_eff,i = max(|g_i|, 1e-3·‖g‖∞)` in place of `|g_i|`
in both the agreement envelope and the accuracy floor. This reading of 0005 item 4 is open
question Q4; report the plain per-component ratio alongside.

**Inference run time.** 1,000 solves per case; run `inference_p9` with `--release` (about 10–30 s;
in a debug build several minutes).

**P9-smooth.** The same table against `P9_smooth` refs. Differences from summer4 are structural only
(hoisted `KnotDerivs` vs derivatives inside `defer`); L1 compares summer4's hoisted values (the
`x_k`), which `H` contains.

### 3.3 Split

- **R9a** (L0–L4, generator, `BETA`): needs X3a's refs. The builder can be written before them.
- **R9b** (L5, FD, inference, the timing test `timing_p9` as in `parity_l5.rs`): needs R9a and X3b.

---

## 4. Python calibration and benchmark (cards Y9, B9)

### 4.1 Files

| File | Content |
|---|---|
| `crates/summer4-py/tests/p9_calibration.py` | puts `tools/` on `sys.path`; `build(s4, arrays, variant, *, n_age=16, likelihood=None, **run_kwargs)` returns the `BayesianModel` from the exported data; `check_against_reference` for 20 components (P7's, vectorised, with the §3.2 gradient envelope) |
| `crates/summer4-py/tests/test_p9_l5.py` | marker `jax`: summer4rust Python `log_likelihood` and `jax.value_and_grad` at the 3 points vs `L5.*` and `TRUTH.L5.*`, both variants; `likelihood="rust"` and `"numpyro"` |
| `crates/summer4-py/tests/test_numpyro_p9.py` | marker `e2e`: NUTS through summer4rust, both variants, §4.2 |
| `crates/summer4-py/bench/bench_p9.py` | §4.3 |
| `pixi.toml` (feature `pyparity`) | `calibrate-p9`, `bench-p9` |
| `docs/results/p9-age16.md` | tables of §4.2–4.3, settings, caveats (shape of `mvp-p7.md`) |

### 4.2 NUTS through summer4rust (Y9)

Settings exactly as §2.4 (read from `<case>.json["settings"]`), `bm.numpyro_model()` of
summer4rust, default `likelihood="rust"`.

**P9-linear against summer4's P9-linear posterior** (decision 0005 item 5, D19), per site:

| Assertion | Bound |
|---|---|
| mean | `|m_rs − m_s4| ≤ 4·hypot(mcse_rs, mcse_s4)` |
| sd | `|sd_rs / sd_s4 − 1| ≤ max(0.15, 4·sqrt(1/(2·ess_rs) + 1/(2·ess_s4)))` (Q5) |
| mixing (summer4rust run) | `r_hat < 1.02`, `ess > 200` |
| divergences | ≤ 1% of draws |
| truth | within 4 posterior sd for `beta0`, `rw_sigma`, `rho`, `susc_young`, `nb_phi` |

Informational, not asserted: max `|draw_rs − draw_s4|` over the thinned draws; NUTS wall times.

**P9-smooth:** the same assertions against `P9_smooth.json` (summer4 + ref). Then the comparison
decision 0004 claims, informational, one table, both variants, both libraries where available:

| Column | Source |
|---|---|
| min / median bulk ESS over sites | `numpyro.diagnostics.effective_sample_size` |
| ESS per second | min ESS / NUTS wall time (compile included; say so) |
| divergences; max-depth hits | extra fields |
| mean leapfrog steps per draw | `num_steps` |
| max `r_hat` | |
| solver steps (accepted / rejected) at the posterior mean and averaged over 50 posterior draws | `cm.run(...).solver` |
| posterior of `beta(t)` | 5/50/95% bands on the daily grid from 200 draws (`SavedExpr` run), as a figure in the results page |

ETA: 5–12 min per variant through summer4rust (estimate; R9b's `timing_p9` gives ms per gradient,
and the test prints the extrapolation after warmup). Task: `scripts/laptop.sh -e pyparity
calibrate-p9`.

### 4.3 Benchmarks (B9)

`bench_p9.py`, run only as `LAPTOP_BENCH=1 scripts/laptop.sh -e pyparity bench-p9` (devq bench
`--strict --opportunistic`; the release extension is built first by `develop`; retry once on exit
75, rerun once on 76). Median, min and max over repeats (default 50; 200 for P7) after 3 warm-up
calls:

| Measured | summer4rust | summer4 |
|---|---|---|
| log-likelihood | native `Problem.log_likelihood` | `jax.jit(bm.log_likelihood)` |
| log-likelihood + gradient | native `log_likelihood_and_grad`; bridge `jax.jit(jax.value_and_grad(bm.log_likelihood))` | `jax.jit(jax.value_and_grad(bm.log_likelihood))` |
| batch of 4 (as vectorized NUTS calls) | bridge under `jax.vmap` | the same |

Models: P7 (3 states), P9-linear with `n_age = 4, 8, 16` (16, 32, 64 states; same data, since the
group bounds 20 and 60 are band edges for those `n_age`), and P9-smooth (64). Output:
`crates/summer4-py/bench/results-p9.json` (no machine name) and a table plus a log-log plot of ms per
gradient against state count in `docs/results/p9-age16.md`, with the fitted slope for each library.
NUTS wall times come from Y9's runs and `<case>.json`, marked indicative (not a strict bench).
ETA: 10–15 min (JAX compiles: 5 models × 3 functions × 2 libraries).

---

## 5. Expected gaps

What summer4rust may lack for this model. The scalar spelling of P9 needs none of them: every node
it uses exists (`Interp`, `HermiteInterp`/`KnotDerivs`, `Foi` with `MatVec`, `MaskedScale`,
`PairGather`, `SavedExpr`, post-tape closed roots for `* Param("rho")`, NB2 with an expression
scale), each with a VJP.

| Gap | Status | Card |
|---|---|---|
| Array-parameter knot values: `Item(arg, j)` | summer4 has it (`flows/rates.py:262-272`); summer4rust replaced it by `Field` for records only, so an array parameter cannot be indexed | **G1** |
| `Lookup` / `Interp` over array params, array sample sites through `BayesianModel` and the bridge | `Lookup` over `Param` is tested (`port_epi_foi.rs`); `Hermite::call_array` exists; an array-valued numpyro site end to end (shape declaration, `_theta`, gradient mapping in `log_likelihood_and_grad`) is untested | **G2** |
| Parameter-valued mixing (`MixingSource::Expr`), `normalize="none"` | lowered (`lower_epi.rs:573-600`); gradient w.r.t. matrix entries and the `none` path untested | **G2** |
| Dense-mass-friendly parameterisation | none needed: non-centred walk, numpyro transforms all sites (§1.5); the bridge only sees constrained values. A `random_walk` helper (ref `smooth.py:182-195`) is a convenience, not a gap | — |
| Performance at 64 states and 16×16 mixing | unmeasured; candidates below | **P9P** |

Performance hot-spot candidates, per Tsit5 stage (6 per step, ~150–250 steps per solve, and the
discrete adjoint recomputes stages):

| Candidate | Size at P9 | Why it may matter |
|---|---|---|
| interpreter dispatch on short vectors | ~60–100 instructions per RHS, most of length 16 | overhead per instruction comparable to the arithmetic |
| infectious and population group sums (`GatherSum`/`SegmentSum`, 64 → 16) | 2 per stage | gathers |
| `MaskedScale` for two age adjustments | 16 edges | mask expansion per stage |
| `PairGather`/`ScatterAdd` for ageing | 60 edges | the largest flow |
| `Interp` search over 16 knots; `HermiteInterp` | 1 per stage | `searchsorted` |
| `MatVec` 16×16 (+ VJP) | 256 MACs | small; check it is not allocating |
| reverse pass | stage recompute + VJP of every instruction | typically 2–3× forward |
| post tape | 3 × (select, sum, integrate, rolling) over 211 rows | once per call |

---

## 6. Cards

Each about a day or less. Workers run narrow checks only (their tests with a filter plus
`pixi run quick`); the orchestrator runs the wide suite. Long jobs (exports, NUTS, benches) start as
tracked background jobs; benches go through `devq bench` with `--wait` and are re-queued on exit 75.

| Card | Work | Files (disjoint per lane) | Depends on | Acceptance |
|---|---|---|---|---|
| **X3a** | `tools/p9_model.py`; P9 builders and L5/`BETA` extras in the exporter; README; tasks; run `parity-ref-p9` | `tools/p9_model.py`, `tools/export_summer4.py`, `parity/README.md`, `pixi.toml` (parity tasks), `parity/refs/models/P9_*` | — | §2.2 keys present; four self-checks pass; attack fraction and max weekly cases recorded; ETA met |
| **X3b** | generalise `export_posterior.py`; smoke; both P9 posteriors | `tools/export_posterior.py`, `parity/refs/posterior/P9_*`, `pixi.toml` (one task) | X3a | §2.4 files; reference run meets its own mixing bounds; wall time and ms per gradient recorded |
| **G1** | `Node::Item { arg, index: usize }`: stage = arg's; kind `Array([n, rest..]) → Array([rest..])` or `Scalar`; `ExprError::ItemIndex { index, len }` at kind inference; lowered as a slice `Copy` with VJP accumulation; `Expr::item(k)`; Python `summer4rust.Item(expr, k)` (no `__getitem__`, as summer4); stub and `__all__` | `summer4-expr/src/{node,expr,kind,stage,error}.rs`, `summer4-model/src/lower.rs`, `summer4-py/src/expr.rs`, `python/summer4rust/__init__.py`, stubs, new `summer4-model/tests/item.rs`, new `summer4-py/tests/test_item.py` | — | unit tests (kind, stage, out-of-range error, VJP vs dual numbers); P9-linear in the array spelling (built in the test from `p9::knot_values` rewritten with `item`) gives bitwise-equal L1/L2 and L5 value/gradient to rtol 1e-14 against the scalar spelling (runs only once R9a's builder exists; otherwise on a 2-knot toy model) |
| **G2** | tests (and fixes if they fail) for array sites and parameter-valued mixing, on small models so it does not wait for X3a: SIR × age(3) with `Hermite(2,"centred")(Time(), knots, Param("rw_x"))`, `compile(params={"rw_x": np.zeros(6)})`, `NumpyroPrior("rw_x", Normal(0, 0.3).expand([6]).to_event(1))`; and `MixingMatrix(age, Param("mixing"), normalize=…)` | new `summer4-py/tests/test_array_sites.py`, new `summer4-model/tests/param_mixing.rs`; fixes in `python/summer4rust/calibration.py` or `summer4-model/src/lower_epi.rs` if needed | — | array site: value and gradient equal the scalar-site build to rtol 1e-13 under `jit`, `vmap` and `grad`; 10 NUTS iterations with `dense_mass=True` run; `log_likelihood_and_grad` returns `rw_x` with shape `(6,)`. Mixing: `Param` vs static `dy` bitwise equal for `none` and `rows`; gradient w.r.t. 3 matrix entries matches FD (rel 1e-6) |
| **R9a** | §3.1 builders, plans and L0–L4, generator and `BETA` tests, both variants | `summer4-parity/src/{p9,lib,plans}.rs`, the four `summer4-model/tests` files, `summer4-outputs/tests/{common/p9.rs, parity_l4.rs}` | X3a (refs) | §3.2 rows L0–L4 pass for both cases; per-case report printed |
| **R9b** | L5, FD, inference, `timing_p9` | `summer4-outputs/tests/{p9_likelihood.rs, inference_p9.rs}` | R9a, X3b | §3.2 rows L5 and inference pass for both cases; ms per value and per gradient printed (release) |
| **P9P** | `tape-profile` cargo feature (off by default): per-`Instr`-kind call counts and accumulated ns, forward and reverse, printed by `timing_p9`; fix any kind above 25% of gradient time if it fits the card | `summer4-model/src/tape/*`, `summer4-model/Cargo.toml` | R9a | profile table in `docs/results/p9-age16.md`; before/after ms per gradient; L2 and L5 results unchanged to 1e-15 rel; no new `unsafe` without a `// SAFETY:` comment and test |
| **Y9** | §4.1 Python files except the bench; §4.2 runs; results page (calibration part) | `summer4-py/tests/{p9_calibration, test_p9_l5, test_numpyro_p9}.py`, `pixi.toml` (`calibrate-p9`), `docs/results/p9-age16.md` | R9b (Rust side equivalent first), X3b | `test_p9_l5` passes; §4.2 assertions pass for both variants; the smooth-vs-linear table is filled |
| **B9** | `bench_p9.py`, task, results page (bench part) | `summer4-py/bench/bench_p9.py`, `pixi.toml` (`bench-p9`), `docs/results/p9-age16.md` (bench section) | Y9 (`p9_calibration.py`), P9P | strict bench completed (or retried and reported); scaling table and plot; per-call speed-ups stated with their medians |

Order and parallelism (at most two lanes building Rust at once):

```
X3a (parity env, Python only) ──► X3b (NUTS refs, long, background)
G1 ║ G2   (Rust lanes, own worktrees, disjoint files; start with X3a)
R9a (after X3a's refs; may be written alongside) ──► R9b (after X3b) ──► Y9 ──► B9
                                     └──────────► P9P (∥ Y9: tape code vs Python tests) ──┘
```

G1's P9-array check needs R9a's `p9.rs`; if G1 lands first, that one test lands with R9a.

---

## 7. Open questions for the maintainers

> Settled provisionally by the orchestrator on 2026-12-04: every recommended default below is
> adopted (Q1–Q9). The maintainers can revise any of them.


| # | Question | Recommended default |
|---|---|---|
| Q1 | Keep ageing at 1/5 per year with no births over a 210-day window? | Keep: negligible for transmission, real structural coverage (60 edges); births and deaths add nothing the tests need |
| Q2 | Mixing: reciprocal generator with `normalize="none"` (heterogeneous contact intensity), or row-normalised (`"rows"`, as P6)? | `"none"`: rows normalised would erase the age heterogeneity in contact numbers; `"rows"` is already covered by P6 |
| Q3 | P9-smooth reference: summer4 with `defer` around ref's `Hermite`, plus a plain-JAX `BETA` check, rather than a standalone plain-JAX/diffrax SEIR | `defer`: one model definition, and summer4's own exporter, truth solves and `BayesianModel` apply. Switch to summer4's native Hermite when it lands on `main` (0004) |
| Q4 | Gradient agreement per component with `max(|g_i|, 1e-3‖g‖∞)` in the envelope (an extension of 0005 item 4 for vector gradients) | adopt; add it to 0005 as a clarification |
| Q5 | sd band for 20 sites: `max(15%, 4·SE)` instead of a flat 15% (D19), so the family-wise false-alarm rate stays low at ESS of a few hundred | adopt; record in D19 |
| Q6 | Export summer4's P9-smooth posterior (10–25 min more on the laptop), or compare summer4rust's smooth run only against its own linear run? | export it: it makes the smooth variant's inference check real, not only informational |
| Q7 | Data by three broad age groups rather than the total | by group (§1.5) |
| Q8 | Commit about 2 MB of new references (two model cases, two posteriors) | commit with `np.savez` like the others; revisit compression if the refs pass 10 MB |
| Q9 | Free parameters: 20 (`beta0`, `rw_sigma`, 15 innovations, `rho`, `susc_young`, `nb_phi`). Add the infectious period? | no: it is confounded with `beta0` and the walk on weekly data, and would slow mixing without testing anything new |
