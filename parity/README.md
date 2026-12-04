# Parity references

Numbers produced by summer4 itself (and, for the solver, by plain diffrax), which Rust code is
tested against. Pinned to summer4 `v0.3.0a6` (commit `95b4015`), decision D8. Bumping the pin
means regenerating everything here in the same change.

## Regenerate

On the build laptop (never on the shared machine), from the repo root:

```
LAPTOP_DIR=<remote dir> scripts/laptop.sh -e parity parity-ref     # all references
LAPTOP_DIR=<remote dir> scripts/laptop.sh -e parity parity-check   # sanity tests
rsync -az <laptop>:<remote dir>/parity/refs/ parity/refs/          # bring the files back
```

`parity-ref` runs `parity/solver_refs.py`, `tools/export_summer4.py --all`, `tools/export_special.py` and `tools/export_posterior.py`. ETA: environment
install a few minutes the first time, then well under five minutes (each case takes seconds).
The `parity` pixi environment holds Python 3.13, summer4 (git, tag `v0.3.0a6`) and summer4's own
`jax06` stack: jax/jaxlib 0.6.x, diffrax 0.7.x, numpyro 0.18.x, equinox. Everything runs in
float64 (`JAX_ENABLE_X64=1`, set again in code).

A single model case: `pixi run -e parity python tools/export_summer4.py --case P3`.

## How the references are used: equivalence, not exact parity (decision 0005)

`docs/decisions/0005-equivalence-not-exact-parity.md` replaced bit-for-bit agreement with JAX by
a measure against a **high-accuracy reference**. Everything here that is called `truth`, `TRUTH`
or `mp.` is that reference; the plain JAX/diffrax numbers stay, as summer4's own results and as
the baseline to beat:

1. **Structure (L0)** is exact.
2. **Accuracy.** For each saved state or output, `err_rust <= max(1.5 * err_summer4, floor)`,
   where `err_summer4` is the error stored here against the truth. The floor is a few ulp, or
   `atol + rtol * |y|` for solves.
3. **Agreement** rust vs summer4: within `10 * (atol + rtol * |y|)` at the run's tolerances.
   Step counts and step times are reported, never asserted.
4. **Gradients** correct by finite differences / dual numbers / adjoint identity on Rust alone;
   agreement with `jax.grad` within the same envelope.
5. **Inference unchanged:** importance weights `exp(logp_rust - logp_jax)` over
   `posterior/P7_draws.npz` must have efficiency >= 0.99 and shift the means by <= 0.05 sd.

The L1-L5 table below is the older, exact-parity scheme; it stays as a debugging aid.

## Truth: solver cases

Each `refs/solver/<case>.json` has a `truth` object:

| Field | Meaning |
|---|---|
| `source` | `"closed_form"` (`exp_decay`, `logistic`: the exact formula in float64) or `"diffrax"` |
| `method`, `rtol`, `atol` | the diffrax truth solve: `Dopri8` + `PIDController(rtol=1e-12, atol=1e-14, step_ts=save times)`, x64, `dt0` and save times as the case. It is computed for every case; for the closed-form cases it is only a cross-check |
| `ys` | truth at `save_ts`, `ys[i][j]` as the case's `ys` |
| `diffrax_vs_closed_form_max_abs` | closed-form cases: max abs difference of the Dopri8 solve from the formula; else `null` |
| `diffrax_n_accepted` | accepted steps of the truth solve |
| `rel_floor` | 1e-6: see below |
| `err_summer4` | summer4's (plain diffrax) error against `truth` at the case's own tolerance, per state: `max_abs`, `max_rel` = max over saves of `|err| / max(|truth|, rel_floor * max_t |truth|)`, and `max_envelope_ratio` = max of `|err| / (atol + rtol |truth|)` (`null` for the Euler case, which has no tolerance) |

## Truth: model cases

Every run in `refs/models/<case>/` is solved a second time through summer4 itself, with the
same model, parameters, y0 and save plan, using `run(solver=Diffrax(diffrax.Dopri8(), stepsize_controller=PIDController(rtol=1e-12,
atol=1e-14, step_ts=<save times>)))` (public API only; `step_ts` makes the solver step exactly onto the
save times, because diffrax's Dopri8 interpolates between steps with a cubic Hermite that is only
~1e-10 accurate; the P1 Euler run is also scored against this tight solve). Keys in `arrays.npz`
(`<kind>` is `saves` for L3 quantities, `outputs` for L4):

| Key | Content |
|---|---|
| `TRUTH.<run>.saves.<key>`, `TRUTH.<run>.outputs.<key>` | truth values, same shape as `L3.<run>.<key>` / `L4.<run>.<key>` (the save times are asserted equal) |
| `TRUTH.<run>.final_state` | truth state at the end of the window |
| `TRUTH.<run>.err.<kind>.<key>.max_abs`, `.max_rel` | summer4's default-tolerance error against truth, per flattened column (trailing axes row-major; one column for an untimed array); `max_rel` as above |
| `TRUTH.<run>.err.saves.<key>.env_ratio` | `max |err| / (atol + rtol |truth|)` at summer4's own controller tolerances (adaptive runs only; not given for derived outputs, whose error is not under the controller's control) |
| `TRUTH.L5.log_likelihood`, `.grad` (P7) | the likelihood and its `jax.grad` at the three `L5.theta` points with the tight solve; `TRUTH.L5.err_log_likelihood`, `.err_grad` are the absolute differences from the default-tolerance values |

`meta.json` `runs[*].truth` repeats the settings and the error statistics as plain JSON.

## Parity levels (D5, `docs/decisions/open.md`)

| Level | Compared | Tolerance |
|---|---|---|
| L0 | compiled structure (index arrays, weights, order) | exact |
| L1 | hoisted run-stage values, y0 | rtol 1e-14 |
| L2 | vector field at sampled (t, y) | rtol 1e-12 |
| L3-L4 | trajectories and outputs (Tsit5 + PID), plus step counts | rtol 1e-6 / atol 1e-9 x scale; ~1e-9 expected when step sequences coincide |
| L5 | log-likelihood; gradient | value rtol 1e-6; gradient rtol 1e-5 |

## Solver references: `refs/solver/<case>.json`

Plain diffrax 0.7 (no summer4). Cases: `exp_decay_tsit5`, `logistic_tsit5`, `sir_tsit5`,
`lotka_tsit5` (Tsit5 + `PIDController(rtol=1e-6, atol=1e-9)`, summer4's defaults,
`dt0=0.1`), `sir_euler` (Euler, `ConstantStepSize`, dt 0.01), `lotka_tsit5_tight`
(rtol 1e-8, atol 1e-10). Four forced cases (`forced_linear_tsit5`, `forced_linear_tsit5_jumps`,
`forced_step_tsit5`, `forced_step_tsit5_jumps`) solve `dy/dt = -k y + u(t)` (`k = 0.5`, `y0 = 0`, `t` in
[0, 20], rtol 1e-6, atol 1e-9) with `u` piecewise linear (`jnp.interp`) or right-continuous
piecewise constant (`jnp.searchsorted`) through the knots `0, 2, ..., 20`; the `_jumps` cases use
`PIDController(..., jump_ts=2, 4, ..., 18)`. Their truth is the exact closed form, chained over the
segments (the diffrax Dopri8 truth, with `jump_ts` at the knots and `step_ts` at the other save
times, is stored for comparison). Systems and parameters are in `parity/solver_refs.py`;
`python parity/solver_refs.py --case NAME` (repeatable) regenerates only the named cases
(`scripts/laptop.sh -e parity python parity/solver_refs.py --case forced_linear_tsit5`, about 1
minute; the generated files are on the build laptop, copy them back).

Schema (one object, compact JSON):

| Field | Meaning |
|---|---|
| `case`, `system {kind, params}` | name; `exp_decay`, `logistic`, `sir`, `lotka`, `forced_linear`, `forced_step` and the parameter values |
| `y0`, `t0`, `t1`, `dt0` | initial state, window, first (or constant) step |
| `method` | `"tsit5"` or `"euler"` |
| `controller` | `"pid"` (diffrax `PIDController`, defaults pcoeff 0, icoeff 1, dcoeff 0) or `"constant"` |
| `rtol`, `atol` | PID tolerances; **`null` for the constant controller** |
| `jump_ts` | optional, only in the `_jumps` cases: the jump times given to `PIDController(jump_ts=...)` (diffrax's `ClipStepSizeController`); absent = none |
| `save_ts`, `ys` | 101 evenly spaced saves on [t0, t1]; `ys[i][j]` |
| `accepted_ts` | step boundaries: `t0`, then the end of every accepted step (`n_accepted + 1` values), from a second solve with `SaveAt(steps=True)`; the generator checks the stats and step count match the main solve. After a jump `J` the step starts at `nextafter(J)`, so that value appears here |
| `n_accepted`, `n_rejected` | diffrax `sol.stats` |
| `w`, `loss` | `w[i][j] = 1 + 0.01 i + 0.1 j`; `loss = sum(w * ys)` |
| `grad_y0`, `grad_params` | `jax.grad` of that loss through `diffeqsolve` with the default adjoint (`RecursiveCheckpointAdjoint`, discretise-then-optimise); `grad_params` keyed by parameter name (including `N` for `sir`) |

`max_steps` is not in the schema: adaptive cases use summer4's rule `max(4096, ceil(span/dt0) * 64)`
(`src/summer4/solvers/base.py:16-19`); the Euler case uses `steps + 64`.

## Model references: `refs/models/<case>/{meta.json, arrays.npz}`

Cases (ladder from research A section 5.1): `P1` (analytic SIR; Euler dt 1e-4 and dopri5),
`P2` (basic SIR, default solver, contact-rate sweep), `P3` (predator-prey), `P5a` (SIR x age),
`P5b` (ragged stage x focus, dynamic split), `P5b_adjust` (same via `Dest` adjustments),
`P6_proportionate` / `P6_assortative` (mixing, EVERYTHING plan), `P7` (calibration likelihood).
P4 and P8 come later. The notebook or test each model was copied from is in `meta.json["source"]`.

`meta.json`: summer4 version and commit, environment versions, properties and compartment labels,
flow list (name, kind, edge count, rate and adjustment reprs), L0 coverage (what could and could
not be obtained), hoist table, and per run: parameters, the solver configuration actually used
(backend, method, rtol/atol and every PID controller field read from the object, dt, t0, t1,
max_steps), step statistics, and an index of every exported array with shape and dims. P7 adds
the target and likelihood description (`l5`).

`arrays.npz` keys (float64 unless noted; `.` separates parts; `<run>` is a run name from meta):

| Key | Level | Content |
|---|---|---|
| `L0.pmap.codes` (int16), `L0.pmap.parent_row` | L0 | compartment x property trait codes (-1 = absent) |
| `L0.flow.<f>.src_idx`/`dest_idx` (int32), `.weight`, `.scale`, `.adjust_mask.<k>` (uint8), `.pair_src_codes`/`.pair_dest_codes`, `.dynsplit.*` | L0 | per-edge structure |
| `L0.init.member`, `L0.init.free` (uint8) | L0 | initial-population plan masks |
| `L1.<run>.y0`, `L1.<run>.hoisted.<i>` | L1 | initial state; hoisted run-stage slots in hoist-table order |
| `L2.<run>.t`, `.y`, `.dy`, `.flow.<f>` | L2 | 10 sampled points (up to 6 on the trajectory, rest random on the simplex), vector field and per-flow masses there |
| `L3.<run>.<save>`, `.times` | L3 | saved quantities and their times |
| `L3.<run>.accepted_ts`, `.final_state` | L3 | accepted step boundaries (adaptive runs); state at the end |
| `L4.<run>.<output>`, `.times` | L4 | evaluated `OutputSet` outputs (and `Result` post-ops) |
| `L5.theta`, `L5.log_likelihood`, `L5.grad`, `L5.obs_*` | L5 (P7) | log-likelihood and its gradient at 3 parameter points |
| `L5.<run>.loss`, `L5.<run>.grad_scale` | L5-like (P1) | gradient of the y0-scale loss from `tests/helpers/loss.py` |
| `L5.<run>.saves_loss`, `.saves_grad.<param>` (0-d) | L5-like (P2, P5a, P6 x2 main; P7 truth) | `jax.grad` of `sum_key sum(w * saves[key])`, `w[i][j] = 1 + 0.01 i + 0.1 j` (`i` the time index, `j` the row-major flat index over the trailing axes) |
| `L5.<run>.outputs_loss`, `.outputs_grad.<param>` (0-d) | L5-like (P5a main, P7 truth) | the same loss over the evaluated `OutputSet` outputs |

`meta.json` also holds `diffrax_result_codes` (`successful`, `max_steps_reached`).

## Special functions: `refs/special.npz`

Written by `tools/export_special.py` (JAX 0.6, numpyro 0.18, float64) for the Rust special
functions and likelihood kernels: `x`, `gammaln`, `digamma` (207 points, 1e-3 to 1e5, with 0.5, 1, 2
and 7.999, 8, 8.001); `betaln.{a,b,value,da,db}` (30 x 30 grid, `[i_a, j_b]`); and per
likelihood `normal`, `poisson`, `negbin` (50 triples each, `y = 0` included): `.y`, `.mu`,
`.scale`, `.logp`, `.dmu`, `.dscale`. JAX's `betaln` is exact to rounding for `max(a, b) < 8`;
for `max(a, b) >= 8` its `algdiv` series differs from the exact value by up to about 1e-6, so a Rust
port must copy JAX's formula to match it.

### Arbitrary-precision references (`mp.`), decision 0005

`tools/export_special.py` also evaluates the same points with **mpmath at 50 digits** (rounded
to float64); `mpmath` is in the `parity` feature of `pixi.toml`:

| Key | Content |
|---|---|
| `mp.gammaln`, `mp.digamma`, `mp.trigamma` | `loggamma`, its derivative `digamma` (so `mp.digamma` is d gammaln) and the derivative `trigamma` of digamma, at `x` |
| `mp.betaln.value`, `.da`, `.db` | `lgamma(a) + lgamma(b) - lgamma(a + b)` and its exact derivatives `psi(a) - psi(a + b)`, `psi(b) - psi(a + b)`, on the `betaln` grid |
| `mp.<lik>.logp`, `.dmu`, `.dscale` | `normal`, `poisson` (no `dscale`), `negbin` (NegativeBinomial2, mean/concentration) log-density and exact analytic gradients at the same `y, mu, scale` triples |
| `jaxerr.abs.<key>`, `jaxerr.rel.<key>` | JAX's error against `mp.<key>` (`<key>` as in the JAX array it measures, for example `betaln.value`): `|jax - mp|` and `|jax - mp| / max(|mp|, 1e-12)`. This is summer4's baseline for special functions |

## Posterior draws: `refs/posterior/P7_draws.npz` (the inference check)

For item 5 of the measure, written by `tools/export_posterior.py` from the same NUTS run as
`P7.json` (4 chains x 1000 draws), thinned by taking every 4th draw of each chain: 1,000 draws.
Keys: `contact_rate` (constrained draw), `chain`, `draw` (index in the full chain), `stride`,
`logp_prior`, `logp_lik`, `logp_jax`, `logp_lik_truth` and `definition` (the text below).

**logp definition.** `logp_jax` is the unnormalised log joint numpyro's model
`BayesianModel.numpyro_model()` has at the constrained draw, `logp_prior + logp_lik`:

- `logp_prior = sum_sites prior.log_prob(draw)`; here `Uniform(0.1, 1.5)`, so the constant
  `-log 1.4`. It has no transform Jacobian (the sampler works in an unconstrained space; this is
  the density of the model, not of the sampler's potential).
- `logp_lik = BayesianModel.log_likelihood(draws, strict=True)`: the `numpyro.factor("likelihood")`
  term, summer4's default solver (Tsit5, PID 1e-6 / 1e-9). It is `Poisson('sum')` of the
  `new_infections` target at days 5, 10, ..., 40, including the `-1e30` solver-failure penalty
  (not triggered here).
- The exporter checks `logp_jax` against `numpyro.infer.util.log_density` to 1e-9.
- `logp_lik_truth` is the same likelihood with `Dopri8`, rtol 1e-12, atol 1e-14.

The Rust side computes `delta = logp_rust - logp_jax` on the same `contact_rate` values and forms
importance weights `w = exp(delta - max delta)`; efficiency is `(sum w)^2 / (n sum w^2)`, and the
reweighted mean shift is measured in posterior sd (`P7.json`).

## Posterior: `refs/posterior/P7.json`

Written by `tools/export_posterior.py`: summer4's own numpyro NUTS on P7 (4 chains, vectorized,
500 warmup, 1000 draws, `PRNGKey(0)`, default tree depth). Per site: `mean`, `sd`, `q05`, `q50`,
`q95`, `ess`, `mcse_mean`, `r_hat`; plus divergences and wall time.

## P9 model references: `refs/models/P9_linear/`, `refs/models/P9_smooth/`

SEIR x age(16), 16x16 heterogeneous mixing (`normalize="none"`), a random-walk transmission rate
`beta(t) = beta0 exp(x(t))` at 16 knots (every 14 days, `x_0 = 0`, 15 non-centred innovations
`rw_z_01 ... rw_z_15`, scale `rw_sigma`); `P9_linear` interpolates `x` linearly, `P9_smooth` with
Hermite order 2, rule `centred`. Spec: `docs/specs/p9-age16-random-walk.md`. The model is defined once
in `tools/p9_model.py` (constants, contact-matrix generator, model builders, priors, targets), written
for summer4 and reusable by summer4rust's Python. summer4 v0.3.0a6 has no Hermite, so the smooth
reference defers to smooth.py's `Hermite` (pinned commit `fab4fa8`, loaded from `$SMOOTH_PY`, a clone
named by `$SUMMER4_REPO`, or downloaded; not vendored). Python inside the *reference* model is allowed;
decision 0003 binds summer4rust only.

Run: `scripts/laptop.sh -e parity parity-ref-p9` (also part of `parity-ref`). One run `main` at
`true_params()` (20 sites, 0..210 days, 211 daily saves: `compartments`, `beta_t` = `beta(t)`
itself, `onset` flow mass), with every key of the ladder above (L0-L4, truth solves with Dopri8 that
step onto every knot, `L5.main.saves_grad.*` and `outputs_grad.*` for all 20 parameters), plus:

| Key / meta | Content |
|---|---|
| `P9.mixing` (16 x 16), `P9.population` (16), `P9.knot_times` (16) | generator outputs, to check the Rust generator (<= 4 ulp) |
| `L5.theta` (3 x 20), `meta.p9.sites`, `meta.p9.L5_points` | the points `truth`, `near`, `prior_median`; site order = `BayesianModel.prior_names()` |
| `L5.log_likelihood` (3), `L5.grad` (3 x 20) | `bm.log_likelihood(draws, strict=True)` and its `jax.grad`, default solver |
| `TRUTH.L5.log_likelihood`, `.grad`, `.err_log_likelihood`, `.err_grad` | the same with `solver=truth_backend(arange(1, 210), 0, 210)` |
| `L5.obs.<g>.values`, `L5.obs_times`, `L5.expected_at_true.<g>` | data, `<g>` in `0_19`, `20_59`, `60p`; `L5.obs_times` = weeks 7, 14, ..., 210 |
| `BETA.<point>.t` (841), `BETA.<point>.values` | plain-JAX `beta(t)` on `t = 0, 0.25, ..., 210` at each L5 point (no summer4): `beta0 exp(jnp.interp(...))`, or smooth.py's `Hermite(2, centred)`. `beta_t` saves match it at integer `t` (rtol 1e-13, checked) |
| `meta.p9` | constants, `BETA0_TRUE`, `R0_TRUE`, attack fraction, maximum weekly cases per group, the array-spelling check result |

**Data rule.** `expected[g]` = `cases_<g>` of summer4 P9-linear at `true_params()` (default solver)
at the observation weeks; then `rng = default_rng(9)` and, per group in order,
`obs[g] = rng.poisson(rng.gamma(20, expected[g] / 20))`. Both cases carry the same data (generated
once from P9-linear). `cases_<g>` = `rho` x the 7-day rolling sum of the trapezoid integral of the
`onset` edges into age group `<g>`. `rho` multiplies the integrated onsets *before* the rolling sum
(`(integrate_intervals() * rho).rolling(7, "sum")`, the same values as the spec's `rolling(...) * rho`):
summer4 v0.3.0a6 returns a NaN gradient for a `Param` multiplied after `rolling` (NaN warm-up rows times a
zero cotangent), and the `L5` gradient of `rho` must be finite. The Rust output pipeline should
multiply by `rho` at the same place. Reference sizes: about 0.45 MB `arrays.npz` per case.

**Self-checks** (the exporter raises on failure): (1) `beta_t` saves equal `BETA.truth.values` at
integer `t` to rtol 1e-13; (2) `MixingMatrix.validate(C, N)` passes, row sums positive; (3) the data are
plausible (final `R/N` in [0.2, 0.9], max weekly cases >= 200 per group); (4) P9-linear only: the array
spelling (one site `rw_z`, `Item(Param("rw_z"), j)`) gives the same log-likelihood (rtol 1e-12) and
gradient (rtol 1e-10) as the 15 scalar sites at the 3 points.

## P9 with jump times: `refs/models/P9_linear_jumps/`

The `P9_linear` model, plan, data, L5 points and truth solve, with one change: summer4's solver is
`Diffrax(Tsit5(), stepsize_controller=PIDController(rtol=1e-6, atol=1e-9, jump_ts=KNOT_TIMES[1:-1]))`
(summer4 v0.3.0a6 accepts `jump_ts` unchanged; diffrax turns it into a `ClipStepSizeController`). The
controller is recorded in `meta.runs[0].solver.controller` as `class: "PIDController"`, the PID
controller's fields and `jump_ts` = `[14.0, 28.0, ..., 196.0]` (14 interior knots). `accepted_ts` holds
`nextafter(J)` after each jump. Written by `tools/export_summer4.py --case P9_linear_jumps` (about 5
minutes; part of no pixi task yet, run it with `scripts/laptop.sh -e parity python ...`). The L5 keys use
the same solver (`bm` has `run_kwargs["solver"]`), so `L5.grad` is the jump-aware gradient.

**Self-checks** (the exporter raises on failure), besides those of `P9_linear` (1 to 4, with the array
spelling run on the same jump solver): (5) the recorded controller carries the 14 jump times; (6)
summer4's `L5.grad` error against `TRUTH.L5.grad` is at most 1e-4 at all three points on the effective
scale `max(|truth_i|, 1e-3 max|truth|)`; (7) every jump is crossed (a step starts at `nextafter(J)`).
`meta.p9.jump_run` holds the accepted and rejected step counts, the number of jumps crossed and the
per-point gradient error.

## Reproducibility

Two runs of the same exporter agree to rounding, not bitwise: XLA's CPU reductions are not
bitwise reproducible, and the PID step-size controller amplifies that into accepted step times
that differ by up to ~2e-9 between runs (`lotka_tsit5_tight`; 2.6e-10 for `lotka_tsit5`), while
states and gradients agree to ~1e-13. Step times are therefore not a tight target; compare
states, not step times, below rtol ~1e-7. The sanity tests check reproducibility at those levels.

Public API only. Not reachable: adjustment multiplier values as arrays, the initial-population
split plan internals, and expression trees as data (only `repr` strings are exported).
