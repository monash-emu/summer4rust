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

`parity-ref` runs `parity/solver_refs.py` then `tools/export_summer4.py --all`. ETA: environment
install a few minutes the first time, then well under five minutes (each case takes seconds).
The `parity` pixi environment holds Python 3.13, summer4 (git, tag `v0.3.0a6`) and summer4's own
`jax06` stack: jax/jaxlib 0.6.x, diffrax 0.7.x, numpyro 0.18.x, equinox. Everything runs in
float64 (`JAX_ENABLE_X64=1`, set again in code).

A single model case: `pixi run -e parity python tools/export_summer4.py --case P3`.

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
(rtol 1e-8, atol 1e-10). Systems and parameters are in `parity/solver_refs.py`.

Schema (one object, compact JSON):

| Field | Meaning |
|---|---|
| `case`, `system {kind, params}` | name; `exp_decay`, `logistic`, `sir`, `lotka` and the parameter values |
| `y0`, `t0`, `t1`, `dt0` | initial state, window, first (or constant) step |
| `method` | `"tsit5"` or `"euler"` |
| `controller` | `"pid"` (diffrax `PIDController`, defaults pcoeff 0, icoeff 1, dcoeff 0) or `"constant"` |
| `rtol`, `atol` | PID tolerances; **`null` for the constant controller** |
| `save_ts`, `ys` | 101 evenly spaced saves on [t0, t1]; `ys[i][j]` |
| `accepted_ts` | step boundaries: `t0`, then the end of every accepted step (`n_accepted + 1` values), from a second solve with `SaveAt(steps=True)`; the generator checks the stats and step count match the main solve |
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

## Posterior: `refs/posterior/P7.json`

Written by `tools/export_posterior.py`: summer4's own numpyro NUTS on P7 (4 chains, vectorized,
500 warmup, 1000 draws, `PRNGKey(0)`, default tree depth). Per site: `mean`, `sd`, `q05`, `q50`,
`q95`, `ess`, `mcse_mean`, `r_hat`; plus divergences and wall time.

## Reproducibility

Two runs of the same exporter agree to rounding, not bitwise: XLA's CPU reductions are not
bitwise reproducible, and the PID step-size controller amplifies that into accepted step times
that differ by up to ~2e-9 between runs (`lotka_tsit5_tight`; 2.6e-10 for `lotka_tsit5`), while
states and gradients agree to ~1e-13. Step times are therefore not a tight target; compare
states, not step times, below rtol ~1e-7. The sanity tests check reproducibility at those levels.

Public API only. Not reachable: adjustment multiplier values as arrays, the initial-population
split plan internals, and expression trees as data (only `repr` strings are exported).
