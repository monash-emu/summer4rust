# Track C: ODE solvers, numerics, SIMD and parallelism in Rust

Research only (web and source reading). Nothing here was built or run. All web sources were accessed on 2026-12-03.

References used throughout:

- **REF** = summer4 `main`, shallow clone, paths relative to the repo root (for example `src/summer4/solvers/resolve.py:16`).
- **diffrax** = v0.7.2 (released 2026-02-18), `patrick-kidger/diffrax` on GitHub.
- **spike** = the earlier s4native spike (a hand-written Tsit5, RKC2, ROCK4 and discrete adjoints in Rust, plus its findings write-up).

## Executive summary

1. summer4's default solve is diffrax `Tsit5` with `PIDController(rtol=1e-6, atol=1e-9)` and all other controller fields at diffrax defaults (pcoeff 0, icoeff 1, dcoeff 0, safety 0.9, factormin 0.2, factormax 10). That is an **I-controller** with exponent 1/5, float64, `dt0 = run(dt=...)`, no `jump_ts`, and diffrax's default adjoint (`RecursiveCheckpointAdjoint`, discretise-then-optimise).
2. diffrax freezes step sizes against differentiation (`stop_gradient` on the step factor). So the gradient numpyro needs is the exact gradient of a Tsit5 map with a fixed step sequence. A Rust **discrete adjoint over a recorded tape** reproduces it exactly, and the spike already did this.
3. Output parity depends on replicating diffrax's *arithmetic*, not just the algorithm. That means the Tsit5 tableau and 5th-order dense output, the RMS error norm scaled by `atol + rtol*max(|y0|,|y1|)`, the clip-to-t1 rule, and the `t1 - t0` step bookkeeping. This note lists every detail (section 1).
4. **No existing Rust crate can match this.** The two serious candidates, `diffsol` (0.20.3, MIT, very active) and `differential-equations` (0.7.1, Apache-2.0), have different controllers (diffsol: PI with a dead-band and a different error scaling) and either lack reverse-mode support for the methods we need (differential-equations) or tie it to their own solver-state types (diffsol). **Recommendation: write our own small solver module** (Tsit5, diffrax-compatible PID, dense output, tape and adjoint, about 600 lines, much of it already proven in the spike).
5. Keep `diffsol` as the candidate for **later implicit methods** (BDF, ESDIRK) behind a trait. Its 2026 releases added discrete adjoints for Runge-Kutta, batching and a sparse/dense backend choice. It can be adopted for implicit work without constraining the explicit path.
6. Linear algebra: **no heavy dependency for the explicit MVP.** The vector field is gathers, scatters and elementwise maths over index arrays, which we hand-write on `Vec<f64>` or slices. Add `faer` when implicit solvers arrive (dense LU, sparse LU). Skip `ndarray` and `nalgebra` in the hot path.
7. SIMD: stable choices are `wide` (simple, fixed width) and `fearless_simd` (v1.3, runtime dispatch). `std::simd` is still nightly (tracking issue #86656 open). With 41 to 160 states, **SIMD within one state vector is of marginal value**; the vector field is gather/scatter-bound. **SIMD across an ensemble** (lanes = parameter sets, masked per-lane controllers) is the real SIMD win on x86, but on aarch64 NEON it is only 2 f64 lanes. Treat it as phase 3.
8. Parallelism: prefer coarse tasks (one chain or setting per task) with release of the Python GIL, and let the caller's thread pool decide. If we use rayon, use a dedicated, explicitly sized pool and many small tasks. The spike's finding (rayon worst under external load) is consistent with static-ish chunking plus spin-then-sleep workers.
9. Floating point: XLA:CPU enables FMA contraction and uses its own transcendental implementations, with fast-math off by default. Bit parity with diffrax is therefore **not achievable or necessary**. Realistic target: identical step sequences in the large majority of runs, relative differences around 1e-10 to 1e-8 on outputs, and gradient agreement around 1e-6 to 1e-8 relative. Rare accept/reject flips can reach about 10x rtol.
10. Experiment plan (section 7) is minutes-scale: SIR then a stratified model, comparing step sequences, saved outputs and gradients against diffrax.

---

## 1. What summer4 uses, and what diffrax does exactly

### 1.1 summer4 configuration (REF)

| Item | Value | Where |
|---|---|---|
| Default solver | `Diffrax(diffrax.Tsit5(), stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol))` | `src/summer4/solvers/resolve.py:26-41` |
| Default tolerances | `DEFAULT_RTOL = 1e-6`, `DEFAULT_ATOL = 1e-9` | `resolve.py:16-17` |
| Other PID parameters | not set, so diffrax defaults (see 1.2) | `resolve.py:39-41` |
| Named solvers | `"heun"`, `"tsit5"`, `"dopri5"` (diffrax classes), plus `"euler"` via a separate fixed-step Euler backend; any `diffrax.AbstractSolver` instance on the expert path | `diffrax_backend.py:11-15`, `euler_backend.py` |
| Controller if the caller gives none to the `Diffrax` backend | `ConstantStepSize()` | `diffrax_backend.py:217-221` |
| `dt0` | `float(spec.dt)`, which is the `dt` argument of `run()`. `run()` requires `dt` | `diffrax_backend.py:251`, `src/summer4/flows/compiled.py:1375` |
| Integration window | `t0 = spec.t0`; `t1 = max(spec.end, last save time of every group)` | `diffrax_backend.py:223-228` |
| `max_steps` | if not given: `max(4096, ceil((t1-t0)/dt) * 64)` | `diffrax_backend.py:230-234`, `src/summer4/solvers/base.py:19-27` |
| `throw` | defaults to `False`, so failure is reported through `SolverInfo.result_code` and not raised | `diffrax_backend.py:235-236` |
| SaveAt | `SaveAt(subs={group: SubSaveAt(ts=group.ts, fn=save_fn), "__summer4_final__": SubSaveAt(t1=True)}, dense=spec.dense)`. `fn` is an observation callback run on the **interpolated** state | `diffrax_backend.py:203-215` |
| Adjoint | not set unless the caller passes one, so diffrax's default `RecursiveCheckpointAdjoint()`. `BacksolveAdjoint` is explicitly unsupported | `diffrax_backend.py:239-244`, docstring at `:155-160` |
| Events / `jump_ts` / `step_ts` | none by default. A caller can pass `event=` or a `PIDController(jump_ts=..., step_ts=...)` through the expert path | `diffrax_backend.py:241-242` |
| Precision | `jax_enable_x64` switched on at `import summer4` (float64), unless `JAX_ENABLE_X64` is set | `src/summer4/__init__.py:3-5`, `src/summer4/_precision/__init__.py` |
| CPU runtime | the XLA:CPU runtime flavour (thunk or legacy) can be selected through `XLA_FLAGS` or `SUMMER4_CPU_RUNTIME`. This affects codegen details, so record it in parity runs | `src/summer4/_cpu_runtime.py` |
| Time-varying inputs | linear, sigmoidal and step interpolation of rates inside the vector field. Step functions are *not* declared to the solver as `jump_ts`, so the PID controller meets the discontinuities by rejection | `src/summer4/timevarying.py:44-132` |

Consequence for the MVP: the first acceptance configuration is exactly **Tsit5 + default-coefficient PIDController (rtol, atol) + float64 + dt0 given + SaveAt ts + final state**. Euler and constant-step Heun/RK4 are trivial additions. Dopri5 needs its own tableau and interpolation. Anything else (jump_ts, events, implicit solvers) is out of MVP scope.

### 1.2 The diffrax algorithm we must replicate

Sources: `diffrax/_step_size_controller/pid.py`, `diffrax/_solver/tsit5.py`, `diffrax/_solver/base.py`, `diffrax/_integrate.py` at v0.7.2 (GitHub raw files, read through the GitHub API).

**PIDController defaults** (`pid.py`, dataclass fields): `norm = optx.rms_norm`, `pcoeff = 0`, `icoeff = 1`, `dcoeff = 0`, `factormin = 0.2`, `factormax = 10.0`, `safety = 0.9`, `dtmin = dtmax = None`. `jump_ts` / `step_ts` make the constructor return a `ClipStepSizeController` wrapper. `rtol` and `atol` are required.

**Error order.** `error_order = solver.order()` for ODEs (base.py: "p == q+1 == order()"). Tsit5 order = 5, so `error_order = 5`.

**Initial step.** summer4 always passes `dt0`, so the Hairer-style `_select_initial_step` is not used. For completeness (if `dt=None` is ever exposed): `scale = atol + |y0|*rtol; d0 = rms(y0/scale); d1 = rms(f0/scale); h0 = 1e-6 if min(d0,d1) < 1e-5 else 0.01*d0/d1; y1 = y0 + h0 f0; d2 = rms((f(y1)-f0)/scale)/h0; h1 = max(1e-6, h0*1e-3) if max(d1,d2) <= 1e-15 else (0.01/max(d1,d2))^(1/order); dt0 = min(100*h0, h1)`. Then `stop_gradient`. With `dt0` given, the first proposed step is `t1 = t0 + dt0`, and the controller state starts as `(prev_inv_err, prev_prev_inv_err) = (1, 1)`.

**Per-attempt logic** (`adapt_step_size`):

```
prev_dt = t1 - t0                                   # computed from the stored times, not a stored h
y1c = y1_candidate; if any(isnan(y1c)): y1c = y0    # NaN guard
scale = atol + max(|y0|, |y1c|) * rtol              # elementwise
scaled_error = rms(y_error / scale)                 # sqrt(mean(q^2)), all components
keep = scaled_error < 1                             # strict
inv = 1 / scaled_error                              # stop_gradient; inf if error == 0
c1 = (icoeff + pcoeff + dcoeff)/order = 1/5         # with defaults: only factor1 active
factor = safety * inv^c1 * prev_inv^c2 * prev_prev_inv^c3
factormin = keep ? 1   : 0.2
factormax = keep ? 10  : safety (0.9)               # a rejected step must shrink
factor = clip(factor, factormin, factormax)         # stop_gradient
dt = prev_dt * factor
next_t0 = keep ? t1 : t0
next_t1 = next_t0 + dt
```

Two details are easy to get wrong:

- `factormin = 1` for accepted steps: an accepted step never shrinks the next one. The spike's `(1.0, 10.0)` / `(0.2, 0.9)` pairs implement this.
- For PI or PID settings the history update is gated (`inv_scaled_error` is only pushed on accepted steps, and replaced by 1 where it is 0 or inf). The default coefficients make c2 = c3 = 0, so the history is unused, but we should implement the full formula so that users who pass `pcoeff`, `icoeff`, `dcoeff` still match.

**Step execution and clipping** (`_integrate.py`). After each attempt `tnext` is clipped to `t1` only when the step was accepted and `tnext > t1 - 100 ulp` (`_clip_to_end`). A rejected step is never clipped (to avoid infinite rejection loops). The loop runs while `tprev < t1` and the result is successful. `max_steps` counts loop iterations (accepted and rejected). On exhaustion the result code becomes `max_steps_reached`.

**Tsit5.** Seven stages, FSAL, order 5, embedded order 4 (Tsitouras 2011). The tableau `a`, `c`, `b_sol`, `b_error` is the published one. The spike reproduced it with `b_error = [0.0017800110522257773, 0.0008164344596567463, -0.007880878010261994, 0.1447110071732629, -0.5823571654525552, 0.45808210592918686, -0.015151515151515152]` and the high-precision `a` rows in `s4native/rust/solver.rs`. (Copy those constants; they were checked against diffrax.) Stage values are `k_i = h * f(t0 + c_i h, y0 + sum_j a_ij k_j)`, so **diffrax's `k` already includes `h`**. The error vector is `sum_i b_error_i k_i`, and `b_sol` is the last row of `a`.

**Dense output.** `_Tsit5Interpolation`: with `theta = (t - t0)/(t1 - t0)` (`linear_rescale`), `y(t) = y0 + sum_i b_i(theta) k_i`, with seven polynomial weights `b_i(theta)` (each of degree 4 in theta; the spike's `interp_b` function has the exact coefficients). The interpolation does not use `y1`.

**SaveAt ts.** After each accepted step, every save time `ts[idx]` with `ts[idx] <= tnext` (not yet saved) is evaluated by the interpolant on `(tprev, tnext]`. Saves at exactly `t0` come out as `y0` (`b_i(0) = 0`). `SubSaveAt(t1=True)` stores the solver's final `y1` (not an interpolant value).

**Differentiation semantics.** The step factor and the initial step are `stop_gradient`ed. So reverse-mode through `diffeqsolve` (default adjoint) differentiates the Tsit5 map *with the realised step sequence frozen* (including the interpolation weights, whose `theta` is therefore constant). The Rust discrete adjoint should do the same: tape `(t_n, h_n, y_n, stages)`, treat `h_n` and `theta` as constants. This is what the spike's `backward` does.

**Parity implementation notes** (each affects whether the step sequence matches):

1. Carry `t0` and `t1` as diffrax does and use `h = t1 - t0` for the stage arithmetic and the next `prev_dt`. The spike used `hh` directly, and `(t + h) - t` is not always `h` in floating point.
2. Stage times are `t0 + c_i * h`. Use the same expression order. Step functions in the vector field compare against these times, so one ulp can move a discontinuity between steps.
3. The error norm is `sqrt(sum(q^2)/n)`. The summation order is a source of ulp noise only (section 6).
4. Strict `err < 1` accept test, NaN guard on `y1`, and `inf`/`0` handling of `inv_scaled_error`.
5. Clip-to-end rule only on accepted steps.
6. `max_steps` counts rejected steps too, and the default value formula above must be copied.

---

## 2. Rust ODE crates (state at 2026-12-03)

Data from the crates.io API and GitHub API on the access date, plus README and docs pages.

| Crate | Version / updated | Licence | Activity | Methods | Notes |
|---|---|---|---|---|---|
| `diffsol` | 0.20.3, 2026-12-01 | MIT | very active (releases every 1 to 4 weeks, 143 stars, about 53k recent downloads) | BDF (NDF), TR-BDF2, ESDIRK34, user SDIRK tableaux, explicit RK with `TSIT45` or user tableau | see below |
| `differential-equations` | 0.7.1, 2026-12-02 | Apache-2.0 | active (519 commits, 82 stars, about 7k recent downloads) | fixed and adaptive explicit RK (DOP853 and others), index-1 DAE, DDE, SDE | generic over a simba `RealField`-based `Real` trait; no reverse-mode support described |
| `ode_solvers` | 0.6.2, 2026-06-07 | Apache-2.0 (badge says BSD-3; inconsistent) | slow (87 stars, last push June 2026) | RK4, Dopri5, Dop853; dense output via `ContinuousOutputModel` | nalgebra vectors; no events; no stiff solvers; about 394k recent downloads, popular but minimal |
| `russell_ode` | 5.6.0, 2026-11-23 | MIT | moderate (209 stars) | DoPri5/8, Merson, Fehlberg, Verner, Radau5 (implicit, DAE), BwEuler | own vector types, sparse Jacobian through faer or optional UMFPACK/MUMPS; dense output; f64 only |
| `peroxide` | 0.43.1, 2026-08-02 | MIT OR Apache-2.0 | active | RK4, RKF45, DP45 and similar as part of a general scientific crate | not a focused ODE library |
| Newer, minor | `ordinary-diffeq` 0.8 (Tsit5 keyword), `numra-ode`, `ivp`, `ruintegrate`, `petir`, `scirs2-integrate`, `numeris` | various | very low recent downloads (under 1,500 in recent downloads each) | various | not evaluated in depth; none show reverse-mode or diffrax-compatible control |
| `sundials-sys` | 0.6.2, 2024-12-25 | BSD-style | stale | bindings to CVODES/IDAS | C library build burden; stale |

No crate on crates.io (searches for `rock4`, `rosenbrock`, `runge-kutta-chebyshev`, `radau`, `tsit5`, "ode solver") offers stabilised explicit methods (RKC/ROCK). The only ROCK4 reference implementation we know of is SciML OrdinaryDiffEq.jl (MIT), which the spike ported.

### diffsol in detail

- **Features** (README, release notes v0.17 to v0.20): sensitivities by forward mode and by a continuous adjoint, plus a **discrete adjoint** ("discretise-then-optimise", step sizes held constant, agrees with forward sensitivities; the book recommends it); `vjp` of a step for Runge-Kutta added in v0.18 (2026-10-20) and `interpolate_vjp` in v0.19; events (root finding and `tstop`); dense output by interpolation; **batching** (ensembles) in the linear-algebra layer since v0.17; `fixed_step` mode (v0.20); `max_number_timesteps` option; nalgebra and faer backends, dense and sparse, optional KLU through SuiteSparse; DiffSL JIT (LLVM or Cranelift, out of scope for us); an optional `autodiff` feature using Rust's `std::autodiff` (nightly).
- **Generic scalar:** the `Scalar` trait requires `Signed + Pow + FromPrimitive + ... + Copy + Send + Sync + 'static` and is implemented for `f32` and `f64`. A dual-number type could implement it in principle, but nothing in the docs suggests this is supported, and we do not need it if we write the adjoint ourselves.
- **Explicit RK restrictions:** the tableau must be stiffly accurate (last row of `a` equals `b`, `c_last = 1`). Tsit5 satisfies this (it is FSAL). Interpolation uses the tableau's `beta` matrix if present, otherwise Hermite interpolation. Its `TSIT45` tableau may therefore not use the same dense output as diffrax's Tsit5 (the docs do not say).
- **Controller** (`ode_solver/pi_controller.rs`, `runge_kutta.rs::factor`): `factor = 0.9 * err^(-ki) [* prev^kp]` with the exponent divided by `order + 1`; a "dead band" (a factor between `max_reduce` and `min_increase` is snapped to 1); NaN error shrinks the step; the error norm scales by `atol + rtol*|y|` using the **new** state `y` (diffrax uses `max(|y0|,|y1|)`); and min/max shrink and growth factors are configurable (`config.rs`). Defaults for those factors were not verified. **It cannot reproduce diffrax's step sequence without changing the crate.**
- **Allocation:** the 2026 releases moved Tableau and BDF onto `SmallVec`/`SmallMat` and added non-allocating LU on nalgebra; step paths appear designed to reuse buffers. We did not verify zero allocation per step.
- **Performance evidence:** the repo runs benchmark CI (`benchmarks_*.yml`). The JOSS 2026 paper is cited from the README. We did not read numbers. No independent evidence for 100 to 1,000 state stiff or non-stiff compartmental models was found.
- **Risk:** the API churns (v0.17, v0.18 and v0.19 all carry "breaking" notes within about six weeks). It is a single-maintainer project, though very active.

### differential-equations in detail

- Wide scope (ODE, DAE, DDE, SDE, PDE helpers). State types: scalar, `[T; N]`, `Vec<T>`, nalgebra, ndarray, faer, or derived structs. Generic float through a `Real` trait built on simba's `RealField`; whether `num-dual` types satisfy it is unverified.
- Events and dense output are listed for ODEs. No sensitivity/adjoint support is documented. Controller details are undocumented on the pages we could read.
- Young (0.7.x, no GitHub releases listed) and wide; the trait-heavy design makes it harder to guarantee zero per-step allocation or to control arithmetic order.

### Build vs buy

Our MVP acceptance criterion is parity with diffrax's controller plus a discrete adjoint whose tape is *ours* (so that VJP calls into our Rust vector field, with parameters and observation callbacks). That argues for building:

| Need | Crate adoption | Own module |
|---|---|---|
| diffrax-identical controller and Tsit5 dense output | would require forking or patching diffsol | a few dozen lines, already proven in the spike |
| Discrete adjoint through accepted steps, saves and observation functions | diffsol's discrete adjoint is tied to its state and problem traits | straightforward; the spike's `backward` is about 60 lines for Tsit5 |
| Zero allocation per step, SoA layouts for ensembles | not controllable | full control |
| Mixed arithmetic order matching (section 6) | no | yes |
| Stiff / implicit methods (BDF, ESDIRK) | **diffsol is the best candidate** | large effort (Newton, linear algebra, sparse patterns) |
| Stabilised explicit methods (ROCK4) for stability-bound models | none | spike has a ROCK4 port with discrete adjoint |

**Recommendation:** build `s4-ode` as our own module: `trait Rhs` (rhs and VJP), `Tsit5` plus `PidController` (diffrax-compatible), Euler and fixed-step RK, tape and adjoint. Put implicit methods behind a trait boundary and prototype a `diffsol` adapter later, accepting that its controller and adjoint will not be diffrax-identical (parity for implicit methods will be at the tolerance level and must be judged against diffrax `Kvaerno5` only if users select it). Revisit ROCK4 after the parity baseline: it halved the solve on the spike's stability-bound Kiribati model.

---

## 3. Linear algebra and arrays

What the vector field needs (REF `src/summer4/flows/compiled.py` and `jax/propertydata.py`): `take` (gather) over compartment indices, `segment_sum` (`compiled.py:213`, `propertydata.py:181`), `.at[...].add` scatter-add and its fused form (`compiled.py:774-795`), small dense matrix products (`grouped @ M`, `compiled.py:156-170`), and elementwise rate expressions with time-varying interpolation. None of these needs a linear-algebra library: they are index loops over precomputed `u32` index arrays. In the spike, the Kiribati model (160 states, 1,494 flows) ran with hand-written loops.

| Library | Version (2026-12-03) | Use for us |
|---|---|---|
| `faer` | 0.24.4 (2026-06-24), MIT, codeberg | best fit when implicit solvers arrive: dense LU, sparse LU/Cholesky, sparse matrices; it is also what diffsol and russell use for sparse work. Not needed in the explicit MVP |
| `nalgebra` | 0.35.0 (2026-05-24) | fine for small dense matrices (mixing matrices); no advantage over a flat `Vec<f64>` in the hot path; skip unless a dependency drags it in |
| `ndarray` | 0.17.2 (2026-01-10) | useful at the Python boundary (`numpy` crate 0.30 exchanges `ndarray` views); do not put it in solver loops |
| `sprs` | 0.11.6 | CSR/CSC for the Jacobian sparsity pattern; faer's sparse types are more capable |

Approach: store state as a flat `Vec<f64>` (SoA across ensemble members later), precompute CSR-style gather/scatter tables at model compile time, and keep all buffers in a reusable workspace struct. Jacobians (for implicit work) should come from model structure (sparse, with the pattern known statically), not from dense finite differences. The spike measured the Kiribati Jacobian at 22% dense, which is why dense Rosenbrock did not pay; sparse implicit methods are a separate question for later.

The VJP of the vector field: each IR node's adjoint is mechanical (adjoint of gather = scatter-add and vice versa; elementwise nodes have analytic derivatives). Hand-written per-node VJPs, tested against `jax.vjp`, avoid dependence on nightly `std::autodiff` (Enzyme, still experimental and needing special build flags and fat LTO as of the 2026 dev-guide) and against the spike's finding that Enzyme gave wrong results early in the time range.

---

## 4. SIMD

### State of the ecosystem (December 2026)

- **`std::simd` (portable_simd):** still nightly-only; tracking issue #86656 is open (last update 2026-08-12). The 2026 survey by Davidoff notes occasional breaking changes, poor `reduce_sum` and trig, and that hardware-width generic code is verbose. Not usable on stable.
- **`wide` 1.7.1** (Zlib OR Apache-2.0 OR MIT, MSRV 1.89): stable, v1.x, broad platform coverage, fixed-width types (`f64x2`, `f64x4`, `f64x8`), includes `exp`/`ln`/trig with unspecified precision. Does not compose with runtime multiversioning; best for fixed `target-cpu` or NEON.
- **`pulp` 0.22.3** (MIT): built for `faer`; native-width vectors and runtime dispatch; fixed-width use is awkward.
- **`fearless_simd` 1.3.0** (Apache-2.0 OR MIT, 2026-11-24, Linebender): the survey's pick for "stable, portable, low unsafe"; multiversioning and `#[simd]` attributes; AVX-512 only on Ice Lake and later and AMD; no trig yet; boilerplate (generic `Simd` parameter).
- **`macerator` 0.6.0:** generic over element type; built for Burn; sparse documentation.
- **Autovectorisation:** works with chunked loops (`as_chunks`) and needs checking in assembly. Float reductions do not vectorise unless reassociation is allowed (see `algebraic_*`, section 6). Gather/scatter autovectorised by LLVM can be slow on AVX-512.
- `multiversion` or `-C target-cpu` for x86 portability; NEON is baseline on aarch64 so no dispatch is needed.

### What benefits in a compartmental vector field

| Operation | SIMD within one state vector | Notes |
|---|---|---|
| Elementwise rate expressions (products of parameters and compartment values, `exp`, `min`, sigmoids) | yes, but n is only 41 to 160 | few instructions per element; overheads of dispatch and masks matter |
| Gather (`take`) of compartment values by index | poor | NEON has no gather; AVX2/AVX-512 gather is slow on many cores |
| Scatter-add into derivative array (flows) | poor | conflicting indices; scalar loop is the norm |
| Segment sums, grouped totals | partial | sort so segments are contiguous, then SIMD reduce |
| RK stage updates `y + sum a_ij k_j`, error norm | yes (n-long axpy loops) | autovectorises with chunking; algebraic reductions for the norm if we accept ordering changes |

Spike evidence: fixed-size arrays and `algebraic_*` gave 0 to 12% (0 to 8% on the larger model). That suggests that the scalar loop is near its limit and hand-vectorising the elementwise portion would move the total by a similar single-digit-to-low-double-digit percentage.

### Ensembles across lanes

Evaluate L parameter sets (or settings) at once, state stored as `[n][L]` (SoA). Elementwise ops and even gather/scatter become **contiguous lane operations**: the gather index is shared by all lanes, so `y[idx[k]]` is a vector load of L lanes, and scatter-add is a vector add. That removes the gather/scatter penalty. Costs and pitfalls:

- **Per-lane adaptivity.** Each lane has its own `t`, `h`, controller state and accept/reject decision. To preserve diffrax parity per lane, run all lanes in lockstep stages with masks: lanes that have finished or been rejected still compute (wasted work) but their state is not updated. This is exactly what `jax.vmap` over `diffeqsolve` does (one `while_loop` that runs until all lanes finish, with per-lane state), so its efficiency characteristics are the same. The step counts must be similar across lanes for efficiency; MCMC chains at different parameter values vary.
- **Width.** aarch64 NEON is 128-bit: 2 f64 lanes. AVX2: 4. AVX-512: 8 (only worth it on Ice Lake or later and AMD Zen 4/5; early Intel throttles). On the main Apple M-series build machine the ideal ensemble speedup is therefore at most about 2x per core, which threads can match more simply.
- **Branches in the vector field** (step functions, conditional flows) turn into selects, and transcendental precision of the SIMD library (wide) is unspecified, which affects parity.

Recommendation: write the scalar path first, with a workspace layout that allows an L-lane variant (index tables shared, SoA state). Prototype ensemble lanes with `wide::f64x4` on a x86 machine and `f64x2` on Apple silicon only after parity is proven. Use autovectorisation for stage updates; look for `fearless_simd` if runtime dispatch on x86 wheels becomes necessary (Python wheels must run on any x86-64 host, so either build for a baseline target or dispatch at runtime).

---

## 5. Parallelism

- Each chain, setting or scenario is an independent solve: embarrassingly parallel at the task level. The cheapest correct design is **one solve per task**, allocation-free after warm-up (workspace per worker), no inter-task data sharing beyond read-only model tables.
- Who owns the thread pool matters more than the pool itself. If numpyro or the sampler already parallelises chains (processes or JAX devices), Rust should stay **single-threaded** and just release the GIL while solving (pyo3 0.30 `Python::detach`, formerly `allow_threads`). Nested parallelism (a sampler pool times a Rust pool) oversubscribes the machine.
- **rayon 1.12.0:** work stealing with worker threads that spin before sleeping, and a pool sized to the core count. The spike found rayon the worst performer under external load (other jobs on the shared machine). The usual mechanism: with a fixed set of per-core threads and a handful of long tasks, one descheduled thread delays the join (straggler), and the spin-wait burns cycles that the external load needs. Mitigations: (a) many more tasks than threads so the last tasks are short; (b) a dedicated `ThreadPoolBuilder` pool with `num_threads` below the core count; (c) avoid `par_iter` over a handful of items; (d) a plain `std::thread::scope` with an atomic work counter, which has no spinning and is trivial to reason about; (e) `RAYON_NUM_THREADS` for users.
- Alternatives such as `chili` or `par-iter` exist but we found no evidence on their behaviour under load. Not recommended before measuring.
- Experiment worth adding: the same workload (for example 32 solves of the stratified model) under three schedulers (rayon default, rayon with a small dedicated pool, scoped threads with an atomic counter), each measured with and without a competing busy loop, run through the machine's benchmark queue.

---

## 6. Floating point and realistic parity

### Rust side

- `f64::algebraic_add/sub/mul/div/rem` were stabilised in **Rust 1.98** (confirmed in `RELEASES.md`); the tracking issue #136469 is closed. They permit the compiler to reassociate and fuse, so results may differ from plain operators, which makes reductions vectorisable. Latest stable at the access date is 1.100.1 (2026-11-27). The spike found 0 to 12% from algebraic ops, so they are an optional, late optimisation that we can enable *only* where parity noise is already unavoidable (error norm, sums over states).
- FMA: Rust never contracts `a*b+c` implicitly. Use `f64::mul_add` explicitly if we want FMA, and know that on targets without hardware FMA it falls back to a slow software path (baseline x86-64 has no FMA; aarch64 always does).
- Determinism: stable Rust on one target produces the same bits every run for the same binary. Different `target-cpu` or algebraic ops change bits.

### XLA/JAX side

- XLA:CPU has `xla_cpu_enable_fast_math` defaulting to **false** (`xla/debug_options_flags.cc`; the `honor_nans/infs/division/functions` flags only apply when fast math is on). That is good: no unsafe reassociation by default.
- However XLA:CPU forms FMAs (`contract` fast-math flag on every float add, sub and multiply, `xla/service/llvm_ir/llvm_util.h`, with a per-function opt-out attribute). So `a*b + c` expressions in the compiled vector field are fused, and our scalar Rust (unfused) differs in the last bit.
- Transcendentals (`exp`, `log`, `tanh`, `expm1` and so on) are XLA's own polynomial or vectorised implementations (`xla/hlo/builder/lib/math.cc` and LLVM IR emitters), not the platform libm. Rust's `f64::exp` uses libm. Expect differences of a few ulp, and `powf`, sigmoids and exponential decay terms (the usual contents of rates) are where they appear.
- Reductions (segment sums, the RMS norm) can be tiled and ordered differently by XLA than by a simple loop.
- Fusion decisions (which intermediates are materialised) do not change the f64 values of individual operations, only whether FMA is formed, so the FMA point above is the main source.
- The CPU runtime flavour (thunk or legacy) in `_cpu_runtime.py` can change codegen details. Record it in every parity run.

### What tolerance is realistic

1. For a **given step sequence**, one step of Tsit5 differs by a few ulp between implementations, and errors accumulate roughly like a random walk over the steps. For a few hundred to a few thousand steps and well-conditioned compartmental dynamics, expect relative differences on saved outputs of order **1e-13 to 1e-10**.
2. The controller is a discontinuous function of the error: if `err` lands within a few ulp of 1 (accept test), or `factor` lands on a clip boundary, the two implementations can take a different step. After one flip the step grids diverge, and the outputs then differ by about the *local truncation error of the method*, which the tolerance bounds. With `rtol = 1e-6`, expect relative output differences up to about **1e-7 to 1e-6** in such cases. Flips are rare for smooth problems but become likelier with step-function inputs (the controller meets them by rejection) and for tight tolerances.
3. Gradients: both implementations differentiate the same frozen-step map, so gradients agree to about **1e-8 to 1e-6 relative** when step sequences match, and to roughly the output-difference scale of case 2 when they do not. Finite-difference checks are not a good parity oracle at rtol 1e-6, because the step controller makes the numerical function slightly non-smooth in the parameters.
4. Proposed acceptance gates (tunable after the first experiments): (a) identical `num_accepted_steps` and `num_rejected_steps` plus step times within 1e-12 relative on at least the SIR and stratified benchmark cases; (b) saved outputs within `max(10*rtol*|y|, 10*atol)` always, and within 1e-8 relative when step sequences match; (c) gradients within 1e-5 relative to diffrax's reverse-mode gradient when step sequences match; (d) any mismatch is reported with the first differing step index.

---

## 7. Recommendation and experiment plan

### Recommendation

1. Write `s4-ode` ourselves, starting from the spike's Tsit5 and adjoint, with the parity details of section 1.2 applied (time bookkeeping, clipping, full PID formula, `max_steps` semantics, result codes).
2. Use plain slices and index tables for the vector field; no linear-algebra crate yet. Add `faer` with implicit work.
3. Scalar first. Keep workspaces SoA-ready; try ensemble lanes only after parity.
4. Parallelism through the caller or a small dedicated pool of scoped threads; release the GIL.
5. Plan a trait boundary for implicit solvers and evaluate a `diffsol` adapter later (its discrete adjoint for Runge-Kutta and batching exist; BDF reverse-mode support was not verified).
6. Re-evaluate ROCK4 for stability-bound models after the baseline, since the spike showed a 2x gain on the 160-state model near a fast mode.

### Experiment plan (dev-scale; each step is minutes; run through the repository's build queue)

**E1. Step-sequence parity on SIR.** Three-compartment SIR, parameters `beta, gamma` fixed, `t in [0, 100]`, `dt0 = 1`, `rtol = 1e-6, atol = 1e-9`. In diffrax use `SaveAt(steps=True, ts=...)` to record accepted `(t_n)` and step counts (`sol.stats`). In Rust record the same. Pass: identical step counts and times to 1e-12 relative. Repeat for `rtol in {1e-3, 1e-6, 1e-9}` and `dt0 in {0.1, 1, 10}` (the last probes the first-step and clipping logic). Also include `t1` not a multiple of `dt0`.

**E2. Output parity on SIR.** Save at 101 grid times plus the final state through the interpolant; compare to diffrax float64. Report max relative error. Add a run with save times that coincide with `t0`, `t1` and step boundaries.

**E3. Gradient parity on SIR.** `jax.jacrev` (default adjoint) of a scalar loss (sum of squared saved infected counts) with respect to `beta, gamma, y0`, against the Rust discrete adjoint. Also compare to central finite differences with a tight reference solve to show the expected noise floor.

**E4. Stratified model.** Take a summer4 test model with age strata and a mixing matrix, about 40 to 160 compartments, with a time-varying (step and linear) parameter. Compare: step sequence, outputs, gradients. Extra case: a step-function rate with a breakpoint at a non-dyadic time to test stage-time arithmetic and rejection behaviour at discontinuities. If the sequences diverge, bisect on the first differing step: compare `err`, `factor` and stage values (dump from both sides) to locate FMA or `exp` differences.

**E5. FMA and transcendental sensitivity.** In Rust, switch the vector field between plain and `mul_add` forms and between libm `exp` and a polynomial `exp`, and measure the rate of step-sequence flips across 200 random parameter draws. This quantifies the achievable parity tolerance (section 6).

**E6. Performance sanity.** Time forward and forward-plus-adjoint on E4 against JAX with the same settings (warm, steady state), recording steps per solve and allocation counts (a counting allocator in the Rust test harness). Use the machine's benchmark queue; rerun if it reports suspect timings.

**E7. Parallel scheduler comparison** (section 5), with and without competing load.

**E8 (later). Ensemble lanes.** `f64x2` (NEON) and `f64x4` (AVX2) lane evaluation of E4 with masked controllers, measured per lane against scalar, reporting wasted-lane fraction across parameter draws.

---

## 8. Open questions for the user

1. **Parity bar:** is "same step sequence for the benchmark models, outputs within about 1e-8 relative" acceptable, or do you require something looser or tighter? Is bit-for-bit with XLA explicitly not required?
2. **Scope of the controller:** is support for non-default `pcoeff/icoeff/dcoeff`, `jump_ts`, `step_ts`, `dtmin/dtmax` and events needed in the MVP, or only the default PID controller, Euler and constant-step Heun/RK4?
3. **Solvers beyond Tsit5:** are Dopri5 and Heun (named in summer4) required, and are stiff solvers (diffrax Kvaerno/Kencarnation) expected in a later phase or are ROCK4-type stabilised methods preferable?
4. **Gradient interface:** will numpyro call Rust through a JAX `custom_vjp` (host callback or XLA FFI), or will sampling itself move to Rust (nuts-rs 0.19.1 exists)? This decides whether the Rust solver must expose a VJP only, or also whole-posterior evaluation.
5. **Who owns parallelism:** should chain-level parallelism stay in Python/JAX, with Rust single-threaded?
6. **Targets:** is x86 (AVX2/AVX-512) a deployment target for wheels, or only Apple silicon and generic x86-64 baseline? That determines whether runtime SIMD dispatch is needed.
7. **Toolchain policy:** is a stable-only policy acceptable (excluding `std::simd` and `std::autodiff`)? Is a minimum Rust of 1.98 (for `algebraic_*`) acceptable?
8. **Float32:** summer4 supports `JAX_ENABLE_X64=0`. Should Rust support f32 at all, or only f64?

---

## Sources (accessed 2026-12-03)

- summer4 `main` (REF), local read-only clone; files cited in section 1.
- diffrax v0.7.2 source: https://github.com/patrick-kidger/diffrax (files `diffrax/_step_size_controller/pid.py`, `diffrax/_solver/tsit5.py`, `diffrax/_solver/base.py`, `diffrax/_integrate.py`), release metadata via the GitHub API.
- diffsol: https://github.com/martinjrobins/diffsol (README; releases v0.17.0 to v0.20.3; `crates/diffsol/src/ode_solver/{explicit_rk.rs,runge_kutta.rs,pi_controller.rs}`; book page `book/src/solve/adjoint_sens.md`); docs: https://docs.rs/diffsol/latest/diffsol/scalar/trait.Scalar.html
- differential-equations: https://github.com/Ryan-D-Gast/differential-equations ; https://docs.rs/differential-equations/latest/differential_equations/
- ode_solvers: https://github.com/srenevey/ode-solvers
- russell_ode: https://github.com/cpmech/russell/tree/main/russell_ode
- crates.io API for versions, dates, licences and download counts (diffsol, differential-equations, ode_solvers, russell_ode, peroxide, faer, nalgebra, ndarray, sprs, wide, pulp, fearless_simd, macerator, rayon, num-dual, nuts-rs, pyo3, numpy): https://crates.io
- Rust releases and tracking issues: https://github.com/rust-lang/rust/blob/master/RELEASES.md (1.98 algebraic float ops; 1.100.1); https://github.com/rust-lang/rust/issues/86656 (portable SIMD); https://github.com/rust-lang/rust/issues/136469 (float_algebraic)
- "The state of SIMD in Rust in 2026": https://shnatsel.github.io/state-of-simd-rust-2026/
- Rust autodiff status: https://rustc-dev-guide.rust-lang.org/autodiff/installation.html ; https://rust-lang.github.io/goals/2026/high-level-ml.html
- XLA: https://github.com/openxla/xla (`xla/debug_options_flags.cc`, `xla/service/llvm_ir/llvm_util.h`, `xla/service/llvm_ir/llvm_util.cc`, `xla/hlo/builder/lib/math.cc`)
- rayon: https://github.com/rayon-rs/rayon/issues/576 (idle spin-wait behaviour); https://docs.rs/crate/rayon/1.12.0/source/FAQ.md
- Spike: s4native `FINDINGS.md` and `rust/solver.rs` (tableau constants, I-controller, discrete adjoint, ROCK4).

Unverified items (flagged in the text): diffsol default shrink/growth factors and whether its Tsit5 dense output equals diffrax's; whether BDF in diffsol has reverse-mode support; whether num-dual types satisfy `differential-equations`' `Real` trait; behaviour of `chili`/`par-iter` under load; exact XLA:CPU transcendental implementations for each function.
