# Open decisions

Decisions the maintainers need to make. Each has a recommendation. Once a decision is made, it
moves to its own record in this folder (`NNNN-<slug>.md`), and this list keeps a one-line pointer.

Phase 1 of the [plan](../plan.md) doesn't depend on any of these. D1–D3 are decided, so nothing blocks phase 2.

## Blocking phase 2

**D1.** Accepted: [0001](0001-port-planned-unified-idiom.md).

**D2.** Accepted: [0002](0002-python-api-backed-by-rust.md).

**D3.** Decided: models are pure Rust ([0003](0003-pure-rust-models.md)); hard `where_` included, smooth Hermite-based conditions are the default ([0004](0004-conditions-smooth-first.md)).

## Needed before the MVP is declared

**D4. Toolchain policy.** Stable Rust (conda-forge, currently 1.100.1) is the default and the only
toolchain needed for releases. Enzyme lives in an optional `enzyme` pixi environment with a pinned
nightly installed by rustup, and its CI job may fail without blocking.
*Recommendation:* adopt. (Research B Q1, C Q7, D Q5.)

**D5.** Replaced by [0005](0005-equivalence-not-exact-parity.md): structure is exact; numerics are judged by accuracy against a high-accuracy reference (no worse than summer4), agreement within the solver's tolerance envelope, correct gradients, and unchanged inference (IS efficiency ≥ 0.99, posterior agreement).

**D6. How numpyro reaches Rust in the MVP.** Rust provides model outputs and their VJP as a JAX
`custom_vjp` (forward and backward are `pure_callback`s, batch-aware for `vmap` over chains).
Priors and likelihoods stay in numpyro, so existing calibration code is unchanged. Later: Rust
log-likelihoods, an XLA FFI fast path, a native nuts-rs posterior.
*Recommendation:* adopt. (Research A Q10, Q11; D Q4; C Q4, Q5.)

**D7. Solvers in the MVP.** Euler and Tsit5 with diffrax's PID controller; Heun and Dopri5 when a
model needs them (same RK machinery); no events, `jump_ts` or non-default controller
coefficients; ROCK4 and implicit solvers after the MVP.
*Recommendation:* adopt. (Research A Q7, B14; C Q2, Q3.)

**D8. Parity reference version.** Pin summer4 v0.3.0a6 (commit `95b4015`) and bump on purpose,
regenerating references in the same change.
*Recommendation:* adopt. (Research A Q12; D Q7.)

**D9. The batch of API breaks marked "Adopt"** in [research A §4](../research/A-summer4-architecture.md):
- B1: flat parameter vector with a named layout, plus an optional `#[derive(Params)]`;
- B2: closed operator enums;
- B5: value alignment decided at compile time;
- B6: typed stages;
- B7: separate edge and compartment selector types;
- B10: builder plus an immutable, thread-safe compiled model;
- B11: `Result` errors mapped to summer4's Python exceptions;
- B12: no JIT-cache machinery;
- B13: single-trajectory kernels, with batching by the caller;
- B15: f64 only;
- B16: calendar time handled in Python;
- B18: entry-flow grouping inferred from value kinds.

*Recommendation:* accept as a batch; any can be pulled out for discussion.

## Housekeeping

**D10. Licence.** summer4 is Apache-2.0. summer4rust ports its logic, so it carries Apache-2.0
with a NOTICE crediting summer4.
*Status:* applied provisionally in the first commit; easy to change before outside contributions.

**D11. Minimum versions.** Python ≥ 3.11 for the bindings (abi3), JAX 0.6 to latest in the parity
environment, Rust ≥ 1.98. Wheels for macOS arm64 and Linux x86_64 first.
*Recommendation:* adopt.

## From research E (labelled arrays)

**D12. Outputs are our own small type, with optional axis-kind typestate.** No labelled-array or
AD-tensor crate in the core: summer4's `Output` is time plus one strata axis labelled by a
`PropertyMap`, and its ops are gathers, segment sums and banded maps along time with exact
transpose VJPs on our own tape. Optional typestate on axis kind (`Timed`/`Untimed`;
`Compartments`/`Edges`/`Groups`) turns summer4's run-time errors (`at_times` on a time-free
output, `sum_by` on edges without `side`) into compile errors for Rust-authored code. That breaks
from summer4's single `Output` class. *Recommendation:* own type, adopt the typestate.

**D13. Data and dataframes stay at the edges.** Polars, Arrow and DataFusion have no AD. Targets are
handed in from Python by default; Polars/Arrow loading and export are optional cargo features.
Results return as numpy arrays plus labels, with xarray/pandas built in a thin Python layer.
*Recommendation:* adopt.

Smaller questions to settle when the outputs card is specified (research E §7):
- rolling windows with `min_periods`: keep summer4's NaN rows (zero gradient) or return a mask;
- the `-1e30` failure sentinel: keep it, or also return an explicit failure flag on the Rust path;
- how exactly `to_frame()` column names and `to_pandas()` datetime indexes must match;
- a special-functions dependency (`lgamma`, `digamma`) for NegativeBinomial2 gradients.

## From the phase-2 spec (`docs/specs/expr-model-tape.md`)

The design agent found more break candidates (N1–N16 in the spec). Most are small or behaviour-
preserving. The ones that need a maintainer's eye:

- **N3 (overrides B18):** summer4 picks entry-flow weight groups from the rate expression's
  *syntax*. A rule based on value kinds (B18 as written) would give different numbers for rates
  wrapped in `TableInterp`, a unary op or an interpolation. *Recommendation:* keep summer4's rule
  for parity; withdraw B18.
- **N4 (summer4 bug):** `Split` mapping weights are stacked in key order but indexed by trait code.
  Rust uses trait order. *Recommendation:* report upstream; summer4rust matches summer4 once fixed.
- **N5:** a scalar `Reduce(where)` keeps only rows where the selector is True, while a grouped
  `Reduce` and the force of infection keep True and Unknown. Ported as is; worth confirming it's
  intended upstream.
- **N6, N16:** array parameter shapes are declared at compile time; extra (unused) parameters need
  a policy (error, warning or ignore).

## Jump times outside parity runs

**D14. Pass C0 and step-interpolation breakpoints to the solver as jump times in native models.**
Parity runs of summer4 models keep summer4's behaviour (no jump times). For models authored in
summer4rust, a solver option `jumps: Auto | Off` (default `Auto`) feeds the breakpoints of
`step` and `linear` interpolation, and of hard time switches, to the controller as `jump_ts`.
- *For:* no rejected steps around kinks (summer4's design note: 97 steps with 49 rejected became
  45 with 6 rejected on linear input data); each smooth piece is integrated at full order; the
  step sequence is more stable as parameters move, so less gradient noise at about `rtol`; and
  with the adjoint differentiating through jump-pinned step boundaries (card S-J), correct
  gradients for breakpoints that are parameters, including `step`, whose gradient is otherwise
  exactly zero.
- *Against:* dense knots (a daily data table) cap the step size at the knot spacing, which can
  cost more steps than adaptive stepping over gentle kinks. The likelihood is still kinked when
  a calibrated breakpoint crosses a save or observation time, and Hessians are still
  discontinuous. Calibrated breakpoints must stay ordered.
- *Status (card SJ6, 2026-12-04):* implemented as `jumps="auto"` (default) or `"off"`, see D-sj-1
  and `docs/results/p9-age16.md`. P9-linear NUTS with jump times: 48 of 3200 divergences with
  `PRNGKey(0)` (1.50%) and 27 with `PRNGKey(1)` (0.84%), against 39 without jump times and 17 for
  summer4. The excess over summer4 is **open**; it is not the frozen step times.
- *Recommendation:* `Auto` with a density guard: pin only breakpoints sparser than a threshold,
  or those that are parameters. Steer calibrated changes to smooth Hermite interpolation and ramps
  (0004), which need no jump times and also give smooth Hessians.

## From the phase-3 specs (`docs/specs/saves-outputs-likelihood.md`, `docs/specs/python-bindings.md`)

New break candidates N17–N35 are listed in each spec. The questions below need the maintainers;
the orchestrator's provisional default is in italics.

- **D15. Python package name.** `summer4rust`, or also a namespace under `summer4`?
  *Default: `summer4rust` only; no namespace.*
- **D16. Rust likelihood as the default path.** Once L5 parity holds, should the numpyro bridge use
  the Rust log-likelihood (faster) instead of Rust outputs plus numpyro likelihoods?
  *Default: no for the MVP, opt-in flag; revisit after benchmarks.*
- **D17. Save plan at compile time.** A model is compiled for one save plan, rather than re-lowered
  per plan. *Default: plan at `compile()`.*
- **D18. Research E's smaller questions** are settled provisionally in SOL §8:
  - rolling windows keep summer4's NaN rows, with zero gradient;
  - the `-1e30` failure sentinel stays and gains a status;
  - `to_frame` names match summer4 byte for byte;
  - no `statrs` dependency.

  *Default: accept.*
- **D19. Posterior comparison for the numpyro end-to-end test.**
  *Default: means within an MCSE-based band, posterior sds within 15%; `chain_method="vectorized"`.*
- **D20. Dopri5.** Needed only for P1's second exported run. *Default: a small solver card after M5b.*

## Found while building P9

- **N36 (summer4 bug):** in summer4 v0.3.0a6, multiplying a `rolling(...)` output by a `Param` gives a
  NaN gradient for that parameter (reproduced in isolation). P9 applies `rho` before the rolling
  sum, which gives identical values and a finite gradient. Worth reporting upstream together with N4.

## From card S-J (`docs/specs/jump-times.md`)

**D-sj-1 (provisional id; takes the next D number when it merges). Jump times on by default, and
how equivalence is judged for kinked models.** *Adopted by the maintainers on 2026-12-04: (a), (b)
and (c) below as written.* Implementing D14 raised three questions:
- (a) `jumps="auto"` (Rust `Jumps::Auto`) is the default for **every** summer4rust run. summer4rust
  can't tell a ported summer4 model from a native one, so D14's "parity runs keep summer4's
  behaviour" is kept by the parity harness, not by the library default: a comparison with a summer4
  reference passes exactly the `jump_ts` summer4 used (none for every existing reference). A ported
  model with linear, step or sigmoidal interpolation in time, a time table or a hard time switch
  then takes a different, more accurate step sequence than summer4's default `run`.
- (b) A summer4rust-only keyword `jumps="auto" | "off"` on `CompiledModel.run` and `build_problem`
  (so `BayesianModel(run_kwargs={"jumps": ...})`). summer4 has no such argument; summer4 code that
  passes nothing gets `"auto"`. summer4 v0.3.0a6 itself accepts jump times without an API change,
  through `Diffrax(Tsit5(), stepsize_controller=PIDController(..., jump_ts=...))`.
- (c) Decision 0005 item 3 gets the exemption item 4 already has: where summer4's own error against
  the truth exceeds the envelope (a saved column, an output, an L5 value), agreement for it is
  reported, not asserted, and accuracy binds. Without it, summer4rust at its defaults fails
  agreement with summer4 at its defaults on P9-linear because it is more accurate: summer4's
  default solve is 60 × the envelope off the truth at L3 and 28 × at the L5 `near` value, while
  summer4 with jump times is within about 1 × (measured; spec §1.2).
- *Also for information:* the P9 results page's hypothesis that JAX differentiates through the
  step-size controller doesn't hold for summer4. diffrax stops the gradient of the step factor and
  of `dt0`, and summer4 passes constant `t0`/`dt0`, so both libraries compute frozen-step
  gradients (spec §1.1).
- *Outcome:* the maintainers adopted (a), (b) and (c) on 2026-12-04. Decision 0005 item 3 now
  carries (c). Cards SJ1–SJ5 didn't depend on the answer.

## From the performance track (`docs/specs/perf-track.md`)

Adopted by the maintainers on 2026-12-04, as proposed in the spec. Provisional ids; each takes the next
D number when it lands on `main`.

- **D-perf-1 (provisional id; takes the next D number on main). Adopted 2026-12-04.** `CompileOptions` gains a
  `tape: TapeOptions` field. `TapeOptions` is `#[non_exhaustive]` with public boolean fields
  (`fast_kernels`, `fuse_flows`, `matvec_transpose`, `elide_identity_gather`). `Default` is the fast tape (every
  optimisation on); `TapeOptions::reference()` is today's lowering and interpreter. `Instr` is marked
  `#[non_exhaustive]`, and the same change adds the instructions `FlowAccum`, `MatVecT` and `Transpose`, fields on
  `Tape` and `Pools`, and the methods `Tape::forward_reference`, `Tape::reverse_reference`, `Tape::prefix`,
  `Tape::slot_active` and `Tape::zero_active_adj`. Python is unchanged. Until the fast kernels and lowerings
  exist (cards A2 to A4), the default behaves exactly like the reference wherever a fast form is missing.
- **D-perf-2 (provisional id). Adopted 2026-12-04, as recommended.** Order-changing rewrites stay opt-in: the default
  tape stays exactly equal to the reference interpreter; rewrites that change a summation or product order
  (overlapping adjustment factors, compartment permutation, reassociated reductions) ship behind `TapeOptions`
  flags, default off, until the maintainers accept them under decision 0005 with measured gains.
- **D-perf-3 (provisional id). Adopted 2026-12-04, as recommended.** SIMD baseline: rely on the compiler's baseline
  targets (NEON on aarch64, SSE2 on x86-64) with no runtime dispatch and no SIMD crate. Revisit `pulp` or
  `multiversion` if linux-64 measurements after Phase A show AVX2 would pay.

- **D-perf-4 (provisional id). Adopted by the maintainers on 2026-12-05.** A provided trait method
  `OdeVjp::rhs_vjp_after_rhs` (non-breaking for existing implementors), as in `docs/specs/perf-phase-b.md`.
- **D-perf-5 (provisional id). Adopted 2026-12-05, as public API.** `summer4_solve::SolverKernels` with
  `solve_with_kernels`, `solve_with_tape_kernels` and `adjoint_with_kernels`; `TapeOptions` gains
  `fold_constants`, `solver_reuse_stages` and `solver_vector_loops`, and its documentation covers the solver.
- **D-perf-6 (provisional id). Adopted 2026-12-05.** The adjoint keeps one workspace per solver stage (about
  118 KB at P9), with no stored stage history and no user option.
- **D-perf-7 (provisional id). Adopted 2026-12-05.** Hoists that change gradient summation order move to
  Phase C as opt-in `TapeOptions` flags; exact fusion of parameter adjustment factors joins C1.
- **D-perf-8 (provisional id). Adopted by the maintainers on 2026-12-05.** `TapeOptions` gains
  `activity_index`, `fuse_mul_chains` and `matvec_blocked`; the public tape gains `Instr::MulChain`, the
  `#[non_exhaustive]` `ChainFactor` and `MAX_CHAIN_FACTORS` (`docs/specs/perf-phase-c.md`). A fused masked
  factor's intermediate `Mul` output is no longer written to the workspace; every slot a layout names still is.
- **D-perf-9 (provisional id). Adopted 2026-12-05.** No order-changing rewrite ships in Phase C: none reaches 2%
  at P9. The deferred hoists, layout permutation and reassociated reductions keep the decision-0005 acceptance
  protocol of `perf-phase-c.md` section 7.2 for if one returns.
- **D-perf-10 (provisional id). Adopted by the maintainers on 2026-12-05.** The sliced save tape (card D2,
  `docs/specs/perf-phase-d.md`) is on by default and treated as exact. Edge case: where a branch no save reads
  would turn a zero cotangent into NaN, the sliced gradient is finite where the full tape's was NaN (and refused).
- **D-perf-11 (provisional id). Adopted 2026-12-05, as experimental.** The public step-grid API for the D1
  experiment across the solve, model, outputs and Python crates; `StepControl` becomes `#[non_exhaustive]` and
  `Problem` gains interior state for a frozen grid set between warmup and sampling.
- **D-perf-12 to D-perf-14 (provisional ids). Deferred to their measurements, 2026-12-05.** D-perf-12 (frozen-grid
  sampling protocol) only if the D1 divergence verdict is "supported"; D-perf-13 (accumulator outputs) stays closed
  unless its probe shows at least 5%; D-perf-14 (ensemble lanes) does not start unless all three gates hold.

## From Phase 5 (`docs/specs/cumulative-outputs.md`)

- **D-perf-13 (provisional id). Resolved by the maintainers on 2026-12-07: adopt, on by default.** The
  D2 probe measured `default / obs_saves = 1.084` on P9-linear 64 states, above the 5% gate. Observation
  outputs that summer4 computes as a quadrature of instantaneous flow rates (P9's weekly cases from daily
  `onset`) become exact integrals from hidden accumulator states, with summer4's rule kept behind a switch
  for parity. Carried forward as D-phase5-1.
- **D-phase5-1 (provisional id; takes the next D number on main). Exact observation integrals on by
  default.** `summer4_outputs::Observation { Exact, Trapezoid }` (default `Exact`) on the `OutputSet`,
  `ProblemBuilder::observation` and `narrow_saves`, Python `observation="exact" | "trapezoid"` on
  `CompiledModel.run` and `build_problem`. Accumulators are excluded from the error norm
  (`OdeSystem::error_dim`), so step sequences and model states are bitwise those of the trapezoid run; a
  `Problem` whose targets are all accumulator increments saves them only at the times the targets read.
  Decision 0005 gains "Modelling choices summer4 lacks" (parity runs with `Trapezoid`; accuracy against an
  exact-integral truth; inference reported). *Needs sign-off:* the breaks B1 to B6 of the spec's section
  2.3 (`Quantity`, `PostOpKind`, `InputKind` and `plan::Kernel` gain variants and become
  `#[non_exhaustive]`; `StepLayout` gains a field; default outputs change) and questions Q1 to Q6 of its
  section 9. *Recommendation:* accept all as written in the spec. **Resolved (maintainers, 2026-12-07):** B1 to B6 accepted, with the four enums made `#[non_exhaustive]`; Q1 to Q6 adopted as written (Q3: the error norm covers model states only).
