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

**D5. What "same output" means.** Parity levels against JAX-compiled summer4:

| Level | Compared | Tolerance |
|---|---|---|
| L0 | compiled structure (index arrays, weights, order) | exact |
| L1 | hoisted run-stage values, y0 | rtol 1e-14 |
| L2 | vector field at sampled (t, y) | rtol 1e-12 |
| L3–L4 | trajectories and outputs (Tsit5 + PID), plus step counts | acceptance rtol 1e-6 / atol 1e-9·scale; ~1e-9 expected when step sequences coincide |
| L5 | log-likelihood; gradient | value rtol 1e-6; gradient rtol 1e-5 |

Bit-for-bit agreement with XLA is not a goal: XLA fuses FMAs and has its own `exp`/`log`.
Gradients come from a frozen-step discrete adjoint, which matches diffrax's default adjoint
because diffrax stops gradients through the step-size choice.
*Recommendation:* adopt these tolerances. (Research A Q8, Q9, Q13; C Q1.)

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
