# Open decisions

Decisions the maintainers need to make. Each has a recommendation. Once a decision is made, it
moves to its own record in this folder (`NNNN-<slug>.md`), and this list keeps a one-line pointer.

Phase 1 of the [plan](../plan.md) doesn't depend on any of these. Phase 2 needs D1–D3.

## Blocking phase 2

**D1. Port summer4's planned unified idiom, not today's `main`.**
summer4 v0.3.0a6 has landed only part of the unified lazy idiom: stages are still
`Literal["run", "step"]` with no post stage, and `OutputExpr` is still a second expression
language. The plan (`plans/unified-lazy-idiom.plan.md`, steps 36–38 and 43) makes rate
expressions the only expression type, with stages `Run <: Step <: Post` checked by type.
*Recommendation:* port the planned design. Rust's typed `Expr<S>` gives the stage typing summer4
plans (step 43). Risk: if summer4 changes its plan, we follow. (Research A, Q1 and B6, B8.)

**D2. How Python users define models.**
(a) Build in summer4 and export to Rust (needs summer4 and JAX installed). (b) A summer4-like
Python API backed by Rust classes. (c) Both.
*Recommendation:* (b) as the product, with (a) kept only as the parity tool (`tools/export_summer4.py`).
(Research A Q2, D Q1.)

**D3. Python callables inside models** (`defer`, `Transform`, `prepare_fn`, FOI `kind=callable`,
`defer` over outputs).
These can't run inside compiled Rust with gradients.
*Recommendation:*
- widen the built-in operation set, including a named `Where(cond, a, b)` and comparison nodes in
  rates (breaks summer4's rule that masks belong to selectors, B4), which covers most uses of
  `defer`;
- add a Rust-side registry of named functions, generic over the scalar type, for the rest;
- no Python callbacks inside the solve in the MVP.

(Research A Q3, Q4, B3, B4, B17.)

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
