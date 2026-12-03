# 0004. Conditions: hard `where_` exists, smooth is the default path

- Status: accepted by the maintainers, 2026-12-03 (settles open decision D3, with 0003). The API
  sugar below is the orchestrator's proposal, adopted unless the maintainers object.
- Context: with no Python inside models (0003), summer4's `defer`-with-`jnp.where` has no
  equivalent unless the expression language gains conditions. Hard conditions have two costs for
  calibration: a parameter used only as a threshold gets exactly zero gradient, and a jump in t or
  y makes the adaptive solver reject steps (gradient noise at about `rtol`). summer4's design note
  on smooth interpolators (branch `docs/smooth-interpolators`, commit `fab4fa8`,
  `futureplans/smooth-interpolators.md`, not yet on summer4 `main`) measured this. A hard
  calibrated window gave `∂LL/∂start = 0` and chains that never moved. A smooth order-2 ramp
  matched finite differences and mixed in about 10 leapfrog steps per draw.

## Decision

1. **Smooth interpolation follows summer4's generalised interpolator design:** one Hermite factory,
   `Hermite { order: 0 | 1 | 2, derivs: Rule }`, with the rules `flat`, `centred`, `spline` and
   `monotone`. Its building blocks:
   - a run-stage `KnotDerivs` node and a step-stage `HermiteInterp` node;
   - `ramp(arg, at, width, order)`, the two-knot `flat` Hermite;
   - `staircase` and `window` built as arithmetic on ramps.

   Custom rules are Rust implementations of a `Rule` trait (no Python, 0003). Parity references
   come from the design note's plain-JAX reference module (`smooth.py`) at the pinned commit, and
   follow summer4 once it lands.
2. **Hard conditions are included:**
   - comparisons build a `Cond<S>` (`lt`, `le`, `gt`, `ge`; `and`, `or`, `not`; no float
     equality), a separate type from `Expr<S>`;
   - `where_(cond, a, b)` sends the cotangent to the branch taken and none to the condition.
3. **Users are pushed to the smooth form by the API, not only by the docs:**
   - **Smooth is the short name.** `t.gt(at, width)` builds a smooth condition (`SoftCond<S>`, a
     ramp-valued weight in [0, 1]); it requires a `width` (an `Expr<Run>`, so it can be
     calibrated). Soft conditions compose: `and` is a product, `not` is `1 − w`, `or` is
     `w₁ + w₂ − w₁w₂`. `where_(soft, a, b)` blends: `w·a + (1 − w)·b`. A window is
     `t.gt(start, w) & t.lt(end, w)`.
   - **Hard is explicit.** Hard comparisons live in `summer4::hard` (`hard::gt(t, at)`), which must
     be imported by name. In Python the spelling is `hard.gt(...)`. There is no operator overload
     (`t > at`) for either, so nothing hard is ever written by accident.
   - **Compile-time diagnostics.** `compile()` records a `HardThreshold` diagnostic for every hard
     condition whose operands depend on parameters (zero gradient), and a `Discontinuity`
     diagnostic for every hard condition on t or y. `CompiledModel::diagnostics()` lists them.
   - **Calibration refuses them unless asked.** The gradient entry points (`log_likelihood_and_grad`,
     the numpyro wrapper) return an error for a model with `HardThreshold` diagnostics unless the
     model opts in with `.allow_hard_conditions()`. Running a model forward never refuses.
   - **Time-only hard switches get exact steps.** A hard condition on time with a run-stage
     threshold feeds its switch times to the solver as `jump_ts`, so the controller steps onto
     them instead of rejecting steps around them. This applies only to features with no summer4
     counterpart; parity runs of summer4 models keep summer4's no-`jump_ts` behaviour.

## Consequences

- summer4rust goes beyond summer4 `main` here (the interpolator factory is a summer4 design
  proposal). If summer4's eventual API differs, summer4rust follows it and records the change.
- The solve crate gains `jump_ts` (diffrax `ClipStepSizeController` semantics) after the MVP's
  parity work.
