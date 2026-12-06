# 0005. Equivalence with summer4 is measured by accuracy and inference, not exact parity

- Status: direction from the maintainers, 2026-12-03 ("stop trying to achieve exact parity,
  especially where JAX is demonstrably worse; we need another measure of equivalence"). The
  concrete measure below is the orchestrator's design, adopted unless the maintainers revise it.
  Replaces the numerical levels L1–L5 of D5.
- Context. Chasing JAX bit for bit spends effort on JAX's own artefacts:
  - XLA:CPU reductions aren't reproducible across processes, so diffrax's accepted step times
    differ between two runs of the same code by about 1e-9 relative;
  - JAX's `betaln` (the b ≥ 8 branch) is off by up to 6.9e-5 relative;
  - some results agree to the last bit only by accident of summation order.

  Matching those makes summer4rust no more correct, and sometimes less.

## The measure

summer4rust and summer4 are **equivalent** when each of the following holds.

1. **Structure is identical (exact).** Compartment order, flow edges, weights, masks and
   topological order (former L0) are combinatorics, not floating point, so they stay exact.
2. **Accuracy is at least as good.** Both implementations are scored against a **high-accuracy
   reference**, not against each other:
   - for ODE solutions: a tight-tolerance solve (rtol 1e-12, atol 1e-14) or the closed form where
     one exists;
   - for special functions and likelihoods: arbitrary-precision values (mpmath).

   summer4rust passes when its error is no worse than summer4's at the same settings:
   `err_rust ≤ max(1.5 · err_jax, floor)`, where `floor` is a few ulp of the quantity, or
   `atol + rtol·|y|` for solves.
3. **Agreement stays within the solver's envelope.** Directly between the two, saved states and
   outputs agree to `k · (atol + rtol·|y|)` with `k = 10` at the run's own tolerances. Step counts,
   step times and bitwise equality are **reported, never asserted**.
   - Where summer4's own error against the high-accuracy truth already exceeds the envelope (a
     saved column, an output, an L5 value), agreement for it is reported, not asserted. Accuracy
     (`err_rust ≤ max(1.5·err_jax, envelope)`) still binds. First seen on P9-linear, where
     summer4rust with jump times (the default) is near the truth and summer4 without them is 60
     times the envelope away at L3 (card S-J, 2026-12-04). Comparisons with a summer4 reference
     pass exactly the jump times summer4 used, so this applies only where summer4's own solve
     is the inaccurate side.
4. **Gradients are correct, and agree.** Correctness is shown on summer4rust alone, by finite
   differences, dual numbers and the adjoint identity. Agreement with `jax.grad` is checked to the
   same envelope as in item 3, applied to the gradient.
   - For vector gradients (many parameters whose components differ by orders of magnitude), the
     envelope uses the effective scale `max(|g_i|, 1e-3·‖g‖∞)` per component.
   - Where summer4's own gradient error against the high-accuracy truth already exceeds the
     envelope, agreement for that component is reported, not asserted. Accuracy
     (`err_rust ≤ max(1.5·err_jax, envelope)`) and the finite-difference check still bind. First
     seen on P9-linear, whose 14 interior kinks leave both libraries about 1e-5 off the exact
     gradient for the late knots (card R9a, 2026-12-04).
5. **Inference is unchanged.** This is the test that matters for calibration. For each likelihood
   case:
   - Importance-weight the summer4 posterior draws by `Δ = logp_rust − logp_jax`. The IS efficiency
     must be at least 0.99, and the posterior means must shift by no more than 0.05 posterior sd.
     This is the check the November 2026 spike used to clear its faster solvers.
   - An end-to-end NUTS run through summer4rust must match summer4's run within MCSE-based bands
     for the means and 15% for the sds.

## Modelling choices summer4 lacks

- **Exact observation integrals (D-phase5-1, 2026-12-07).** summer4rust computes a quadrature of
  a flow mass in an `OutputSet` (`integrate_intervals`, `integrate`, `cumulative_integral`) as an
  exact integral by default, from hidden accumulator states; summer4 applies the trapezoid or
  Simpson rule to saved rates. Every comparison with a summer4 reference (items 3 to 5) runs
  summer4rust with `Observation::Trapezoid` (Python `observation="trapezoid"`), as comparisons
  pass exactly the jump times summer4 used. Accuracy (item 2) for exact outputs is scored against a
  truth for the exact-integral model: a tight solve (rtol 1e-12, atol 1e-14) with each integral
  taken by composite Simpson on a 1/64-day save grid. Exact outputs must lie within item 3's
  envelope of that truth; summer4's trapezoid error against it is reported. Inference with exact
  observations is reported (item 5's IS efficiency and mean shifts between the two observation
  models), not asserted: they are different likelihoods. Spec:
  `docs/specs/cumulative-outputs.md`.
- The same rule covers jump times (D-sj-1) and applies to any later default-on choice summer4
  lacks: parity runs with the switch that restores summer4's behaviour; accuracy binds against a
  truth for the model summer4rust actually solves.

## Consequences

- The exporter adds high-accuracy reference solves and mpmath special-function values. Existing
  JAX outputs remain, for envelope checks and as summer4's error baseline.
- The parity harness (`summer4-parity`) gains `assert_equivalent(rust, jax, truth, envelope)`.
  Tests that asserted exact step counts or bitwise values become informational reports.
- Where JAX is less accurate, summer4rust uses the accurate method. For example, `betaln` comes
  from lgamma, not JAX's `algdiv`. The difference is logged as an intended deviation.
- Exact parity remains a useful **debugging** tool when a check in items 2–5 fails. It is not an
  acceptance criterion.
