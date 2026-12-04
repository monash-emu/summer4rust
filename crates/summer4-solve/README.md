# summer4-solve

ODE solvers for summer4rust that reproduce diffrax 0.7.2's `Tsit5` + `PIDController` (and `Euler` with
`ConstantStepSize`) step for step, with a discrete adjoint over the accepted steps.

- `solve` / `solve_with_tape`: forward solve with `SaveAt(ts=...)` semantics (dense output of the
  accepting step, `max_steps` failure with `inf` saves).
- `adjoint`: gradients of a loss on the saved states, with the step sequence frozen (as `jax.grad`
  through `diffeqsolve` does).
- `SolveSpec::jump_ts`: times where the vector field is not smooth (diffrax's
  `PIDController(..., jump_ts=...)`); steps end at `prev_float(J)` and restart at `next_float(J)`.
  See `docs/specs/jump-times.md`.
- `testing` (feature `testing`): exponential decay, logistic, SIR, Lotka-Volterra and the forced
  systems with kinked or discontinuous input (used by the jump-time tests), with VJPs.

Run the tests on the build laptop: `scripts/laptop.sh test -p summer4-solve`. The parity test reads
`parity/refs/solver/*.json` and skips when the directory is absent.
