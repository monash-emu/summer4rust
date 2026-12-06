# Spec: jump times at interpolation knots and hard time switches (card S-J, decision D14)

Status: implementation spec, 2026-12-04. Branch base `phase2/p9-age16`. Implements D14
(`docs/decisions/open.md`), which the maintainers asked us to implement. One new question for the
maintainers is raised as **D-sj-1** (section 4.5, and `docs/decisions/open.md`).

Sources:
- diffrax 0.7.2, read from the parity environment's site-packages: `_step_size_controller/clip.py`
  (`ClipStepSizeController`, which `PIDController(..., jump_ts=...)` returns through the metaclass
  `_MetaPID` in `pid.py:89-97`), `_step_size_controller/pid.py` (`adapt_step_size`), `_integrate.py`
  (`loop`, `_clip_to_end`, `save_ts_impl`), `_solver/runge_kutta.py` (FSAL and `made_jump`),
  `equinox/internal/_nextafter.py` (`nextafter`, `prevbefore`).
- summer4 v0.3.0a6 (`solvers/resolve.py`, `solvers/diffrax_backend.py`).
- Decisions 0004 (smooth first; time-only hard switches get exact steps) and 0005 (equivalence),
  spec `conditions-and-hermite.md` §2.5 and §4 (jump-time candidates and the planned solver hook),
  spec `p9-age16-random-walk.md`, results `docs/results/p9-age16.md`.

Every rule below is settled. Where this spec deviates from diffrax it says so; everywhere else
the Rust solver reproduces diffrax's arithmetic step for step.

---

## 0. Summary

| Item | Decision |
|---|---|
| Solver | `SolveSpec::jump_ts: Vec<f64>`; diffrax's `ClipStepSizeController(PIDController, jump_ts)` reproduced exactly: a step that would cross a jump `J` ends at `prev_float(J)`, the next starts at `next_float(J)`, and the first Tsit5 stage is re-evaluated there (no FSAL reuse). `J` itself is never evaluated. |
| What pins | Breakpoints of `linear`, `step` and `sigmoidal` interpolation (scalar knots or a time table) and of Hermite order 0, when the argument is affine in time; switch times of hard time comparisons (existing `JumpSource`). Hermite order ≥ 1, ramps and soft conditions do not pin. |
| Where collected | At compile time by the diagnostics walk (`diagnostics.rs`), from the expression nodes, only under flow rates, adjustments and splits. Evaluated per run from the prepared parameters. No tape change. |
| Guard | Per source, at most 64 breakpoints strictly inside the solve window, unless the breakpoints read parameters. Jumps within `1e-10 · max(1, t1 − t0)` of each other or of `t0`/`t1` are merged or dropped. |
| API | `RunSpec::jumps: Jumps` (`Auto` default, `Off`); Python `jumps="auto" \| "off"` on `CompiledModel.run` and `build_problem` (so `BayesianModel(run_kwargs={"jumps": ...})`). `Auto` has no effect with a constant step. |
| Parity rule | A comparison with a summer4 reference passes exactly the `jump_ts` summer4 used: `Off` for every existing reference, `Auto` for the new reference `P9_linear_jumps`, which is summer4 run with `jump_ts` (summer4 v0.3.0a6 accepts it unchanged). |
| Adjoint | Records each step's start and end separately and recomputes stage 0 at the true start. Jump times are constants of the reverse pass. The gradient w.r.t. a jump time that depends on parameters is deferred (card SJ-G). |
| Expected effect | Measured in diffrax/summer4 (section 1.2): on P9-linear, summer4's gradient error against the truth gradient falls from 1.7e-3–6.1e-3 to 1.4e-6–3.1e-5 (effective scale), rejected steps from 30 to 17. |

---

## 1. Background

### 1.1 The divergence hypothesis, checked against the source

`docs/results/p9-age16.md` hypothesises that summer4rust's adjoint holds the accepted step times
fixed while JAX also differentiates through the step-size controller. The diffrax source does not
support the second half:

- `PIDController.adapt_step_size` puts `lax.stop_gradient` on `inv_scaled_error` (`pid.py:499`) and
  on the step factor (`pid.py:529`, followed by `eqxi.nondifferentiable`), and `init` stops the
  gradient of `dt0` (`pid.py:374`).
- `dt = prev_dt * factor` with `prev_dt = t1 - t0` is differentiable in principle, but summer4 passes
  `t0` and `dt0` as Python floats (`diffrax_backend.py:240-250`) and no `jump_ts`. Every step time
  therefore has a zero tangent, and `jax.grad` is the gradient of the method on the realised step
  sequence. That is what `summer4-solve::adjoint` computes.

So both libraries compute frozen-step gradients, and that difference cannot explain the 1.22%
against 0.53% divergence rates. (Card X3c saw diffrax's default `RecursiveCheckpointAdjoint` give a
gradient 1% away from `DirectAdjoint` on the truth solve, so summer4's gradient is not obviously
identical to the frozen-step gradient either. That is a separate open item; this card doesn't
depend on it.) What jump times *do* fix is measured below. The NUTS rerun (section 6.7) is therefore
a measurement with a stated target, not a confirmation of the hypothesis.

### 1.2 What jump times change (measured)

Measured in the parity environment (diffrax 0.7.2, summer4 v0.3.0a6, JAX x64 CPU) with a throwaway
script. Card SJ2's references reproduce the toy rows (`parity/refs/solver/forced_*`) and the P9
rows (`parity/refs/models/P9_linear_jumps`).

Toy: `dy/dt = -k y + u(t)`, `k = 0.5`, `y0 = 0`, `t ∈ [0, 20]`, `dt0 = 0.1`, rtol 1e-6, atol 1e-9,
knots `0, 2, …, 20` (definition in section 6.2), `jump_ts = 2, 4, …, 18`.

| Case | jumps off: accepted / rejected | jumps on: accepted / rejected |
|---|---|---|
| toy, linear `u` | 71 / 90 | 51 / 7 |
| toy, step `u` | 124 / 258 | 42 / 5 |
| P9-linear in summer4 at `true_params()` | 121 / 30 | 124 / 17 |

P9-linear in summer4 at the three L5 points (`truth`, `near`, `prior_median`), errors against the
exported high-accuracy truth (`TRUTH.L5.*`, Dopri8 at rtol 1e-12 stepping onto the save times).
Gradient error is `max_i |g_i − g_truth,i| / max(|g_truth,i|, 1e-3 ‖g_truth‖∞)` over the 20 sites.

| | truth | near | prior_median |
|---|---|---|---|
| log-likelihood error, jumps off | 5.8e-4 (0.97 × envelope) | 1.9e-2 (**27.8 ×**) | 2.9e-3 (0.21 ×) |
| log-likelihood error, jumps on | 2.5e-6 | 2.2e-6 | 2.8e-3 |
| gradient error, jumps off | 1.7e-3 | 6.1e-3 | 5.1e-3 |
| gradient error, jumps on | 2.8e-6 | 1.4e-6 | 3.1e-5 |
| (P9-smooth, for scale) | 1.8e-5 | 2.0e-5 | 5.0e-5 |

summer4's default P9-linear L3 solve is 60.5 × the envelope off the truth
(`TRUTH.main.err.saves.compartments.env_ratio`); P9-smooth is at 2.0 ×. (Decision 0005 item 4
quotes "about 1e-5" for P9-linear's gradient error; on the effective scale it is 1.7e-3 to 6.1e-3.)

Consequences used below:
- With jumps on, both libraries land near the truth, so summer4rust with jumps on **cannot** agree
  with summer4's default run within `k = 10` envelopes for P9-linear (L3: 60 ×, L5 `near`: 28 ×).
  Agreement is therefore asserted against summer4 run *with* `jump_ts` (section 4.4), and D-sj-1
  asks the maintainers how 0005 should treat this.
- Accepted steps barely change on P9 (+3), and each jump costs one extra RHS evaluation. RHS
  evaluations go from about 907 to 861 per solve; the adjoint replays 124 instead of 121 steps.
  Expect performance to be neutral (± 5%), not faster.

---

## 2. Solver semantics

### 2.1 What diffrax does (0.7.2)

`PIDController(rtol=…, atol=…, jump_ts=J)` returns `ClipStepSizeController(PIDController(...),
step_ts=None, jump_ts=J)` (`pid.py:89-97`). `J` is sorted at construction (`clip.py`
`_none_or_sorted_array`). The pieces:

1. **`init`** (`clip.py` `init`): the inner controller proposes `t1 = t0 + dt0` (clamped by
   `dtmin`/`dtmax`). Then `jump_index = searchsorted(J, t0, side="right")`, the first jump strictly
   after `t0`, and `t1 = min(prevbefore(J[jump_index]), t1)` (`_clip_t` with `prevbefore=True`;
   `_get_t` gives `inf` past the end, so no clip then). `diffeqsolve` then takes
   `tnext = min(tnext, t1_solve)`. A jump equal to `t0` is ignored, because the index is strictly
   after `t0`.
2. **`adapt_step_size`** (`clip.py`): the inner PID returns `(keep, next_t0, next_t1, made_jump =
   False)`, with `next_t0 = keep ? t1 : t0` and `next_t1 = next_t0 + dt`. Then the jump branch:
   - **bump** (`_bump_next_t0`): `na = nextafter(next_t0)`; `mj1 = any(na == J)`;
     `mj2 = any(next_t0 == J)`; then `next_t0 = mj1 ? nextafter(na) : next_t0`, and after that
     `next_t0 = mj2 ? na : next_t0`. A step that ended at `prevbefore(J)` restarts at
     `nextafter(J)`, skipping `J` by two floats. The source comment says why: diffrax doesn't know
     whether the jump is left- or right-continuous. `made_jump = mj1 | mj2`.
   - `next_t1 = max(nextafter(next_t0), next_t1)` (the fix for diffrax issue 713, so the interval
     is never empty).
   - `jump_index` = the first jump strictly greater than the bumped `next_t0`
     (`_find_idx_with_hint`; the hint is only an accelerator), and
     `next_t1 = min(prevbefore(J[jump_index]), next_t1)`.
   - Note: `next_t1` was computed from the *unbumped* `next_t0`, so the step after a jump is two
     floats shorter than `dt`. The PID's next `prev_dt` is the *clipped* step length, so a step
     clipped short at a jump makes the next proposal small (at most 10 × it). diffrax behaves this
     way, and we keep it (section 8, S-J4).
3. **`_integrate.loop`** after `adapt_step_size`: `tprev = min(next_t0, t1)`;
   `tnext = _clip_to_end(tprev, next_t1, t1, t1 − 100 ulp, keep)`. The jump clip comes *before*
   the end clip. On a rejected attempt `made_jump = static_select(keep, made_jump,
   state.made_jump)` keeps the old flag, and the solver state (FSAL `f0`, `first_step`) reverts.
4. **FSAL** (`runge_kutta.py:684-690`): the first stage is evaluated iff `first_step | made_jump`;
   otherwise the stored `f1` of the previous step is reused. After a jump the RHS is evaluated at
   `(nextafter(J), y)`, where `y` is the state at `prevbefore(J)` carried over unchanged.
5. **Saves** (`save_ts_impl`): after an accepted step, every pending save time `≤ state.tnext`
   (the step's end) is interpolated on `[state.tprev, state.tnext]`. A save exactly at a jump `J`
   is therefore *not* taken in the step ending at `prevbefore(J)`. It is taken in the next step,
   `[nextafter(J), …]`, at `theta = (J − nextafter(J)) / h`, a tiny negative extrapolation.
6. **`SaveAt(steps=True)`** records the *new* `tprev` after each accepted step: the step end
   normally, `nextafter(J)` after a jump.
7. `nextafter(x)` / `prevbefore(x)` flush `0` to `±tiny` (`_nextafter.py`), the same as
   `controller.rs`'s `next_up` / `next_down`.

### 2.2 The Rust rules (`crates/summer4-solve`)

**`SolveSpec`** (`spec.rs`) gains

```rust
/// Times at which the vector field is not smooth (diffrax `PIDController(..., jump_ts=...)`, i.e.
/// `ClipStepSizeController`). A step never crosses one: it ends at `prev_float(J)` and the next
/// starts at `next_float(J)` with a fresh first stage. Finite and non-decreasing; values outside
/// `(t0, t1)` have no effect. Only with [`StepControl::Pid`]. Empty: none (the default).
pub jump_ts: Vec<f64>,
```

`SolveSpec::new` sets `jump_ts: Vec::new()`. `validate` adds, in this order after the existing
checks:
- any `jump_ts` element not finite, or `jump_ts[i] < jump_ts[i-1]` →
  `InvalidSpec("jump_ts must be finite and non-decreasing")`;
- `!jump_ts.is_empty()` with `StepControl::Constant` →
  `InvalidSpec("jump_ts needs an adaptive (PID) controller")` (diffrax refuses to wrap a
  non-adaptive controller).

**`Stats`** gains `pub jumps: usize`: "accepted steps that ended at `prev_float` of a jump time
(the next step restarted after it)".

**`controller.rs`** gains

```rust
/// diffrax `ClipStepSizeController`'s jump handling over a sorted `jump_ts` (`clip.py`).
pub(crate) struct JumpClip<'a> {
    ts: &'a [f64],
}

impl<'a> JumpClip<'a> {
    pub(crate) fn new(ts: &'a [f64]) -> Self;
    /// `ts` contains `x` (`==`, as `jnp.any(x == ts)`): `i = ts.partition_point(|&j| j < x)`,
    /// then `i < len && ts[i] == x`.
    fn contains(&self, x: f64) -> bool;
    /// `prev_float` of the first jump strictly after `t`, or `+inf` if none
    /// (`partition_point(|&j| j <= t)`).
    fn clip_before_next(&self, t: f64) -> f64;
    /// `init`: `proposed.min(self.clip_before_next(t0))`.
    pub(crate) fn init(&self, t0: f64, proposed: f64) -> f64;
    /// `adapt_step_size`, jump branch: returns `(next_t0, next_t1, made_jump)`.
    pub(crate) fn adapt(&self, next_t0: f64, next_t1: f64) -> (f64, f64, bool);
}
```

`adapt`, exactly:

```text
na  = next_up(next_t0)
mj1 = contains(na)
mj2 = contains(next_t0)
t0n = next_t0
if mj1 { t0n = next_up(na) }
if mj2 { t0n = na }                       // diffrax applies mj2 after mj1
t1n = max(next_t1, next_up(t0n))
t1n = min(t1n, clip_before_next(t0n))     // prev_float of the first jump > t0n
return (t0n, t1n, mj1 || mj2)
```

`next_up` / `next_down` are the existing flush-to-`MIN_POSITIVE` helpers. All values are finite
here, so `f64::max` / `f64::min` equal `jnp.maximum` / `jnp.minimum`. No allocation, `O(log n)`
per attempt.

**The loop** (`solve.rs::solve_impl`), Tsit5 + PID. Changes are marked ★; the rest is unchanged:

```text
clip = JumpClip::new(&spec.jump_ts)
tnext = pid.initial_t1(t0, dt0, t_end)
★ if jumps non-empty { tnext = clip.init(t0, tnext) }
tnext = tnext.min(t_end)
tprev = t0; first = true; ★ made_jump = false
loop while tprev < t_end && steps < max_steps:
    ★ tsit5_step(..., eval_first = first || made_jump, ...)   // was `first`
    (keep, next_t0, next_t1) = pid.adapt(...)
    ★ (next_t0, next_t1, mj) = if jumps non-empty { clip.adapt(next_t0, next_t1) } else { (next_t0, next_t1, false) }
    new_tprev = next_t0.min(t_end)
    new_tnext = clip_to_end(new_tprev, next_t1, t_end, floor, keep)
    if keep:
        saves: every pending save_ts[i] <= tnext, theta = (t - tprev) / (tnext - tprev)   (unchanged)
        ★ tape: t_ends.push(tnext); ts.push(new_tprev); y_starts as now
        y = ycand; swap(f0, fnew); first = false
        ★ made_jump = mj; if mj { stats.jumps += 1 }
    else:
        rejected += 1        // made_jump unchanged (diffrax static_select)
    tprev = new_tprev; tnext = new_tnext
```

- `eval_first` makes `tsit5_step` evaluate `f0 = f(tprev, y)` (it is `first` today). After a
  rejected attempt that followed a jump, `made_jump` is still true and `f0` is evaluated again
  (diffrax does the same).
- Euler and `StepControl::Constant` never see jumps (`validate` refuses them).
- With `jump_ts` empty, every branch marked ★ is a no-op and the arithmetic is bitwise today's:
  `ts.push(new_tprev)` equals `ts.push(tnext)` for a kept step, because `next_t0 = t1 = tnext ≤
  t_end`.

### 2.3 Floating-point edge cases (all follow from 2.1 and 2.2; the tests in 6.1 pin them)

| Situation | Result |
|---|---|
| `J ≤ t0` | ignored: init clips at the first jump `> t0`. A jump exactly at `t0` is not pinned at init; diffrax's quirk of bumping a *rejected* first attempt to `next_float(t0)` (`mj2`) is reproduced, but the model collector never produces such a jump (3.4). |
| `J ≥ t1` | no effect: a clip at `prev_float(J) ≥ prev_float(t1)` is above `t1 − 100 ulp`, so `_clip_to_end` sets a kept step's end to `t1` as it would without the jump. |
| `t1 − 50 ulp ≤ J < t1` | bitwise the same step sequence as without the jump (the clipped end `prev_float(J)` is still above `t1 − 100 ulp`). |
| A save time equal to `J` | saved from the step starting at `next_float(J)`, `theta ∈ (−1e-15, 0)` (`SaveRec::InStep` with that step). `dense_weights` is a polynomial and is exact there to rounding. |
| A save time equal to `prev_float(J)` | saved in the step ending there, `theta = 1`. |
| Two jumps 1–2 ulp apart, or `J = next_float(t0)` | diffrax makes a zero-length or 1-ulp step and the PID then needs about 16 steps to grow back. Reproduced as is; the model collector merges such jumps (3.4), so it can't happen through `Jumps::Auto`. `theta` for a zero-length step is 0 (existing guard). |
| Duplicates in `jump_ts` | harmless (`contains` and `partition_point` behave as `any`/`searchsorted`). |
| `max_steps` reached between `prev_float(J)` and `next_float(J)` | impossible: both belong to one controller decision. |

### 2.4 The tape and the adjoint's view of steps

`Tape` (`solve.rs`):
- `ts` keeps its public meaning through `step_times()`: `t0`, then the *start of the next step*
  after every accepted step (diffrax's `SaveAt(steps=True)`). It equals the step end except after
  a jump, where it is `next_float(J)`; the last entry is `t1`. Update the doc comment of
  `step_times()` to say so.
- **new** `pub(crate) t_ends: Vec<f64>`, the end of each accepted step (`accepted` entries), with
  `pub fn step_ends(&self) -> &[f64]`. `solve_with_tape` reserves it like `ts`.
- So accepted step `s` integrates `[ts[s], t_ends[s]]`, with `h = t_ends[s] − ts[s]`, exactly as
  in the forward pass.

`adjoint.rs`: `let t0 = tape.ts[s]; let t1 = tape.t_ends[s];` replaces `t1 = tape.ts[s + 1]`.
Nothing else changes. Stage 0 is already recomputed as `rhs(t0, y_s)` at the step's own start,
which is the forward pass's value whether it came from FSAL (`t0 = previous end`, identical) or
from the post-jump re-evaluation (`t0 = next_float(J)`). The carried state is the identity across
the two-float gap, so the cotangent passes through unchanged. See section 5.

---

## 3. Where the breakpoints come from

### 3.1 Which nodes pin

| Node | Pins at | Why |
|---|---|---|
| `Interp { kind: Step }` | every breakpoint | right-continuous jump |
| `Interp { kind: Linear }` (also `Hermite` order 0 through `call`, which builds this node) | every breakpoint, including the first and last (flat extension outside) | C0 kink |
| `Interp { kind: Sigmoidal }` with `n ≥ 2` | every breakpoint | C0 kink: both one-sided slopes at a knot carry the same factor `D = sc · s · g₀(1 − g₀)` but different neighbouring `Δy/Δx`; at summer4's default `sharpness = 1.0`, `D ≈ 0.96` ("linear-equivalent", `expr.rs`), so the kink is nearly as large as linear's |
| `HermiteInterp { order: 0 }` (from `call_array`) | every breakpoint | piecewise linear |
| `TableInterp { kind: Step \| Linear \| Sigmoidal }` | every entry of `times` | as above |
| `Where` with a hard `Cmp` affine in time (the existing `JumpSource`, spec `conditions-and-hermite.md` §2.5 S3) | `τ = (c − a)/b` | jump |
| `Interp { Linear \| Sigmoidal }` with `n = 1`, `Interp { Sigmoidal }` with `n < 2` | nothing | constant |
| `HermiteInterp { order: 1 \| 2 }`, `ramp`/`staircase`/`window` (smoothstep, smootherstep), soft conditions, `GaussianPulse` | nothing | C1 or smoother: 0004's smooth path needs no jump times |
| `Unary { Floor }` of time, `Lookup` indexed by time | nothing in this card | an unbounded family of jumps (one per integer); a follow-up (section 9) |

Only nodes reached from **flow rates, adjustments and dynamic splits** (`RootLoc::FlowRate`,
`Adjustment`, `Split`) pin. Nodes reached only from saves, outputs or the initial population don't
affect the vector field and never pin. The existing walk already attributes a shared node to the
first root that reaches it, and flows are walked first.

### 3.2 The argument must be affine in time

For interpolators, the argument must normalise to `a + b · Time()` with run-stage scalars `a`, `b`,
using the existing `Cx::affine` (the forms of S3). Breakpoint `x_k` then maps to
`τ_k = (x_k − a) / b`. For `arg = time()`, `affine` returns `(Const 0, Const 1)`, and
`(x − 0) / 1 = x` exactly in IEEE arithmetic, so P9's jump times equal its knots bitwise. If the
argument isn't affine (it depends on state, or `Time` sits under a nonlinear op), the node doesn't
pin.

Each breakpoint must pass the existing `Cx::run_scalar`: constants, scalar parameters and
`Unary`/`Binary` arithmetic over them. If any breakpoint of a node fails it (for example a `Call`),
the whole node doesn't pin. For `TableInterp`, `times` are constants (`Node::Const(times[k])` is
built as the `x_k` node).

### 3.3 Constant and parameter breakpoints

- **Constant** (P9: `constant(14.0 * k)`): `τ` is a constant expression.
- **Parameter-dependent**: `τ` reads parameters; it is evaluated per run from `Prepared::p()` by
  the existing `JumpSource::eval`, so the forward solve pins the knot wherever the current
  parameters put it. Such nodes already carry a **refusing** `HardThreshold` (spec
  `conditions-and-hermite.md` S2), so gradient-based calibration still needs
  `allow_hard_conditions()`. This card doesn't switch on the S5 downgrade; card SJ-G does
  (section 5.2).

### 3.4 From groups to the solver's list (per run)

`CompiledModel::jump_plan(prepared, t0, t1)`:

1. `span = t1 − t0`; `merge = JUMP_MERGE_REL * span.max(1.0)` with `JUMP_MERGE_REL = 1e-10`.
2. For each group (one node, or one hard `Cmp`): evaluate every `τ` with `JumpSource::eval`; keep
   finite values with `t0 + merge < τ < t1 − merge`.
3. **Density guard:** if the group reads no parameters and keeps more than
   `MAX_JUMPS_PER_GROUP = 64` values, skip the whole group (record its index in `skipped`).
   Groups that read parameters are never skipped (D14: "or those that are parameters").
4. Concatenate the kept values; sort with `f64::total_cmp`; then merge: walk in order, keep the
   first value, and keep each next value only if it exceeds the last *kept* value by more than
   `merge`. This also removes exact duplicates.
5. Return `JumpPlan { times, skipped }`.

Why these numbers (settled, section 8): 64 per source keeps a weekly data table over a 210-day run
(30 knots) and P9's 14 interior knots, and drops a daily table over the same run (209). D14's
concern: dense knots cap the step at the knot spacing. `1e-10 · span` (2e-8 days on P9) sits far
above the two-ulp skip, so diffrax's zero-length-step pathology (2.3) can't happen. It's also far
below any kink spacing that matters: a kink ignored at that distance from a step start perturbs a
fifth-order step by much less than `rtol`.

### 3.5 Code (`crates/summer4-model/src/diagnostics.rs`; no tape files)

```rust
/// What a jump group pins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JumpOrigin {
    /// A hard comparison on time (`Where`).
    Cond,
    /// `Interp` over scalar knots, by kind.
    Interp(InterpKind),
    /// `TableInterp` over constant times, by kind.
    TableInterp(InterpKind),
    /// `HermiteInterp` of order 0.
    HermiteOrder0,
}

/// One source of jump times: the switch time of one hard time comparison, or the breakpoints of
/// one interpolator in time (spec `jump-times.md` §3). Collected at compile time, evaluated per run.
#[derive(Clone, Debug)]
pub struct JumpGroup {
    /// The root holding the node (a flow rate, adjustment or split).
    pub location: RootLoc,
    /// What kind of node.
    pub origin: JumpOrigin,
    /// The node, as text (`py_repr`).
    pub node: String,
    /// One switch time per breakpoint (one for `Cond`).
    pub taus: Vec<JumpSource>,
    /// The parameters the switch times read (sorted; empty for constant knots).
    pub params: Vec<ParamPath>,
}

/// The jump times of one solve (`CompiledModel::jump_plan`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JumpPlan {
    /// Sorted, merged, strictly inside the window.
    pub times: Vec<f64>,
    /// Indices into `CompiledModel::jump_groups()` skipped by the density guard.
    pub skipped: Vec<usize>,
}

/// At most this many breakpoints of one parameter-free group are pinned (spec §3.4).
pub const MAX_JUMPS_PER_GROUP: usize = 64;
/// Jumps closer than this times `max(1, t1 - t0)` are merged (spec §3.4).
pub const JUMP_MERGE_REL: f64 = 1e-10;
```

- `Analysis` gains `pub(crate) jump_groups: Vec<JumpGroup>`, filled by the same walk. `Cx::site`
  gains arms for `Interp` (all kinds), `TableInterp` and `HermiteInterp { order: 0, .. }`, each
  calling a new `Cx::interp_jumps(loc, origin, node, breakpoints: &[NodeRef] | times: &[f64], arg)`,
  which pushes a group when `loc` is a flow rate, adjustment or split, `affine(arg)` succeeds and
  every breakpoint is `run_scalar`. `Cx::cond` pushes a `Cond` group with `taus = vec![jump]`
  whenever it computes `jump: Some(..)` and `loc` qualifies. Existing diagnostics are **not**
  changed (no new `Diagnostic` variants; sigmoidal and table sites still report nothing there).
- `impl CompiledModel`:
  - `pub fn jump_groups(&self) -> &[JumpGroup]`
  - `pub fn jump_plan(&self, prepared: &Prepared<'_>, t0: f64, t1: f64) -> JumpPlan` (3.4)
  - `jump_times(&self, prepared)` keeps its signature and becomes "every group's `τ` at these
    parameters: finite, sorted, exactly deduplicated, no window, no guard". Its doc loses
    "Description only; nothing feeds them to the solver yet (card S-J)".
- `lib.rs` re-exports `JumpGroup`, `JumpOrigin`, `JumpPlan`, `MAX_JUMPS_PER_GROUP`,
  `JUMP_MERGE_REL`.

---

## 4. API

### 4.1 Rust (`crates/summer4-model/src/run.rs`)

```rust
/// Whether the solver is told where the vector field has kinks and jumps (decision D14,
/// `docs/specs/jump-times.md`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Jumps {
    /// Pass the breakpoints of time interpolators and hard time switches to an adaptive
    /// controller as jump times (density guard applied, `CompiledModel::jump_plan`). No effect
    /// with a constant step.
    #[default]
    Auto,
    /// No jump times: the step sequence of summer4 (diffrax without `jump_ts`).
    Off,
}
```

- `RunSpec` gains `pub jumps: Jumps` (doc: "Jump times; `Jumps::Auto` unless comparing with a run
  that had none").
- `SolverChoice` is unchanged: it mirrors summer4's `solver=` argument, and jumps are independent
  of the method.
- `SaveSchedule` gains

  ```rust
  /// Set `solve.jump_ts` for `jumps` at `prepared`'s parameters: `Auto` with a PID controller
  /// takes `model.jump_plan(prepared, solve.t0, solve.t1).times`; otherwise it is emptied.
  pub fn set_jumps(&mut self, model: &CompiledModel, prepared: &Prepared<'_>, jumps: Jumps);
  ```

  `SavedModel::run` and `SavedModel::run_with_tape` (`grad.rs`) call
  `sched.set_jumps(&self.model, prepared, spec.jumps)` right after `SaveSchedule::new`. Those two
  are the only solve paths (`Problem`, `forward_batch` and the Python `run` all go through them).
  `RunTape::solve_spec()` exposes the list used.
- The literal `RunSpec { .. }` constructions (about 20; the compiler lists them) get `jumps:` (list in card SJ3).

### 4.2 Python (`crates/summer4-py`)

- `CompiledModel.run(params, y0=None, *, t0, t1=None, dt, steps=None, save=None, solver=None,
  epoch=None, rtol=None, atol=None, max_steps=None, throw=None, outputs=None, jumps="auto")`.
- `build_problem(..., drop_unused_free=False, jumps="auto")`. `BayesianModel` forwards
  `run_kwargs` to `build_problem` unchanged, so `run_kwargs={"jumps": "off"}` works with no change
  to `calibration.py`.
- Conversion (`outputs.rs`, next to `solver_of`):
  `pub(crate) fn jumps_of(j: Option<&Bound<'_, PyAny>>) -> PyResult<Jumps>`: `None` (argument
  absent) or `"auto"` → `Auto`; `"off"` → `Off`; another string →
  `ValueError("jumps must be 'auto' or 'off', got 'xyz'.")`; a non-string →
  `TypeError("jumps must be 'auto' or 'off', got int.")` (using `type_name`).
- Docstring sentence appended to `run`: "`jumps` is `'auto'` (the default: breakpoints of linear,
  step and sigmoidal interpolation in time, time tables and hard time switches are passed to the
  adaptive controller as jump times, decision D14) or `'off'` (the step sequence summer4 takes).
  It is a summer4rust extension; summer4's `run` has no such argument."
- `SolverInfo` is unchanged (summer4's fields). `num_accepted_steps` / `num_rejected_steps` show the
  effect.

### 4.3 summer4 and `jump_ts`

summer4 v0.3.0a6 accepts jump times with no API change. `run(solver=...)` and
`BayesianModel(run_kwargs={"solver": ...})` take a backend object, and
`Diffrax(diffrax.Tsit5(), stepsize_controller=diffrax.PIDController(rtol=1e-6, atol=1e-9,
jump_ts=knots))` passes the controller straight to `diffeqsolve` (`diffrax_backend.py:226-257`,
`resolve.py:120-128`). Only the `rtol=`/`atol=` sugar can't express it. The exporter therefore
builds that backend for the equivalence reference (card SJ2), and summer4's own defaults are
untouched.

### 4.4 The parity rule

**A summer4rust run compared with a summer4 reference uses exactly the jump times summer4 used.**
- The exporter records them: `meta.runs[i].solver.controller.jump_ts` (a list) is present iff the
  summer4 controller had `jump_ts`.
- Rust harness (`summer4-parity/src/outputs.rs`): `tsit5_run` sets `jumps: Jumps::Off` when the
  field is absent, and `Jumps::Auto` when present. The new `pub fn run_jump_ts(run: &Value) ->
  Option<Vec<f64>>` returns it, so tests assert that `jump_plan(...).times` equals it bitwise.
- Python harness (`tests/ladder_runs.py::solver_kwargs`): adds `"jumps": "off"` or `"auto"` by the
  same rule. `tests/p9_calibration.py::build` passes `jumps=` through `**run_kwargs`.
- So every existing reference comparison runs with `Off` and is unaffected. The new reference
  `P9_linear_jumps` runs with `Auto` and is compared like for like.
- Step counts and times stay reported, never asserted (0005). The solve crate's diffrax parity
  tests assert exact step counts, as today, including the new jump cases.

### 4.5 Decision for the maintainers: D-sj-1 (provisional id)

Written up in `docs/decisions/open.md`. In short:
- (a) `Jumps::Auto` is the default for every summer4rust run. A summer4 model ported to
  summer4rust can't be told apart from a native one, so D14's "parity runs keep summer4's
  behaviour" is implemented by the parity rule (4.4), not by the library default. A ported model
  with kinked inputs gets a different, more accurate step sequence than summer4's default `run`.
- (b) A summer4rust-only keyword, `jumps=`, on `run` and `build_problem`.
- (c) Decision 0005 item 3 gets the exemption item 4 already has: where summer4's own error against
  the truth exceeds the envelope (a saved column, an output, an L5 value), agreement for it is
  reported, not asserted; accuracy binds. Without it, summer4rust at its defaults is
  "non-equivalent" to summer4 at its defaults on P9-linear precisely because it is more accurate
  (60 × and 28 × the envelope, section 1.2).

Orchestrator default until the maintainers answer: (a), (b) and (c) as written. Cards SJ1–SJ5
don't depend on the answer, because every summer4 comparison follows 4.4. Only the wording of
results pages and of 0005 waits for it.

---

## 5. Adjoint

### 5.1 Fixed jump times (this card)

The discrete adjoint differentiates "Tsit5 on the realised steps" (`adjoint.rs` module doc).
- Jump-pinned boundaries are realised step boundaries like any other; the only new fact is that
  step `s + 1` starts two floats after step `s` ends.
- With `t0 = ts[s]`, `t1 = t_ends[s]` (2.4), stage times, `h` and the stage-0 recomputation match
  the forward pass exactly; the state map across the gap is the identity.
- For constant knots, `τ` has no parameter dependence, so no gradient w.r.t. jump times exists to
  compute.
- Saves taken at a jump time (`theta` slightly below 0) back-propagate through `dense_weights(theta)`
  as any other save.
- No change to `OdeVjp`, `rhs_vjp` or the model's reverse tape.

### 5.2 Parameter-dependent jump times

- **In scope now:** the forward solve pins them at their current values. The gradient is the
  frozen-boundary gradient: the pointwise partials through the node's own VJP (`interp::rev`'s
  `Wrt::Xp` for linear and sigmoidal; zero for step and hard `Cmp`), with the boundary treated as
  a constant.
  - For C0 sources (linear, sigmoidal), the boundary term of the exact derivative is
    `λ(τ)·(f(τ⁻) − f(τ⁺))·∂τ/∂θ = 0`, so the frozen-boundary gradient is consistent to the
    solver's error. That's better than without jumps.
  - For discontinuous sources (step, hard `Cmp`), the missing term is nonzero and the gradient is
    wrong (zero, as today).
  - Both kinds keep their **refusing** `HardThreshold`, so nothing changes for calibration.
- **Deferred (card SJ-G, not scheduled):** differentiate pinned boundaries.
  - For each jump `J` crossed between steps `s` and `s + 1`, accumulate
    `J̄ = ∂L/∂t_end(s) + ∂L/∂t_start(s+1)`. That covers the stage-time and `h` dependence of both
    steps and the `theta` dependence of their saves; for a continuous state it reduces to
    `λ_{s+1}·(f(J⁻, y) − f(J⁺, y))` plus dense-output terms.
  - Then route `J̄` into `H̄[τ]`, which requires lowering `JumpSource.tau` onto the run tape as an
    `H` entry (`conditions-and-hermite.md` §4).
  - Then switch on the S5 downgrade (refusing → informational) for groups whose parameters all sit
    inside `τ`.
  - Its acceptance (from that spec): a calibrated hard time switch's gradient matches finite
    differences.
  - This touches `lower.rs`/run-tape layout, so schedule it after the performance track's
    instruction-set change.

---

## 6. Tests and acceptance

Tolerances state their source. "Asserted" binds; "reported" prints only. Workers run narrow
filters (section 7.2).

### 6.1 Solve crate unit tests (card SJ1, new `crates/summer4-solve/tests/jumps.rs`)

Test systems (in `testing.rs`, feature `testing`, each with a hand-written VJP; parameters `[k]`):

```rust
/// `dy = -k y + u(t)`, `u` linear through the knots `(2j, V[j])`, `j = 0..=10`, flat outside.
pub struct ForcedLinear { pub k: f64 }
/// `dy = -k y + u(t)`, `u(t) = W[#{j : 2j <= t}]` (right-continuous step), `W = V ++ [0.5]`.
pub struct ForcedStep { pub k: f64 }
/// `V = [0.0, 1.0, 0.2, 1.5, 0.3, 1.2, 0.0, 0.8, 0.1, 1.0, 0.5]`.
pub const FORCED_VALUES: [f64; 11];
/// The interior knots `2, 4, ..., 18`.
pub fn forced_jumps() -> Vec<f64>;
```

`ForcedLinear::rhs` evaluates `u` as `lo + (t − x0) / (x1 − x0) * (hi − lo)` on segment
`i = search_right(t).clamp(1, 10)`, with flat extension. `u` doesn't depend on `k`, so
`p_bar += -y v` and `y_bar += -k v`.

Common spec: `SolveSpec::new(0.0, 20.0, 0.1, linspace(0, 20, 41))`, PID rtol 1e-6, atol 1e-9,
`y0 = [0.0]`.

| Test | Assertions |
|---|---|
| `jumps_cut_rejections_linear` | off: `rejected >= 60` (diffrax 90, Rust 104; the two libraries' jumps-off sequences diverge after the first kink, 6.2). On (`jump_ts = forced_jumps()`): `rejected <= 10`, `accepted <= 60`, `stats.jumps == 9`, `status == Success`. (diffrax: 71/90 → 51/7, section 1.2.) |
| `jumps_cut_rejections_step` | off: `rejected >= 200`; on: `rejected <= 10`, `accepted <= 50`, `stats.jumps == 9`. (diffrax: 124/258 → 42/5.) |
| `steps_land_on_jumps` | for each `J`: `step_ends()` contains `prev_float(J)` exactly and `step_times()` contains `next_float(J)` exactly; no step interval `[ts[s], t_ends[s]]` contains any `J` in its closure. |
| `fsal_restarts_after_jump` | A recording wrapper (`RefCell<Vec<f64>>` of every `rhs` time) around `ForcedStep`: no recorded time lies in `(prev_float(J), next_float(J))` (so `J` is never evaluated); `next_float(J)` is recorded at least once for each `J`; `1 + 6·(acc + rej) + jumps ≤ rhs_evals ≤ 1 + 6·(acc + rej) + jumps + rej`. |
| `save_at_jump_uses_post_jump_step` (a `#[cfg(test)]` unit test in `solve.rs`, because `SaveRec` is `pub(crate)`) | `save_ts = [4.0]` (a jump): the `SaveRec` is `InStep { step, theta }` with `ts[step] == next_float(4.0)` and `-1e-15 < theta < 0`. Through the public API (in `jumps.rs`): `step_times()` contains `next_float(4.0)`, and a second solve with `save_ts = [prev_float(4.0)]` (same `step_times()` bitwise) saves a `y` within 1e-14 (absolute) of the first. |
| `empty_jumps_are_bitwise_unchanged` | `ExpDecay`, `Sir`, `Lotka` cases of `solver.rs` with `jump_ts = vec![]` against a run with `jump_ts = vec![t1, t1 + 1.0, -1.0]` (all outside `(t0, t1)`): identical `ys`, `ts`, `stats`, `step_times()` (bitwise). |
| `jump_within_50_ulp_of_t1_is_noop` | `jump_ts = [t1 − 50 ulp]`: bitwise identical to no jumps. |
| `invalid_jump_ts` | `[NaN]`, `[2.0, 1.0]` → `InvalidSpec("jump_ts must be finite and non-decreasing")`; non-empty with `StepControl::Constant` → `InvalidSpec("jump_ts needs an adaptive (PID) controller")`. |
| `adjoint_with_jumps_matches_fd` | `check_adjoint` (from `solver.rs`, moved to a shared `tests/common/mod.rs`) on both forced systems with jumps on, PID rtol 1e-10 / atol 1e-13, `eps_rel = 1e-5`, `tol = 1e-4` (the same justification as `run_case`'s PID row). |
| `adjoint_tape_ends` | `step_ends().len() == accepted`; `step_ends()[s] == step_times()[s+1]` for every `s` not followed by a jump; for the 9 steps that end at a jump, `step_times()[s+1] == next_up(next_up(step_ends()[s]))`. |

`tests/alloc.rs`: add the `ForcedLinear` + jumps case to the "allocation count does not depend on
the number of steps" check (`t1 = 20` versus `t1 = 40` with knots extended by `forced_jumps()`
shifted by 20).

### 6.2 diffrax parity references (card SJ2 writes, SJ1 reads)

`parity/solver_refs.py` gains systems `forced_linear` and `forced_step` (definitions as in 6.1,
with `jnp.interp` for linear and `jnp.asarray(W)[jnp.searchsorted(knots, t, side="right")]` for
step) and four cases:

| case | system | `jump_ts` |
|---|---|---|
| `forced_linear_tsit5` | forced_linear | none |
| `forced_linear_tsit5_jumps` | forced_linear | `2, 4, …, 18` |
| `forced_step_tsit5` | forced_step | none |
| `forced_step_tsit5_jumps` | forced_step | `2, 4, …, 18` |

- All four: `params {"k": 0.5}`, `y0 [0.0]`, `t0 0`, `t1 20`, `dt0 0.1`, rtol 1e-6, atol 1e-9,
  `N_SAVES = 101` (the knots fall on the save grid, which exercises 2.3's save-at-jump row).
- The schema gains `"jump_ts": [...]` (absent = none). `accepted_ts` keeps its meaning
  (`SaveAt(steps=True)`, which holds `nextafter(J)` after a jump; see 2.1 item 6).
- Jumps-off cases with kinked forcing (`forced_linear_tsit5`, `forced_step_tsit5`) are compared by
  accuracy, not by step sequence (decision 0005): the two libraries' step sequences agree to about
  1e-11 until the first step that straddles a kink, which amplifies last-bit differences (FMA, `pow`)
  until a rejection decision flips (`forced_linear`: Rust 76/104, diffrax 71/90). `parity.rs` reports
  counts, step times and `max |ys − ys_diffrax|` (52 envelopes for `forced_linear`: both solutions are
  about 50 to 60 envelopes from the truth, so the 10-envelope agreement bound cannot apply once the
  sequences have diverged) and asserts the accuracy, `max |ys − truth| ≤ max(1.5 max |ys_diffrax −
  truth|, 1)` in envelopes `atol + rtol |truth|` (Rust 46.7, diffrax 61.1). The jumps-on cases keep exact
  step-count and step-time assertions.
- Truth: the closed form, per segment `[a, b)` with `u = α + β (t − a)`:
  `y(t) = (y(a) − c₀) e^{−k(t−a)} + c₀ + (β/k)(t − a)`, `c₀ = (α − β/k)/k` (`β = 0` for step, whose value on `[2j, 2j+2)` is `W[j+1]`: `searchsorted(side="right")` counts the knots `≤ t`, which is `j + 1`),
  chained over segments in float64. Add `closed_form` branches. The diffrax truth for these cases
  passes `jump_ts` at the knots as well as `step_ts` at the remaining save times.
- CLI `--case NAME` (repeatable) so only the new cases are regenerated.
- `crates/summer4-solve/tests/parity.rs`: map kinds `forced_linear` / `forced_step` to the new
  systems; read `jump_ts` into `spec.jump_ts`. Comparisons as for every case: step counts exact,
  step times `LOOSE_STEP`, `ys` `LOOSE_YS`, gradients `LOOSE_GRAD` (strict values under
  `PARITY_STRICT=1`). `step_times()[1..]` is compared with `accepted_ts[1..]`.

### 6.3 Model-side unit tests (card SJ3, new `crates/summer4-model/tests/jumps.rs`)

A one-compartment model `dy/dt = -0.5·y + rate(t)` (the `model_of` helper from
`tests/diagnostics.rs`, moved to `tests/common/`).

| Test | Assertions |
|---|---|
| `linear_knots_are_groups` | `linear(time(), [0, 2, …, 20], V)`: one group, origin `Interp(Linear)`, 11 `taus`, `params` empty; `jump_plan(prep, 0, 20).times == [2.0, 4.0, …, 18.0]` bitwise. |
| `step_sigmoidal_table_hermite0` | `step`, `sigmoidal` (sharpness 1), `TableInterp` linear over the same times, and `Hermite::new(0, …).call_array(...)`: each gives one group and the same 9 interior times. `Hermite` order 2 gives no group. |
| `affine_argument` | `linear(time() - 3.0, [0, 10], …)` pins `3` and `13` (window `[0, 20]`); `linear(2.0 * time(), [0, 10], …)` pins `5`; `linear(exp(time()), …)` and an argument reading a compartment give no group. |
| `save_only_nodes_do_not_pin` | the same `linear` used only in a `SavedExpr` request (not in a rate): `jump_groups()` empty after `plan_saves`; a node shared by a rate and a save gives one group with a `FlowRate` location. |
| `parameter_knots` | `linear(time(), [0, param("t1"), 20], …)` with `t1 = 7.5`: group `params == ["t1"]`; `jump_plan` contains `7.5`; it still has a refusing `HardThreshold`. |
| `density_guard` | a parameter-free table with 65 interior times: skipped (`skipped == [0]`, `times` empty); 64: kept. A parameter-dependent group with 65 interior times: kept. |
| `merge_and_window` | knots `{0, 5, 5 + 1e-12, 5 + 1e-3, 20}` over `[0, 20]`: `times == [5.0, 5.001]` (`1e-12 < 2e-9` merges; `0` and `20` are on the window edges); a hard switch at `5.0` plus a knot at `5.0`: one `5.0`. |
| `run_uses_plan` | `SavedModel::run` with `Jumps::Auto`: `stats.jumps == 9`, `rejected <= 10`; with `Jumps::Off`: `stats.jumps == 0` and the saves are bitwise equal to a direct `summer4_solve::solve` of the same `Prepared` with `SolveSpec::jump_ts` empty; with `SolverChoice::Euler` and `Auto`: no jumps, no error. |
| `run_with_tape_uses_plan` | `RunTape::solve_spec().jump_ts == jump_plan(...).times`; `vjp` gradient w.r.t. the decay parameter (the test model writes the decay as `param("k")`, `k = 0.5`) matches central FD of `run` (rtol 1e-10 / atol 1e-13, `Auto`) to `1e-4 · (|fd| + 1e-3 gmax)`. |
| `existing_diagnostics_unchanged` | `tests/diagnostics.rs` passes unmodified, except the helper move. |

### 6.4 P9-linear with jumps against the truth and summer4 (card SJ5)

Reference: `parity/refs/models/P9_linear_jumps` (card SJ2). The same model, plan, data, L5 points
and truth solve as `P9_linear`; only the summer4 run's controller is
`PIDController(rtol=1e-6, atol=1e-9, jump_ts=KNOT_TIMES[1:-1])`, recorded as
`controller.jump_ts = [14.0, 28.0, …, 196.0]`. Exported with `grads=True` and L5 like `P9_linear`.
Its exporter self-checks (it raises if one fails):
- summer4's L5 gradient error against `TRUTH.L5.grad` on the effective scale ≤ 1e-4 at all three
  points (measured 3.1e-5 at most);
- the run's stats are reported in `meta.runs[0].stats` (expected 124 / 17).

Rust (`summer4-parity` ladder case `P9_linear_jumps`: model `p9(BetaShape::Linear, 16)`, plans of
`P9_linear`):

| Level | Assertions (asserted unless marked) |
|---|---|
| Jump plan | `cm.jump_plan(prep, 0, 210).times == run_jump_ts(meta)` bitwise (14 values); `RawResult.stats.jumps == 14`. |
| L3 (`equiv_l3.rs::l3_p9`, add `check_case("P9_linear_jumps")`) | `assert_equivalent` against `P9_linear_jumps`: accuracy `err ≤ max(1.5 err_jax, floor)` and agreement `≤ 10` envelopes. **Plus** `rust_env_ratio ≤ 10` for `compartments` and `onset` (expected about 2; P9-smooth's summer4 is at 2.0; summer4's jumps-off run is at 60.5). Steps rust vs summer4 reported (expected within ± 3 of 124 / 17). |
| L3 report | also print Rust-with-jumps against `P9_linear`'s summer4 run (jumps off): the agreement ratio, expected about 60, reported only (D-sj-1 c). |
| L4 (`parity_l4.rs::l4_p9_linear_jumps`) | as L3 for `onset`, `cases_<g>` against `TRUTH.main.outputs.*`. |
| L5 value (`p9_likelihood.rs`, case `P9_linear_jumps`, `kinked = false`) | `|rs − truth| ≤ max(1.5 err_jax, atol + rtol·|truth|)` and agreement `≤ 10` at all three points. |
| L5 gradient | effective-scale error against `TRUTH.L5.grad` **≤ 1e-4** for every component at every point (summer4 with jumps: 3.1e-5 at most); agreement with `L5.grad` of `P9_linear_jumps` asserted per 0005 item 4 (NOTE only where summer4's own error exceeds the envelope; expected at `prior_median` `rw_z_13..15`). |
| L5 saves gradient (`gradients.rs::grad_p9_linear_jumps`) | `gradient_case("P9_linear_jumps")` with the same bounds as `grad_p9_smooth` (no kink exemption). |
| Inference (`inference_p9.rs`) | a `P9_linear_jumps` variant of the IS check against summer4's P9-linear posterior draws (`Δ = logp_rust(jumps) − logp_jax`): IS efficiency ≥ 0.99, mean shifts ≤ 0.05 sd (0005 item 5). Expected to pass: `Δ` is at most about 2e-2 nats. |

Existing `P9_linear` tests keep running with `Off` (4.4) and are unchanged.

### 6.5 Gradient against finite differences (card SJ5)

`p9_likelihood.rs::fd_check("P9_linear_jumps")` with `c.tight()` plus `jumps: Auto`
(rtol 1e-12 / atol 1e-14), 4-point Richardson, `h = 1e-4 max(1, |θ_i|)`, at `truth` and `near`:
`|g − fd| / eff < 1e-6` for all 20 components. This is P9-smooth's `FD_RTOL`; the jumps-off bound
was 1e-5 because of the kinks.

### 6.6 Expected improvement in gradient accuracy (card SJ5, reported plus one assertion)

`p9_likelihood.rs` prints a table, per point: the max and median effective-scale error against
`TRUTH.L5.grad` for Rust `Off` (on `P9_linear`) and Rust `Auto` (on `P9_linear_jumps`), next to
summer4's two values. Asserted: at every point, Rust `Auto`'s max error ≤ 0.1 × Rust `Off`'s
(measured in summer4: 600 ×, 4400 ×, 160 ×).

Informational test `p9_linear_roughness` (`#[ignore]`, Rust, about 1 s): at each L5 point, with
`u = g / ‖g‖`, evaluate the spec-tolerance log-likelihood at `θ + s u` for `s = j · 1e-6`,
`j = −50..=50`. Print, for `Off` and `Auto`:
- the max deviation from a least-squares quadratic in `s` (roughness);
- the fitted slope against the adjoint's `g · u`.

This measures directly how consistent the gradient is with the log-density at the scale HMC sees.

### 6.7 NUTS rerun (card SJ6)

`crates/summer4-py/tests/test_numpyro_p9.py -k linear`, unchanged settings (600 + 800, 4
vectorized chains, `PRNGKey(0)`, `likelihood="rust"`). `build(...)` without `jumps=` now runs
`Auto`. About 15 min (863 s before) through `scripts/laptop.sh -e pyparity calibrate-p9 -k linear`,
as a tracked background job.

- The test prints `jumps: auto`. `solver_and_beta` prints step counts for `Auto` and `Off` (the
  latter with `jumps="off"`) at the posterior mean and over 50 draws.
- **Target:** divergences ≤ 1% (32 of 3200), P9-smooth's bound. Before: 39 (1.22%); summer4: 17
  (0.53%).
- If met: lower the P9-linear divergence bound in the test from 2% to 1% (one bound for both
  variants) and update the comment.
- If not met: keep 2%, and report in `docs/results/p9-age16.md`:
  - divergences per chain;
  - max-depth hits;
  - mean leapfrog steps;
  - final step size per chain against the `Off` run's;
  - the 6.6 roughness table;
  - one more run with `PRNGKey(1)` (about 15 min), to tell chance from effect.

  Then record P9-linear's divergence excess as open, with the source finding of 1.1 (it is not the
  frozen step times).
- Posterior assertions are unchanged (summer4's jumps-off posterior is the reference; inference
  must not change).
- Results page: new section "Jump times (card S-J)" with:
  - the step-count table before and after (toy, P9 at the truth point, P9 posterior mean and
    50-draw mean, Rust and summer4);
  - the gradient-accuracy table;
  - the L3 envelope ratios;
  - the NUTS row (wall time, divergences, ESS, leapfrog steps).

  Also replace the "Hypothesis, not a finding" paragraph with the outcome and section 1.1's
  correction.

### 6.8 Python (card SJ4, new `crates/summer4-py/tests/test_jumps.py`)

| Test | Assertions |
|---|---|
| `test_default_is_auto` | a one-state model with `linear(time(), [0, 2, …, 20], V)`: `cm.run(..., t1=20, dt=0.1)` and `jumps="auto"` give equal `num_accepted_steps` / `num_rejected_steps`, with `num_rejected_steps <= 10`; `jumps="off"` gives `num_rejected_steps >= 100`. |
| `test_jumps_errors` | `jumps="on"` → `ValueError`, message exactly `jumps must be 'auto' or 'off', got 'on'.`; `jumps=1` → `TypeError`, `jumps must be 'auto' or 'off', got int.` |
| `test_euler_ignores_jumps` | `solver="euler", jumps="auto"` runs and equals `jumps="off"` bitwise. |
| `test_build_problem_jumps` | `build_problem(..., jumps="off")` and `BayesianModel(..., run_kwargs={"jumps": "off"})` give the jumps-off log-likelihood bitwise; default gives the `Auto` value. |

Also:
- `test_p9_l5.py` parametrises over `("linear", "off")`, `("smooth", "auto")` and
  `("linear_jumps", "auto")`, the last against refs `P9_linear_jumps` with `kinked = False`;
- `test_vs_summer4.py` passes through `solver_kwargs` (4.4).

### 6.9 Step counts, before and after (summary of what to report)

| Run | Before (jumps off) | After (jumps on), expected | Source |
|---|---|---|---|
| toy linear | 71 / 90 (diffrax; Rust 76 / 104, see 6.2) | 51 / 7 (exact, parity ref) | 6.2 |
| toy step | 124 / 258 | 42 / 5 (exact, parity ref) | 6.2 |
| P9-linear, summer4, true params | 121 / 30 | 124 / 17 | 6.4 |
| P9-linear, summer4rust, true params | reported by `equiv_l3` | ≈ 124 / 17 (reported) | 6.4 |
| P9-linear, summer4rust, posterior mean | 121 / 40 | reported | 6.7 |
| P9-linear, summer4rust, mean of 50 draws | 134.9 / 51.0 | reported | 6.7 |

---

## 7. Cards

### 7.1 Card list

| Card | Content | Files | After | Parallel with | Suggested implementer |
|---|---|---|---|---|---|
| **SJ1** solver | 2.2–2.4; test systems; 6.1; `parity.rs` reader (6.2) | `crates/summer4-solve/src/{spec,controller,solve,adjoint,testing,lib}.rs`, `crates/summer4-solve/README.md`, `crates/summer4-solve/tests/{jumps.rs (new), common/mod.rs (new), solver.rs (move check_adjoint), alloc.rs, parity.rs}` | — | SJ2 | Sonnet (numerical, diffrax-exact) |
| **SJ2** references | 6.2 generator and refs; 6.4 exporter case and self-checks; controller serialisation of `ClipStepSizeController` (`class: "PIDController"`, the inner controller's fields, `jump_ts` list) | `parity/solver_refs.py`, `parity/README.md`, `tools/export_summer4.py`, `parity/refs/solver/forced_*.json` (4 new), `parity/refs/models/P9_linear_jumps/{meta.json, arrays.npz}` (new), `parity/tests/*` if a test enumerates cases | — | SJ1 | Sonnet (Python, laptop runs: `scripts/laptop.sh -e parity python parity/solver_refs.py --case …`, about 1 min; `scripts/laptop.sh -e parity python tools/export_summer4.py --case P9_linear_jumps`, about 5 min) |
| **SJ3** model side | 3.5; 4.1; 6.3; mechanical `jumps:` on the RunSpec literal sites; one-line note in `conditions-and-hermite.md` §2.5 that D14 supersedes "Step and linear interpolation breakpoints are not jump candidates" | `crates/summer4-model/src/{diagnostics,run,grad,lib}.rs`, `crates/summer4-model/tests/{jumps.rs (new), common/ (model_of helper), diagnostics.rs (helper import only), equiv_l3.rs, gradients.rs}`, `crates/summer4-parity/src/outputs.rs` (literal only: `Jumps::Off`), `crates/summer4-outputs/tests/{vjp_p7.rs, parity_l5.rs, common/p9.rs}` (literal: `Jumps::Off`), `crates/summer4-py/src/{outputs.rs, calibration.rs}` (literal: `Jumps::Auto`), `docs/specs/conditions-and-hermite.md` | SJ1 | — | Sonnet |
| **SJ4** Python | 4.2; 6.8; harness rule in `ladder_runs.py` | `crates/summer4-py/src/{outputs.rs, model.rs, calibration.rs}`, `crates/summer4-py/python/summer4rust/calibration.py` (docstring), `crates/summer4-py/tests/{test_jumps.py (new), ladder_runs.py, p9_calibration.py, test_p9_l5.py}`, `docs/specs/python-bindings.md` (the keyword, as an extension) | SJ3 (and SJ2 for the `linear_jumps` parametrisation) | SJ5 | Sonnet |
| **SJ5** P9 equivalence | 4.4 Rust harness; 6.4–6.6 | `crates/summer4-parity/src/{outputs.rs (tsit5_run, run_jump_ts), plans.rs (ladder case P9_linear_jumps)}`, `crates/summer4-model/tests/{equiv_l3.rs, gradients.rs}`, `crates/summer4-outputs/tests/{parity_l4.rs, p9_likelihood.rs, inference_p9.rs, common/p9.rs}` | SJ2, SJ3 | SJ4 | Sonnet |
| **SJ6** NUTS and results | 6.7; results page; D14 status line in `open.md` | `crates/summer4-py/tests/test_numpyro_p9.py`, `docs/results/p9-age16.md`, `docs/decisions/open.md` | SJ4, SJ5 | — | Sonnet, or the orchestrator (mostly a run and a write-up) |
| SJ-G (deferred) | 5.2 | `summer4-solve/src/adjoint.rs`, `summer4-model/src/{diagnostics,lower,grad}.rs`, run tape | after the performance track | — | — |

Order: `(SJ1 ∥ SJ2) → SJ3 → (SJ4 ∥ SJ5) → SJ6`.
- SJ1 and SJ2 have disjoint files.
- SJ4 and SJ5 have disjoint files: SJ3 touches `summer4-parity/src/outputs.rs` and the Python
  sources only for the mechanical literal, and SJ5 and SJ4 each take over one of them.
- `parity.rs` in SJ1 skips a case whose JSON is absent, so SJ1 can merge before SJ2's refs exist.
  Its forced-case parity comparison then runs once both are merged.

### 7.2 Worker rules (put in every brief)

- Narrow checks only: the card's own test filters (for example
  `scripts/laptop.sh test -p summer4-solve --test jumps`, `-p summer4-model --test jumps`,
  `-p summer4-outputs --test p9_likelihood`; Python `scripts/laptop.sh -e pyparity pytest
  crates/summer4-py/tests/test_jumps.py`) plus `scripts/laptop.sh quick`. No workspace-wide
  `test`; the orchestrator runs the wide suite.
- Every long job runs as a tracked background task (the Bash tool's `run_in_background`, or a
  Monitor). Never end a turn waiting on a detached job. State an ETA. Benchmarks aren't part of
  this track.
- Implementers don't commit or push.
- Repository is public: no usernames, home paths or machine names in code, comments or docs.

### 7.3 Files the performance track should know about

This track changes **no tape file**: nothing under `crates/summer4-model/src/tape/`, nor
`lower.rs`, `lower_epi.rs`, `lower_save.rs`, `prepared.rs` or `compiled.rs`. In `summer4-model`
it changes:
- `diagnostics.rs` (compile-time walk over expression nodes);
- `run.rs` and `grad.rs` (one call each after `SaveSchedule::new`);
- `lib.rs` (re-exports).

The solver changes are confined to `summer4-solve`. The only shared-file overlap to schedule is
`summer4-model/src/lib.rs`, plus `grad.rs` if the performance track touches the reverse-pass
driver.

---

## 8. Settled questions (orchestrator defaults; flagged to the maintainers with D-sj-1)

| # | Question | Default |
|---|---|---|
| S-J1 | Which interpolators pin | step, linear, sigmoidal (C0 at knots, D ≈ 0.96 at the default sharpness), Hermite order 0, time tables, hard time `Cmp`; not Hermite ≥ 1, ramps, soft conditions; `floor`/`Lookup` of time deferred |
| S-J2 | Density guard | 64 interior breakpoints per parameter-free source; parameter-dependent sources always pin |
| S-J3 | Merge tolerance | `1e-10 · max(1, t1 − t0)`; jumps that near `t0` or `t1` are dropped |
| S-J4 | Step after a jump | diffrax's: the PID's `prev_dt` is the clipped step, and the post-jump step is two floats shorter. Carrying the unclipped proposal across a clip would save one to two steps per jump on P9 but would break step-for-step equivalence with summer4 + `jump_ts`; not done |
| S-J5 | Parity comparisons | exactly summer4's `jump_ts` (4.4) |
| S-J6 | Jump times w.r.t. parameters | pinned forward, frozen in the adjoint; gradient deferred to SJ-G; refusals unchanged |

## 9. Out of scope and follow-ups

- **SJ-G** (5.2): gradient w.r.t. pinned jump times and the S5 downgrade.
- **`floor(a + b·t)` and `Lookup` indexed by it**: jumps at `t_k = (k − a)/b` for every integer `k`
  in the window. They would need the same guard; tb_scale's yearly mixing table over two centuries
  (200 jumps) would be skipped by it anyway.
- **A global cap** on the total jump count across many small sources. Not needed for any model so
  far.
- **`step_ts`** (stepping onto times without restarting FSAL), which the truth solves use. Not
  needed by models; add it if a native truth backend is built.
- **Dopri5/Heun**: when they arrive (D20), they reuse `JumpClip` unchanged; Dopri5 is FSAL too and takes the same `eval_first = first || made_jump` rule.
