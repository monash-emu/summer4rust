# Spec: performance Phase D, gradients through adaptive solves

Status: implementation spec, 2026-12-05. Plan: [perf-track.md](perf-track.md) section 8.
Measurements it builds on: [perf-phase-c.md (results)](../results/perf-phase-c.md) (card C4,
strict) and the NUTS runs in [p9-age16.md](../results/p9-age16.md) ("Jump times (card SJ6)").
Numerics: perf-track section 4 (default-on rewrites exact; anything that changes results is opt-in,
D-perf-2) within decision [0005](../decisions/0005-equivalence-not-exact-parity.md).

"Exact" means what the equivalence harness checks: `a.to_bits() == b.to_bits()`, or both NaN
(`same_bits` in `tests/tape_equiv.rs` and `tests/tape_equiv_e2e.rs`). Card ids are new (D0 is not
used). Decision ids `D-perf-10` to `D-perf-14` are provisional; real numbers are taken on `main`.

The maintainers asked for optimisation aimed at gradients through adaptive ODE solves. The
orchestrator's plan had three items (D1 step-grid reuse, D2 saves only at observation times, D3
SIMD across chains). Section 1.2 checks each against the code and the measurements; two are
reshaped and one is gated.

---

## 1. What Phase D changes

| Item | What | Default | Switch | Expected, P9-linear 64 states (from C4's 1.036 ms) |
|---|---|---|---|---|
| **D2** sliced save tape | The save tape runs only the instructions the save requests read (a backward liveness slice), not the whole step tape plus the save suffix. Forward values of every request slot are bitwise unchanged; the save VJP drops only terms whose cotangent is exactly zero | on | `TapeOptions::slice_save_tape` | **10-14%**, exact (one documented edge case, D-perf-10) |
| **D1** frozen step grid | Tsit5 on a recorded sequence of steps: no controller, no rejected attempts, the local error estimate computed and reported on every step. Recorded once from an adaptive solve; in NUTS, recorded after warmup and kept for the whole sampling run, shared by all chains | off (opt-in) | `StepControl::Grid`, `Problem::set_step_grid`, Python `Problem.freeze_step_grid` | **2-5%** at the point the grid was recorded (the rejected attempts only); NUTS-average effect measured, not estimated. Main purpose: test whether controller discontinuities explain P9-linear's divergence excess |
| **D2 probe** | Two timing arms that bound what "save only at the 31 observation times" (accumulator states) could still gain after D2 | | harness only | measured; decides whether the accumulator design is ever specified (D-perf-13) |
| **D3** ensemble lanes | Run `L` chains (2 or 4) of one batch in lockstep on one thread, lane-major workspace, one instruction dispatch for `L` chains; needs D1's shared grid | gated | | per-chain CPU time 20-35% lower at best; wall-clock gain only when chains outnumber free cores (section 7) |

Together, with only D2 on by default: P9-linear 64 states from 1.036 ms to about 0.89-0.93 ms,
every result bitwise equal to the Phase C default on every parity case, identical step sequences,
identical inference.

### 1.1 Where a gradient's time goes now (from the code and C4's numbers)

C4 (strict, P9-linear 64 states, jumps off): `R = 909` RHS evaluations in the forward solve,
`A = 121` accepted steps (30 rejected), `S = 211` saves, `C = 120` reused last stages; `rhs`
215 ns, `rhs_vjp` 535 ns, reverse alone 332 ns; gradient 1.036 ms; tape share 0.77. The gradient
path (`summer4-model/src/grad.rs`, `summer4-solve/src/{solve,adjoint}.rs`, `prepared.rs`):

| Part | Sweeps | Time (sweeps x ns) | Share of 1.036 ms |
|---|---:|---:|---:|
| forward solve, accepted attempts (`7 + 6(A-1)`) | 727 | 156 us | 15% |
| forward solve, rejected attempts (`6 x 30`, plus the stray first-stage re-evaluations) | 182 | 39 us | 3.8% |
| saves in the forward run (`Prepared::save`, whole save tape) | 211 | 45 us | 4.4% |
| save VJPs (`Prepared::save_vjp`: whole save tape forward, then reverse) | 211 | 113 us | 10.9% |
| adjoint stage forwards (`7A - C`) | 727 | 156 us | 15% |
| adjoint stage reverses (`7A`) | 847 | 281 us | 27% |
| **tape total** | | **790 us** | **76%** (C4: 0.77) |
| rest: stage combinations, error norm, dense output and the adjoint's save loop, zeroing, post tape, allocations | | about 250 us | 24% |

Facts from the code that this table rests on:

- **The save tape is the whole step tape plus the save suffix** (`lower.rs`
  `Walked::into_lowered`: "The step tape is the save tape's prefix"). `Prepared::save` runs it
  forward; `Prepared::save_vjp` runs it forward again, zeroes the active adjoints, seeds the
  request slots and reverses **all** of it (`Tape::reverse` prunes by forward activity only, so the
  FoI, the mixing product and the four flow instructions all run with zero cotangents). The
  `tape-profile` counts confirm it: forward `Interp` calls equal `R + 7A - C + 2S` and reverse calls
  `7A + S`, so every save evaluation runs the step tape's `Interp`. A P9 save plan reads only
  `onset` (the 16 `E -> I` flow masses, one `FlowAccum` output) and possibly `compartments` (the
  `y` slot itself).
- **Rejected attempts cost forward sweeps only**, about 3.8% jumps off and about 2.5% with jump
  times (the P9-linear default, `Jumps::Auto`: 124 accepted, 17 rejected at the truth). The error
  estimate and norm are a few axpys per attempt, under 1%.
- **Every one of the 211 daily saves receives a non-zero cotangent** (`grad.rs` skips a save VJP
  only when its cotangent is all zero): the targets are `rolling(7, sum)` of `integrate_intervals`
  (trapezoid) of daily `onset`, observed at 7, 14, ..., 210 (`tools/p9_model.py` `OBS_TIMES`), so
  each weekly value reads the eight daily saves `t-7 .. t`.

### 1.2 What the plan proposed that this spec reshapes, and why

**D1 (step-grid reuse): expected 12-20%; this spec expects 2-5%.** The controller itself is cheap
(one error norm per attempt), and only rejected attempts disappear: 30 x 6 forward sweeps (3.8%)
jumps off, about 2.5% with jump times. The forward solve is a quarter of the gradient; the adjoint
and the saves, which a grid does not touch, are the rest. In NUTS the effect can be larger or
smaller: a grid recorded at the posterior mean (120 steps with jumps) is shorter than the average
adaptive solve over draws (132 accepted + 18 rejected, p9-age16.md), so it saves accepted steps
too, at the cost of exceeding the tolerance at some draws (reported, section 5.6). The protocol
measures this rather than estimating it.

**D1: "re-adapt at trajectory boundaries" is not feasible through the bridge, and would break the
sampler's target.** Checked against `summer4-py/python/summer4rust/jax.py` and `src/calibration.rs`:

- numpyro runs whole NUTS trajectories inside a jitted `lax.while_loop`; the host callback sees
  only `theta` rows (`pure_callback`, `vmap_method="broadcast_all"`). It never learns where a
  trajectory starts or ends.
- Rows are chains only for `chain_method="vectorized"`. With `"parallel"` every device calls with
  `B = 1` concurrently, with `"sequential"` the chains take turns in row 0. A cache keyed by row
  index would mix chains.
- Most important: a log-density that depends on which grid was cached (history) is not a fixed
  function of `theta`, so the Hamiltonian is not conserved across a re-adaptation inside a
  trajectory, and changing it between trajectories is adaptive MCMC with a moving target (biased
  unless the changes vanish). `Problem::run_taped` is documented as "a pure function of `theta`",
  and the bridge's tape cache relies on it.

Reshaped: **one grid per sampling run.** It is recorded after warmup (warmup itself runs the
adaptive solver), at one `theta` (the mean of the chains' final warmup positions), and kept for all
chains and all draws. The sampled density is then a fixed function of `theta`: the Tsit5
discretisation on that grid, which is smooth in `theta` wherever the model is (no step decision
can flip). The error estimate is computed on every step and reported (`Stats::over_tol`,
`Solution::max_err_norm`, `Problem::grid_stats`); it never triggers re-adaptation. The state lives
in the native `Problem` (an `RwLock`), set from Python between `mcmc.warmup` and `mcmc.run`; a
setter call does not retrace anything, because the callback's host code is not traced.

**D1's hypothesis has a weak prior, so the experiment adds a direct measurement.** numpyro marks a
transition divergent when the energy error exceeds 1000 (`max_delta_energy`). A step-decision flip
moves the log-density by roughly the solver tolerance times the likelihood's sensitivity to the
predictions, of order 1e-4 to 1e-2, five or more orders of magnitude below that threshold. So the
prediction is that a frozen grid does **not** change the divergence rate. The NUTS comparison the
plan asks for stays (two seeds per arm), and section 5.6 adds a roughness scan (the one specified in
jump-times.md section 6.6 and never run) that measures the flips' size directly, in seconds.

**D2 (save only at the observation times): split.** The plan's mechanism, cumulative-onset
accumulator states with weekly cases as differences of 31 saves, is two things at once:

1. a speed-up, most of which comes from the save tape running the whole step tape (section 1.1).
   An **exact** liveness slice of the save tape takes about 85% of the save cost away without
   changing what is computed. That is card D2 (10-14%, default on).
2. a **modelling change**. summer4's weekly cases are a trapezoid rule over daily instantaneous
   onset rates; the accumulator integrates exactly. For an epidemic curve growing at `r` per day the
   trapezoid's relative error is about `r^2 / 12` per day (about 1e-3 at `r = 0.1`), a thousand
   times the 0005 agreement envelope at `rtol 1e-6`. So it cannot be judged as numerics under 0005:
   it is a different observation model (more accurate, and different from summer4's), which is the
   maintainers' call. After D2, its remaining gain is the 180 removed interpolations and the
   adjoint's save loop (about 0.15-0.25 us per save, 3-4%), minus the accumulator states' cost on
   every one of the about 3100 sweeps (one extra instruction, about 1-3%): net 0-3%.

So D2 here is the exact slice, plus two **probe arms** that measure the accumulator design's upper
bound with no engine change (section 4.6). The accumulator design is specified only if the probe
shows at least 5% and the maintainers want exact integrals (D-perf-13).

**D3 (SIMD across chains): 1.5-2.5x is not supported; gated.** Phase A already vectorises every
element loop within one chain (16 to 108 lanes of the same chain fill the SIMD unit), so batching
chains into lanes adds no SIMD width to the element kernels. What it buys is amortising each
instruction's fixed cost (dispatch, slot setup, the three scalar instructions `Interp`, `exp`, the
`beta0` multiply) over `L` chains. From C4's per-sweep times (129 / 145 / 215 ns forward at 16 /
32 / 64 states) the fixed part is roughly 40-45% of a sweep at 64 states, so per-chain CPU time
could fall by about 0.45 x (1 - 1/L): 23% at `L = 2`, 34% at `L = 4`, before the cost of
lane-major gathers and scatters. Wall-clock: the bridge already solves the 4 rows of a vectorized
batch on 4 threads (`par_rows`, B9: 2x faster than JAX), so lanes help only when chains outnumber
free cores (best case about 1.3-1.5x throughput). Section 7 specifies the design and the gates.

**Rejected directions (agreed):**
- *Continuous / backsolve adjoint*: its gradient is not the gradient of the discretised
  log-density NUTS evaluates (inconsistent value and gradient, bad for the energy error), and
  P9-linear already has an open divergence excess.
- *Forward sensitivities*: each forward sweep would carry `n_h` tangents (64 states x 20
  parameters at P9), about `1 + n_h` times a sweep's cost per stage, against the adjoint's fixed
  multiple (about 2.5 forward-sweep equivalents per stage after Phase B). They win only for one to
  three free parameters, on a model as small as P7, whose gradient is already 0.047 ms.

**Notes (no cards):**
- Looser tolerances or a higher-order method (fewer steps) is a modelling decision for the
  maintainers (it changes the target density under 0005), not a performance rewrite.
- Per-model code generation stays a later option (perf-track section 7).

**To revisit with a native sampler** (maintainers, 2026-12-05). The per-trajectory and per-chain
variants dropped above are not wrong in themselves. They are impossible only through numpyro's
jitted loop. Revisit them once summer4rust has its own Rust NUTS (`docs/plan.md`, "Later"):
re-adapting at trajectory boundaries, a grid per chain, reusing a trajectory's step record across
its leapfrog steps, and a shared grid for lockstep chains (D3).

### 1.3 Expected effect per cell

| Cell (C4 default ms) | D2 | D1 (grid at the same point) | Phase D default (D2) |
|---|---:|---:|---:|
| P7 (0.047) | 0-8% (its infection flow needs the FoI, so little is sliced away) | 3-6% (rejections are a larger share of 38 steps) | about 0.044-0.047 |
| linear 16 states (0.607) | 11-15% | 3-5% | about 0.52-0.54 |
| linear 64 (1.036) | 10-14% | 4-5% after D2 | about 0.89-0.93 |
| smooth 64 (0.957) | 10-14% | 2-4% (fewer rejections) | about 0.82-0.86 |
| linear_16_jumps (1.034) | 10-14% | 2.5-3.5% | about 0.89-0.93 |

---

## 2. Rules for every Phase D card

- **Exact by default.** D2 is on by default and must be bitwise equal to the Phase C default
  (and to `TapeOptions::reference()`) on every parity case at L2 to L5 (`tape_equiv`,
  `tape_equiv_e2e`), including `P9_linear_jumps`. A failure is a bug, not a tolerance problem.
- **Opt-in for anything that changes results.** A frozen grid changes the step sequence away from
  the point it was recorded at; it is never on unless a caller sets it (D-perf-2, D-perf-11).
  Where it is judged, it is judged by 0005: accuracy against the high-accuracy references, the IS
  inference check (`inference_p9.rs`), the NUTS posterior bands (`test_numpyro_p9.py`).
- **Jumps keep working.** A grid recorded with jump times carries them; a step after a jump starts
  at `next_float(J)` with a fresh first stage, exactly as jump-times.md section 2.2 says; the
  adjoint's FSAL reuse test (`tape.ts[s+1] == ti` bitwise) is unchanged.
- **Worker rules (put in every brief):**
  - Run your card's narrow checks (listed per card in section 9) plus `scripts/laptop.sh quick`.
    Don't run a crate's whole test suite, the workspace's tests, or a wide group unless your card
    names it as the proof or a failure needs it to diagnose (then say why).
  - Every build and test goes through `scripts/laptop.sh` (devq on the build machine); keep runs
    dev-sized and state an ETA when you queue one.
  - Start every long job (builds, tests, benches, NUTS runs) as a **tracked background job** that
    wakes you when it ends (the Bash tool's background mode or a monitor). Never end a turn
    waiting on a job that cannot wake you.
  - Benches: `LAPTOP_BENCH=1 LAPTOP_BENCH_WAIT=1200 scripts/laptop.sh …` (devq bench `--strict
    --opportunistic --wait 1200`). Exit 75 means no quiet window: re-queue later. Exit 76 or the
    warning "macOS scanners were busy" means the timings are suspect: rerun. Never bypass the
    queue.
  - Don't commit or push; the orchestrator merges, runs the wide checks and commits.
  - If a count or a bitwise check in this spec does not hold, stop and report the listing; don't
    change the expected numbers or loosen a bound.
  - Public repository: no usernames, home paths, emails or machine names in code, docs or output
    you commit.

---

## 3. Switch (part of card D2)

`crates/summer4-model/src/model.rs`, `TapeOptions` (already `#[non_exhaustive]`):

```rust
/// Card D2 (spec perf-phase-d.md section 4): the save tape keeps only the instructions the save
/// requests read (a backward liveness slice of the step tape plus save suffix). Forward values
/// of every request slot are unchanged bit for bit; the save VJP drops only reverse terms whose
/// cotangent is exactly zero. `false`: the save tape is the whole step tape plus the suffix.
pub slice_save_tape: bool,
```

`Default`: `true`. `reference()`: `false`. No other `TapeOptions` field is added in Phase D (the
grid is a run-time choice, not a compile option).

---

## 4. D2: sliced save tape (card D2)

### 4.1 Semantics

Given the planned model's full save tape `T` (step instructions, then the save suffix, after
Phase C's `MulChain` pass) and the request slots `R = { r.slot : r in SaveLayout.requests }`, the
sliced tape `T'` contains, in their original order, exactly the instructions of `T` that are
**needed**, defined by one backward walk over `T` with an element-level `live` array (length
`layout.len`):

1. Start: `live[e] = true` for every element `e` of every slot in `R`; everything else `false`.
2. For `i = n-1` down to `0`, with `ins = T.instrs[i]`:
   - `writes` = the elements of every slot `ins.for_each_output` reports (outputs and `aux`) and of
     `ins.rw()` (the `dy` of `ScatterAdd` and `FlowAccum`).
   - `ins` is **needed** iff some element of `writes` is live.
   - If needed: mark every element of every slot `ins.for_each_operand` reports live. Leave the
     `rw` slot's liveness as it is (it is live before `ins` exactly when it was live after: an
     accumulation needs the previous value only if its result is read). Never clear a live flag
     (no kill step): the builder allocates every output once (`TapeBuilder` doc: "never reused"),
     so the only slots written twice are `rw` targets and their `Zero`, and keeping a live flag
     set is always safe (it can only keep more instructions).
3. `T' = T.with_instrs(needed instructions, in order)`: same layout, pools and switches, `info`
   and `active_prefix` recomputed (`Tape::with_instrs`, perf-phase-c section 3.2).

Masks referenced by `MaskId` and index arrays (`IdxId`, `CodeId`) are pool data, not slots; they
need no liveness.

**Why the forward is exact.** Every slot a needed instruction reads is an input region, a constant
(both written by `Prepared::save` / `new_ws`), or the output of an earlier needed instruction
(step 2). Each needed instruction therefore sees the same operand values as in `T` and computes the
same bits. A needed `FlowAccum` whose `dy` is not live accumulates into `dy` without the `Zero`
that `T` runs first; `dy` is then garbage in the save workspace, but no needed instruction and no
caller reads `dy` after a save (the step tape's own `Zero` restores it at the next `rhs`, and every
solver path calls `rhs` before reading `dy`).

**Why the reverse is exact (with one edge case).** In `T`, a removed instruction's outputs are read
by no needed instruction and are not request slots, so their adjoints stay at the zero that
`zero_active_adj` wrote. Its reverse adds terms of the form `0 * x` (or `0 / b`) into its
operands' adjoints. For finite `x` and non-zero `b` such a term is `+0` or `-0`, and `a + (±0)`
equals `a` under the harness's equality (IEEE `==`, which also treats `+0 == -0`). **Edge case:**
when a removed instruction's forward values are non-finite, or it divides by zero, the term is NaN
and `T`'s `y_bar` / `h_bar` become NaN (the gradient is then refused by the failure rule), while
`T'` gives the finite value. This can only happen in a branch the saves do not read. It is the only
way the two differ (D-perf-10); every parity case runs with finite values and must be bitwise equal.

### 4.2 Code

**New file `crates/summer4-model/src/tape/slice.rs`** (add `mod slice;` to `tape/mod.rs`; nothing
re-exported):

```rust
//! Card D2 (spec perf-phase-d.md section 4): backward liveness slice of a tape.

use super::plan::{Slot, Tape};

impl Tape {
    /// The instructions needed to compute `keep` (section 4.1 of the spec), in order, over this
    /// tape's layout and pools, with `info` and `active_prefix` recomputed. Exact forward values
    /// for every element of `keep`.
    pub(crate) fn slice_to(&self, keep: &[Slot]) -> Tape {
        let mut live = vec![false; self.layout.len];
        for s in keep {
            live[s.range()].fill(true);
        }
        let mut needed = vec![false; self.instrs.len()];
        for (i, ins) in self.instrs.iter().enumerate().rev() {
            let mut hit = false;
            ins.for_each_output(&mut |s| hit |= live[s.range()].iter().any(|&b| b));
            if let Some(rw) = ins.rw() {
                hit |= live[rw.range()].iter().any(|&b| b);
            }
            if hit {
                needed[i] = true;
                ins.for_each_operand(&mut |s| live[s.range()].fill(true));
            }
        }
        let instrs: Box<[_]> = self
            .instrs
            .iter()
            .zip(&needed)
            .filter(|(_, n)| **n)
            .map(|(ins, _)| ins.clone())
            .collect();
        self.with_instrs(instrs)
    }
}
```

(`Instr: Clone` already holds. If the borrow checker rejects mutating `live` inside the
`for_each_output` closure while it is also read, collect the slots into a small `Vec<Slot>` first,
as `analysis.rs` does.)

**`crates/summer4-model/src/lower.rs`, `Walked::into_lowered`**, the `extras.is_some()` branch:

```rust
let step = full.prefix(n_step);
let width = l.saves.values().map(|s| s.width).sum();
let save_tape = if l.opts.slice_save_tape {
    let keep: Vec<Slot> = l.saves.values().map(|s| s.slot).collect();
    full.slice_to(&keep)
} else {
    full
};
let layout = SaveLayout { requests: l.saves, width };
(step, Some(SaveTape { tape: save_tape, layout }))
```

The step tape is taken before slicing, so it is unchanged. The A6 tiny-model rule needs no change:
slicing is exact on both interpreters (`with_instrs` keeps `tiny_fallback`).

**`crates/summer4-model/src/save.rs`**, doc of `SaveTape::tape`: replace "All instructions (the
step tape is its prefix; layout and pools are identical)" with "The instructions that compute the
save requests: with `TapeOptions::slice_save_tape` (the default) only those the requests read
(spec perf-phase-d.md section 4), otherwise the step tape followed by the save suffix. Layout and
pools are the step tape's, so one `StepWs` serves both." `prepared.rs` needs no code change (it
runs whatever `SaveTape::tape` holds); update the doc of `Prepared::save` ("run the whole save
tape" becomes "run the save tape").

### 4.3 What the slice does on P9 (assert in 4.5)

- P9-linear `n_age` 16, default compile, plan `compartments` + `onset` (the perf harness's plan):
  the sliced save tape has **exactly one** instruction, the `FlowAccum` whose `mass` is the
  `onset` request slot. (`compartments` is the `y` input slot; the `E -> I` rate is a hoisted
  value.)
- The same with plan `onset` only (what `Problem` plans for the P9 output set): one instruction.
- `SavePlan::everything()` on P9 (compartments, every flow mass, every capture): expected every
  step instruction except the leading `Zero(dy)` (the FoI capture and the infection mass need the
  rest), 12 of the step tape's 13, plus the suffix instructions the requests need. Reported, not
  asserted.
- With `slice_save_tape = false`: the Phase C save tape, `instrs[..13]` equal to the step tape.

### 4.4 Interaction with other passes

- `fuse_mul_chains` runs before slicing (on `full`), so `protected_step_slots` is unchanged; a
  `MulChain` is kept whole if any of its outputs (`mids` or `out`) is live.
- `zero_active_adj` and the fast reverse use the sliced tape's own recomputed `info`: fewer active
  ranges, less zeroing.
- `summer4-outputs`' post tape is not touched.

### 4.5 Tests (card D2)

**In `tape/slice.rs`, `#[cfg(test)] mod tests`**, a hand-built tape (use `tape/testkit.rs`'s
helpers as `chain_tests.rs` does):
- Instructions `a = Unary(exp, x)`, `b = Binary(Mul, a, c)`, `d = Binary(Add, x, x)`,
  `Zero(dy)`, `ScatterAdd(dy, b)`, `m = FlowAccum(rate = d, y, dy, mass)`. `slice_to(&[mass])`
  keeps exactly `[Binary(Add) (d), FlowAccum]` in that order; `slice_to(&[b])` keeps
  `[Unary, Binary(Mul)]`; `slice_to(&[dy])` keeps all six (a live `rw` keeps every earlier writer
  of `dy`).
- For each slice: forward on random inputs gives the same bits in the kept slots as the full tape;
  reverse seeded at the kept slots gives the same bits in the input adjoints (`same_bits`).

**New `crates/summer4-model/tests/save_slice.rs`:**
- `p9_slice_counts`: the counts of 4.3 for P9-linear `n_age` 16 with `compartments` + `onset`
  and with `onset` only (exactly one instruction, a `FlowAccum` whose `mass` is the `onset`
  request slot), P9-smooth 16 with `compartments` + `onset` (one instruction), and with
  `slice_save_tape = false` (Phase C save tape: its first 13 instructions format-equal the step
  tape's). For `SavePlan::everything()` assert only that the sliced tape has no `Zero` whose `out`
  is the `dy` slot and is shorter than the unsliced one; print its count (4.3's "12 plus suffix" is
  an expectation, not an assertion).
- `sliced_save_matches_full`: for every case of `summer4_parity::plans::ladder_cases()` with its
  own plan, plus `p9(Linear, 4)`, `p9(Linear, 8)`, `p9(Smooth, 4)` with `SavePlan::everything()`
  and with `compartments` + `onset`: compile with `CompileOptions::default()` and with
  `slice_save_tape = false` (other switches default), `plan_saves`, prepare both at the same
  random parameters (`Rng` as in `tape_equiv.rs`, values in 0.2-0.8; `y0` from the model or a
  random positive vector when the model has none). For `t` in `[0.0, 3.7, 14.0]`, a random positive
  `y` and a random `s_bar` (values in -1..1): `Prepared::save` outputs are bitwise equal, and
  `Prepared::save_vjp`'s `y_bar` and `h_bar` (both starting from the same random non-zero values,
  to test accumulation) are `same_bits` equal. Also run `save` and `save_vjp` twice in a row on the
  same workspace and check the second call equals the first (the `dy` garbage of 4.1 must not
  leak).
- `sliced_save_is_fast_ok`: on the default compile of every case above, the save tape's
  `slow_instrs()` is empty (the same invariant `tape_equiv.rs` part 1 checks).

**Changed by D2:**
- `tests/lowering_mul_chain.rs` (the test that compares `save_tape().tape.instrs[..k]` with the
  step tape): compile that model with `slice_save_tape = false`; keep the assertion. Add: with the
  default compile, the save tape has one instruction (4.3).
- `tests/tape_equiv.rs` part 1 (no slow instructions on the save tape) and part 2 (fast vs
  reference kernels on the save tape) need no change; they now run on the sliced tape.
- `tests/lowering_fold.rs` `assert_no_folded_ops_left` needs no change (a slice of a folded tape
  has no unfolded constant ops).

**Unchanged and must pass:** `tests/save_tape.rs` (dual numbers against the save VJP),
`tests/gradients.rs` (FD and dual, including the Euler dual check, which reads the save tape),
`tests/equiv_l3.rs`, `tests/tape_noalloc.rs`, `summer4-outputs`' `tape_equiv_e2e.rs` (L3 to L5
default against reference: the reference compile has `slice_save_tape = false`, so this is the
end-to-end exactness proof), `p9_likelihood.rs`, `inference_p7.rs`, `inference_p9.rs`.

### 4.6 The D2 probe (timing arms, card D4a)

Two arms in `perf_p9.rs` `p9_scaling`, P9 cells only, default compile:

| Arm | What changes | What it bounds |
|---|---|---|
| `obs_cot` | the save cotangents are zero except on the rows of days 0, 7, ..., 210 (31 rows); `grad.rs` then skips 180 save VJPs | the VJP side of the accumulator design |
| `obs_saves` | the plan saves `compartments` + `onset` on the grid `[0, 7, ..., 210]` only (31 times), unit cotangents | both sides: 180 fewer save evaluations, interpolations and adjoint save-loop rows; the step sequence is unchanged (interpolated saves never change steps) |

`default / obs_saves` is an upper bound on what accumulator states could still gain after D2 (it
ignores their cost on every sweep). **Gate for D-perf-13:** if `default / obs_saves < 1.05` on
P9-linear 64 states in the strict run, close the accumulator design for performance (it may still
come back as a modelling choice). If it is at least 1.05, the maintainers decide whether to spend a
phase on it (new hidden states, an increments post op, an error norm over the original states only;
section 1.2).

---

## 5. D1: frozen step grid (cards D1a, D1b, D1c)

### 5.1 The type (`crates/summer4-solve/src/spec.rs`)

```rust
use std::sync::Arc;

/// A fixed sequence of Tsit5 steps (spec perf-phase-d.md section 5): step `s` integrates
/// `[starts[s], ends[s]]`. Recorded from an accepted adaptive step sequence
/// ([`crate::Tape::step_grid`]); solving with [`StepControl::Grid`] replays it with no
/// controller and no rejected attempts, and reports the local error estimate of every step
/// against `rtol` / `atol` ([`Stats::over_tol`], [`Solution::max_err_norm`]).
///
/// Invariants (checked by [`StepGrid::new`]): `starts.len() == ends.len() >= 1`; every value
/// finite; `starts[s] < ends[s]`; `ends[s] <= starts[s + 1]` (equal, or `next_float(J)` after the
/// step that ended at `prev_float(J)` of a jump `J`); `jump_ts` finite and non-decreasing;
/// `rtol > 0`, `atol >= 0`, both finite.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct StepGrid {
    /// Start of each step (`starts[0]` is the solve's `t0`).
    pub starts: Arc<[f64]>,
    /// End of each step (the last is the solve's `t1`).
    pub ends: Arc<[f64]>,
    /// The jump times the grid was recorded with; a solve on the grid must pass the same list
    /// (bitwise) in [`SolveSpec::jump_ts`].
    pub jump_ts: Arc<[f64]>,
    /// Tolerances the error estimate is reported against (the adaptive solve's own, unscaled).
    pub rtol: f64,
    /// See `rtol`.
    pub atol: f64,
}

impl StepGrid {
    /// Check the invariants above. Errors (exact strings):
    /// `"step grid is empty"`, `"step grid starts and ends differ in length"`,
    /// `"step grid times must be finite"`, `"step grid step must have start < end"`,
    /// `"step grid steps must not overlap or go backwards"`,
    /// `"step grid jump times must be finite and non-decreasing"`,
    /// `"step grid tolerances must be finite with rtol > 0 and atol >= 0"`.
    pub fn new(
        starts: Vec<f64>,
        ends: Vec<f64>,
        jump_ts: Vec<f64>,
        rtol: f64,
        atol: f64,
    ) -> Result<StepGrid, &'static str>;
    /// Number of steps.
    pub fn len(&self) -> usize;
    /// Always false for a valid grid (kept for clippy's `len_without_is_empty`).
    pub fn is_empty(&self) -> bool;
}
```

`StepControl` gains a variant and becomes `#[non_exhaustive]`:

```rust
/// A recorded step sequence (Tsit5 only; spec perf-phase-d.md section 5). Every step is
/// accepted; `max_steps` and `dt0` are ignored.
Grid(Arc<StepGrid>),
```

`Stats` gains (it keeps `Eq`):

```rust
/// Accepted steps whose error norm was not below 1 (the adaptive controller would have rejected
/// them). Always 0 under `StepControl::Pid` unless `dtmin` forces a step.
pub over_tol: usize,
```

`Solution` gains:

```rust
/// Largest RMS error norm (`err / (atol + rtol max(|y0|, |y1|))`, the controller's measure) over
/// the accepted steps: below 1 under `StepControl::Pid`; any value on a grid (NaN counts as
/// `+inf`). 0.0 for Euler, `StepControl::Constant`, an empty or invalid solve.
pub max_err_norm: f64,
```

Export `StepGrid` from `lib.rs` next to `StepControl`.

### 5.2 Solver changes (`crates/summer4-solve/src/{controller,solve,adjoint}.rs`)

**`controller.rs`.** Extract the norm from `PidController::adapt` without changing an operation:

```rust
impl PidController {
    /// The RMS error norm `adapt` uses (NaN guard on `y1_candidate` included). `y_error` must
    /// already have NaNs replaced by `inf`.
    pub(crate) fn err_norm(&self, y0: &[f64], y1_candidate: &[f64], y_error: &[f64]) -> f64;
}
```

`adapt` calls it (same loop, same `acc / len` and `sqrt`, same `y0.is_empty()` rule) and returns
it: `Adapted` gains `pub err: f64`. Exact refactor: every existing solver test and `equiv_tests.rs`
stay bitwise.

**`solve.rs`.**
- `validate`: `jump_ts` is allowed with `Pid` **or** `Grid` (the message stays "jump_ts needs an
  adaptive (PID) controller" for `Constant`). New checks, in this order, for `StepControl::Grid(g)`:
  method must be Tsit5 (`"a step grid needs Tsit5"`); `g.starts[0].to_bits() == t0.to_bits()` and
  `g.ends[last].to_bits() == t1.to_bits()` (`"step grid does not span [t0, t1]"`);
  `g.jump_ts.len() == spec.jump_ts.len()` and every pair bitwise equal (`"step grid was recorded
  with other jump times"`). A `t0 == t1` spec with a grid fails the span check (a grid step has
  `start < end`).
- Factor the save loop of the accepted branch into
  `fn save_pending(spec, &b, &y, tprev, tnext, step_index, save_idx: &mut usize, out_ts, out_ys,
  tape, kernels)`; the adaptive loop calls it unchanged (exact refactor).
- Track `max_err` in the adaptive loop: after `adapt`, on `keep`, `max_err = max(max_err,
  nan_to_inf(a.err))`; `stats.over_tol += (a.keep && !(a.err < 1.0)) as usize` (only reachable
  with `dtmin`).
- New `fn solve_grid<S: OdeSystem>(sys, ws, y0, spec, g: &StepGrid, tape, kernels) -> Solution`,
  called from `solve_impl` after validation and the `t0 == t1` early return when the control is
  `Grid`:

```rust
let pid = PidController::with_tolerances(g.rtol, g.atol);
let n_steps = g.starts.len();
for s in 0..n_steps {
    let (tprev, tnext) = (g.starts[s], g.ends[s]);
    // A fresh first stage at the first step and after every jump: exactly when the adaptive solve
    // had `first || made_jump` for the accepted attempt (made_jump <=> start != previous end).
    let eval_first = s == 0 || g.starts[s].to_bits() != g.ends[s - 1].to_bits();
    tsit5_step(sys, ws, &mut b, tprev, tnext, &y, eval_first, true, &mut stats.rhs_evals,
               kernels.vector_loops);
    let err = pid.err_norm(&y, &b.ycand, &b.yerr);
    max_err = max_err.max(if err.is_nan() { f64::INFINITY } else { err });
    if !(err < 1.0) { stats.over_tol += 1; }
    stats.accepted += 1;
    save_pending(/* tprev, tnext, step index stats.accepted - 1, ... */);
    let next_start = if s + 1 < n_steps { g.starts[s + 1] } else { tnext };
    if let Some(tp) = tape.as_deref_mut() {
        tp.y_starts.extend_from_slice(&y);
        tp.t_ends.push(tnext);
        tp.ts.push(next_start);
    }
    y.copy_from_slice(&b.ycand);
    std::mem::swap(&mut b.f0, &mut b.fnew); // FSAL
    if s + 1 < n_steps && next_start.to_bits() != tnext.to_bits() {
        stats.jumps += 1;
    }
}
// status Success, t_final = g.ends[n_steps - 1], y_final = y, max_err_norm = max_err
```

  `stats.rejected` stays 0. `rhs_evals` is `7 + 6 (n_steps - 1) + jumps`. `Solution` literals in
  `invalid` and the `t0 == t1` branch set `max_err_norm: 0.0`.

**`Tape::step_grid`** (`solve.rs`, public):

```rust
impl Tape {
    /// The accepted step sequence as a [`StepGrid`], with the tolerances of `spec`'s PID
    /// controller and `spec.jump_ts`. Errors: `"step grid needs a successful solve"` (`sol.status`
    /// not `Success`), `"step grid needs Tsit5 with a PID controller"`,
    /// `"step grid needs at least one accepted step"`.
    pub fn step_grid(&self, spec: &SolveSpec, sol: &Solution) -> Result<StepGrid, &'static str>;
}
```

`starts = ts[..accepted]`, `ends = t_ends`, then `StepGrid::new`.

**`adjoint.rs`:** no change. The tape a grid solve records has the same shape as an adaptive one
(`ts`, `t_ends`, `y_starts`, `saves`), and the FSAL reuse test compares bits, so jumps are handled
as before.

**Replay property (asserted in 5.7):** a grid recorded from an adaptive solve, replayed on the same
system, `y0` and spec, gives bitwise the same `ys`, `ts`, `y_final`, `t_final`, `max_err_norm`,
tape (`ts`, `t_ends`, `y_starts`, `saves`), `accepted` and `jumps`, with `rejected == 0` and
`over_tol == 0`, and bitwise the same adjoint. Reason: each accepted attempt of the adaptive solve
ran `tsit5_step` with the same `(t0, t1, y, eval_first)` and the same `f0` (a rejected attempt
changes neither `y` nor `f0`, since the swap happens only on keep).

### 5.3 Model layer (`crates/summer4-model/src/{run,grad,error,lib}.rs`)

**`error.rs`:** `ModelError::StepGrid { reason: String }`, message `cannot use a step grid:
{reason}` (Python `ValueError`).

**`run.rs`:**

```rust
impl SaveSchedule {
    /// Replace the adaptive controller with `grid` (call after `set_jumps`). Errors
    /// (`ModelError::StepGrid`) unless the solve is Tsit5 with a PID controller: "step grids need
    /// the adaptive Tsit5 solver (SolverChoice::Default, or a named tsit5 with tolerances)".
    pub fn use_grid(&mut self, grid: &Arc<StepGrid>) -> Result<()>;
}

impl SavedModel {
    /// [`SavedModel::run`] on a recorded step grid (`None`: the adaptive solve, i.e. `run`).
    pub fn run_on(&self, prepared: &Prepared<'_>, spec: &RunSpec, grid: Option<&Arc<StepGrid>>)
        -> Result<RawResult>;
    /// Record the accepted step sequence of the adaptive solve at `prepared` with both
    /// tolerances multiplied by `rtol_scale` (finite, > 0; 1.0 records the run's own sequence),
    /// as a grid whose reporting tolerances are the run's own (unscaled). Jump times as `spec`
    /// says. Errors: `ModelError::StepGrid` for a non-adaptive solver, a bad `rtol_scale`
    /// ("rtol_scale must be finite and > 0"), or an adaptive solve that did not succeed
    /// ("the adaptive solve did not succeed: {status:?}").
    pub fn record_step_grid(&self, prepared: &Prepared<'_>, spec: &RunSpec, rtol_scale: f64)
        -> Result<StepGrid>;
}
```

`run` becomes `self.run_on(prepared, spec, None)`. In `run_on`: `SaveSchedule::new`, `set_jumps`,
then `if let Some(g) = grid { sched.use_grid(g)?; }`, then the existing solve. `record_step_grid`:
schedule, `set_jumps`, clone the `Pid` controller (else error), scale `rtol` and `atol`, solve with
`solve_with_tape_kernels`, `tape.step_grid(&sched.solve, &sol)` (map the `&'static str` into
`ModelError::StepGrid`), then rebuild with `StepGrid::new(starts, ends, jump_ts, pid.rtol,
pid.atol)` (unscaled).

`RawResult` gains `pub max_err_norm: f64` (from `sol.max_err_norm`, set in `assemble`).

**`grad.rs`:** `SavedModel::run_with_tape_on(&'m self, prepared, spec, grid: Option<&Arc<StepGrid>>)`
with the same rules; `run_with_tape` calls it with `None`. `vjp` is unchanged (it replays the
recorded tape).

**`lib.rs`:** re-export `summer4_solve::StepGrid` as `summer4_model::StepGrid`.

**`tests/equiv_l3.rs`** (lines that `match` `StepControl` exhaustively): add a `_ =>
panic!("unexpected control")` arm (needed because `StepControl` is now `#[non_exhaustive]`).

### 5.4 `Problem` (`crates/summer4-outputs/src/problem.rs`)

The grid is interior state, so the bridge's `&'static Problem` can carry it without new plumbing:

```rust
pub struct Problem {
    // ... existing fields ...
    /// Card D1b: the recorded step grid every solve of this problem uses, if any.
    grid: std::sync::RwLock<Option<Arc<StepGrid>>>,
    /// Counters of solves made on the grid since it was set.
    grid_counters: GridCounters, // calls, calls_over_tol: AtomicU64; max_err_bits: AtomicU64
}

/// What the solves on the current step grid reported (see [`Problem::grid_stats`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct GridStats {
    /// Solves made on the grid.
    pub calls: u64,
    /// Of those, solves with at least one step over the tolerance (`Stats::over_tol > 0`).
    pub calls_over_tol: u64,
    /// Largest `RawResult::max_err_norm` over those solves (0.0 before any).
    pub max_err_norm: f64,
}

impl Problem {
    /// Record a grid from the adaptive solve at `theta` (the current grid is ignored), with
    /// tolerances scaled by `rtol_scale` (see `SavedModel::record_step_grid`).
    pub fn record_step_grid(&self, theta: &[f64], rtol_scale: f64) -> Result<StepGrid>;
    /// Set (`Some`) or clear (`None`) the grid every later solve uses; resets the counters.
    /// Opt-in (spec perf-phase-d.md, D-perf-11): with a grid, every evaluation of this problem is
    /// a function of `theta` **and** the grid.
    pub fn set_step_grid(&self, grid: Option<StepGrid>);
    /// The current grid.
    pub fn step_grid(&self) -> Option<Arc<StepGrid>>;
    /// Counters since the grid was last set.
    pub fn grid_stats(&self) -> GridStats;
}
```

- `ProblemBuilder::build` initialises `grid: RwLock::new(None)` and zeroed counters.
- `run_full` and `run_taped` read the grid **once** per call (`self.grid.read().expect("step grid
  lock").clone()`), pass it to `SavedModel::run_on` / `run_with_tape_on`, and when it is `Some`
  update the counters: `calls += 1`; `calls_over_tol += (raw.stats.over_tol > 0) as u64`;
  `max_err_bits.fetch_max(bits)` where `bits = raw.max_err_norm` mapped NaN to `+inf`, then
  `to_bits()` (non-negative floats order like their bits). `Ordering::Relaxed` throughout.
- Every other method goes through those two, so `log_likelihood`, `log_likelihood_and_grad`,
  `forward`, `vjp`, `evaluate` all honour the grid. Update the docs of `run_taped` ("a pure function
  of `theta`" becomes "of `theta` and the current step grid") and of `Taped`.
- A solve on a grid whose jump times differ from the run's (a parameter-dependent breakpoint)
  returns `Status::InvalidSpec("step grid was recorded with other jump times")`; the failure rule
  then gives `-1e30` and a zero gradient. P9's knots are constants, so this never happens there.
- Re-export `GridStats` from `lib.rs`.

### 5.5 Python (`crates/summer4-py/src/calibration.rs`)

`PyProblem` gains three methods; no new Python module code is needed (`BayesianModel.problem` is
the `PyProblem`):

```rust
/// Record a step grid from the adaptive solve at `theta` (shape (n_free,)), tolerances scaled by
/// `rtol_scale`, and use it for every later call; clears the tape cache. Returns the number of
/// steps. Errors as `ValueError`.
#[pyo3(signature = (theta, rtol_scale = 1.0))]
fn freeze_step_grid(&self, py: Python<'_>, theta: PyReadonlyArray1<'_, f64>, rtol_scale: f64)
    -> PyResult<usize>;
/// Go back to the adaptive solver; clears the tape cache.
fn clear_step_grid(&self);
/// `{"steps": int | None, "calls": int, "calls_over_tol": int, "max_err_norm": float}`.
fn step_grid_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>>;
```

- `freeze_step_grid` checks the shape (`check_shape` style message `theta must have shape
  ({n},), got (…).`), releases the GIL around `record_step_grid`, then `set_step_grid(Some(..))`,
  then clears `self.cache` (the cache is keyed by `theta` bits only, so entries from another grid
  would be wrong).
- `clear_step_grid`: `set_step_grid(None)`, clear the cache.
- Set or clear the grid only between sampler runs, never while a batch is in flight (rows of one
  batch read the grid independently). Document this in the method docs.

### 5.6 Experiment protocol (card D1c runs it; card D5 writes it up)

**E1. Replay and mechanics (Rust, fast).** 5.7's tests. Required for everything below.

**E2. Speed.**
- `perf_p9.rs` `p9_scaling` arm `grid` (P9 cells and P7): the default compile; the cell's grid is
  recorded once at the cell's own parameters (`record_step_grid(&prep, &spec, 1.0)`), and each timed
  gradient calls `run_with_tape_on(prep, spec, Some(&grid))` then `vjp`. Same point, so the result
  is bitwise the default's (assert once, before timing) and the ratio `default / grid` is exactly
  the cost of the rejected attempts. Print `PERF gain <key> grid <default/grid>`.
- `p9_likelihood.rs` `timing_p9`: arm `grid`, the same through `Problem::set_step_grid` with the
  grid recorded at the L5 `truth` point.
- Expected 2-5% (section 1.3). Speed is reported; it is not a go criterion beyond "not slower than
  the default by more than 1%".

**E3. Roughness scan (Rust, ignored test `roughness_p9` in the new
`crates/summer4-outputs/tests/step_grid_p9.rs`, about 2 min in release).**
- Case `P9_linear_jumps` (`p9::load`, its own `spec`). Centre `theta_c` = the mean of the summer4
  posterior draws (`parity/refs/posterior/P9_linear_draws.npz`, columns in `c.sites` order, as
  `inference_p9.rs` reads them); per-site posterior sd from `P9_linear.json`. Skip with a message
  when the files are absent.
- Three directions, each a unit vector scaled by the posterior sds: `beta0` alone, `rw_z_07`
  alone, and a fixed pseudo-random direction (`Rng(0x5EED)` normals, times the sds, normalised).
- Along each, 2001 points `theta_c + u d` for `u` in `[-0.5, 0.5]`. At each point: the adaptive
  `log_likelihood` (no grid), the grid `log_likelihood` (grid recorded at `theta_c`, scale 1.0),
  and the adaptive solve's `(accepted, rejected)` counts (`Problem::run_raw`).
- Report per direction and mode: the number of points where the adaptive step sequence changes
  (accepted or rejected count differs from the previous point); the second differences
  `d2[i] = ll[i+1] - 2 ll[i] + ll[i-1]`, their median absolute value `m2`, and every `i` with
  `|d2[i]| > 100 m2` with its `|d2[i]|` (a discontinuity of size `J` shows as `|d2|` about `J`);
  the largest such `|d2|` for each mode; and, for the grid mode, `grid_stats()`.
- Assert only what the design guarantees: in the grid mode no point has `|d2| > 100 m2` caused by a
  step change (the grid has none), and every value is finite. Everything else is reported.
- Reading: if the adaptive mode's largest discontinuity is below 1 (log-density units), step
  flips cannot produce a divergence (threshold 1000) and E4 is expected to show no change.

**E4. NUTS divergences (Python, `test_numpyro_p9.py -k linear`, P9-linear with jump times, the
reference settings: 600 + 800, 4 vectorized chains, dense mass, target_accept 0.95, max tree
depth 8, `likelihood="rust"`).** New environment switches in the test (defaults keep today's run):
- `P9_SPLIT=1`: run `mcmc.warmup(key, extra_fields=("diverging", "num_steps"))`, then
  `mcmc.run(mcmc.post_warmup_state.rng_key, extra_fields=("diverging", "num_steps"))` instead of
  one `mcmc.run(key, ...)`. Divergences are counted over the 800 sampling draws per chain, as
  today.
- `P9_GRID=1` (implies the split): between the two calls, freeze the grid:
  1. `z = mcmc.post_warmup_state.z` (unconstrained sites, leading chain axis);
  2. constrained positions per chain:
     `jax.vmap(lambda zc: numpyro.infer.util.constrain_fn(model, (), {}, zc))(z)`, with `model =
     bm.numpyro_model()`; keep the sample sites (`bm.prior_names()`);
  3. `theta_c` = `bm._theta(bm.merge_params({k: mean over chains of v}), np)` as float64;
  4. `n = bm.problem.freeze_step_grid(theta_c, P9_GRID_SCALE)` (env, default `1.0`); print `n`.
  After sampling, print `bm.problem.step_grid_stats()` and the fraction `calls_over_tol / calls`,
  then `bm.problem.clear_step_grid()`.
- Print `split: …, grid: …, grid steps: …` next to the existing `seed …, jumps …` line.

Runs (each about 15 min on the build machine; tracked background jobs, two at a time at most;
about 1 h in total):

| Arm | Env | Seeds |
|---|---|---|
| control | `P9_SPLIT=1` | `P9_SEED=0`, `P9_SEED=1` |
| grid | `P9_GRID=1` | `P9_SEED=0`, `P9_SEED=1` |

Command: `P9_SPLIT=1 P9_SEED=0 scripts/laptop.sh -e pyparity calibrate-p9 -k linear` (and the
other three). The control arm exists because the split may not reproduce the single-call run's
random stream; if it reproduces 48 and 27 (SJ6), say so.

**E5. Inference under the grid (Rust, `inference_p9.rs`).** Test
`p9_linear_jumps_grid_inference_is_unchanged`: as `p9_linear_jumps_inference_is_unchanged`, with
the problem's grid set from `record_step_grid(theta_mean, 1.0)` (`theta_mean` = mean of the draws)
before the loop; same assertions (IS efficiency at least 0.99, every mean shift at most 0.05
posterior sd); also print `grid_stats()` over the 1000 draws.

**Go / no-go for D1:**

| Question | Criterion | Outcome |
|---|---|---|
| Mechanics | 5.7 passes (bitwise replay; adjoint bitwise; jumps) | required |
| Inference under the grid | E5 passes, and the E4 grid runs pass every posterior assertion of `test_numpyro_p9.py` (means within the MCSE bands, sds within the bands, r-hat < 1.02, ESS > 200, truth within 4 sd) | required for any use of grid mode in calibration |
| Divergence hypothesis, `Dg` = grid divergences over seeds 0 + 1 (of 6400), `Dc` = control's | **supported** if `Dg <= 0.6 Dc` and `Dg <= 40` (0.63%; summer4: 17 of 3200); **refuted** if `Dg >= 0.8 Dc`; otherwise **inconclusive**: run seeds 2 and 3 in both arms (another hour) and apply the same rule to four seeds (`Dg <= 80`) | the verdict D5 reports |
| Speed | E2 `default / grid >= 0.99` on every cell | required; the gain itself is reported |

- **Supported:** recommend the grid protocol (freeze after warmup) for P9-linear calibration, still
  opt-in, and record the open divergence excess as explained. D3 may proceed to its own gate.
- **Refuted:** record that step-decision discontinuities do not explain the excess (with E3's
  magnitudes); keep the code opt-in (it is small, exact on replay, and D3's prerequisite) unless
  the maintainers prefer to remove it; D3's case rests on throughput alone.
- **Over-tolerance:** report `calls_over_tol / calls` from E4 and E5. Above 10% with
  `P9_GRID_SCALE=1.0`, rerun the grid arm with `P9_GRID_SCALE=0.5` (about 15% more steps) before
  drawing the verdict.

### 5.7 Tests

**New `crates/summer4-solve/tests/grid.rs`** (card D1a; uses `summer4_solve::testing`):
- `grid_replays_adaptive_bitwise`: for `ExpDecay`, `Sir`, `LotkaVolterra` (the parameters
  `tests/solver.rs` uses) and `ForcedLinear { k: 0.5 }` with `forced_jumps()` (spec as
  `tests/jumps.rs` `forced_spec(true)`): adaptive `solve_with_tape`; `grid =
  tape.step_grid(&spec, &sol)`; replay with `spec.control = StepControl::Grid(Arc::new(grid))`.
  Assert bitwise: `sol.ys`, `sol.ts`, `sol.y_final`, `sol.t_final`, `sol.max_err_norm`;
  `tape.step_times()`, `tape.step_ends()`, `y_starts` (through a debug-format comparison or a
  `testing` accessor) and `saves`; `stats.accepted` and `stats.jumps` equal; `stats.rejected == 0`;
  `stats.over_tol == 0`; `stats.rhs_evals == 7 + 6 (accepted - 1) + jumps`. Then for a random
  `ys_bar` (fixed seed) the adjoint (`adjoint_with_kernels`, both `SolverKernels::default()` and
  `reference()`) of the replay equals the adaptive one bitwise.
- `grid_counts_rejections_away`: for at least one of the cases above the adaptive solve has
  `rejected > 0` (print the counts; the assertion makes sure the test exercises rejections).
- `grid_at_other_parameters`: `ExpDecay` grid recorded at rate 1.0, solved at rate 1.05: status
  `Success`, `rejected == 0`, `accepted == grid.len()`, `max_err_norm` finite and reported; error
  against the closed form at every save at most `10 (atol + rtol |y|)`.
- `grid_validation`: `StepGrid::new` rejects each invalid input of 5.1 with its exact message;
  `solve` with a grid that does not span `[t0, t1]`, with other `jump_ts`, or with
  `Method::Euler` returns `Status::InvalidSpec` with the 5.2 message.
- `grid_pid_max_err_below_one`: an adaptive solve has `0 < max_err_norm < 1` and `over_tol == 0`.

**`crates/summer4-solve/src/equiv_tests.rs`:** unchanged and must pass (the `err_norm` extraction
is exact).

**New `crates/summer4-outputs/tests/step_grid_p9.rs`** (card D1b, non-ignored part):
- `p9_grid_replay_is_exact`: for `P9_linear`, `P9_smooth`, `P9_linear_jumps` (`p9::load`) and P7
  (`common::load_p7` with its Poisson targets): `theta` = the L5 `truth` row (P7: its export
  parameters). `(v0, g0, s0) = problem.log_likelihood_and_grad(theta)`; `grid =
  problem.record_step_grid(theta, 1.0)`; `problem.set_step_grid(Some(grid))`; `(v1, g1, s1)` again:
  `v1 == v0` bitwise, `g1` bitwise `g0`, statuses equal; `grid_stats()` has `calls >= 1`,
  `calls_over_tol == 0`, `max_err_norm < 1`. `set_step_grid(None)` restores the adaptive solve (a
  third call equals the first).
- `p9_grid_near_point`: grid from `truth`, evaluated at `near` and `prior_median`: status `Ok`,
  finite value and gradient; print `|ll_grid - TRUTH.L5.log_likelihood|`,
  `|ll_adaptive - TRUTH|`, and the grid stats (report only).
- `grid_rejects_non_adaptive`: a problem whose run uses `SolverChoice::Euler`:
  `record_step_grid` returns an error whose text contains "step grids need the adaptive Tsit5
  solver".
- (card D1c) the ignored `roughness_p9` of E3.

**New `crates/summer4-py/tests/test_step_grid.py`** (card D1b; no JAX; build the problem with
`summer4rust._native.build_problem` as `test_calibration.py` does, on the two-state kinked model of
`test_jumps.py` with `jumps="auto"`): `freeze_step_grid(theta)` returns a positive int equal to
`step_grid_stats()["steps"]`; `log_likelihood_and_grad` before and after the freeze gives equal
values (`==`) and `np.array_equal` gradients; after a call, `calls >= 1` and
`calls_over_tol == 0`; `clear_step_grid()` sets `steps` to `None`; a `theta` of the wrong shape
raises `ValueError`.

---

## 6. Harness (card D4a)

`crates/summer4-model/tests/perf_p9.rs`:

| Arm | Compile | Run |
|---|---|---|
| `reference` | `TapeOptions::reference()` | as today |
| `phase_c` | default with `slice_save_tape = false` | as today |
| `default` | `TapeOptions::default()` | as today |
| `obs_cot` (P9 cells) | default | cotangents zero except the 31 rows of days 0, 7, ..., 210 (section 4.6) |
| `obs_saves` (P9 cells) | default, plan on the 31-point grid | unit cotangents |
| `grid` (card D1c adds it) | default | `run_with_tape_on` with the cell's grid (section 5.6 E2) |

- `ARM_NAMES` becomes `["reference", "phase_c", "default", "obs_cot", "obs_saves"]` (D1c appends
  `"grid"`). P7 has no `obs_*` arms (its saves are not weekly); skip them there and print `n/a`.
- `print_grad_cell`: `PERF gain <key> phase_d <phase_c/default> obs_cot <default/obs_cot>
  obs_saves <default/obs_saves> vs_ref <reference/default>` (and `grid <default/grid>` after D1c).
- `PERF save_instrs <key> default <n> phase_c <n>`: instruction counts of the save tapes.
- Sweep formulas unchanged (the sliced save tape changes the cost of a save sweep, not the count).
- `p9_rhs`: add, for `phase_c` and `default`, `save_ns` (median ns of `Prepared::save` at `t = 50`,
  `y0`) and `save_vjp_ns` (same for `save_vjp` with unit `s_bar`), and print `PERF save <key> <arm>
  save_ns … save_vjp_ns … save_share <(save_ns + save_ns + save_vjp_ns) x S / grad_ns>`.
- New ignored test `p9_lanes_probe` (D3's gate, section 7.1): for the `default` arm at `n_age` 4,
  8, 16, take `fwd_ns` and `rev_ns` from `time_rhs`; fit `t(n) = a + b n + c n^2` exactly through
  the three points (`n` = 16, 32, 64 states) for forward and reverse separately; with the 64-state
  cell's sweep counts `F = R + 7A - C + 2S` and `V = 7A + S`, print `PERF lanes_probe fixed_fwd_ns
  <a_f> fixed_rev_ns <a_r> fixed_share <(a_f F + a_r V) / (t_f(64) F + t_r(64) V)> projected_L2
  <fixed_share x 0.5> projected_L4 <fixed_share x 0.75>`.

`crates/summer4-outputs/tests/p9_likelihood.rs` `timing_p9`: arms `reference`, `phase_c`,
`default` (and `grid` from D1c); print medians and `phase_c/default`.

---

## 7. D3: ensemble lanes (gated; cards D3a to D3c only after the gate)

### 7.1 Gate

D3 starts only when all three hold, and the maintainers confirm:
1. D1's mechanics and inference rows of the go/no-go table pass (a shared, frozen grid is a valid
   way to sample; without it the lanes cannot run in lockstep).
2. `p9_lanes_probe` gives `projected_L4 >= 0.25` (at least a quarter of per-chain CPU time is
   fixed cost a lane batch can amortise).
3. A workload where chains outnumber the free cores is named (more chains than performance cores,
   or a shared build machine where throughput matters more than latency). With chains at most the
   free cores, lanes are slower in wall-clock than today's one-thread-per-row batches.

Expected if it goes: per-chain CPU time down by about `projected_L4` minus the lane-major
overhead (gathers and scatters across lanes, transposes at the boundaries): 20-35%; throughput up
to about 1.3-1.5x when core-bound; no change in results (every lane bitwise equal to the scalar
grid solve).

### 7.2 Design

**Lanes.** `const L: usize` in `{2, 4}`. A lane value is `[f64; L]`; a lane workspace is
`Vec<[f64; L]>` over the same `Layout` as the scalar tape (element `e`, lane `j` at `ws[e][j]`).
`[f64; 2]` and `[f64; 4]` map to one NEON register pair or one AVX2 register; elementwise lane
arithmetic is written as `for j in 0..L` loops over arrays, which LLVM vectorises (no SIMD crate,
D-perf-3 stands).

**Exactness.** Every lane performs, for its own chain, exactly the scalar kernel's operations in the
scalar kernel's order (lanes never mix). So each lane's result is bitwise the scalar solve of that
chain on the same grid. This is the acceptance test of every D3 card.

**Interpreter (`crates/summer4-model/src/tape/lanes.rs`, new).**

```rust
/// A tape that can run `L` chains in lockstep, or `None` if it holds an instruction without a
/// lane kernel (then the caller uses the scalar path, one chain per thread).
pub struct LaneTape<'t, const L: usize> { tape: &'t Tape }
impl<'t, const L: usize> LaneTape<'t, L> {
    pub fn new(tape: &'t Tape) -> Option<Self>;
    pub fn forward(&self, ws: &mut [[f64; L]]);
    pub fn reverse(&self, ws: &[[f64; L]], adj: &mut [[f64; L]]);
    pub fn zero_active_adj(&self, adj: &mut [[f64; L]]);
}
```

Lane kernels are required for the instructions of P9's default step and save tapes and the P7
tiny path: `Zero`, `SegmentSum`, `Binary` (`Add`, `Sub`, `Mul`, `Div`), `Unary` (`Exp`, `Log`),
`MatVecT`, `Interp`, `HermiteInterp`, `KnotDerivs`, `MulChain`, `FlowAccum`, `FlowMass`,
`ScatterAdd`, `Gather`, `Copy`. Each is the fast kernel's loop with the element body applied to
every lane, broadcast slots (length 1) read as `ws[slot.off]` for every element as today, and masks
(`MaskId`, static) shared by all lanes. Value-dependent control flow is per lane: `Interp` and
`HermiteInterp` search their segment per lane (with a shared grid `t` is equal across lanes, but
the operand need not be time). The reverse mirrors `reverse.rs`'s fast arms; activity and
`fast_ok` come from the scalar `info` (layout facts are shared).

**Solver (`crates/summer4-solve/src/lanes.rs`, new).**

```rust
pub trait OdeSystemLanes<const L: usize> {
    type Workspace;
    fn dim(&self) -> usize;
    fn workspace(&self) -> Self::Workspace;
    fn rhs_lanes(&self, ws: &mut Self::Workspace, t: f64, y: &[[f64; L]], dy: &mut [[f64; L]]);
}
pub trait OdeVjpLanes<const L: usize>: OdeSystemLanes<L> {
    fn n_params(&self) -> usize;
    fn rhs_vjp_after_rhs_lanes(&self, ws: &mut Self::Workspace, t: f64, y: &[[f64; L]],
        v: &[[f64; L]], y_bar: &mut [[f64; L]], p_bar: &mut [[f64; L]]);
}
/// Tsit5 on a grid (`spec.control` must be `StepControl::Grid`), `L` chains in lockstep:
/// per-lane `Solution` and `Tape`, each bitwise the scalar `solve_with_tape` of that lane.
pub fn solve_lanes_with_tape<S: OdeSystemLanes<L>, const L: usize>(sys: &S, ws: &mut S::Workspace,
    y0: &[[f64; L]], spec: &SolveSpec, kernels: SolverKernels) -> [(Solution, Tape); L];
pub fn adjoint_lanes<S: OdeVjpLanes<L>, const L: usize>(sys: &S, tapes: &[Tape; L],
    spec: &SolveSpec, ys_bar: &[&[f64]; L], kernels: SolverKernels) -> [(Vec<f64>, Vec<f64>); L];
```

Stage combinations, the error norm (per lane, its own `over_tol` and `max_err_norm`), dense output
and the adjoint's loops run per lane in the scalar order. Only the grid control is supported: an
adaptive controller would make the lanes' steps diverge.

**Model (`crates/summer4-model/src/lanes.rs`, new).** `PreparedLanes<'m, const L: usize>` built
from `L` `Prepared` of the same `SavedModel` (each its own `H` and `y0`, transposed into lanes);
implements both lane traits over `LaneTape`; `SavedModel::run_lanes_with_tape(&self, prepared:
[Prepared<'m>; L], spec, grid: &Arc<StepGrid>) -> Result<[(RawResult, RunTape<'m>); L]>` and
`vjp` per lane (the save VJPs and the run-tape reverse stay scalar; they are a small share after
D2).

**Outputs and bridge.** `Problem::log_likelihood_and_grad_lanes::<L>(&self, thetas: [&[f64]; L])`
requires a grid set; the post tape and likelihood run per lane (scalar). `PyProblem` gains a
constructor flag or method `set_lanes(L: int | None)`; with a grid and lanes set,
`forward_grad_batch` groups rows into chunks of `L` (a short last chunk pads with a copy of its last
row and discards it) and runs chunks on threads with `par_rows`.

### 7.3 Cards (after the gate; each needs a fix-round-tolerant implementer)

| Card | Files | Acceptance |
|---|---|---|
| **D3a lane interpreter** | new `crates/summer4-model/src/tape/lanes.rs`, new `tape/lanes_tests.rs`, `tape/mod.rs` | for every instruction with a lane kernel and the P9 / P7 step and save tapes, forward and reverse of `L` random lanes equal the scalar fast kernels lane by lane (`same_bits`), `L = 2` and `4`; `LaneTape::new` is `Some` on P9 and P7 default tapes |
| **D3b lane solve** | new `crates/summer4-solve/src/lanes.rs`, `lib.rs`; new `crates/summer4-model/src/lanes.rs`, `lib.rs` | `solve_lanes_with_tape` and `adjoint_lanes` on the `testing` systems and on P9 (4 chains at 4 different `theta`, one shared grid) equal the scalar grid solves and adjoints lane by lane, bitwise |
| **D3c bridge and measure** | `crates/summer4-outputs/src/problem.rs`, `crates/summer4-py/src/calibration.rs`, `perf_p9.rs` (`lanes` arms), results doc | bitwise per row against the scalar grid path; strict bench of CPU time per chain and of throughput with 8 chains on 4 threads |

---

## 8. Measurement and write-up (cards D4 and D5)

**D4 (benches).** As perf-track section 3 and C4: build, warm, strict benches; the in-process
interleaved A/B is the primary measure.

| Step | Command | ETA |
|---|---|---|
| build | `scripts/laptop.sh test --release -p summer4-model --test perf_p9 --no-run` and `scripts/laptop.sh test --release -p summer4-outputs --test p9_likelihood --no-run` | 5-10 min |
| warm | the bench commands below without `LAPTOP_BENCH=1` | 5 min |
| bench (twice) | `LAPTOP_BENCH=1 LAPTOP_BENCH_WAIT=1200 scripts/laptop.sh test --release -p summer4-model --test perf_p9 -- --ignored --nocapture --test-threads=1 p9_scaling` | about 5 min |
| bench | `LAPTOP_BENCH=1 LAPTOP_BENCH_WAIT=1200 scripts/laptop.sh test --release -p summer4-model --test perf_p9 -- --ignored --nocapture --test-threads=1 p9_rhs` | about 3 min |
| bench | `LAPTOP_BENCH=1 LAPTOP_BENCH_WAIT=1200 scripts/laptop.sh test --release -p summer4-model --test perf_p9 -- --ignored --nocapture --test-threads=1 p9_lanes_probe` | about 2 min |
| bench | `LAPTOP_BENCH=1 LAPTOP_BENCH_WAIT=1200 scripts/laptop.sh test --release -p summer4-outputs --test p9_likelihood timing_p9 -- --ignored --nocapture` | about 1 min |
| roughness (not a bench) | `scripts/laptop.sh test --release -p summer4-outputs --test step_grid_p9 roughness_p9 -- --ignored --nocapture` | about 3 min |
| inference (not a bench) | `scripts/laptop.sh test --release -p summer4-outputs --test inference_p9 -- --nocapture` | about 2 min |
| JAX comparison | `scripts/laptop.sh -e pyparity develop`, then `LAPTOP_BENCH=1 LAPTOP_BENCH_WAIT=1200 scripts/laptop.sh -e pyparity bench-p9 --out crates/summer4-py/bench/results-p9-phase-d.json` | 10-15 min |
| NUTS (section 5.6 E4) | four runs, two at a time, after the benches | about 1 h |

Every step as a tracked background job; record each run's exit code and warnings.

**D5 (`docs/results/perf-phase-d.md`).** Perf-track section 3.3's tables for every cell and arm;
`phase_c/default` per cell against section 1.3; save-tape instruction counts (default 1 / phase_c
13 + suffix on the P9 plans); `save_ns`, `save_vjp_ns` and the save share before and after; the D2
probe ratios and the D-perf-13 gate call; the `grid` arm's gain; the roughness tables (E3); the
inference-under-grid numbers (E5); the NUTS table (E4: divergences per chain, per seed and arm,
max-depth hits, final step sizes, mean leapfrog steps, wall time, min ESS, max r-hat, grid steps
and `calls_over_tol / calls`) with the verdict of section 5.6; the D3 probe and the D3 gate call;
the P7 guardrail (`phase_c/default` within 0.97-1.10); the jumps-on cell; the same-run JAX
comparison; the equivalence result (D2 exact, no exceptions expected on the corpus).

**Keep-or-revert for D2:** if `phase_c/default` is below 1.01 on every P9 cell of the strict run,
recommend switching `slice_save_tape` off by default (keep the code).

---

## 9. Cards

At most two cards run at once, each in its own worktree, with disjoint files. Workers don't commit;
the orchestrator merges, runs the wide checks (9.2) and commits.

| Card | Files | Depends on | Runs with | Expected gain (P9-64) | ETA |
|---|---|---|---|---|---|
| **D1a solver grid** | `crates/summer4-solve/src/{spec,solve,controller,lib}.rs`, new `crates/summer4-solve/tests/grid.rs`; `crates/summer4-model/tests/equiv_l3.rs` (the non-exhaustive `match` arms only) | none | D2 | 0 alone | half a session |
| **D2 sliced save tape** | new `crates/summer4-model/src/tape/slice.rs`, `src/tape/mod.rs`, `src/model.rs` (one field), `src/lower.rs` (`into_lowered`), `src/save.rs` (doc), `src/prepared.rs` (doc only), new `tests/save_slice.rs`, `tests/lowering_mul_chain.rs` | none | D1a | 10-14%, exact | half a session |
| **D1b grid plumbing** | `crates/summer4-model/src/{run,grad,error,lib}.rs`; `crates/summer4-outputs/src/{problem,lib}.rs`, new `crates/summer4-outputs/tests/step_grid_p9.rs` (non-ignored tests); `crates/summer4-py/src/calibration.rs`, new `crates/summer4-py/tests/test_step_grid.py` | D1a merged | D4a | 0 (opt-in) | half a session |
| **D4a harness** | `crates/summer4-model/tests/perf_p9.rs`, `crates/summer4-outputs/tests/p9_likelihood.rs` (`timing_p9`) | D2 merged | D1b | | half a session |
| **D1c experiment code** | `perf_p9.rs` and `p9_likelihood.rs` (`grid` arms), `crates/summer4-outputs/tests/step_grid_p9.rs` (`roughness_p9`), `crates/summer4-outputs/tests/inference_p9.rs` (grid test), `crates/summer4-py/tests/test_numpyro_p9.py` (`P9_SPLIT`, `P9_GRID`, `P9_GRID_SCALE`) | D1b and D4a merged | none | | half a session |
| **D4 measure** | none edited (runs only) | all above merged | none | | 45 min benches, then about 1 h NUTS |
| **D5 write-up** | new `docs/results/perf-phase-d.md`, new `crates/summer4-py/bench/results-p9-phase-d.json`, `docs/results/p9-age16.md` (a short "Frozen step grid (Phase D)" note under "Jump times" with the E4 verdict) | D4 | none | | half a session |
| D3a-D3c | section 7.3 | the 7.1 gate | | per-chain CPU 20-35% at best | 2-3 sessions |

Order: **wave 1** D1a with D2 (solver crate and one test match arm, against the model crate's
tape, lowering and save files: disjoint). **Wave 2** D1b with D4a (the plumbing files against the
two bench files: disjoint). **Wave 3** D1c alone (it touches the bench files D4a made and the
plumbing D1b made). **Wave 4** D4, then D5. D1 and D2 are parallel from the start, as asked.

Implementers: D2's slice is short but its tests need the whole corpus; D1a is mechanical given 5.1
and 5.2; D1b is plumbing; D1c needs care with numpyro's warmup/run split and `constrain_fn` under
vectorized chains (the one card where a fix round is likely).

### 9.1 Per-card narrow checks and acceptance

**D1a.** `scripts/laptop.sh test -p summer4-solve --test grid`, `… -p summer4-solve --lib`,
`… -p summer4-solve --test jumps`, `… -p summer4-solve --test solver`,
`… -p summer4-model --test equiv_l3`, `scripts/laptop.sh quick`. Acceptance: 5.7's solve tests;
`equiv_tests.rs` and every existing solver test bitwise unchanged.

**D2.** `scripts/laptop.sh test -p summer4-model --lib tape::slice`, `… --test save_slice`,
`… --test lowering_mul_chain`, `… --test save_tape`, `… --release --test tape_equiv`,
`… --test gradients grad_p9`, `scripts/laptop.sh test -p summer4-outputs --release --test
tape_equiv_e2e`, `scripts/laptop.sh quick`. Acceptance: 4.5; exact default against reference at L2
to L5 including `P9_linear_jumps`.

**D1b.** `scripts/laptop.sh test -p summer4-model --test equiv_l3`, `… -p summer4-model --test
jumps`, `scripts/laptop.sh test -p summer4-outputs --release --test step_grid_p9`,
`… -p summer4-outputs --release --test p9_likelihood -- --skip timing`, `scripts/laptop.sh -e py
develop` then `scripts/laptop.sh -e py test-py -k step_grid`, `scripts/laptop.sh quick`.
Acceptance: 5.7's model, outputs and Python tests; every existing caller of `run`,
`run_with_tape`, `Problem` unchanged in behaviour with no grid set.

**D4a.** Build-check: `scripts/laptop.sh test --release -p summer4-model --test perf_p9 --no-run`
and the same for `p9_likelihood`; one unbenched `p9_scaling` run to confirm the output parses.

**D1c.** Build-check as D4a; `scripts/laptop.sh test --release -p summer4-outputs --test
inference_p9 grid -- --nocapture`; one unbenched `roughness_p9`; the NUTS smoke run
`P9_SMOKE=1 P9_GRID=1 scripts/laptop.sh -e pyparity calibrate-p9 -k linear` (a few minutes;
asserts nothing, must print the grid lines).

**D4, D5.** Section 8.

### 9.2 The orchestrator's wide run (after each wave)

- `summer4-solve`: all tests.
- `summer4-model`: `--lib tape`, `gradients`, `jumps`, `parity_l0`, `parity_l1_y0`, `parity_l1l2`,
  `equiv_l3`, `save_tape`, `save_slice`, `lowering`, `lowering_fused`, `lowering_fold`,
  `lowering_mul_chain`, `param_mixing`, the `port_*` suites, `tape_noalloc`, `tape_equiv`
  (release).
- `summer4-outputs`: `parity_l4`, `parity_l5`, `p9_likelihood`, `vjp_p7`, `post_tape`,
  `tape_equiv_e2e` (release), `step_grid_p9` (release), and in release `inference_p7` and
  `inference_p9`.
- `summer4-py`: `test-py`.

---

## 10. Decisions for the maintainers

Provisional ids; real numbers are taken on `main` when they land.

- **D-perf-10: the sliced save tape is on by default.** `TapeOptions` gains `slice_save_tape`
  (public, default on, off in `reference()`). Observable changes: `SaveTape::tape` no longer has
  the step tape as its prefix (its doc changes), and a save leaves garbage in the `dy` slot of the
  workspace it ran in (nothing reads it). Numerics: forward exact; the save VJP differs from the
  full tape's only when an instruction the saves do not read would turn a zero cotangent into NaN
  (non-finite forward values, or a zero divisor, in a branch no save reads), where the full tape's
  gradient is NaN and refused and the sliced one is finite and correct. *Recommendation:* adopt as
  exact (the parity corpus is bitwise equal end to end), with the edge case written into the
  `TapeOptions` doc.
- **D-perf-11: step grids (public API, opt-in).** `summer4_solve::StepGrid`,
  `StepControl::Grid` (and `StepControl` becomes `#[non_exhaustive]`), `Stats::over_tol`,
  `Solution::max_err_norm`, `Tape::step_grid`; `summer4_model::{SavedModel::run_on,
  SavedModel::run_with_tape_on, SavedModel::record_step_grid, SaveSchedule::use_grid,
  RawResult::max_err_norm, ModelError::StepGrid}`; `summer4_outputs::{Problem::record_step_grid,
  Problem::set_step_grid, Problem::step_grid, Problem::grid_stats, GridStats}`; Python
  `Problem.freeze_step_grid / clear_step_grid / step_grid_stats`. `Problem` gains interior mutable
  state, so with a grid set its evaluations depend on `theta` and the grid. No summer4 counterpart
  (diffrax has `StepTo`, which is the same idea without the error report). *Recommendation:* adopt
  as experimental (documented as such) for the D1 experiment; revisit after its verdict. The
  alternative to interior state, a `RunSpec` field, would break every `RunSpec` literal and does not
  reach the bridge's already-built `Problem`.
- **D-perf-12: the frozen-grid sampling protocol.** Warmup adaptive; one grid recorded at the mean
  of the chains' final warmup positions, shared by all chains, kept for the whole sampling run, no
  re-adaptation; the error estimate reported, never acted on. The target density is then the Tsit5
  discretisation on that grid (a fixed, smooth function of `theta`), judged by 0005 item 5 (IS and
  NUTS bands). *Recommendation:* use only for the D1 experiment; make it the recommended P9-linear
  protocol (still opt-in) only if the verdict is "supported" and the inference checks pass.
- **D-perf-13: exact-integral observation outputs (accumulator states) are a modelling choice.**
  Not equivalent to summer4 under 0005 (they replace the trapezoid on daily rates); after D2 their
  speed case is small. *Recommendation:* close for performance unless the D2 probe shows at least
  5%; if the maintainers want exact integrals for accuracy, specify them as a new feature (hidden
  accumulator states, an increments post op, an error norm over the model's own states) with its own
  0005 assessment.
  *Resolved by the maintainers on 2026-12-07: adopt, on by default* (probe 1.084); specified in
  [cumulative-outputs.md](cumulative-outputs.md).
- **D-perf-14: ensemble lanes.** Gated by section 7.1; if it goes, it adds public
  `OdeSystemLanes`/`OdeVjpLanes`, `solve_lanes_with_tape`, `adjoint_lanes`, `PreparedLanes`,
  `SavedModel::run_lanes_with_tape`, `Problem::log_likelihood_and_grad_lanes` and a bridge option.
  *Recommendation:* do not start unless all three gate conditions hold; the plan's 1.5-2.5x per
  batch is not supported by the code (element loops are already SIMD within a chain, and the rows
  already run on separate threads).

---

## 11. Coordination

- D1a and D1b change the solver's public types; `jumps.rs` (solve and model), the `P9_linear_jumps`
  equivalence tests and `grad_p9_linear_jumps` guard jump handling. The adaptive path's operations
  are unchanged (`err_norm` and `save_pending` are exact extractions).
- D2 does not touch the step tape, the run tape, the solver or the post tape. Card A6's tiny-model
  path keeps working (slicing is interpreter-independent).
- Phase C's leftover candidates stay open for a later exact phase: the adjoint zeroing (C4: about
  3%), `FlowAccum`'s setup (44% of profiled instruction time) and register-resident kernels like
  C3's for it. They are not gradient-specific, so Phase D leaves them.
