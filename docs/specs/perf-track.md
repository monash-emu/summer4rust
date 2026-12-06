# Plan: the performance track (tape vectorisation, hoisting, XLA-style rewrites)

Status: plan, 2026-12-04; Phase C measured 2026-12-05; Phase D measured 2026-12-05 (D2 keep on;
divergence hypothesis refuted; D3 gated off). Phase A has a full implementation
spec in [perf-phase-a.md](perf-phase-a.md) and is measured in
[perf-phase-a.md (results)](../results/perf-phase-a.md); Phase B has a full implementation spec in
[perf-phase-b.md](perf-phase-b.md) and is measured in
[perf-phase-b.md (results)](../results/perf-phase-b.md); Phase C has a full implementation spec in
[perf-phase-c.md](perf-phase-c.md) and is measured in
[perf-phase-c.md (results)](../results/perf-phase-c.md); Phase D (gradients through adaptive
solves) has a full implementation spec in [perf-phase-d.md](perf-phase-d.md) and is measured in
[perf-phase-d.md (results)](../results/perf-phase-d.md). Numerics are judged by decision
[0005](../decisions/0005-equivalence-not-exact-parity.md); this track adds a stricter internal bar
(section 4).

## 1. Baseline, as measured

Sources: [p9-tape-profile.md](../results/p9-tape-profile.md) (card P9P),
[p9-age16.md](../results/p9-age16.md) section "Benchmarks" and
`crates/summer4-py/bench/results-p9.json` (card B9). B9's strict run exited 76 (scanners busy), so
absolute times are indicative and the ratios are the result.

| Quantity (P9-linear unless noted) | summer4rust native | summer4 (JAX) |
|---|---:|---:|
| one gradient, 64 states (n_age 16), median ms | 3.101 | 2.018 |
| one gradient, P9-smooth 64 states | 2.657 | 1.713 |
| one gradient, 16 / 32 states | 0.826 / 1.576 | 0.833 / 1.186 |
| vmap-4 gradient, 64 states (bridge vs summer4) | 3.450 | 7.277 |
| log-log slope of gradient time, 16 to 64 states | 0.96 | 0.64 |
| P7 gradient (3 states) | 0.050 | 0.066 |

What the code says about where the time goes (read from `lower.rs`, `lower_epi.rs`,
`tape/forward.rs`, `tape/reverse.rs`, `prepared.rs`, `summer4-solve/src/adjoint.rs`):

- **The P9 step tape is 27 instructions per right-hand-side (RHS) evaluation**, and the count does
  not depend on `n_age`: `Interp` (or `HermiteInterp`), `Unary(exp)`, `Binary(Mul)` (beta), two
  `SegmentSum` (I, N), `Binary(Div)`, `MatVec` (16x16), `Binary(Mul)` (times beta), `Gather`,
  two `Binary(Mul)` + two `MaskSelect` (the susceptibility adjustments), `Binary(Mul)` (ageing
  rate times scale), four `FlowMass`, `Zero`, eight `ScatterAdd`. This matches the profile's
  per-RHS call ratios exactly (5 `Mul`, 1 `Div`, 8 `ScatterAdd`, 4 `FlowMass`, 2 `SegmentSum`,
  2 `MaskSelect`, 1 each of the rest).
- **Only 3 of the 27 are scalar** (`Interp`, `exp`, the beta `Mul`). The others run over 16 to
  108 elements. The P9P write-up called the instructions "almost all one-element scalar ops"; the
  accurate statement is that each instruction's *inner loop* is element-at-a-time scalar code:
  every element goes through `ws[slot.at(i)]` with a bounds check, a per-element broadcast branch
  (`Slot::bi`), and index-array indirection for gathers and scatters. None of it vectorises.
- **Per-element work dominates at 64 states.** The instruction count is constant across n_age 4,
  8, 16, yet the native gradient grows 3.8x from 16 to 64 states (slope 0.96). If dispatch
  dominated, the slope would be near 0. The profile's "per-instruction overhead dominates" was
  inflated by its own timers (about 25 ns per call, on calls that each do 16 to 108 elements of
  work).
- **Sweep counts per gradient** (truth point, 121 accepted steps): the profile's 1058 reverse
  sweeps are exactly 7 x 121 adjoint stages (847) plus 211 save VJPs. Its 3025 forward sweeps are
  about 907 forward-solve stages, 847 stage recomputes in the adjoint (`adjoint.rs` recomputes
  all 7 stages of each step), 847 recomputes inside `rhs_vjp` (`prepared.rs` re-runs the step
  tape before each reverse sweep), and 422 save-tape evaluations. The table's call counts sum to
  about 110 000 instruction executions per gradient (81 700 forward, 28 600 reverse); the
  write-up's "about 50 000" undercounts.
- **Tape share.** After subtracting the timer cost, instruction time is roughly 60 to 80% of the
  gradient (inferred, not measured cleanly). The rest is the solver's stage combinations, error
  norm and dense output, the post tape, and per-sweep adjoint zeroing (`ws.adj.fill(0.0)` over the
  whole workspace, constants included). Card A0 measures the share properly.

## 2. The phases

| Phase | What | Expected effect on one P9 64-state gradient | Numerics |
|---|---|---|---|
| **A. SIMD and vectorisation** ([spec](perf-phase-a.md)) | slice kernels the compiler vectorises; contiguous-run forms of gathers, scatters and segment sums; one fused instruction per flow (mass and `dy` updates); `MatVec` as column sweeps over a transposed copy; activity-pruned reverse; adjoint zeroing of active slots only | tape time about halved; gradient 3.1 to about 1.8-2.2 ms; slope 0.96 to about 0.75-0.8 | exact (same operations in the same order) |
| **B. Removing sweeps** ([spec](perf-phase-b.md)) | the adjoint evaluates each stage once and reverses it in place, reusing the next step's first stage (967 of 3025 forward sweeps at P9); constant folding and literal adjustment factors; solver loops interchanged so they vectorise. Hoisting run-stage chains and parameter factors moved to Phase C (not exact) | a further 20-25% after Phase A's measured 1.57 ms: about 1.2-1.3 ms | exact (no gated rewrite left in Phase B) |
| **C. Cheaper instructions** ([spec](perf-phase-c.md), section 7) | O(1) activity lookups in the reverse; one `MulChain` instruction per run of multiplies and masked adjustments (the exact fusion of parameter adjustment factors); register-blocked `MatVecT` | a further 9-15% after Phase B's measured 1.167 ms: about 1.00-1.06 ms | exact; no order-changing rewrite clears the bar at P9 (D-perf-9) |
| **D. Gradients through adaptive solves** ([spec](perf-phase-d.md), section 8) | the save tape keeps only the instructions the saves read (exact); an opt-in frozen step grid (no controller, no rejected attempts; one grid per NUTS sampling run) to test whether step-decision discontinuities explain P9-linear's divergence excess; ensemble lanes across chains, gated | a further 10-14% after Phase C's measured 1.036 ms: about 0.89-0.93 ms; the grid 2-5% more where used | exact by default (D-perf-10); the grid is opt-in and judged by 0005 (D-perf-11, D-perf-12) |

Each phase ends with the same measurement (section 3), and its results go to
`docs/results/perf-phase-<x>.md` with the before/after tables.

Why this order works: Phase A cuts the per-element cost, which section 1 shows is what grows with
the model. Phase B removes whole sweeps, which helps every model size equally. Phase C trims
per-instruction overhead (activity scans, instruction setup, accumulator traffic), which matters
once A and B have made each instruction's arithmetic cheap.

### Choice of SIMD mechanism (Phase A)

**Auto-vectorised loops over plain slices, with no new dependency.** From the code:

1. The work is short elementwise maps (16 to 108 `f64`: `Mul`, `Div`, select, the flow product),
   index operations, and order-sensitive reductions. LLVM vectorises a `zip` loop over
   `&[f64]`/`&mut [f64]` on both supported targets (osx-arm64 NEON and linux-64 SSE2, the
   baselines in `pixi.toml`'s platforms) once bounds checks and broadcast branches leave the loop.
   Today's loops index one shared `ws` slice, so they can't vectorise.
2. The index operations matter more than lane width. P9's compartments are state-major (`stratify`
   appends strata in order), so every flow's source and destination lists, and both FoI segment-id
   arrays, are unions of 1 to 4 contiguous runs. Turned into runs, a gather or scatter is a slice
   copy or add. No SIMD crate helps a true gather: NEON has no gather instruction and AVX2 gathers
   are slow.
3. Reductions must keep their order (section 4), so they are vectorised across outputs (segment
   sums by runs, `MatVec` as column sweeps), never by splitting accumulators. Explicit SIMD types
   don't help here.
4. The kernels stay generic over `Scalar`, so the same code runs for `f64` and `Dual64`, and the
   existing dual-number tests cover the new kernels. `wide` or `pulp` would need a separate `f64`
   path. `pulp` would add runtime dispatch to AVX2 or AVX-512 on x86-64, but at 16 to 108 lanes
   the remainder and dispatch costs are comparable to the extra width. `std::simd` is nightly-only.
5. Rust never contracts `a * b + c` into an FMA and never reassociates floats, so a vectorised map
   gives the same bits as the scalar loop.

Revisit `pulp` only if linux-64 measurements after Phase A show AVX2 would pay (D-perf-3).

## 3. Benchmark protocol

Every phase measures the same things the same way. Benchmarks are built first under devq, then
timed with `devq bench --strict` through `scripts/laptop.sh` (AGENTS.md). Runs are dev-sized; ETAs
below.

### 3.1 Instruments

| Instrument | What it gives | Command |
|---|---|---|
| `crates/summer4-model/tests/perf_p9.rs` (new, card A0; ignored tests) | Rust-only: ms per gradient (run with tape plus VJP of unit save cotangents) for P9-linear n_age 4, 8, 16 and P9-smooth 16; ns per `rhs` and per `rhs_vjp`; sweep counts; tape-share estimate; slope over 16 to 64 states. From A5, default against `TapeOptions::reference()` in the same process | build: `scripts/laptop.sh test --release -p summer4-model --test perf_p9 --no-run`; bench: `LAPTOP_BENCH=1 scripts/laptop.sh test --release -p summer4-model --test perf_p9 -- --ignored --nocapture --test-threads=1` (about 2 min) |
| `timing_p9` in `crates/summer4-outputs/tests/p9_likelihood.rs` | ms per log-likelihood and per gradient through `Problem` (the L5 path); from A5, default against reference | build: `scripts/laptop.sh test --release -p summer4-outputs --test p9_likelihood --no-run`; bench: `LAPTOP_BENCH=1 scripts/laptop.sh test --release -p summer4-outputs --test p9_likelihood timing_p9 -- --ignored --nocapture` (about 1 min) |
| `tape-profile` feature | per-instruction-kind call counts and time. Shares only: the timers inflate small instructions. Not a bench | `scripts/laptop.sh test --release -p summer4-outputs --features tape-profile --test p9_likelihood timing_p9 -- --ignored --nocapture` (about 5 min with build) |
| `bench-p9` (`crates/summer4-py/bench/bench_p9.py`) | the comparison with summer4/JAX: native, bridge and vmap-4, P7 and P9 at 16, 32 and 64 states; slope fit | build: `scripts/laptop.sh -e pyparity develop`; bench: `LAPTOP_BENCH=1 scripts/laptop.sh -e pyparity bench-p9 --out crates/summer4-py/bench/results-p9-<phase>.json` (10-15 min; `--out` added by card A5) |

### 3.2 Procedure

1. Narrow correctness checks pass (the card's own).
2. Build the bench binaries with the build commands above (devq build, 5-10 min).
3. Warm: run each binary once without `LAPTOP_BENCH` (the same command minus the variable). This
   takes macOS's first-run scan outside the timing and confirms the output parses.
4. Bench with `LAPTOP_BENCH=1` (devq bench `--strict --opportunistic`). Exit 76, or the warning
   "macOS scanners were busy", means the timings are suspect: rerun. Exit 75 means no quiet
   window: retry later, never bypass the queue.
5. Record median and min over the repeats (perf_p9: 3 warm-up and 30 timed calls per cell).
   Results docs report medians; ratios come from the same bench run.
6. At phase end only: run `bench-p9` for the comparison with JAX.

The in-process A/B (default against `TapeOptions::reference()`, same binary, same bench window) is
the primary per-card measure: it cancels machine drift, which B9 showed is large on the shared
build machine.

### 3.3 What each results doc reports

- Gradient ms (median, min) for P7, P9-linear at 16, 32 and 64 states, P9-smooth at 64; native
  and, at phase end, summer4 and bridge.
- Speed-up against summer4 at 64 states (same run); slope over 16 to 64 states.
- Per-RHS forward and reverse ns, sweep counts, estimated tape share (perf_p9).
- The profile's shares, before and after.
- The equivalence result (section 4): exact, or the named exceptions.

## 4. Numerics policy for the track

- **Default-on rewrites are exact.** Every rewrite that is on by default keeps each value's
  operations and summation order, so results equal the reference interpreter's. "Equal" means
  IEEE equality, with NaN equal to NaN: `a == b || (a.is_nan() && b.is_nan())`. That treats `+0`
  and `-0` as equal. Phase A meets this everywhere: the tests assert it on every parity case at
  L3 to L5, which also means identical step sequences and identical inference.
- **Order-changing rewrites are opt-in.** A rewrite that changes a summation order (reassociated
  reductions, compartment permutation) or a product order (overlapping adjustment factors) is
  judged by 0005 (agreement within `10 (atol + rtol |y|)`, finite-difference gradients, the
  inference checks `inference_p7.rs` and `inference_p9.rs`). It ships behind a `TapeOptions`
  flag, default off, until the maintainers accept it with measured gains (D-perf-2).
- Bitwise agreement with JAX is never a goal (0005).

## 5. Success targets

| Target | Phase A exit | Track end |
|---|---|---|
| Single gradient, P9-linear 64 states, against summer4 in the same `bench-p9` run | speed-up at least 1.0 (parity; about 2.0 ms or less) | at least 1.3 |
| P9-smooth 64 states | at least 1.0 | at least 1.3 |
| Native log-log slope, 16 to 64 states (P9-linear) | 0.80 or less | 0.70 or less (summer4: 0.64) |
| P7 gradient (guardrail) | no slower than baseline + 5% | same |
| vmap-4 bridge speed-up at 64 states (guardrail) | at least 1.8x | at least 2x |
| Numerics | exact against the reference interpreter on every parity case | exact by default; opt-in rewrites within 0005 |

If Phase A misses the first row, it still merges when exact and faster. Phase B1 alone (section 6)
removes 32% of the forward sweeps (967 of 3025 at P9-64). Phase A met the first rows (A5: 1.29x
and 1.17x against B9's JAX medians, cross-file); it missed the P7 guardrail, which card A6 fixes.

## 6. Phase B: removing sweeps

Full implementation spec: [perf-phase-b.md](perf-phase-b.md). The outline below is what the spec
settled after checking each item against the code (`summer4-solve/src/{solve,adjoint}.rs`,
`prepared.rs`, `lower.rs`, `lower_epi.rs`) and the A0/A5 sweep counts; its section 1.2 gives the
reasons in full.

| Card | Scope (files) | What | Expected (P9-linear 64 states, from 1.57 ms) | Numerics |
|---|---|---|---|---|
| **B1a / B1b adjoint reuses stage evaluations** | `summer4-solve` (`adjoint.rs`, `system.rs`, `spec.rs`, new `reference.rs`); `summer4-model` (`prepared.rs`, `grad.rs`, `run.rs`, `model.rs`) | The adjoint evaluates each stage once into its own workspace and reverses that workspace with a new provided method `OdeVjp::rhs_vjp_after_rhs` (no forward re-run inside the VJP). A step's last stage reuses the next step's first-stage evaluation when both are bitwise the same point (not after a jump). Per accepted step: 6-7 forward and 7 reverse sweeps instead of 14 and 7 | forward sweeps 3025 to 2058 (-32%); about 12-17% of the gradient. Memory: 7 step workspaces per adjoint call (118 KB at P9-64), independent of the step count | exact |
| **B2 exact lowering folds** | `lower.rs`, `tape/plan.rs`, `model.rs` | `Unary`/`Binary` on constant operands folded at lowering (P9: the ageing `rate x scale` `Mul`); a masked `Multiply` adjustment by a finite literal becomes one `Mul` by a per-edge constant factor (P9: `SUSC_OLD`) | step tape 18 to 16; about 2-4% | exact |
| **B4 solver loops vectorise** | `summer4-solve/src/{solve,adjoint,reference}.rs` | Stage combinations, error estimate, dense output and the adjoint's save loop as `j`-outer, `m`-inner loops with each component's order unchanged | about 3-7% (least certain; B5's ablation decides keep or revert) | exact |
| **B5 measure** | `perf_p9.rs`, `p9_likelihood.rs`, results doc | Six interleaved arms (reference, Phase A, one-item ablations, default), a jumps-on cell, same-run `bench-p9` | | |

Corrections to the earlier outline, from the code:
- **B1:** storing each accepted step's `k` (434 KB at P9) would remove the adjoint's 7 `rhs` per
  step, but `rhs_vjp` re-runs the forward anyway, so it saves the same 847 sweeps as reusing the
  adjoint's own stage workspaces, with memory that grows with the step count. Reusing workspaces
  plus FSAL reuse saves 967. Storing whole stage workspaces (6.8 MiB at P9) costs about what it
  saves (D-perf-6). The removed share is 32%, not 28%.
- **Old B2 (ii)/(iii) and B3's parameter case are not exact.** Moving a run-stage chain, a
  `RowNormalize` or a parameter adjustment factor to the run tape keeps forward values but changes
  the association of the parameter gradient (cotangents summed over calls before, not after, the
  sum over edges). At P9 they gain nothing beyond B2 (its only run-stage chain is the constant
  ageing `Mul`; its mixing matrix is static, already `MatVecT`; `susc_young` is a parameter). They
  move to Phase C as opt-in rewrites (D-perf-7); the exact fusion of parameter adjustments joins
  Phase C (card C2 of perf-phase-c.md, `MulChain`). The outline's "1-3 instructions per RHS at P9" for B2 is 1, and B3's "4 instructions become
  1" is 2 become 1 (the literal factor only).
- **Old B5** (knot-segment cache) is dropped: under 1% by the A0 profile, below its own 2% bar.
- **B4's share:** A0/A5 measured a tape share of 0.83-0.95, so the solver's loops are part of at
  most about 0.27 ms of a 1.57 ms gradient; 3-7% is the estimate, not the outline's 5-10%.
- S-J (jump times) has merged; B1 and B4 keep its semantics (perf-phase-b.md section 11).

## 7. Phase C: cheaper instructions

Full implementation spec: [perf-phase-c.md](perf-phase-c.md). Its section 1 grounds every item in
B5's measurements and a `tape-profile` ranking of the Phase B default; its section 1.2 gives the
reasons for each change to the outline below in full.

| Card | Scope (files) | What | Expected (P9-linear 64 states, from 1.167 ms) | Numerics |
|---|---|---|---|---|
| **C0 switches** | `model.rs`, `tape/plan.rs`, `lower.rs` | `TapeOptions::{activity_index, fuse_mul_chains, matvec_blocked}`, the matching `Tape` fields, `Tape::with_instrs` | 0 | |
| **C1 activity index** | `tape/plan.rs` | `Tape::slot_active` from prefix counts (O(1)) instead of scanning the slot; the fast reverse calls it for every operand, and inactive operands (P9's 256-element static mixing matrix, the ageing rate, the constant factor) are scanned to the end on every reverse sweep | 4-6% | exact |
| **C2 multiply chains** | `tape/*` (new `chain.rs`), `lower.rs` | A run of `Binary(Mul)`, each optionally followed by its `MaskSelect`, becomes one `MulChain` with one loop per factor, reproducing the reference's zero contributions on unmasked lanes (D-perf-7's exact fusion of parameter adjustments). P9 step tape 16 to 13 | 3-5% (6-9% at 16 states) | exact |
| **C3 blocked `MatVecT`** | new `tape/matvec.rs`, `tape/{forward,reverse}.rs` | Accumulator in a `[S; K]` array for sides 2 to 16 | 2-4% | exact |
| **C4 measure** | `perf_p9.rs`, `p9_likelihood.rs`, results doc | Six interleaved arms (reference, Phase B, one-item ablations, default), `zero_active_adj` timed, keep-or-revert per item | | |

Corrections to the earlier outline, from the code and the measurements:
- **Old C1 (general `Fused` micro-program over lane chunks):** reshaped into C2. The memory
  traffic fusion saves in XLA is nil here (P9's step workspace is 8 KB, in L1); what a fused
  instruction saves is the per-instruction setup (about 5 ns forward and 7 ns reverse, from B5's
  B2 ablation and the 16-state per-RHS times), and an interpreted micro-program keeps most of that
  per op. P9 has one multiply chain (C2 takes it with a dedicated kernel) and one scalar
  `exp -> Mul` pair (about 1.4%). The outline's "about 6 instructions fewer per RHS" is 3.
- **Old C2 (CSE, algebraic identities):** dropped; P9's tapes have none after B2.
- **Old C3 (multi-output fused reductions):** dropped; the two FoI segment sums share `y`, and
  merging them saves one instruction's setup per sweep, about 1.4%. P9 has no infectiousness
  weights.
- **Old C4 (buffer assignment, assign-first adjoints):** dropped for Phase C. Slot reuse has
  nothing to gain in an L1-resident workspace; assign-first adjoints need an assign variant of
  every reverse kernel. C4 times `zero_active_adj`, so a later phase can decide on a compact
  layout if zeroing exceeds 3%.
- **Old C5 (layout permutation) and C6 (reassociated reductions), and D-perf-7's hoists:** none
  gains 2% at P9 (P9's index lists are already runs; its longest serial reductions are 16 lanes;
  P9 has no run-stage rate chain or normalised matrix left, and after C2 the parameter-factor
  hoist gains under 1%). Each would need the full 0005 acceptance; none is implemented (D-perf-9).
  perf-phase-c.md section 7.2 is the acceptance protocol for when a model brings one back.
- **Expected gain:** 9-15% at P9-64 (outline: 10-20%), most of it from C1, which the outline did
  not have: the profile shows `MatVecT`'s reverse/forward cost ratio rising from 1.03 at `k = 4`
  to 1.76 at `k = 16` with no extra arithmetic.

Doesn't fit without JIT: code generation per model, register allocation across instructions,
shape-specialised kernels beyond a small set (C3's const-generic sides 2 to 16 are that set),
autotuning. Lane-batching the 4 `vmap` rows into SIMD lanes doesn't fit either: adaptive step
sizes diverge per row, so the rows can't run in lockstep. Rows already run in parallel (B9: 2x
faster than JAX). (Phase D revisits this on a shared frozen step grid, where lockstep is possible;
it stays gated, section 8.)

## 8. Phase D: gradients through adaptive solves

Full implementation spec: [perf-phase-d.md](perf-phase-d.md). The maintainers asked for
optimisation aimed at gradients through adaptive ODE solves. Its section 1.1 splits C4's 1.036 ms
gradient by part (forward solve 19%, of which rejected attempts 3.8%; saves 15%; adjoint 42%; the
rest outside the tape); its section 1.2 gives the reasons for each change to the outline below.

| Card | Scope (files) | What | Expected (P9-linear 64 states, from 1.036 ms) | Numerics |
|---|---|---|---|---|
| **D2 sliced save tape** | new `tape/slice.rs`, `lower.rs`, `model.rs`, `save.rs` | The save tape keeps only the instructions the save requests read (backward liveness). Today it is the whole step tape plus the suffix, run forward in the solve and forward plus reverse in every save VJP, for each of the 211 daily saves; P9's `onset` save needs one `FlowAccum` | 10-14% | exact (one edge case, D-perf-10) |
| **D1a / D1b / D1c frozen step grid** | `summer4-solve` (`spec.rs`, `solve.rs`, `controller.rs`); `run.rs`, `grad.rs`; `problem.rs`; `calibration.rs`; the bench, inference and NUTS tests | `StepControl::Grid`: Tsit5 on a recorded step sequence, error estimate reported on every step; `Problem::set_step_grid` (interior state, so the bridge needs no new plumbing); in NUTS one grid recorded after warmup at the chains' mean position, shared by all chains for the whole sampling run | 2-5% where used (rejected attempts only) | opt-in; bitwise on replay at the recording point; judged by 0005 elsewhere |
| **D2 probe** | `perf_p9.rs` | Arms with cotangents only on the 31 observation-time rows, and with saves only there: the upper bound of the accumulator-state design after D2 | measured | |
| **D3 ensemble lanes** | new `tape/lanes.rs`, `summer4-solve/src/lanes.rs`, `summer4-model/src/lanes.rs`, bridge | `L` chains in lockstep on one thread over a shared grid; gated on D1, a probe (`projected_L4 >= 0.25`) and a core-bound workload | per-chain CPU 20-35% at best; wall-clock only when chains outnumber free cores | exact per lane |
| **D4 / D5 measure** | harness, results doc | interleaved arms, roughness scan, inference under the grid, NUTS divergences (P9-linear with jumps, seeds 0 and 1, grid against a split-run control; SJ6 had 48 and 27 of 3200, summer4 17) | | |

Corrections to the outline, from the code and the measurements:
- **D1's 12-20% is 2-5%.** Only rejected attempts disappear (forward sweeps, 3.8% jumps off, about
  2.5% with jump times); the controller is one norm per attempt. Its value is the experiment.
- **Re-adapting at trajectory boundaries is not possible through the bridge** (numpyro's
  trajectories run inside a jitted loop the host never sees, and rows are chains only for
  vectorized chains), and a history-dependent density would break the sampler's target. One grid
  per sampling run replaces it. A divergence needs an energy error above 1000, far above the size of
  a step-decision flip, so the prediction is "no change"; a roughness scan measures the flips
  directly.
- **D2's accumulator states are a modelling change** (an exact integral instead of summer4's
  trapezoid on daily rates, about 1e-3 relative apart, a thousand times the 0005 envelope), and
  most of their speed comes from the save tape running the whole step tape, which an exact slice
  removes. They are deferred behind a probe (D-perf-13).
- **D3's 1.5-2.5x is not supported:** Phase A's element loops already fill the SIMD unit within one
  chain; lanes amortise only per-instruction fixed costs, and rows already run on separate threads.
- Rejected directions stay rejected: continuous adjoints (gradient not that of the discretised
  density), forward sensitivities (cost grows with the parameter count; only P7-sized calibrations
  would gain). Looser tolerances or a higher-order method are modelling decisions; per-model code
  generation stays a later option.

## 9. Decisions for the maintainers

Provisional ids; numbers are taken on `main` when the decisions land.

- **D-perf-1: a `TapeOptions` field on `CompileOptions`** (public Rust API; Python unchanged).
  `TapeOptions` is `#[non_exhaustive]` with public boolean fields (`fast_kernels`, `fuse_flows`,
  `matvec_transpose`, `elide_identity_gather`), `Default` (all on) and `TapeOptions::reference()`
  (all off: today's lowering and interpreter). It exists for the equivalence tests, for A/B
  timing, and as a fallback. The same change:
  - adds instruction variants (`FlowAccum`, `MatVecT`, `Transpose`) to the public
    `summer4_model::tape::Instr`, and fields to `Tape` and `Pools`;
  - adds the methods `Tape::forward_reference`, `Tape::reverse_reference`, `Tape::prefix`,
    `Tape::slot_active` and `Tape::zero_active_adj`.

  *Recommendation:* adopt, and mark `Instr` `#[non_exhaustive]` at the same time, so later phases
  can add instructions without breaking downstream matches.
- **D-perf-2: order-changing rewrites stay opt-in.** The default tape stays exactly equal to the
  reference interpreter. Rewrites that change a summation or product order (the Phase C hoists of D-perf-7,
  C5, C6) ship behind `TapeOptions` flags, default off, and are switched on only after the
  maintainers accept them under 0005 with measured gains. *Recommendation:* adopt.
- **D-perf-3: SIMD baseline.** Rely on the compiler's baseline targets (NEON on aarch64, SSE2 on
  x86-64) with no runtime dispatch and no SIMD crate. Revisit `pulp` (or `multiversion`) if
  linux-64 measurements after Phase A show AVX2 would pay. *Recommendation:* adopt for Phase A.
- **D-perf-4 to D-perf-7** (Phase B): `OdeVjp::rhs_vjp_after_rhs`; the public solver switches
  (`SolverKernels` and the `*_with_kernels` functions) and three new `TapeOptions` fields; the
  adjoint's memory (one workspace per stage, no stored stages); hoisting moved to Phase C as
  opt-in. Text and recommendations: [perf-phase-b.md](perf-phase-b.md) section 10.
- **D-perf-8 and D-perf-9** (Phase C): the three new `TapeOptions` fields and the public
  `Instr::MulChain` / `ChainFactor`; no order-changing rewrite in Phase C, with the acceptance
  protocol for when one returns. Text and recommendations:
  [perf-phase-c.md](perf-phase-c.md) section 11.
- **D-perf-10 to D-perf-14** (Phase D): the sliced save tape on by default (and its one edge
  case); the public step-grid API with `Problem`'s interior grid state; the frozen-grid sampling
  protocol; accumulator outputs as a modelling choice; ensemble lanes, gated. Text and
  recommendations: [perf-phase-d.md](perf-phase-d.md) section 10.
