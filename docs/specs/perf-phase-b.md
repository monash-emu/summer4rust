# Spec: performance Phase B, removing whole sweeps

Status: implementation spec, 2026-12-04. Plan: [perf-track.md](perf-track.md) section 6.
Measurements it builds on: [perf-baseline.md](../results/perf-baseline.md) (card A0) and
[perf-phase-a.md](../results/perf-phase-a.md) (card A5). Solver semantics it must keep:
[jump-times.md](jump-times.md). Numerics: perf-track section 4 (default exact against the
reference; anything else opt-in, D-perf-2) within decision 0005.

"Exact" means what the equivalence harness checks: `a.to_bits() == b.to_bits()`, or both NaN
(`same_bits` in `tests/tape_equiv.rs` and `tests/tape_equiv_e2e.rs`). This is stricter than
perf-track section 4's `==` (it also separates `+0` from `-0`), and every Phase B default meets it.

---

## 1. What Phase B changes

| Item | What | Default | Switch | Expected, P9-linear 64 states |
|---|---|---|---|---|
| **B1** adjoint reuses stage evaluations | The adjoint evaluates each stage once into its own workspace and reverses that workspace without re-running the forward (`OdeVjp::rhs_vjp_after_rhs`). A step's last stage reuses the next step's first-stage evaluation when it is the same point (FSAL), except after a jump | on, exact | `SolverKernels::reuse_stages`, `TapeOptions::solver_reuse_stages` | 967 of 3025 forward sweeps gone (32%); gradient about 12-17% faster (1.57 to about 1.30-1.38 ms) |
| **B2** exact lowering folds | (a) `Unary`/`Binary` whose operands are all constants are computed at lowering. (b) A masked `Multiply` adjustment by a finite literal becomes one `Mul` by a per-edge constant factor | on, exact | `TapeOptions::fold_constants` | step tape 18 to 16 instructions; about 2-4% |
| **B4** solver loops vectorise | Stage combinations, error estimate, dense output and the adjoint's save loop run as `j`-outer, `m`-inner axpy loops with each component's operation order unchanged | on, exact | `SolverKernels::vector_loops`, `TapeOptions::solver_vector_loops` | about 3-7% (estimate; measured by B5's ablation) |

Together: P9-linear 64 states from 1.57 ms (A5, indicative) to about 1.2-1.3 ms, every result
bitwise equal to the reference (`TapeOptions::reference()`), identical step sequences, identical
inference. Card B5 measures it.

### 1.1 Where the sweeps go (from the code, checked against A0/A5 counts)

Per gradient (`prepare` + `SavedModel::run_with_tape` + `SavedModel::vjp`, Tsit5, `A` accepted
steps, `R` RHS evaluations in the solve, `S` saves, `J` jumps that restarted a step inside the
window):

| Where | Today: forward sweeps | Today: reverse sweeps | After B1: forward | After B1: reverse |
|---|---:|---:|---:|---:|
| forward solve (`solve_impl`) | `R` | | `R` | |
| save tape in the run (`assemble`, `Prepared::save`) | `S` | | `S` | |
| `save_vjp` (forward then reverse of the save tape) | `S` | `S` | `S` | `S` |
| adjoint stage recompute (`adjoint.rs`: 7 `rhs` per step) | `7A` | | `7A - C` | |
| `rhs_vjp` re-running the step tape before each reverse (`prepared.rs`) | `7A` | `7A` | 0 | `7A` |
| **total** | `R + 14A + 2S` | `7A + S` | `R + 7A - C + 2S` | `7A + S` |

`C = A - 1 - J` is the number of steps whose last stage is the next step's first stage (section
4.3). A0/A5's counts (P9-linear 64 states, jumps off: `R` 909, `A` 121, `S` 211, `J` 0) give
3025 forward and 1058 reverse today, exactly the profile's numbers; after B1, 2058 forward. Every
cell:

| Cell (A5 run, jumps off) | R | A | Forward today | Forward after B1 | Removed |
|---|---:|---:|---:|---:|---:|
| linear, n_age 4 (16 states) | 1035 | 124 | 3193 | 2202 | 991 (31%) |
| linear, n_age 8 (32) | 909 | 120 | 3011 | 2052 | 959 (32%) |
| linear, n_age 16 (64) | 909 | 121 | 3025 | 2058 | 967 (32%) |
| smooth, n_age 16 (64) | 735 | 108 | 2669 | 1806 | 863 (32%) |

With jump times (the NUTS configuration, `Jumps::Auto`; p9-age16.md reports 124 accepted, 17
rejected, 14 interior knots): `C = 124 - 1 - 14 = 109`.

**Time model.** With A5's fast per-sweep costs (`rhs` = one forward sweep; `rhs_vjp` = forward +
reverse, so a reverse alone costs `rhs_vjp - rhs`), tape time is
`rhs_ns x (forward-only sweeps) + vjp_ns x (save_vjp calls) + (vjp_ns - rhs_ns) x (stage reverses)`.

| Cell | `rhs` / `rhs_vjp` ns (A5) | Tape time today | After B1 | Change | Gradient A5 ms | After B1, model |
|---|---|---:|---:|---:|---:|---:|
| linear 16 states | 152 / 363 | 713 us | 562 us | -151 us | 0.798 | 0.647 (-19%) |
| linear 32 | 165 / 429 | 774 us | 616 us | -158 us | 0.914 | 0.756 (-17%) |
| linear 64 | 276 / 687 | 1270 us | 1003 us | -267 us | 1.566 | 1.299 (-17%) |
| smooth 64 | 299 / 756 | 1240 us | 982 us | -258 us | 1.469 | 1.211 (-18%) |

The model is an upper bound: the per-RHS numbers are hot-cache microbenchmarks, and B1 adds seven
workspaces per adjoint (section 4.5). Expect 12-17%.

**B2** removes, per forward sweep, the ageing `rate x scale` `Mul` (60 elements, both operands
constant) and one `MaskSelect` (16 elements); per reverse sweep, the `MaskSelect` (the folded `Mul`
was already inactive). At roughly 10-20 ns per forward sweep and 5-8 ns per reverse sweep over
about 2270 forward executions (2058 plus the 211 inside `save_vjp`) and 1058 reverses: 25-50 us,
2-4% of the post-B1 gradient.

**B4.** A5's tape share (0.83 at 64 states) leaves about 0.27 ms of non-tape time per gradient
(solver arithmetic, controller, dense output, workspace setup, `run_vjp`). The element operations
in the loops B4 rewrites are about 0.64 M per gradient at 64 states (forward stage combinations
`21 x 64 x 151 attempts`, error estimate `7 x 64 x 151`, dense output `7 x 64 x 211`, adjoint
stage combinations `21 x 64 x 121`, adjoint save loop `8 x 64 x 211`), today as scalar loops with
short dependent chains. Vectorised 2-wide (NEON, SSE2) with independent lanes they should run 2-3
times faster: 3-7% of the gradient. This is the least certain number in the table.

### 1.2 What the plan proposed that this spec drops or reshapes, and why

| Plan item | Decision | Why (from the code and the measurements) |
|---|---|---|
| B1 "record each accepted step's `k` in the `Tape`" | **Replaced** by stage-workspace reuse | Storing `k` (P9: `121 x 7 x 64 x 8 B` = 434 KB, growing with the step count) removes the adjoint's 7 `rhs` recomputes, but `rhs_vjp` still re-runs the forward, so a step still costs 7 forward and 7 reverse sweeps. Reusing the adjoint's own stage workspaces gives the same 7 + 7 with constant memory (115 KiB at P9-64), no change to `solve.rs`'s step loop, and nothing to keep consistent with jump handling. Adding FSAL reuse makes it 6 + 7 |
| (implied) store the whole stage workspace in the forward solve, so the adjoint runs no forward at all | **Dropped** | `rhs_vjp` reads the full step workspace: `121 x 7 x 1054 x 8 B` = 6.8 MiB per gradient at P9-64 (1054 = `step_tape().layout.len`, A5). Writing it in the solve and reading it back moves about 14 MB, which at L2/DRAM bandwidth costs about as much as the 727 forward sweeps it would save (`727 x 276 ns` = 0.20 ms), and it grows with the step count. Not an option worth offering (D-perf-6) |
| (implied) let `save_vjp` reuse the run's save-tape forward | **Dropped** | Same arithmetic: 211 snapshots of the save workspace (1.8 MB) to save 211 forward sweeps (about 58 us); the copy costs about as much |
| B2 (ii) run-stage flow-rate chains to the run tape; (iii) `RowNormalize` of a run-stage mixing matrix to the run tape | **Moved to Phase C as opt-in** (D-perf-7) | Not exact. Today a run-stage scalar rate `r` reaches the step tape as one `H` entry, and its cotangent is summed over edges inside every `rhs_vjp`, then over calls in `p_bar`. Hoisting `r x scale` makes an `H` entry per edge: the cotangent is summed over calls first, then over edges in `run_vjp`, and the multiply by `scale` moves outside the sum. The forward is bitwise equal, the parameter gradient is not (association). Same for `RowNormalize`. Under D-perf-2 that is a default-off flag, and at P9 it gains nothing: P9's only run-stage chain is the constant ageing `Mul` (B2a folds it exactly) and P9's mixing matrix is static with no normalisation (already `MatVecT`). Plan's "1-3 instructions per RHS at P9" is 1 |
| B3 "consecutive run-stage `Multiply` adjustments become one hoisted per-edge factor; exact when disjoint" | **Reshaped**: the literal-factor case only (B2b); the parameter case moves to C1 | P9's young-band factor is a parameter (`param("susc_young")`). Hoisting it into a per-edge `H` vector changes the association of its gradient exactly as above, even with disjoint masks, so "exact when disjoint" does not hold for the gradient. For a finite literal factor (P9's `SUSC_OLD = 1.25`) the per-edge constant factor is exact (section 5.2): `Mul + MaskSelect` becomes one `Mul`. Fusing the parameter case exactly needs a superinstruction that reproduces the reference's zero contributions (`0 x x` on unmasked lanes), which is C1's job |
| B5 per-step knot-segment cache for `Interp`/`HermiteInterp` | **Dropped** | One scalar instruction per sweep; the A0 profile cannot resolve its cost from the 31 ns timer, and a 16-knot search is a few compares. Upper bound about 1% (3000 calls x a few ns), under the plan's own 2% bar |

---

## 2. Rules for every Phase B card

- **Same arithmetic, same order.** Every value is computed by the same operations, with the same
  operands, in the same order as the reference. The solver's `f64` arithmetic is written exactly
  as section 6 gives it; Rust never contracts to FMA or reassociates, so an interchanged loop that
  keeps each component's sequence gives the same bits.
- **Jumps keep working.** Nothing in Phase B changes the step loop's control flow, the controller,
  `JumpClip`, the tape's `ts`/`t_ends`/`y_starts`/`saves`, or FSAL restart after a jump. B1's FSAL
  reuse checks the step boundary itself (section 4.3) and falls back to evaluating.
- **The reference stays verbatim.** Today's adjoint moves unchanged into
  `crates/summer4-solve/src/reference.rs` (card B1a); today's step and dense-output loops follow
  it there (card B4). `SolverKernels::reference()` and `TapeOptions::reference()` run them.
- **No `unsafe`.** Bounds checks leave loops by slicing and `zip`.
- **Allocation.** The solve's step loop still never allocates (`tests/alloc.rs`). The adjoint
  allocates only before its step loop, and its allocation count does not depend on the step count
  (new test, section 7.1).
- **Clippy `-D warnings`**, Rust 2024, `cargo fmt`. Public items get doc comments that say they
  are exact.
- **Stop, don't loosen.** If an equivalence assertion fails, the card stops and reports the case,
  the element and both values. No tolerance is introduced anywhere in Phase B.
- **Narrow checks only.** Each card runs its own filters (listed per card, section 9) plus
  `scripts/laptop.sh quick`, never a whole crate's or the workspace's tests or the wide parity
  groups; the orchestrator runs those.
- **Tracked jobs only.** Long jobs run as tracked background tasks that report when they end.
  Benches go through `LAPTOP_BENCH=1 scripts/laptop.sh …` (which queues `devq bench --strict
  --opportunistic` with a wait) and are re-queued on exit 75; a bench queued without a wait holds
  the machine's gate.
- **Workers don't commit or push.** The orchestrator merges, runs the wide checks and commits.

---

## 3. The switches

### 3.1 `SolverKernels` (`crates/summer4-solve/src/spec.rs`, card B1a)

```rust
/// Implementation switches for the solver's inner loops (performance track, spec
/// `docs/specs/perf-phase-b.md`). Every combination gives bitwise-identical results (same
/// operations in the same order); the switches exist for equivalence tests, A/B timing and
/// bisecting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SolverKernels {
    /// Tsit5 adjoint: evaluate each stage once into its own workspace and reverse it with
    /// [`crate::OdeVjp::rhs_vjp_after_rhs`]; reuse the next step's first-stage evaluation for a
    /// step's last stage when both are the same point. `false`: the original adjoint, which
    /// recomputes every stage and calls [`crate::OdeVjp::rhs_vjp`].
    pub reuse_stages: bool,
    /// Stage combinations, error estimate, dense output and the adjoint's save loop as
    /// vectorisable loops (component order unchanged). `false`: the original loops.
    pub vector_loops: bool,
}

impl Default for SolverKernels {
    /// Every switch on.
    fn default() -> Self;
}

impl SolverKernels {
    /// The original solver loops and adjoint (every switch off).
    pub fn reference() -> Self;
}
```

Re-exported from `lib.rs` (`pub use spec::{…, SolverKernels}`). Until card B4 lands,
`vector_loops` has no effect (as with Phase A, a switch without its fast path runs the reference).

### 3.2 New solver entry points (`solve.rs`, `adjoint.rs`, card B1a)

```rust
/// [`solve`] with explicit kernels (`solve` = `solve_with_kernels(.., SolverKernels::default())`).
pub fn solve_with_kernels<S: OdeSystem>(
    sys: &S, ws: &mut S::Workspace, y0: &[f64], spec: &SolveSpec, kernels: SolverKernels,
) -> Solution;

/// [`solve_with_tape`] with explicit kernels.
pub fn solve_with_tape_kernels<S: OdeSystem>(
    sys: &S, ws: &mut S::Workspace, y0: &[f64], spec: &SolveSpec, kernels: SolverKernels,
) -> (Solution, Tape);

/// [`adjoint_with_final`] with explicit kernels. With `kernels.reuse_stages` and Tsit5 the
/// adjoint makes its own `STAGES` workspaces with [`OdeSystem::workspace`] and leaves `ws`
/// untouched; otherwise it uses `ws` exactly as before.
pub fn adjoint_with_kernels<S: OdeVjp>(
    sys: &S, ws: &mut S::Workspace, tape: &Tape, spec: &SolveSpec, ys_bar: &[f64],
    y_final_bar: Option<&[f64]>, kernels: SolverKernels,
) -> (Vec<f64>, Vec<f64>);
```

`solve`, `solve_with_tape`, `adjoint` and `adjoint_with_final` keep their signatures and call
these with `SolverKernels::default()`. `solve_impl` gains a last parameter
`kernels: SolverKernels` (B1a passes it through unused, named `_kernels`; B4 uses it).
`lib.rs` exports the three functions.

### 3.3 `TapeOptions` fields (`crates/summer4-model/src/model.rs`)

`TapeOptions` gains three public booleans; `Default` sets them `true`, `reference()` sets them
`false`. Card B2 adds `fold_constants`; card B1b adds the two solver fields.

```rust
    /// Fold `Unary` and `Binary` instructions whose operands are all constants, and lower a
    /// masked `Multiply` adjustment by a finite literal to one `Mul` by a per-edge constant
    /// factor (spec perf-phase-b.md section 5). Exact.
    pub fold_constants: bool,
    /// Solver: the adjoint reuses stage evaluations (`SolverKernels::reuse_stages`). Exact.
    pub solver_reuse_stages: bool,
    /// Solver: vectorisable stage loops (`SolverKernels::vector_loops`). Exact.
    pub solver_vector_loops: bool,
```

The struct's doc comment changes its first sentence to "Lowering, interpreter and solver
switches of the performance track (specs perf-phase-a.md and perf-phase-b.md)." Card B1b adds

```rust
impl TapeOptions {
    /// The solver kernels these options select.
    pub(crate) fn solver_kernels(&self) -> summer4_solve::SolverKernels;
}
```

built as `let mut k = SolverKernels::default(); k.reuse_stages = self.solver_reuse_stages;
k.vector_loops = self.solver_vector_loops; k` (the struct is `#[non_exhaustive]`, so no literal
from another crate).

`TapeOptions` is `#[non_exhaustive]`, so no literal outside `model.rs` needs changing. Tests that
build an arm with some switches off assign fields on a value:
`let mut o = TapeOptions::default(); o.fold_constants = false;`.

---

## 4. B1: the adjoint reuses stage evaluations

### 4.1 The trait method (`crates/summer4-solve/src/system.rs`, card B1a; D-perf-4)

Added to `OdeVjp` as a provided method, so existing implementors keep compiling:

```rust
    /// [`OdeVjp::rhs_vjp`] for a workspace that already holds the forward evaluation at
    /// `(t, y)`: `ws` was last passed to [`OdeSystem::rhs`] with bitwise these `t` and `y`, and
    /// since then only to `rhs_vjp_after_rhs` (any number of times). An implementation may then
    /// skip its forward recomputation. The result must be bitwise what `rhs_vjp(ws, t, y, v, ..)`
    /// would give. Both outputs are **added to**.
    ///
    /// The default calls `rhs_vjp` (recomputes), which is always correct.
    fn rhs_vjp_after_rhs(
        &self,
        ws: &mut Self::Workspace,
        t: f64,
        y: &[f64],
        v: &[f64],
        y_bar: &mut [f64],
        p_bar: &mut [f64],
    ) {
        self.rhs_vjp(ws, t, y, v, y_bar, p_bar)
    }
```

### 4.2 `Prepared` (`crates/summer4-model/src/prepared.rs`, card B1b)

Split today's `rhs_vjp` body after `self.eval_step(ws, t, y);` into a private helper and override
the new method:

```rust
impl Prepared<'_> {
    /// The reverse half of `rhs_vjp`: zero the active adjoints, seed `dy` with `v`, reverse the
    /// step tape over the forward values in `ws.vals`, accumulate into `y_bar` and `p_bar`.
    fn step_reverse(&self, ws: &mut StepWs, v: &[f64], y_bar: &mut [f64], p_bar: &mut [f64]);
}

impl OdeVjp for Prepared<'_> {
    fn rhs_vjp(&self, ws, t, y, v, y_bar, p_bar) {
        self.eval_step(ws, t, y);
        self.step_reverse(ws, v, y_bar, p_bar);
    }

    fn rhs_vjp_after_rhs(&self, ws, t, y, v, y_bar, p_bar) {
        debug_assert!(/* ws.vals[l.t.at(0)] bits == t bits, ws.vals[l.y.range()] bits == y bits */);
        self.step_reverse(ws, v, y_bar, p_bar);
    }
}
```

`step_reverse` is today's code from `let l = …` to the end of `rhs_vjp`, unchanged
(`zero_active_adj`, `copy_from_slice(v)`, `reverse`, the two accumulation loops). Exactness: the
reverse reads `ws.vals` only, and `Tape::reverse` takes `&ws.vals`, so a reverse never changes the
forward values; the forward at `(t, y)` is a pure function of `(t, y, H)`, so the values in `ws`
are bitwise those `eval_step` would write again.

### 4.3 The new Tsit5 adjoint (`crates/summer4-solve/src/adjoint.rs`, card B1a)

`adjoint_with_final(…)` becomes `adjoint_with_kernels(…, SolverKernels::default())`.
`adjoint_with_kernels`:

1. If `!kernels.reuse_stages` or `spec.method == Method::Euler`: return
   `reference::adjoint_reference(sys, ws, tape, spec, ys_bar, y_final_bar)`. That function is
   today's `adjoint_with_final` body, moved **verbatim** to `src/reference.rs` (rename only).
2. Otherwise (Tsit5 with reuse), the asserts, `p_bar`, `g` (with `y_final_bar`) and `y0_extra`
   exactly as today, then the loop below, then `g += y0_extra` exactly as today.

```rust
let steps = tape.accepted_steps();
let last = STAGES - 1; // 6: the stage evaluated at (t1, y1)
// One workspace per stage; made only when there is a step to replay.
let mut sws: Vec<S::Workspace> = if steps == 0 {
    Vec::new()
} else {
    (0..STAGES).map(|_| sys.workspace()).collect()
};
let mut k = vec![0.0; STAGES * n];
let mut ystage = vec![0.0; STAGES * n]; // row 0 unused (it is y_n)
let mut kbar = vec![0.0; STAGES * n];
let mut gn = vec![0.0; n];
let mut ybar_i = vec![0.0; n];
let mut v = vec![0.0; n];
let mut f = vec![0.0; n];      // rhs output of stages 1..=6
let mut f0 = vec![0.0; n];     // this step's stage-0 f
let mut f_next0 = vec![0.0; n]; // the step after's stage-0 f (valid when s + 1 < steps)
let mut si = tape.saves.len();
for s in (0..steps).rev() {
    let t0 = tape.ts[s];
    let t1 = tape.t_ends[s];
    let h = t1 - t0;
    let y = &tape.y_starts[s * n..(s + 1) * n];
    gn.fill(0.0);
    let have_next = s + 1 < steps;
    if have_next {
        // sws[0] holds step s+1's stage-0 forward, at (ts[s+1], y_starts[s+1]): park it in the
        // last-stage position, where it may be reused below.
        sws.swap(0, last);
    }
    // Stage 0.
    sys.rhs(&mut sws[0], t0, y, &mut f0);
    for m in 0..n { k[m] = f0[m] * h; }
    // Stages 1..=6.
    for i in 1..STAGES {
        let ti = if C[i] == 1.0 { t1 } else { t0 + C[i] * h };
        stage_state(&mut ystage[i * n..(i + 1) * n], y, &k, i, n, kernels.vector_loops); // 6.2
        let yi = &ystage[i * n..(i + 1) * n];
        let reuse = i == last
            && have_next
            && tape.ts[s + 1].to_bits() == ti.to_bits()
            && bits_eq(yi, &tape.y_starts[(s + 1) * n..(s + 2) * n]);
        let fi: &[f64] = if reuse {
            &f_next0
        } else {
            sys.rhs(&mut sws[i], ti, yi, &mut f);
            &f
        };
        for m in 0..n { k[i * n + m] = fi[m] * h; }
    }
    kbar.fill(0.0);
    // Saves interpolated in this step: today's loop (or B4's, section 6.3), unchanged otherwise.
    …
    // Stages in reverse, exactly today's order and arithmetic, with rhs_vjp replaced.
    for i in (1..STAGES).rev() {
        if i == last { ybar_i.copy_from_slice(&g); } else { ybar_i.fill(0.0); }
        let ti = if C[i] == 1.0 { t1 } else { t0 + C[i] * h };
        for m in 0..n { v[m] = h * kbar[i * n + m]; }
        sys.rhs_vjp_after_rhs(&mut sws[i], ti, &ystage[i * n..(i + 1) * n], &v, &mut ybar_i, &mut p_bar);
        for m in 0..n { gn[m] += ybar_i[m]; }
        for j in 0..i {
            let a = A[i][j];
            for m in 0..n { kbar[j * n + m] += a * ybar_i[m]; }
        }
    }
    for m in 0..n { v[m] = h * kbar[m]; }
    sys.rhs_vjp_after_rhs(&mut sws[0], t0, y, &v, &mut gn, &mut p_bar);
    // This step's stage 0 is the candidate for the previous step's last stage.
    std::mem::swap(&mut f_next0, &mut f0);
    g.copy_from_slice(&gn);
}
```

with

```rust
/// Bitwise equality of two equal-length slices.
fn bits_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
```

`stage_state` (section 6.2) with `vector_loops == false` is today's loop:
`acc = A[i][0] * k[m]; for j in 1..i { acc += A[i][j] * k[j * n + m] }; out[m] = y[m] + acc`.

The borrow of `fi` from `f` while `sys.rhs` writes into `f` needs the `if` to end the mutable
borrow before `fi` is taken (as written: `sys.rhs` returns, then `&f`).

**Why it is exact.**
- Every stage forward is `rhs` at the same `(ti, Y_i)` as today, so `k` and `ystage` are bitwise
  today's. `Y_i` is computed by the same loop from the same `k`.
- The reverse of stage `i` reads the forward values `rhs` left in `sws[i]` at `(ti, Y_i)`, which
  are bitwise what `rhs_vjp` would recompute (section 4.2).
- `rhs_vjp_after_rhs` is called in today's order (stages 6..1, then 0), with today's `v`,
  `ybar_i`/`gn` and `p_bar`, so every accumulation into `gn`, `kbar` and `p_bar` happens in the
  same order.
- **FSAL reuse:** stage 6 of step `s` is `f(t1, Y_6)`. Step `s+1`'s stage 0 is `f(ts[s+1],
  y_starts[s+1])`, evaluated in the previous iteration into what is now `sws[6]`, with its `f` in
  `f_next0`. When `ts[s+1]` and `t1` are bitwise equal and `Y_6` is bitwise `y_starts[s+1]`, it
  is the same evaluation of the same pure function: same `f`, same workspace values. Both checks
  are made, so correctness does not rest on the forward solve's bookkeeping. After a jump the
  next step starts above `J` while `t_ends[s] = prev_float(J)` (`tests/jumps.rs`
  `adjoint_tape_ends` asserts `ts[s+1] != t_ends[s]` there), so the check fails and stage 6 is
  evaluated, mirroring the forward solve's FSAL restart. On the last step there is no next step.
- Rejected attempts never enter the tape, as today.

**Count:** `rhs` calls in the adjoint = `7A - C`, `C` = number of `s < A - 1` that pass the
check. For a deterministic system with no jumps, `C = A - 1`; with jumps, `C = A - 1 - J`
(`J` = `Solution::stats.jumps`). `rhs_vjp_after_rhs` calls = `7A`; `rhs_vjp` calls = 0.

### 4.4 Model plumbing (card B1b)

- `crates/summer4-model/src/grad.rs`, `SavedModel::run_with_tape`: `solve_with_tape(…)` becomes
  `solve_with_tape_kernels(&prepared, &mut ws, prepared.y0(), &schedule.solve,
  self.model.opts.tape.solver_kernels())`.
- `grad.rs`, `SavedModel::vjp`: `adjoint(prepared, &mut ws, &tape.solve, &sched.solve, &ys_bar)`
  becomes `adjoint_with_kernels(prepared, &mut ws, &tape.solve, &sched.solve, &ys_bar, None,
  self.model.opts.tape.solver_kernels())`.
- `crates/summer4-model/src/run.rs`, `SavedModel::run`: `solve(…)` becomes
  `solve_with_kernels(…, self.model.opts.tape.solver_kernels())`.
- No other crate calls the solver directly (`grep -rn "summer4_solve::" crates/*/src`); the
  outputs crate and the Python bindings go through `SavedModel`.

### 4.5 Memory (D-perf-6)

| Option | Memory per gradient, P9-64 (A = 121) | Grows with | Forward sweeps saved |
|---|---:|---|---:|
| today | 1 step workspace (`vals` + `adj`: `2 x 1054 x 8 B` = 16.9 KB) | | |
| store `k` per accepted step (plan's B1) | + `A x 7 x 64 x 8 B` = 434 KB | steps x states | 847 |
| store every stage's step workspace | + `A x 7 x 1054 x 8 B` = 6.8 MiB | steps x workspace | 1574, minus about 14 MB of copies |
| **B1: one workspace per stage in the adjoint** | + `7 x 16.9 KB` = 118 KB | workspace only | 847 + `C` (967 at P9) |

The seven workspaces are made by `OdeSystem::workspace` once per adjoint call (for `Prepared`:
two allocations of `layout.len` each plus a copy of `H`, a few microseconds in total). They touch
about 118 KB per step, close to an Apple P-core's 128 KB L1D and well inside L2; B5's ablation
measures what that costs against the saved sweeps. Not a user option: the A/B switch is enough.

---

## 5. B2: exact lowering folds (card B2)

### 5.1 Constant folding

`TapeBuilder` (`crates/summer4-model/src/tape/plan.rs`) gains a reverse index of its constants:

```rust
    /// Slot to index in `consts`, for `const_values` (filled by `constant`).
    const_at: HashMap<(u32, u32), usize>,

    /// The values of `s` if `s` is exactly a constant slot made by [`TapeBuilder::constant`].
    pub fn const_values(&self, s: Slot) -> Option<&[f64]>;
```

`constant` inserts `(slot.off, slot.len) -> consts.len() - 1` when it allocates a new slot.

`Em` (`lower.rs`) gains `pub(crate) fold: bool` (`Em::new()` sets `false`); `Lowerer::new` sets
`run.fold` and `step.fold` to `opts.fold_constants`. At the top of `Em::unary` and `Em::binary`,
before the CSE key:

```rust
// Em::unary
if self.fold
    && let Some(xv) = self.tb.const_values(x)
{
    let vals: Vec<f64> = xv.iter().map(|&a| apply_unary::<f64>(op, a)).collect();
    return self.tb.constant(&vals);
}
// Em::binary
if self.fold
    && let (Some(av), Some(bv)) = (self.tb.const_values(a), self.tb.const_values(b))
{
    let n = av.len().max(bv.len());
    let vals: Vec<f64> = (0..n)
        .map(|i| {
            let x = if av.len() == 1 { av[0] } else { av[i] };
            let y = if bv.len() == 1 { bv[0] } else { bv[i] };
            apply_binary::<f64>(op, x, y)
        })
        .collect();
    return self.tb.constant(&vals);
}
```

(`apply_unary`, `apply_binary` from `summer4_expr::kernels`.) The broadcast rule is `Slot::bi`'s
(length 1 broadcasts), and `apply_*::<f64>` is the function the reference interpreter calls, so
each folded element is bitwise the value the interpreter would compute. Clone the constant data
into a local `Vec` before calling `self.tb.constant` (borrow).

Exact on every `f64` path: the folded value is the same, and a constant has no adjoint that any
active computation reads. One documented difference: in a `Dual64` forward a folded constant has
tangent exactly 0, where the unfolded instruction computes `partial x 0`, which is NaN if the
partial is infinite (for example `log` of a constant 0). No `f64` result, gradient or step depends
on it; the doc comment of `fold_constants` says so.

Only `Unary` and `Binary` are folded. Mask, gather and reduction instructions on constants stay
as they are (none appears on a P9 step tape; C2 can extend this).

### 5.2 Literal masked `Multiply` as a constant factor

In `Lowerer::apply_adjustments`, the `Adjustment::Multiply { value, .. }` arm, when
`self.opts.fold_constants`:

```rust
let v = self.lower(value.node())?;
if let (Some(k), Some(m)) = (&v.konst, mask)
    && v.kind == Kind::Scalar
    && k[0].is_finite()
    && prev.n() == m.len()
{
    let c = k[0];
    let f: Vec<f64> = m.iter().map(|&on| if on { c } else { 1.0 }).collect();
    let fs = self.step.tb.constant(&f);
    prev = self.step.binary(BinaryOp::Mul, prev, fs);
    continue; // no MaskSelect
}
```

Otherwise the arm is unchanged (`align_node`, then `Mul`, then the `MaskSelect` below). The
`lower` call is memoised, so lowering the node once more for the check costs nothing and emits
nothing; use `self.align(&v, fe)` for the unchanged path so the node isn't lowered twice.

**Why it is exact** (forward and reverse, bitwise). Reference: `m = prev * c` then
`r = mask ? m : prev`. New: `r = prev * f`.
- Forward: on masked edges both are `prev[e] * c`; elsewhere `prev[e] * 1.0`, which is bitwise
  `prev[e]` for every non-NaN value (including `-0.0` and infinities) and NaN for NaN.
- Reverse into `prev` (`prev.n() == E`, so each element has its own lane; with a broadcast `prev`
  the reference's two sums would interleave differently, which is why that case is excluded).
  With `a` the adjoint already in `prev̄[e]` and `v = r̄[e]`: reference gives
  `(a + v) + (+0.0 · c)` on unmasked lanes and `a + ((+0.0 + v) · c)` on masked lanes; new gives
  `a + v · 1.0` and `a + v · c`. These agree bitwise because adjoints accumulate from a zeroed
  `+0.0`, so neither `a` nor `v` is ever `-0.0` (an IEEE sum of `+0.0` and anything is `-0.0`
  only if both addends are `-0.0`), and `c` is finite (`0 · c` is never NaN). The fast
  `MaskSelect` reverse that adds `-0.0` in skipped lanes leaves those values unchanged.
- No adjoint flows into the constant `f`, as none flowed into the literal `c`.

P9: the `SUSC_OLD` adjustment qualifies (literal 1.25, mask over the old bands, `prev` is the
young adjustment's 16-element output); the `susc_young` adjustment is a parameter and keeps
`Mul` + `MaskSelect`.

### 5.3 The P9 step tape after B2

| Phase A (18) | Phase B |
|---|---|
| `Interp`, `Unary(exp)`, `Binary(Mul)` beta | unchanged |
| `SegmentSum` x 2, `Binary(Div)`, `MatVecT`, `Binary(Mul)` shed x beta | unchanged |
| `Binary(Mul)` x `susc_young` (H), `MaskSelect` | unchanged |
| `Binary(Mul)` x 1.25, `MaskSelect` | `Binary(Mul)` x constant factor (16) |
| `Binary(Mul)` ageing rate x scale (both constant) | folded: `FlowAccum`'s rate is a constant slot |
| `Zero`, 4 `FlowAccum` | unchanged |

16 instructions; the reference compile keeps 27.

---

## 6. B4: vectorisable solver loops (card B4)

### 6.1 What moves where

Card B4 moves today's `tsit5_step` and the Tsit5 branch of the dense-output block in
`solve_impl` **verbatim** into `src/reference.rs` as `tsit5_step_reference` and
`dense_row_reference(row, y, k, theta, n)` (the latter is the existing
`let w = dense_weights(theta); for m … row[m] = y[m] + acc` code as a function). `solve.rs`
calls the reference versions when `!kernels.vector_loops` and the versions below otherwise. The
adjoint's stage-state loop and save loop (section 4.3) dispatch the same way; the reference
adjoint (`adjoint_reference`) is never changed.

### 6.2 The loop forms

Each keeps, per component `m`, exactly the reference's sequence of operations. Write every loop
with slices and `zip`, no indexing inside the loop.

**Stage state** (forward step, `target` = `b.ytmp` or `b.ycand`; adjoint, `target` = `ystage` row
`i`):

```rust
/// out = y + sum_{j<i} A[i][j] k_j, per component in the order A[i][0] k_0, then j = 1..i-1.
fn stage_state(out: &mut [f64], y: &[f64], k: &[f64], i: usize, n: usize, vector: bool) {
    if !vector { /* today's m-outer loop */ return; }
    let a0 = A[i][0];
    for (o, &kv) in out.iter_mut().zip(&k[..n]) { *o = a0 * kv; }
    for j in 1..i {
        let a = A[i][j];
        for (o, &kv) in out.iter_mut().zip(&k[j * n..(j + 1) * n]) { *o += a * kv; }
    }
    for (o, &yv) in out.iter_mut().zip(y) { *o = yv + *o; }
}
```

Reference per `m`: `acc = A[i][0]*k0; acc += A[i][1]*k1; …; out = y + acc`. Same operations,
same order, so same bits (a product's operand order doesn't change its value; the final add keeps
`y + acc`).

**Error estimate** (`want_err`):

```rust
for (e, &kv) in b.yerr.iter_mut().zip(&b.k[..n]) { *e = B_ERR[0] * kv; }
for i in 1..STAGES {
    let w = B_ERR[i];
    for (e, &kv) in b.yerr.iter_mut().zip(&b.k[i * n..(i + 1) * n]) { *e += w * kv; }
}
for e in b.yerr.iter_mut() { if e.is_nan() { *e = f64::INFINITY; } }
```

**Dense output** (one save row):

```rust
let w = dense_weights(theta);
for (r, &kv) in row.iter_mut().zip(&k[..n]) { *r = w[0] * kv; }
for i in 1..STAGES {
    let wi = w[i];
    for (r, &kv) in row.iter_mut().zip(&k[i * n..(i + 1) * n]) { *r += wi * kv; }
}
for (r, &yv) in row.iter_mut().zip(y) { *r = yv + *r; }
```

**Adjoint save loop** (inside the reuse adjoint only; per save row `row` of `ys_bar`):

```rust
for (g, &r) in gn.iter_mut().zip(row) { *g += r; }
for (i, &wi) in w.iter().enumerate() {
    for (kb, &r) in kbar[i * n..(i + 1) * n].iter_mut().zip(row) { *kb += wi * r; }
}
```

Reference: `for m { gn[m] += row[m]; for i { kbar[i*n+m] += w[i]*row[m] } }`. Each target gets
one contribution per save, saves in the same order, so the interchange is exact.

The stage `k_i = f * h` loops and the adjoint's `v`, `gn` and `kbar` update loops are already
`m`-inner; leave them. The controller's error norm (`PidController::adapt`) is a sequential sum
whose order must not change; it stays as it is.

### 6.3 Confirm vectorisation (report, don't assert)

`RUSTFLAGS="--emit=asm"` on a release build of `summer4-solve`; look for `fmul.2d`/`fadd.2d`
(aarch64) or `mulpd`/`addpd` (x86-64) in `stage_state` and the dense loop. Report in the card's
hand-back.

---

## 7. Tests

### 7.1 Solver crate (`crates/summer4-solve`)

**`testing.rs` gains a checking wrapper** (card B1a):

```rust
/// Wraps a test system to check the `rhs_vjp_after_rhs` contract and count calls.
pub struct Checked<S> {
    pub inner: S,
    pub rhs_calls: std::cell::Cell<usize>,
    pub vjp_calls: std::cell::Cell<usize>,
    pub after_rhs_calls: std::cell::Cell<usize>,
}

/// The workspace of `Checked`: the last forward point.
pub struct CheckedWs { pub t: f64, pub y: Vec<f64>, pub valid: bool }

impl<S: OdeVjp<Workspace = ()>> Checked<S> { pub fn new(inner: S) -> Self; }
```

`OdeSystem for Checked<S>`: `Workspace = CheckedWs`; `workspace()` gives `valid: false`, `y` of
length `dim`; `rhs` records `t`, `y`, `valid = true`, increments `rhs_calls`, calls
`inner.rhs(&mut (), …)`. `OdeVjp`: `rhs_vjp` increments `vjp_calls`, records `(t, y)` (it
recomputes) and calls `inner.rhs_vjp`; `rhs_vjp_after_rhs` asserts `ws.valid`, `ws.t` bitwise
equal to `t`, `ws.y` bitwise equal to `y` (panic message names both), increments
`after_rhs_calls`, calls `inner.rhs_vjp(&mut (), …)`. `n_params` forwards. Doc comment on each
item.

**`src/equiv_tests.rs`** (new, `#[cfg(test)] mod equiv_tests;` in `lib.rs`; card B1a writes it,
card B4 needs nothing new in it). It sees `Tape`'s crate-private fields.

Cases (all with saves at `linspace(t0, t1, 11)`):

| System | Specs |
|---|---|
| `ExpDecay`, `Logistic`, `Sir`, `LotkaVolterra` (the constructors used in `tests/solver.rs`) | `SolveSpec::new` (Tsit5, PID defaults); PID `with_tolerances(1e-10, 1e-13)`; Tsit5 with `StepControl::Constant` (dt 0.1); Euler with `Constant`; `max_steps = 5` (status `MaxStepsReached`); `t0 == t1` |
| `ForcedLinear { k: 0.5 }`, `ForcedStep { k: 0.5 }` | as `tests/jumps.rs` `forced_spec(false)` and `forced_spec(true)`; plus `forced_spec(true)` with a save at 4.0 (a jump time) |

Kernel sets: `reference()`, default, and the two mixed ones (`reuse_stages` only, `vector_loops`
only). For each case:
1. **Solve:** for every kernel set, `solve_with_tape_kernels` and `solve_with_kernels` against the
   reference: `Solution` fields bitwise (`ts`, `ys`, `y_final`, `t_final` with `same_bits`;
   `stats`, `status`, `dim` with `==`), and the tape bitwise (`ts`, `t_ends`, `y_starts`, and
   `saves`: same variants, `step` equal, `theta` bitwise).
2. **Adjoint:** from the reference tape, `adjoint_with_kernels` for every kernel set, with
   `ys_bar[f] = 1.0 + 0.01 (f / dim) + 0.1 (f % dim)` and with `y_final_bar` `None` and
   `Some(vec![0.3; dim])`: `y0_bar` and `p_bar` bitwise equal to the reference kernels'.
3. **Contract and counts:** wrap the system in `Checked` and run the default-kernel adjoint (Tsit5
   cases with `A >= 1`): no panic; `vjp_calls == 0`; `after_rhs_calls == 7A`;
   `rhs_calls == 7A - C` with `C` counted from the tape as the number of `s < A - 1` with
   `ts[s+1] == t_ends[s]`; for the no-jump specs assert `C == A - 1`, for `forced_spec(true)`
   assert `C == A - 1 - stats.jumps` and `stats.jumps > 0`. With `reference()`:
   `rhs_calls == 7A`, `vjp_calls == 7A`, `after_rhs_calls == 0`. Euler (any kernels):
   `vjp_calls == A`, `after_rhs_calls == 0`. Results under `Checked` are bitwise those of the
   bare system.

**`tests/alloc.rs`** gains
`adjoint_allocation_count_is_independent_of_step_count`: `Sir` as in `allocs_of`, Tsit5 PID,
`t1 = 10` and `t1 = 1000`; `solve_with_tape` outside the count, then count the allocations of
`adjoint_with_kernels` for `SolverKernels::default()` and for `reference()`: equal at both `t1`
for each kernel set, and under 40.

**Unchanged and must pass:** `tests/solver.rs` (including the FD adjoint checks), `tests/jumps.rs`
(including `adjoint_with_jumps_matches_fd`, `fsal_restarts_after_jump`,
`empty_jumps_are_bitwise_unchanged`), `tests/parity.rs`, `tests/alloc.rs`, the unit test in
`solve.rs`.

### 7.2 Model crate (`crates/summer4-model`)

**`tests/lowering_fold.rs`** (new, card B2):
- P9 (`p9(BetaShape::Linear, 16)`, `CompileOptions::default()`): step tape has 16 instructions;
  with `fold_constants = false` (other switches default), 18; reference compile, 27. Exactly one
  `MaskSelect` in the default step tape. Exactly one `Binary { op: Mul, b, .. }` whose `b` is a
  constant slot of length 16 with value 1.25 on the edges whose source compartment's age band
  is in `old` and 1.0 elsewhere (read the mask from `p9`'s age bands; read the constant from
  `Tape::layout.consts`). The ageing flow's `FlowAccum` has a `rate` that is a constant slot with
  value `AGEING_RATE` on every edge.
- Every model of `tape_equiv.rs`'s corpus (ladder cases with their plans, `tb(false)`, `tb(true)`,
  `mixing_model`, P9 at 4 and 8): no `Unary` or `Binary` in the default run, step or save tape
  has all operands constant (check with `layout.consts` slots).
- If an instruction count differs from the numbers above, the card stops and reports the tape
  listing; it does not change the expected numbers.

**`tests/tape_equiv.rs`** (A1b's harness) needs no change for B2: its part 3 compares the default
compile with `TapeOptions::reference()`, which has `fold_constants = false`. Card B1b adds, in
`check_model` part 3, for each `(t, y)` already drawn:
- `rhs(ws_a, t, y)` then `rhs_vjp_after_rhs(ws_a, t, y, v, …)` gives `y_bar` and `h_bar` bitwise
  equal to `rhs_vjp(ws_b, t, y, v, …)` on a fresh workspace, for the default compile;
- a second `rhs_vjp_after_rhs` on the same `ws_a` with fresh zero `y_bar`/`h_bar` gives the same
  bits again (the reverse leaves the forward values intact).

And a `#[cfg(debug_assertions)] #[should_panic]` test: `rhs` at `t = 1.0`, then
`rhs_vjp_after_rhs` at `t = 2.0` on P7 panics.

**Unchanged and must pass:** `tests/jumps.rs`, `tests/gradients.rs` (FD and dual, including
`grad_p9_linear_jumps`), `tests/lowering.rs`, `tests/lowering_fused.rs`, `tests/save_tape.rs`,
`tests/param_mixing.rs`, `tests/equiv_l3.rs`, the `port_*` suites, `tests/tape_noalloc.rs`,
`--lib tape`.

### 7.3 End to end (`crates/summer4-outputs/tests/tape_equiv_e2e.rs`, card B1b)

- **Compile fix (merge of the jump-times track):** `l3_runs`'s `RunSpec { … }` literal lacks the
  `jumps` field added by S-J, so the file does not compile on the merged branch. Add
  `jumps: summer4_parity::outputs::run_jumps(run)` (skip if the orchestrator already fixed it).
- `L3Run` gains `p_bar: Option<Vec<f64>>`: after `run_with_tape`, call `sm.vjp(&tape, &s_bar,
  &[])` with `s_bar[key][i] = 1.0 + 0.001 (i % 97)` for every save key; `Some(grad.p_bar)` on
  `Ok`, `None` on `Err` (`HardConditionsRefused`). `check_l3` asserts both arms give `None`
  together or `p_bar` bitwise equal. This puts the adjoint (B1, B4) under every exported run.
- Add `l3_test!(l3_p9_jumps, "P9_linear_jumps");` and an L5 test `l5_p9_linear_jumps` calling
  `l5_p9("P9_linear_jumps")` (the case has L5 points: `p9_likelihood.rs` reads them). This is
  the FSAL-reuse fallback after jumps, end to end. `check_l3` already compares
  `stats` (including `jumps`); add `assert!(x.stats.jumps > 0)` for this case.

L4 and L5 compare default against `TapeOptions::reference()`, which now includes the reference
solver kernels and no folding, so they cover B1, B2 and B4 without other changes.

### 7.4 The orchestrator's wide run (unchanged tests, default options)

- `summer4-solve`: all tests.
- `summer4-model`: `--lib tape`, `gradients`, `jumps`, `parity_l0`, `parity_l1_y0`,
  `parity_l1l2`, `equiv_l3`, `save_tape`, `lowering`, `lowering_fused`, `lowering_fold`,
  `param_mixing`, the `port_*` suites, `tape_noalloc`, `tape_equiv` (release).
- `summer4-outputs`: `parity_l4`, `parity_l5`, `p9_likelihood` (FD gradients),
  `vjp_p7`, `tape_equiv_e2e` (release), and in release `inference_p7` and `inference_p9`.
- `summer4-py`: `test-py`.

Because Phase B is exact, these pass unchanged; a failure is a bug, not a tolerance problem.

---

## 8. Timing protocol (card B5)

As perf-track section 3 and card A5: build first under devq, warm, then strict benches; the
in-process interleaved A/B is the primary measure.

### 8.1 `crates/summer4-model/tests/perf_p9.rs`

- `Cell` holds a list of named arms instead of `fast`/`refr`. Arms, all compiled from the same
  model and plan:

  | Arm | `TapeOptions` |
  |---|---|
  | `reference` | `TapeOptions::reference()` |
  | `phase_a` | default with `fold_constants`, `solver_reuse_stages`, `solver_vector_loops` false |
  | `no_b1` | default with `solver_reuse_stages = false` |
  | `no_b2` | default with `fold_constants = false` |
  | `no_b4` | default with `solver_vector_loops = false` |
  | `default` | `TapeOptions::default()` |

- `time_gradient_ab` becomes `time_gradient_arms`: 3 warm-up rounds, then 15 timed rounds; each
  round runs every arm once in the table's order. Median and min ms per arm.
- Print, per cell: `PERF grad <key> states <n> <arm>_median_ms … <arm>_min_ms …` for every arm;
  `PERF gain <key> phase_b <phase_a/default> b1 <no_b1/default> b2 <no_b2/default>
  b4 <no_b4/default> vs_ref <reference/default>` (ratios of medians).
- `GradStats` gains `jumps` (from `raw.stats.jumps`). Print both sweep formulas:
  `PERF sweeps <key> reference forward <R+14A+2S> reverse <7A+S> default forward <R+7A-C+2S>
  reverse <7A+S>` with `C = A - 1 - jumps` (0 if `A == 0`).
- Cells: P7; P9-linear n_age 4, 8, 16; P9-smooth n_age 16; and **P9-linear n_age 16 with
  `spec.jumps = Jumps::Auto`** (key `linear_16_jumps`; the NUTS configuration).
- Slopes as today, for the `default` and `phase_a` arms.
- `p9_rhs`: for the `default` arm also time the reverse alone: one `rhs`, then 2000 calls of
  `rhs_vjp_after_rhs` on that workspace (fresh zero `y_bar`/`h_bar` each call), median ns as
  `rev_ns`. Tape share for the default arm:
  `(fwd_ns x (R + S + 7A - C) + vjp_ns x S + rev_ns x 7A) / grad_ns`.
- With `--features tape-profile`, the profile's forward `Interp` call count per gradient (one
  `Interp` per forward sweep on P9) should equal the default arm's forward sweep formula; print
  both (report, don't assert).

### 8.2 `timing_p9` (`crates/summer4-outputs/tests/p9_likelihood.rs`)

Three arms interleaved through `Problem` (use `p9::load_with`): `reference`, `phase_a`,
`default`; print medians and the `phase_a/default` ratio.

### 8.3 Commands and ETAs

| Step | Command | ETA |
|---|---|---|
| build | `scripts/laptop.sh test --release -p summer4-model --test perf_p9 --no-run` and `scripts/laptop.sh test --release -p summer4-outputs --test p9_likelihood --no-run` | 5-10 min |
| warm | the bench commands below without `LAPTOP_BENCH=1` | 4 min |
| bench | `LAPTOP_BENCH=1 scripts/laptop.sh test --release -p summer4-model --test perf_p9 -- --ignored --nocapture --test-threads=1` | about 4 min (six arms) |
| bench | `LAPTOP_BENCH=1 scripts/laptop.sh test --release -p summer4-outputs --test p9_likelihood timing_p9 -- --ignored --nocapture` | about 1 min |
| profile (not a bench) | `scripts/laptop.sh test --release -p summer4-model --features tape-profile --test perf_p9 p9_scaling -- --ignored --nocapture` | about 5 min |
| JAX comparison (phase end) | `scripts/laptop.sh -e pyparity develop`, then `LAPTOP_BENCH=1 scripts/laptop.sh -e pyparity bench-p9 --out crates/summer4-py/bench/results-p9-phase-b.json` | 10-15 min |

Exit 76, or "macOS scanners were busy", means the timings are suspect: rerun. Exit 75: no quiet
window, re-queue later. Record every run's exit and warnings, as A5 did.

### 8.4 `docs/results/perf-phase-b.md`

Perf-track section 3.3's tables for every cell and arm; the per-item gains (`b1`, `b2`, `b4`)
against this spec's estimates (section 1); sweep counts and the profile cross-check; tape share
before and after; P7 (B1 helps it like any model; the P7 fixed-cost regression is card A6's);
the jumps-on cell; the same-run `bench-p9` comparison with JAX; the equivalence result (exact,
no exceptions expected); and **the B4 keep-or-revert call**: if `no_b4/default` is below 1.01 on
every P9 cell, recommend reverting B4 (it adds code without a measurable gain).

---

## 9. Cards

At most two cards run at once, each in its own worktree when their files are disjoint. Workers
don't commit; the orchestrator merges, runs the wide checks (section 7.4) and commits.

| Card | Files | Depends on | Runs with | ETA |
|---|---|---|---|---|
| **B1a solver: kernels and stage reuse** | `crates/summer4-solve/src/{lib,spec,system,adjoint,solve,testing}.rs`, new `src/reference.rs`, new `src/equiv_tests.rs`, `tests/alloc.rs` | none | B2 | 1 session |
| **B2 lowering folds** | `crates/summer4-model/src/{model.rs (fold_constants only), lower.rs (Em, Lowerer::new, apply_adjustments), tape/plan.rs (TapeBuilder::const_values)}`, new `crates/summer4-model/tests/lowering_fold.rs` | none | B1a | half a session |
| **B1b model plumbing** | `crates/summer4-model/src/{model.rs (solver fields, solver_kernels), prepared.rs, grad.rs, run.rs}`, `crates/summer4-model/tests/tape_equiv.rs`, `crates/summer4-outputs/tests/tape_equiv_e2e.rs` | B1a, B2 merged | B4 | half a session |
| **B4 solver loops** | `crates/summer4-solve/src/{solve,adjoint,reference}.rs` | B1a merged | B1b | half a session |
| **B5 measure and write up** | `crates/summer4-model/tests/perf_p9.rs`, `crates/summer4-outputs/tests/p9_likelihood.rs` (`timing_p9`), new `docs/results/perf-phase-b.md`, new `crates/summer4-py/bench/results-p9-phase-b.json` | all merged | none | build 15 min, benches 25-35 min |

Order: **wave 1** B1a with B2 (solver crate against model lowering: disjoint). **Wave 2** B1b
with B4 (model crate against solver crate: disjoint). **Wave 3** B5.

### B1a: solver kernels and stage reuse

1. `SolverKernels` (3.1), the three entry points (3.2), `solve_impl`'s `_kernels` parameter.
2. `OdeVjp::rhs_vjp_after_rhs` (4.1).
3. Move today's `adjoint_with_final` body verbatim to `src/reference.rs` as
   `pub(crate) fn adjoint_reference`; write `adjoint_with_kernels` and the reuse adjoint (4.3),
   with `stage_state` taking `vector: bool` but implementing only the reference branch (B4 adds
   the other; with `vector == true` it runs the reference loop for now).
4. `testing::Checked` (7.1); `src/equiv_tests.rs` (7.1); the `tests/alloc.rs` test.
5. Doc comments: the crate doc's "Gradients" paragraph and `adjoint.rs`'s module doc say that the
   default adjoint evaluates each stage once and reverses it in place, reusing the next step's
   first stage when it is the same point.
- Narrow checks: `scripts/laptop.sh test -p summer4-solve --lib`, `… --test alloc`,
  `… --test jumps`, `… --test solver`, `scripts/laptop.sh quick`.
- Acceptance: every 7.1 assertion; existing solver tests unchanged and passing.

### B2: lowering folds

Section 5 and `tests/lowering_fold.rs` (7.2); the `fold_constants` field (3.3).
- Narrow checks: `scripts/laptop.sh test -p summer4-model --test lowering_fold`,
  `… --test lowering`, `… --test lowering_fused`, `… --test save_tape`,
  `… --release --test tape_equiv`, `scripts/laptop.sh quick`.
- Acceptance: 7.2's assertions; `tape_equiv` exact on the whole corpus.

### B1b: model plumbing

Sections 3.3 (solver fields, `solver_kernels`), 4.2, 4.4; tests 7.2 (`tape_equiv.rs` additions)
and 7.3.
- Narrow checks: `scripts/laptop.sh test -p summer4-model --release --test tape_equiv`,
  `… --test gradients`, `… --test jumps`, `scripts/laptop.sh test -p summer4-outputs --release
  --test tape_equiv_e2e`, `scripts/laptop.sh quick`.
- Acceptance: exact default against reference at L3 (saves, steps and `p_bar`), L4, L5,
  including `P9_linear_jumps`.

### B4: solver loops

Section 6. Move the reference loops (6.1), add the vector forms (6.2) behind
`kernels.vector_loops` in `tsit5_step`, the dense-output block, and the reuse adjoint's
`stage_state` and save loop.
- Narrow checks: as B1a (the 7.1 equivalence tests already cover `vector_loops` in every
  combination).
- Acceptance: exact in every kernel combination; 6.3's report.

### B5: measure and write up

Section 8.
- Acceptance: the results doc, with the exits of every bench run, and the B4 keep-or-revert call.

Suggested implementers: B1a and B1b need care with borrows and exactness; B2 and B4 are fully
specified; B5 is harness work.

---

## 10. Decisions for the maintainers

Provisional ids; real numbers are taken on `main` when they land.

- **D-perf-4: `OdeVjp::rhs_vjp_after_rhs`** (public trait, provided method with a default that
  calls `rhs_vjp`; non-breaking for implementors). Its contract (section 4.1) lets a system skip
  the forward recomputation when the workspace already holds the evaluation at `(t, y)`.
  *Recommendation:* adopt. The alternative, an adjoint that knows about `Prepared`, would tie the
  solver crate to the model crate.
- **D-perf-5: solver switches in the public API.** `summer4_solve::SolverKernels`
  (`#[non_exhaustive]`, `Default` all on, `reference()` all off) and three functions
  (`solve_with_kernels`, `solve_with_tape_kernels`, `adjoint_with_kernels`); `TapeOptions` gains
  `fold_constants`, `solver_reuse_stages`, `solver_vector_loops`, and its doc widens from "tape"
  to "performance-track switches". They exist for the equivalence tests and the in-process A/B,
  like D-perf-1. *Recommendation:* adopt as public (the integration tests in other crates need
  them); `#[doc(hidden)]` on the three functions is an acceptable alternative.
- **D-perf-6: adjoint memory.** The default adjoint allocates one system workspace per Tsit5
  stage per call (P9-64: 118 KB, independent of the step count). Storing stage increments in the
  `Tape` (434 KB at P9, growing with steps) or whole stage workspaces (6.8 MiB at P9) is not
  offered: the first saves no more sweeps, the second costs about what it saves (section 4.5).
  *Recommendation:* adopt; no user-facing option beyond the A/B switch.
- **D-perf-7: hoisting moves out of Phase B.** Run-stage flow-rate chains, `RowNormalize` of a
  run-stage matrix, and parameter adjustment factors on the run tape all change the association
  of the parameter gradient (section 1.2), so none is exact; at P9 they gain nothing beyond B2.
  They move to Phase C as opt-in rewrites under D-perf-2 (with C5 and C6), and the exact fusion of
  parameter adjustments becomes part of C1. *Recommendation:* adopt.

---

## 11. Coordination

- **Jump times (S-J) has merged.** Phase B keeps its semantics: B1 doesn't touch the forward
  solve's control flow or the tape; its FSAL reuse checks `ts[s+1] == t_ends[s]` and the state
  bits, so it falls back after every jump. B4 changes arithmetic loop order only, never control
  flow. `tests/jumps.rs` (both crates), `grad_p9_linear_jumps` and the new `P9_linear_jumps`
  equivalence tests guard it.
- **Card A6 (the P7 fixed-cost regression)** is separate. Phase B doesn't touch
  `tape/{forward,reverse,reference,analysis,slices}.rs`. Phase B does touch `model.rs`
  (additive `TapeOptions` fields), `tape/plan.rs` (an additive `TapeBuilder` field and method) and
  `prepared.rs` (B1b): if A6 changes any of these, merge A6 first and rebase the Phase B card.
  B5 reports P7 but doesn't judge the regression.
- Phase C starts from B5's numbers: C1 (superinstructions, now including the exact fusion of
  parameter adjustments), C2 (more folds), and the opt-in hoists of D-perf-7.
