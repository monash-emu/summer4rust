# Spec: performance Phase A, SIMD and vectorisation of the tape

Status: implementation spec, 2026-12-04. Plan and baseline: [perf-track.md](perf-track.md).
Tape design: [expr-model-tape.md](expr-model-tape.md) sections 4.4 to 5. Numerics: perf-track
section 4 (exact against the reference interpreter) within decision 0005.

Notation as in expr-model-tape.md: `N` compartments, `E` edges of a flow, `K` traits. "Exact" means
IEEE-equal with NaN equal to NaN (`a == b || (a.is_nan() && b.is_nan())`).

---

## 1. What Phase A changes

1. **Slice kernels.** The forward and reverse interpreters get a second ("fast") implementation of
   the hot instructions. It borrows each instruction's operands and outputs as separate slices
   (operands always lie below outputs, section 4.3), hoists broadcast and op decisions out of the
   loops, and writes `zip` loops the compiler vectorises. The current interpreter is kept,
   unchanged, as the **reference interpreter**.
2. **Contiguous runs.** Every index array (`IdxId`) and code array (`CodeId`) gets a precomputed
   run decomposition. Gathers, scatters, segment sums and the flow source gather use slice
   operations per run when the runs are long enough.
3. **`FlowAccum`.** One instruction per flow computes the mass and applies its `dy` updates,
   replacing `FlowMass` and its two `ScatterAdd`s.
4. **`MatVecT` and `Transpose`.** A matrix-vector product with a constant or run-stage matrix
   reads a transposed copy and runs as column sweeps (vectorised across rows), in the same order
   per output as today.
5. **Activity.** The tape knows which slots depend on an input. The fast reverse skips inactive
   instructions and never accumulates into inactive operands; `rhs_vjp` and `save_vjp` zero only
   the active adjoint ranges.
6. **Identity gathers elided.** A `Gather` whose index is the identity over its whole source is
   not emitted.
7. **`TapeOptions`** (D-perf-1) switches each of 1, 3, 4 and 6 on or off; the default is all on.

Every one of these keeps each value's operations and summation order, so Phase A is **exact**
against the reference on every tape and every parity case, and the solver takes identical steps.
No 0005 exceptions are expected. If a card finds a case it cannot keep exact, it stops and
reports the case and why. It does not loosen a test.

### 1.1 The P9 step tape, before and after

| # | Today (27 per RHS) | After Phase A (18 per RHS) |
|---|---|---|
| 1-3 | `Interp`, `Unary(exp)`, `Binary(Mul)` beta | unchanged (scalar) |
| 4-5 | `SegmentSum` I (ids: one run), `SegmentSum` N (four runs) | same instructions, run kernels |
| 6 | `Binary(Div)` 16 | vectorised |
| 7 | `MatVec` 16x16 (row dot products) | `MatVecT` (16 column sweeps) |
| 8 | `Binary(Mul)` shed x beta | vectorised |
| 9 | `Gather` (identity 0..16) | elided |
| 10-13 | `Mul`, `MaskSelect`, `Mul`, `MaskSelect` (adjustments) | vectorised (fused in Phase B3) |
| 14 | `Binary(Mul)` ageing rate (const) x scale (const) | vectorised; inactive in reverse (folded in Phase B2) |
| 15-18 | four `FlowMass` | four `FlowAccum` |
| 19 | `Zero(dy)` | `Zero(dy)`, now first |
| 20-27 | eight `ScatterAdd` | (inside `FlowAccum`) |

---

## 2. Rules for every Phase A card

- **Same arithmetic, same order.** Every output element is computed by the same operations, with
  the same operands, in the same order as the reference. In particular:
  - Partials come from `summer4_expr::kernels::{unary, binary}` and values from
    `apply_unary`/`apply_binary`, with the op chosen by a `match` outside the loop and passed as a
    literal inside it. Never re-derive a partial (for example `v / b` in place of `v * (1/b)`).
  - A reduction keeps its sequential order: vectorise across independent outputs, never by
    splitting an accumulator.
  - Where the reference skips an element, the fast code either skips it or adds `-0.0`
    (`x + (-0.0) == x` bit for bit for every `x`, `-0.0` included). Never add `+0.0` in place of a
    skip: `(-0.0) + 0.0 = +0.0`.
- **Generic over `Scalar`.** Fast forward kernels are generic (`f64` and `Dual64` share them). The
  reverse is `f64`, as today.
- **No `unsafe`.** Bounds checks leave the loops through slicing and iterators, not
  `get_unchecked`.
- **No allocation** in `forward`, `reverse` or `zero_active_adj` (checked by
  `tests/tape_noalloc.rs`). Runs live in the pools.
- **`tape-profile` keeps working.** Every instruction executed by either interpreter goes through
  `profile::timed` under the feature, and new kinds have names.
- **Fallback, not panic.** When an instruction can't use a fast arm (its slots break the layout
  invariant of section 4.3, or two operands overlap partially), the fast interpreter runs the
  reference arm for that instruction.
- **Clippy `-D warnings`**, Rust 2024, `cargo fmt`. Public items get doc comments that state their
  exactness.
- **Narrow checks only** (AGENTS.md): each card runs its own test filters plus `pixi run quick`
  through `scripts/laptop.sh`, never the workspace suite or the wide parity groups. The
  orchestrator runs those.
- **Tracked jobs only:** run long jobs as tracked background tasks that report when they end. A
  bench queued without `--wait` holds devq's whole-machine gate, so always pass `--wait` or use
  `LAPTOP_BENCH=1` (which does), and re-queue on exit 75.

---

## 3. `TapeOptions` (D-perf-1)

In `crates/summer4-model/src/model.rs`, re-exported from the crate root:

```rust
/// Lowering and interpreter switches of the performance track (spec perf-phase-a.md). Every
/// combination computes exactly the same numbers (same operations in the same order); the switches
/// exist for equivalence tests, A/B timing and bisecting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TapeOptions {
    /// Run the slice kernels; `false` runs the reference interpreter (`tape/reference.rs`).
    pub fast_kernels: bool,
    /// Lower each flow's mass and its `dy` updates to one `FlowAccum`.
    pub fuse_flows: bool,
    /// Lower `MatVec` of a constant or run-stage matrix to `MatVecT` over a transposed copy.
    pub matvec_transpose: bool,
    /// Don't emit a `Gather` whose index is the identity over its whole source.
    pub elide_identity_gather: bool,
}

impl Default for TapeOptions { /* all true */ }

impl TapeOptions {
    /// Today's lowering and interpreter (every switch off).
    pub fn reference() -> Self { /* all false */ }
}
```

`CompileOptions` gains `pub tape: TapeOptions` (its `Default` uses `TapeOptions::default()`).
Every struct literal of `CompileOptions` in the workspace adds `..Default::default()` or
`tape: TapeOptions::default()`. Find them with `grep -rn 'CompileOptions {' crates` (the hits
include the struct definition and its `Default` impl; one literal is in
`crates/summer4-py/src/model.rs`). Python exposes nothing new.

Plumbing:
- `lower::lower_model(am, params, init, extras, opts: TapeOptions)`. `FlowModel::compile` passes
  `opts.tape`, and `CompiledModel::plan_saves` (`save.rs`) passes `src.opts.tape`.
- `Lowerer` stores `opts: TapeOptions`.
- `Walked::into_lowered` sets `fast_kernels` on the run, step and save tapes, and builds the step
  tape with `full.prefix(l.n_step)` (section 4.4) instead of cloning and truncating `instrs`.

---

## 4. Tape data additions (`tape/plan.rs`, `tape/instr.rs`, `tape/analysis.rs`)

### 4.1 Runs

```rust
/// A maximal stretch of an index (or code) array that counts up by one:
/// `idx[k0 + i] == j0 + i` for `i < len`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run { pub k0: u32, pub j0: u32, pub len: u32 }
```

`Pools` gains two fields, parallel to `idx` and `codes`:

```rust
/// Run decomposition of each index array, or `None` when its runs are too short to pay.
pub idx_runs: Vec<Option<Box<[Run]>>>,
/// Run decomposition of each code array (entries `< 0` are skipped, never part of a run).
pub code_runs: Vec<Option<Box<[Run]>>>,
```

They are filled in `TapeBuilder::idx` and `TapeBuilder::codes` by:

```rust
/// Runs of `idx` in ascending `k0`, or `None` unless `idx.len() >= 8` and the number of runs is
/// at most `idx.len() / 4`.
pub(crate) fn index_runs(idx: &[u32]) -> Option<Box<[Run]>>;
/// Runs of the non-negative entries of `codes` (as `u32` ids) in ascending `k0`, or `None` unless
/// at least 8 entries are non-negative and the number of runs is at most (non-negative count) / 4.
pub(crate) fn code_runs(codes: &[i32]) -> Option<Box<[Run]>>;
```

Accessors: `Pools::runs(&self, id: IdxId) -> Option<&[Run]>` and
`Pools::code_runs_of(&self, id: CodeId) -> Option<&[Run]>`.

A run kernel processes runs in ascending `k0`. That keeps each target's accumulation order (k
ascending), repeated indices included, because a repeat always starts a new run. Inside a run the
targets are distinct, so a vector loop is safe.

P9 (state-major compartments): the infection, onset and recovery source and destination lists are
one run of 16 each; ageing's are 4 runs of 15; the FoI ids are one run (I) and 4 runs (N).

### 4.2 Operand tables on `Instr`

In `tape/instr.rs`:

```rust
impl Instr {
    /// Calls `f` with every slot the instruction reads (not counting `rw`).
    pub(crate) fn for_each_operand(&self, f: &mut dyn FnMut(Slot));
    /// Calls `f` with every slot the instruction writes once (outputs and `aux`, not `rw`).
    pub(crate) fn for_each_output(&self, f: &mut dyn FnMut(Slot));
    /// The read-write slot (`dy` of `ScatterAdd` and `FlowAccum`).
    pub(crate) fn rw(&self) -> Option<Slot>;
}
```

| Variant | Operands | Outputs | rw |
|---|---|---|---|
| `Unary` | x | out | |
| `Binary`, `CmpMask`, `MaskAnd`, `MaskOr` | a, b | out | |
| `MaskNot` | x | out | |
| `Where` | c, a, b | out | |
| `Call` | args | outs, aux | |
| `Copy` | src | out | |
| `Stack` | xs | out | |
| `Gather`, `GatherSum`, `Sum`, `Mean`, `SegmentSum` | x | out | |
| `ScatterAdd` | vals | | dy |
| `Zero` | | out | |
| `PairGather` | m | out | |
| `MaskSelect` | new, prev | out | |
| `MaskedScale` | x, s | out | |
| `Interp` | xp, fp, x | out | |
| `TableInterp` | x | out | |
| `Lookup` | table, index | out | |
| `KnotDerivs` | xs, ys | out | |
| `HermiteInterp` | x, xs, ys, d | out | |
| `MatVec` | m, x | out | |
| `RowNormalize` | m | out | |
| `DynSplit` | static_w, each term's table | out, aux | |
| `FlowMass` | rate, y (only with `src`), weight | out | |
| `InitY0` | bases, tables | out, aux | |
| `FlowAccum` (new) | rate, y (only with `gather`), weight (if any) | mass | dy |
| `MatVecT` (new) | m, mt, x | out | |
| `Transpose` (new) | m | out | |

### 4.3 Analysis (`tape/analysis.rs`, new)

```rust
/// Facts about a finished tape, computed once by `TapeBuilder::finish` and `Tape::prefix`.
#[derive(Clone, Debug, Default)]
pub struct TapeInfo {
    /// Per workspace element: depends on an input region (time, state, H or parameters).
    pub slot_active: Box<[bool]>,
    /// Per instruction: its reverse can change an active adjoint.
    pub instr_active: Box<[bool]>,
    /// Per instruction: its slots satisfy the layout invariant, so the fast arm may run.
    pub fast_ok: Box<[bool]>,
    /// Maximal ranges `[start, end)` of active elements, ascending.
    pub active_ranges: Box<[(u32, u32)]>,
}

pub(crate) fn analyse(instrs: &[Instr], layout: &Layout) -> TapeInfo;
```

**Activity** (conservative; a single forward walk):
1. Elements of every input region in `layout.inputs` are active; everything else starts inactive.
2. For each instruction in order, `any` = some operand element is active. `CmpMask`, `MaskAnd`,
   `MaskOr`, `MaskNot` and `Zero` always get `any = false` (their reverse does nothing).
3. `instr_active[i] = any`. If `any`, every element of every output, of `aux`, and of `rw` becomes
   active. Activity is never cleared (a `dy` zeroed early becomes active at its first active
   update).
4. `active_ranges` merges adjacent active elements.

Why this is safe: an inactive instruction has only inactive operands, so skipping its reverse can
change only inactive adjoints. No active computation reads an inactive adjoint, so active
adjoints come out exactly as in the reference.

**Layout invariant** (`fast_ok[i]`), for instruction `i`, with `lo` the lowest offset of its
outputs (outputs and `aux`):
- every operand slot ends at or before `lo`;
- for an instruction with `rw`: `rw` is disjoint from every operand and output, and if it has
  outputs, `rw` ends at or before `lo`;
- for `ScatterAdd` (no outputs): `vals` and `dy` are disjoint (either order).

Every lowered instruction already satisfies this: outputs are allocated after operands
(`TapeBuilder` contract), `dy` is allocated after the masses today, and before them with
`fuse_flows` (section 8.1). `Interp`'s forward already relies on it. Hand-built test tapes may
not satisfy it (`tape_noalloc.rs` makes a `rate` that is a sub-slot of `y`); those instructions
run the reference arm.

### 4.4 `Tape` additions (`tape/plan.rs`)

```rust
pub struct Tape {
    pub instrs: Box<[Instr]>,
    pub layout: Layout,
    pub pools: Pools,
    /// Run the slice kernels (default `true`) or the reference interpreter.
    pub fast_kernels: bool,
    /// Activity and layout facts (section 4.3).
    pub info: TapeInfo,
}

impl Tape {
    /// The first `n` instructions with the same layout and pools, and `info` recomputed.
    pub fn prefix(&self, n: usize) -> Tape;
    /// Whether slot `s` is active (all elements of a slot share one activity).
    pub fn slot_active(&self, s: Slot) -> bool;
    /// Zero the adjoint entries the reverse reads: the active ranges when `fast_kernels`, else
    /// the whole buffer (the reference path is unchanged).
    pub fn zero_active_adj(&self, adj: &mut [f64]);
    /// Every instruction index whose `fast_ok` is false (for tests).
    pub fn slow_instrs(&self) -> Vec<usize>;
}
```

`TapeBuilder::finish` computes `info` and sets `fast_kernels = true`; `into_lowered` then sets it
from `TapeOptions`. Unit tests flip it with `tape.fast_kernels = false`.

### 4.5 Borrow helpers (`tape/slices.rs`, new)

```rust
/// `(operands, out)`: everything below `out.off` read-only, and the output slice.
pub(crate) fn split_out<S>(ws: &mut [S], out: Slot) -> (&[S], &mut [S]);

/// Read-only access to every slot outside one read-write hole.
pub(crate) struct Ro<'a, S> { /* the pieces below and above the hole */ }
impl<'a, S> Ro<'a, S> {
    /// The elements of `s` (which must not overlap the hole).
    pub(crate) fn get(&self, s: Slot) -> &'a [S];
}

/// `(ro, rw, out)` for an instruction with a read-write slot and, optionally, an output slot
/// above it (`FlowAccum`: `rw = dy`, `out = mass`; `ScatterAdd`: `out = None`).
pub(crate) fn split_rw<S>(ws: &mut [S], rw: Slot, out: Option<Slot>) -> (Ro<'_, S>, &mut [S], &mut [S]);

/// An operand over `n` elements: the whole slot, or one broadcast value (a length-1 slot when
/// `n > 1`).
#[derive(Clone, Copy)]
pub(crate) enum Arg<'a, S> { Full(&'a [S]), Splat(S) }
pub(crate) fn arg<'a, S: Copy>(src: &'a [S], s: Slot, n: usize) -> Arg<'a, S>; // src is indexed by absolute offset
pub(crate) fn arg_ro<'a, S: Copy>(src: &Ro<'a, S>, s: Slot, n: usize) -> Arg<'a, S>;

/// Whether two slots overlap without being equal (the fast reverse falls back then).
pub(crate) fn partial_overlap(a: Slot, b: Slot) -> bool;
```

Plus unit tests for each helper in the same file.

---

## 5. New instructions (`tape/instr.rs`)

Operand layout and semantics. The reference implementations (`tape/reference.rs`) are written in
the style of today's interpreter. The "exact equivalence" lines are what the unit tests assert.

### 5.1 `FlowAccum`

```rust
/// One flow's mass and its `dy` updates (perf Phase A). With `c[e] = gather ? rate[e] * y[gather[e]] : rate[e]`:
/// `mass[e] = weight ? c[e] * weight[e] : c[e]`; then, for every `e` in order, `dy[minus[e]] -= mass[e]`
/// (if `minus`); then, for every `e` in order, `dy[plus[e]] += mass[e]` (if `plus`).
/// `rate` and `weight` have length E or 1 (broadcast). `weight: None` means all ones.
FlowAccum {
    rate: Slot,
    gather: Option<IdxId>,
    y: Slot,
    weight: Option<Slot>,
    minus: Option<IdxId>,
    plus: Option<IdxId>,
    dy: Slot,
    mass: Slot,
}
```

- Forward (reference): exactly today's `FlowMass` loop (with the multiply skipped when
  `weight` is `None`), then today's `ScatterAdd { neg: true }` loop over `minus`, then
  `ScatterAdd { neg: false }` over `plus`: `dy[j] = dy[j] - mass[e]` and `dy[j] += mass[e]`.
- Reverse (reference), in this order:
  1. if `plus`: for each `e` in order, `adj[mass[e]] += adj[dy[plus[e]]]`;
  2. if `minus`: for each `e` in order, `adj[mass[e]] += -adj[dy[minus[e]]]`;
  3. today's `FlowMass` reverse with `v = adj[mass]`, where `g = v * w` becomes `g = v` when
     `weight` is `None`, and the `weight` adjoint is skipped.
- **Exact equivalence:** for `weight = Some(w)`, `FlowAccum` equals `FlowMass { weight: w }` then
  `ScatterAdd(minus, neg)` then `ScatterAdd(plus)`, forward and reverse (adjoints at active
  slots), mass and `dy` included. For `weight = None`, it equals the same sequence with an all-ones
  constant weight (`c * 1.0 == c`, `v * 1.0 == v`).

### 5.2 `MatVecT`

```rust
/// `out[i] = Σ_j m[i,j] · x[j]` (j ascending, starting from 0, exactly as `MatVec`), computed as
/// column sweeps over `mt`, the transpose of `m` (`mt[j*k + i] == m[i*k + j]`). The reverse reads
/// `m` and gives `mt` no adjoint.
MatVecT { m: Slot, mt: Slot, x: Slot, k: u32, out: Slot }
```

- Forward (reference): `out[i] = 0`; for `j` ascending: for each `i`, `out[i] += mt[j*k+i] * x[j]`.
  Per `i` this is `((0 + m[i,0] x[0]) + m[i,1] x[1]) + …`, today's `MatVec` order.
- Reverse (reference): today's `MatVec` reverse (reads `m`, writes `m̄` and `x̄`).
- **Exact equivalence:** `MatVecT { m, mt: transpose(m) }` equals `MatVec { m }`, forward and
  reverse, when `mt` holds the transpose.

### 5.3 `Transpose`

```rust
/// `out[j*k + i] = m[i*k + j]` (k x k, row-major in and out).
Transpose { m: Slot, k: u32, out: Slot }
```

Reverse: `adj[m[i*k+j]] += adj[out[j*k+i]]`, for `i` then `j` ascending. One contribution per
element, so order doesn't matter.

### 5.4 Profile

`profile::kind_name` adds `"FlowAccum"`, `"MatVecT"` and `"Transpose"`.

---

## 6. Fast forward kernels (card A2, `tape/forward.rs`)

```rust
impl Tape {
    /// Run the tape forward (fast or reference per `fast_kernels`).
    pub fn forward<S: Scalar>(&self, ws: &mut [S]);
    fn forward_one_fast<S: Scalar>(&self, i: usize, ins: &Instr, ws: &mut [S]);
}
```

`forward_one_fast` runs the reference arm when `!self.info.fast_ok[i]` or the instruction has no
fast arm. Fast arms, with `n` the output length and `Arg` operands from section 4.5:

| Instr | Fast arm |
|---|---|
| `Unary` | `match op` outside; `out[i] = apply_unary(OP, x[i])` over `zip` |
| `Binary` | `match op` outside (`Add`, `Sub`, `Mul` with the operators; others call `apply_binary(OP, ..)`), then `match (a, b)` on `Full`/`Splat` (4 loops; `(Splat, Splat)` writes one element) |
| `Copy` | `out.copy_from_slice(src)` |
| `Stack` | `copy_from_slice` per part |
| `Zero` | `out.fill(S::cst(0.0))` |
| `Gather` | runs: per run, `out[k0..k0+len].copy_from_slice(&x[j0..j0+len])`; else the indexed loop over slices |
| `GatherSum`, `Sum`, `Mean` | the same sequential sum over slices (no reordering); `Mean` divides with `sdiv` as today |
| `SegmentSum` | `x` `Full` and code runs present: `out.fill(0)`, then per run `out[j0..][..len] += x[k0..][..len]` (zip). Otherwise the reference arm |
| `ScatterAdd` | `split_rw(ws, dy, None)`. Runs: per run, `dy[j0..][..len]` `-=` or `+=` `vals[k0..][..len]` (`vals` `Full`) or the splat value; written as `d = d - v` and `d += v`. Else the indexed loop |
| `MaskSelect` | `out[e] = if mask[e] { new_e } else { prev_e }` over `zip` with `Arg`s |
| `MaskedScale` | `out[c] = if mask[c] { x[c] * s } else { x[c] }` |
| `Where` | `out[i] = if c_i.re() != 0.0 { a_i } else { b_i }` |
| `FlowMass` | as `FlowAccum` steps 1-2 below, with `weight` always present |
| `FlowAccum` | `split_rw(ws, dy, Some(mass))`. (1) `c`: with `gather` and runs, per run `mass[k0..][..len] = rate_e * y[j0..][..len]` (rate `Full`: `rate[k0..][..len]`; `Splat`: the value); with `gather` and no runs, the indexed loop; without `gather`, `mass` = rate (copy or fill). (2) if `weight`: `mass[e] = mass[e] * w_e`. (3) if `minus`: scatter-subtract as `ScatterAdd`. (4) if `plus`: scatter-add |
| `MatVec` | row dot products over slices, same order (`s = 0; s += m[i,j] * x[j]`) |
| `MatVecT` | `out.fill(0)`; for `j` in `0..k`: `let xj = x[j]`; zip `out` with `mt[j*k..(j+1)*k]`: `*o += *c * xj` |
| `Transpose` | double loop over slices |

All other instructions (`CmpMask`, `MaskAnd`, `MaskOr`, `MaskNot`, `Call`, `PairGather`,
`Interp`, `TableInterp`, `Lookup`, `KnotDerivs`, `HermiteInterp`, `RowNormalize`, `DynSplit`,
`InitY0`) run their reference arm (section 9).

`FlowAccum` step (1) then (2) is `(r * y) * w`, the reference's `c * w` with `c = r * y`.

In `crates/summer4-expr`, mark `#[inline]` on `kernels::{unary, binary, apply_unary,
apply_binary}` and on the `Scalar` methods of the `f64` and `Dual64` impls (`cst`, `re`,
`chain1`, `chain2`). That lets the compiler fold the op `match` per arm and drop the unused
partials in the `f64` forward (for example `1/b` and `-a/b²` of a `Div`). Values are unchanged.

---

## 7. Fast reverse kernels (card A3, `tape/reverse.rs`, `prepared.rs`)

```rust
impl Tape {
    /// Run the reverse sweep (fast or reference per `fast_kernels`).
    pub fn reverse(&self, ws: &[f64], adj: &mut [f64]);
    fn reverse_one_fast(&self, i: usize, ins: &Instr, ws: &[f64], adj: &mut [f64]);
}
```

Rules for the fast reverse:
1. Skip instruction `i` when `!self.info.instr_active[i]`.
2. Run the reference arm when `!self.info.fast_ok[i]`, when any two operand slots partially
   overlap (`partial_overlap`), or when the instruction has no fast arm.
3. Borrow: `let (adj_lo, adj_hi) = adj.split_at_mut(out.off)`. The output adjoint `v` is
   `&adj_hi[..n]`; operand adjoints are in `adj_lo`; values come from `ws`. For `rw`
   instructions, use `split_rw` on `adj`.
4. **One operand per pass.** Accumulate into one operand's adjoint at a time (a loop over `i`
   per active operand), skipping inactive operands (`slot_active`). Each target then receives
   its contributions in the reference's order. When two operands are the same slot (`x * x`), the
   passes run in the reference's operand order (`a` then `b`), which keeps each element's
   sequence `(adj + v·da) + v·db`.
5. **Broadcast operand.** A `Splat` operand's adjoint is a sequential sum in element order:
   `let mut s = adj[b0]; for i { s += v[i] * db_i }; adj[b0] = s;` (exactly the reference's
   repeated `adj[b0] += …`).
6. Masked accumulation adds `-0.0` for skipped lanes or skips them (section 2), never `+0.0`.

Fast arms:

| Instr | Passes |
|---|---|
| `Unary` | `x̄[i] += v[i] * unary(OP, x[i]).1` |
| `Binary` | pass `a` (if active): `ā[i] += v[i] * binary(OP, a_i, b_i).1`; pass `b`: `b̄[i] += v[i] * binary(OP, a_i, b_i).2`; `Full` or rule 5 for `Splat`. `match op` outside the loops |
| `Copy`, `Stack` | `src̄[i] += v[i]` |
| `Gather` | runs: per run, `x̄[j0..][..len] += v[k0..][..len]`; else indexed |
| `GatherSum` | `x̄[idx[k]] += v0` (no reduction) |
| `Sum`, `Mean` | `x̄[i] += v0` (`Mean`: `v0 = adj_out / n` as today) |
| `SegmentSum` | `x` `Full` with code runs: per run, `x̄[k0..][..len] += v[j0..][..len]`; else the reference arm |
| `ScatterAdd` | `vals` `Full` with runs: per run, `vals̄[k0..][..len] += ±dȳ[j0..][..len]` (as `+= -d` for `neg`); `vals` `Splat`: rule 5 over `k`; else indexed |
| `MaskSelect` | pass `new`: `new̄[e] += if mask[e] { v[e] } else { -0.0 }` (`Full`) or rule 5 over the masked `e`; pass `prev` with `!mask[e]` |
| `MaskedScale` | pass `x`: `x̄[c] += if mask[c] { v[c] * s } else { v[c] }`; pass `s`: rule 5 over masked `c` with `v[c] * x[c]` |
| `Where` | pass `a`: `ā[i] += if c_i != 0 { v[i] } else { -0.0 }`; pass `b` with `c_i == 0`; `Splat` by rule 5 |
| `FlowMass`, `FlowAccum` | (`FlowAccum` first:) borrow `adj` with `split_rw(adj, dy, Some(mass))` and build `v` in the mass adjoint, reading `dy`'s adjoint from the `rw` slice: if `plus`, `adj_mass[e] += adj_dy[plus[e]]` (runs or indexed); then if `minus`, `adj_mass[e] += -adj_dy[minus[e]]`. Then, with `g[e] = weight ? v[e] * w_e : v[e]` computed on the fly, after re-borrowing with `adj.split_at_mut(mass.off)` (operand adjoints below, `v` above): pass `rate`: `ratē[e] += gather ? g[e] * y[gather[e]] : g[e]` (`Splat` by rule 5); pass `y` (with `gather`): `ȳ[gather[e]] += g[e] * r_e` (runs or indexed); pass `weight` (if `Some` and active): `w̄_e += v[e] * c[e]`, `c` recomputed exactly as in the forward |
| `MatVec`, `MatVecT` | pass `m` (if active; reads `m` row-major): for `i`: zip `m̄[i*k..][..k]` with `x`: `+= v_i * x[j]`; pass `x`: for `i` ascending: zip `x̄` with `m[i*k..][..k]`: `x̄[j] += m[i*k+j] * v_i` |
| `Transpose` | `m̄[i*k+j] += v[j*k+i]` |

All other instructions run their reference arm.

In `prepared.rs`, `rhs_vjp` and `save_vjp` replace `ws.adj.fill(0.0)` with
`<tape>.zero_active_adj(&mut ws.adj)` (the step tape in `rhs_vjp`, the save tape in `save_vjp`).
The seeds are written after zeroing, as today. A seed written into an inactive slot (a constant
save request) lands on stale memory that nothing reads, so it is harmless.

---

## 8. Lowering (card A4, `lower.rs`, `lower_epi.rs`)

### 8.1 Fused flows (`TapeOptions::fuse_flows`)

In `Lowerer::walk`, when `self.opts.fuse_flows`:

1. Before the flow loop: `let dy = self.step.zero(am.pmap.size());`.
2. Per flow, compute `rate` and the weight exactly as today, except:
   - `weight = None` when the flow has no dynamic split and `fe.weight.iter().all(|w| *w == 1.0)`
     (no constant slot is made then); otherwise `Some(static_w or the DynSplit output)`;
   - `gather` = today's `src` (`None` for entry and absolute flows);
   - `minus` = `Some(idx_pool(src rows))` for transition and exit flows with source rows, the
     same condition as today's negative `ScatterAdd` (absolute transitions keep their `minus`);
   - `plus` = `Some(idx_pool(dest rows))` for transition and entry flows with destination rows.
3. `let mass = self.step.flow_accum(rate, gather, y, weight, minus, plus, dy, e);`, then
   `self.mass.push(mass)`.
4. After the loop: `self.dy = dy`. Skip today's zero and scatter block.

```rust
/// `FlowAccum` (never interned: each flow updates `dy` once).
pub(crate) fn flow_accum(&mut self, rate: Slot, gather: Option<IdxId>, y: Slot, weight: Option<Slot>,
    minus: Option<IdxId>, plus: Option<IdxId>, dy: Slot, n: usize) -> Slot;
```

Why the result is exact: no instruction reads `dy` except these updates, so `dy` receives the same
additions in the same order (flow by flow in topological order, source before destination). The
mass slots are still written, so `FlowRef`s, saves and captures read the same values.

When `fuse_flows` is off, the walk is unchanged.

### 8.2 Identity gathers (`TapeOptions::elide_identity_gather`)

In `Lowerer::align`:
- `Kind::Grouped` branch: after building `ids`, if `ids.len() == x.n()` and `ids[i] == i` for all
  `i`, return `Ok(x)` without emitting the `Gather`;
- `Kind::PerCompartment` and `Kind::Array([n])` branches: if `gather.len() == n` and
  `gather[i] == i` for all `i`, return `Ok(x)`.

P9: the infection rate's `Gather` of the 16 grouped FoI values by the S rows' age codes is the
identity.

### 8.3 `MatVecT` (`TapeOptions::matvec_transpose`)

In the mixing block of `lower_foi`, choose the matrix and its transpose:

| Source | `m` (row-major, as today) | `mt` |
|---|---|---|
| `MixingSource::Static(a)` | `step.tb.constant(&a.data)` | `step.tb.constant(&transpose(&a.data, k))` |
| `Expr`, `MixingNormalize::None`, literal (`v.konst`) | `step_slot(&v)` | constant transpose of the literal |
| `Expr`, `None`, run stage | `step_slot(&v)` (its `H` entry) | `self.hoist(self.run.transpose(self.run_slot(&v), k))` |
| `Expr`, `MixingNormalize::Rows`, or step stage | as today | none: emit `MatVec` |

Then emit `self.step.mat_vec_t(m, mt, shed, k)` when `mt` is present, else `mat_vec` as today. The
reciprocity check keeps `m`.

```rust
/// `t[j*k + i] = m[i*k + j]`.
fn transpose(m: &[f64], k: usize) -> Vec<f64>;
impl Em {
    pub(super) fn transpose(&mut self, m: Slot, k: usize) -> Slot;               // interned
    pub(super) fn mat_vec_t(&mut self, m: Slot, mt: Slot, x: Slot, k: usize) -> Slot; // interned
}
```

CSE keys follow the existing pattern (`vec![<opcode>, k as u64]` plus `key_slot` of each slot).
Use opcode numbers not already used in `lower.rs` or `lower_epi.rs` (grep for `vec![`).

The run-stage case adds `k²` entries to `H`. `MatVecT`'s reverse writes nothing to `mt`, so their
`H` cotangents are zero, and the gradient reaches `p` through `m`'s entry, as today.

The interpolation instructions (`Interp`, `TableInterp`, `HermiteInterp`, `KnotDerivs`) and their
operand layouts are not touched (see section 12).

---

## 9. What stays scalar

- `Interp`, `TableInterp`, `HermiteInterp`, `KnotDerivs`, `Lookup`: per-call scalar work over the
  knots; operand layouts unchanged (S-J coordination).
- `Call` (registry functions), `DynSplit`, `InitY0` (run tape), `RowNormalize` (moves to the run
  tape in Phase B2), `PairGather`, and the mask instructions.
- Sequential reductions (`Sum`, `Mean`, `GatherSum`, `MatVec` row dots without a transpose, and
  broadcast-operand adjoints): moved onto slices but not reordered, so they stay scalar chains.
- Index operations whose runs don't pay (`None` in the pools): indexed loops over slices.
- `Unary` with a transcendental op (no vector libm): a scalar loop over slices.

---

## 10. Tests

### 10.1 Unit tests (`summer4-model`, `--lib tape`)

In `tape/tests.rs` (card A1a), using `testkit`:
- `index_runs` and `code_runs`: empty, length below 8, one run, several runs, repeats (a repeat
  starts a new run), descending stretches (each element its own run, so `None`), negative codes
  skipped, and the `len / 4` threshold boundary.
- `analyse`: activity on a small tape (constant-only `Binary` inactive; mask instructions
  inactive; `dy` becomes active at its first active update); `fast_ok` false for a hand-built
  instruction whose operand lies above its output; `active_ranges` merging.
- `FlowAccum` (reference): exact equality with `FlowMass` + `ScatterAdd(neg)` + `ScatterAdd`
  (forward values; adjoints at active slots after seeding every active output). Cover:
  `gather` some or none; `weight` none, `E`, `1`; `minus` and `plus` each some or none; `rate` of
  length `E` or `1`; repeated source rows; also reverse against finite differences (central,
  h = 1e-6, rtol 1e-7, as X10-X12), against a `Dual64` forward, and the dot-product test (rtol
  1e-12).
- `MatVecT` and `Transpose` (reference): exact equality with `MatVec`; FD, dual and dot tests.

`testkit` gains:

```rust
/// Run `tape` with `fast_kernels` on and off from the same inputs and assert exact equality of
/// every workspace element (forward, `f64` and `Dual64` with a random tangent), then seed a random
/// adjoint on every active non-input slot and assert exact equality of the adjoint on every
/// active slot after `reverse`. Three input draws from `seed`.
pub fn assert_fast_matches_reference(tape: &Tape, ins: &[In], seed: u64);
```

Cards A2 and A3 call it on every hand-built tape in `tape/tests.rs` and `hermite_tests.rs` (from
their own test files, section 11), and add targeted tapes for the run paths: runs and indexed
paths, broadcast `vals`/`rate`/`weight`, `x * x` (same slot twice), a partial overlap (falls
back), `-0.0` inputs and NaN inputs.

`tests/tape_noalloc.rs` (A1a) adds `FlowAccum`, `MatVecT` and `Transpose` and runs `forward` and
`reverse` with `fast_kernels` both on and off under the counting allocator.

With the feature on, `profile` tests (A1a) check that a fast forward and reverse record one call
per instruction:
`scripts/laptop.sh test -p summer4-model --features tape-profile --lib profile`.

### 10.2 Kernel and lowering equivalence on every model (`crates/summer4-model/tests/tape_equiv.rs`, card A1b)

Corpus: `summer4_parity::plans::ladder_cases()` (P1, P2, P3, P5a, P5b, P5b_adjust,
P6_proportionate, P6_assortative, P7, P9_linear, P9_smooth, each with its full save plan), plus
`models::tb(false)`, `models::tb(true)`, `models::mixing_model(<a fixed reciprocal 3x3 matrix>)`
and `p9::p9(BetaShape::Linear, 4)` and `(…, 8)` with `SavePlan::everything()`. It needs no
`parity/refs`, so it always runs.

For each model, compile twice (`CompileOptions::default()` and with `tape:
TapeOptions::reference()`), then `plan_saves`. Parameters are a deterministic draw in
`[0.2, 0.8]` (xorshift, fixed seed) of `params().len()` values.
1. **Invariant:** `slow_instrs()` is empty for the run, step and save tapes of the default compile.
2. **Kernels:** the integration test can't reach the `#[cfg(test)]` `testkit`, so it does the
   same comparison through the public API. For each of those three tapes: clone the `Tape`, set
   `fast_kernels = false` on the clone, draw inputs with a local xorshift, and compare forward
   (`f64`, and `summer4_expr::scalar::Dual64` with a random tangent) on every workspace element,
   then reverse after seeding every active non-input slot (`Tape::slot_active`) on every active
   slot, exactly as `assert_fast_matches_reference` does. Inputs: `p` as drawn (run tape); `t` in `{0.0, 3.7, 14.0}` (14 is a P9 knot), `y = y0 · (1 + 0.1 u)`
   and `H` from the run tape (step and save tapes).
3. **Lowering:** at the same `p`, `t`, `y`, the default and reference models give exactly equal
   `rhs` (`dy`), `rhs_vjp` (`y_bar` and, through `run_vjp`, the `p` gradient), `save` and
   `save_vjp` (`y_bar` and `p` gradient), and `y0`.

### 10.3 End to end at L3-L5 (`crates/summer4-outputs/tests/tape_equiv_e2e.rs`, card A1b)

For every exported case (skips when `parity/refs` is absent), default against
`TapeOptions::reference()`, exact equality of:
- **L3:** every raw save of every export run (`SavedModel::run` at the export's settings, as
  `equiv_l3.rs` does), and the step record: `RunTape::solve_tape().step_times()`,
  `RunTape::solve_tape().accepted_steps()` and the solution's `stats` (`RunTape::solution().stats`).
  Identical RHS values must give identical steps;
- **L4:** every named output (as `parity_l4.rs`);
- **L5:** `log_likelihood` and `log_likelihood_and_grad` at every L5 point for P7, P9_linear and
  P9_smooth.

The loaders take options: `tests/common/mod.rs` gets `load_p7_with(opts: &CompileOptions)` (with
`load_p7()` calling it with the default), and `tests/common/p9.rs` gets
`load_with(case, opts: &CompileOptions)` (with `load` calling it).

### 10.4 Unchanged tests that must still pass (orchestrator's wide run)

On the default (fast) options:
- `summer4-model`: `--lib tape`, `gradients` (FD and dual), `parity_l0`, `parity_l1_y0`,
  `parity_l1l2`, `equiv_l3`, `save_tape`, `lowering`, `param_mixing`, the `port_*` suites,
  `tape_noalloc`;
- `summer4-outputs`: `parity_l4`, `parity_l5`, `p9_likelihood` (FD gradients), `vjp_p7`, and in
  release `inference_p7` and `inference_p9` (IS efficiency at least 0.99, mean shift at most 0.05
  sd);
- `summer4-py`: `test-py` (the Python layer's parity).

Because Phase A is exact, these pass unchanged; a failure means a bug, not a tolerance problem.

---

## 11. Cards

At most two cards build at once, each in its own worktree when their files are disjoint. Workers
don't commit; the orchestrator merges, runs the wide checks in its CI worktree and commits.

| Card | Files | Depends on | Runs with | ETA |
|---|---|---|---|---|
| **A0 baseline and perf harness** | `crates/summer4-model/tests/perf_p9.rs` (new), `docs/results/perf-baseline.md` (new) | none | A1a | build 10 min, bench 2-3 min (strict window permitting) |
| **A1a scaffolding** | `summer4-model`: `src/model.rs`, `src/lib.rs`, `src/lower.rs` (signature, `opts`, `into_lowered` only), `src/save.rs` (pass-through), `src/tape/{mod,plan,instr,profile,forward,reverse,testkit,tests}.rs`, new `src/tape/{reference,analysis,slices,fast_fwd_tests,fast_rev_tests}.rs`, `tests/tape_noalloc.rs`; every `CompileOptions` literal (incl. `crates/summer4-py/src/model.rs`) | none | A0 | 1 session |
| **A1b equivalence harness** | new `crates/summer4-model/tests/tape_equiv.rs`, new `crates/summer4-outputs/tests/tape_equiv_e2e.rs`, `crates/summer4-outputs/tests/common/{mod,p9}.rs` | A1a | A2 | half a session |
| **A2 fast forward** | `src/tape/forward.rs`, `src/tape/fast_fwd_tests.rs`, `crates/summer4-expr/src/{kernels,scalar}.rs` (`#[inline]` only) | A1a | A1b, then A3 or A4 | 1 session |
| **A3 fast reverse** | `src/tape/reverse.rs`, `src/tape/fast_rev_tests.rs`, `src/prepared.rs` | A1a | A4 | 1 session |
| **A4 lowering** | `src/lower.rs` (`walk`, `align`, `Em::flow_accum`), `src/lower_epi.rs` (mixing block of `lower_foi`, `Em::transpose`, `Em::mat_vec_t`), new `tests/lowering_fused.rs` | A1a | A3 | 1 session |
| **A5 measure and write up** | `tests/perf_p9.rs` (A/B), `crates/summer4-outputs/tests/p9_likelihood.rs` (`timing_p9` A/B), `crates/summer4-py/bench/bench_p9.py` (`--out`), `docs/results/perf-phase-a.md` (new) | A2, A3, A4 merged | none | build 15 min, benches 20-30 min |

Order: **wave 0** A0 with A1a; **wave 1** A1b with A2; **wave 2** A3 with A4; **wave 3** A5.
A4 depends only on A1a (the reference interpreter runs its instructions), so the orchestrator can
swap it with A2 or A3. A3's file set includes `prepared.rs`; nothing else in Phase A touches it.

Suggested implementers: Sonnet for A1a, A2, A3 and A4 (borrow splitting and exactness need
judgement); A0, A1b and A5 are mostly test and harness work, which Sonnet or a well-briefed Haiku
can do.

### A0: baseline and perf harness

- `perf_p9.rs`, all tests `#[ignore]`, printing parseable lines (`PERF <key> <values…>`):
  - `p9_scaling`: for `(Linear, 4)`, `(Linear, 8)`, `(Linear, 16)`, `(Smooth, 16)`:
    - build `summer4_parity::p9::p9(shape, n_age)`; compile; `plan_saves` with compartments and
      `flow_mass("onset")`;
    - parameters and `RunSpec` from the P9 export's first run (`run_params`, `tsit5_run`, as
      `equiv_l3.rs` does for P9; skip with a message without `parity/refs`). The names are the
      same at every `n_age`. Daily saves 0..=210;
    - time 3 warm-ups, then 30 calls of `prepare` + `run_with_tape` + `vjp` with all-ones save
      cotangents; print the median and min ms;
    - print the solver statistics (RHS evals, accepted, rejected) and the derived sweep counts:
      forward = RHS evals + 14 x accepted + 2 x saves; reverse = 7 x accepted + saves.
  - `p9_rhs`: for the same models, 3 warm-ups then 2000 calls each of `rhs` and `rhs_vjp`
    (`OdeSystem`/`OdeVjp` on `Prepared`) at `t = 50` and `y = y0`; median ns per call. Print
    `tape_share = (fwd_ns x forward + vjp_ns x reverse) / grad_ns` (approximate: a save
    evaluation is counted as one RHS).
  - The slope of log median gradient ms against log states over n_age 4, 8, 16.
- Run: build, warm, bench (perf-track section 3.2). Write `docs/results/perf-baseline.md` with
  the numbers, the devq exit status, and whether the strict window was clean.
- Narrow checks: `scripts/laptop.sh test -p summer4-model --test perf_p9 -- --ignored --list`
  (compiles and lists) plus `quick`.

### A1a: scaffolding

Implements sections 3, 4 and 5 (reference semantics) and 10.1's A1a tests:
1. `TapeOptions` and plumbing (section 3). `Lowerer` reads `opts.fast_kernels` in
   `into_lowered`. Lowering otherwise unchanged.
2. Move today's `forward_one` and `reverse_one` bodies, and `dyn_raw`, **verbatim** into
   `tape/reference.rs` as `forward_one_ref` and `reverse_one_ref`, plus
   `pub fn forward_reference<S: Scalar>(&self, ws: &mut [S])` and
   `pub fn reverse_reference(&self, ws: &[f64], adj: &mut [f64])` (both wrap each instruction in
   `profile::timed` under the feature). Add the arms for `FlowAccum`, `MatVecT` and `Transpose`
   (section 5). `sdiv`, `cmp` and `lookup_row` stay in `forward.rs`.
3. `forward.rs` and `reverse.rs` keep `Tape::forward` and `Tape::reverse`, which dispatch on
   `fast_kernels`. `forward_one_fast` and `reverse_one_fast` exist and call the reference arm for
   everything (A2 and A3 fill them). The fast reverse loop doesn't skip yet (A3 adds that).
4. `Run`, `index_runs`, `code_runs`, `Pools` fields and accessors; `Instr` operand tables;
   `analysis.rs`; `Tape` fields and methods (`prefix`, `slot_active`, `zero_active_adj`,
   `slow_instrs`); `slices.rs` with its tests.
5. `profile.rs` names; `mod.rs` declares the new modules (`fast_fwd_tests` and `fast_rev_tests`
   as empty `#[cfg(test)]` files with a module doc, so A2 and A3 don't both edit `mod.rs`) and
   exports `Run` and `TapeInfo`.
6. Tests: 10.1's A1a items, and `tape_noalloc.rs`.
- Narrow checks: `scripts/laptop.sh test -p summer4-model --lib tape`,
  `… --features tape-profile --lib profile`, `… --test tape_noalloc`, `… --test lowering`,
  `quick`.
- Acceptance: all existing `--lib tape` tests pass unchanged (they now run through the dispatch);
  new tests pass.

### A1b: equivalence harness

Sections 10.2 and 10.3. At this point everything is trivially exact (the fast arms delegate to the
reference and the lowering hasn't changed). The harness is what A2 to A4 are judged by.
- Narrow checks: `scripts/laptop.sh test -p summer4-model --release --test tape_equiv`,
  `scripts/laptop.sh test -p summer4-outputs --release --test tape_equiv_e2e`, `quick`.

### A2: fast forward

Section 6, plus tests in `fast_fwd_tests.rs`: `assert_fast_matches_reference` on every hand-built
tape of `tests.rs` and `hermite_tests.rs` (call their builders; move a builder into `testkit.rs`
only where it is private to `tests.rs`, without changing it), and the targeted run-path tapes of
10.1.
- Narrow checks: `--lib tape`, `--test tape_equiv` (release), `--test tape_noalloc`, `quick`.
- Acceptance: exact everywhere. No allocation. Optionally, confirm vectorisation with
  `RUSTFLAGS="--emit=asm"` on a release build and look for `fmul.2d`/`fadd.2d` (aarch64) or
  `mulpd` (x86-64) in `forward_one_fast`; report, don't assert.

### A3: fast reverse

Section 7 (rules and arms) and the `prepared.rs` change, plus tests in `fast_rev_tests.rs` as in
A2 for the reverse.
- Narrow checks: `--lib tape`, `--test tape_equiv` (release), `--test gradients`,
  `--test tape_noalloc`, `quick`.
- Acceptance: exact adjoints at every active slot; `rhs_vjp` and `save_vjp` exact against the
  reference options (from `tape_equiv` part 3).

### A4: lowering

Section 8, plus `tests/lowering_fused.rs`:
- For P9_linear, the step tape of the default compile has 4 `FlowAccum`, 0 `FlowMass`,
  0 `ScatterAdd`, 1 `MatVecT`, no `Gather` from the infection rate, and 18 instructions; the
  reference compile has 27.
- For `mixing_model` with a run-stage (parameter) matrix: `MatVecT` present, and the run tape has
  a `Transpose`; the `p` gradient against FD.
- For a model with an absolute transition, an entry flow and an exit flow (from the `port_flows`
  fixtures): `FlowAccum` operands as section 8.1 says.
- Narrow checks: `--test lowering_fused`, `--test lowering`, `--test tape_equiv` (release),
  `--test save_tape`, `--test param_mixing`, `quick`.
- Acceptance: exact against the reference options on the whole `tape_equiv` corpus.

### A5: measure and write up

- `perf_p9.rs`: every timing twice, default and `TapeOptions::reference()`, interleaved
  (reference, default, reference, default, 15 calls each) so drift cancels. Print the ratio.
- `timing_p9`: the same A/B through `Problem` (use `p9::load_with`).
- `bench_p9.py`: an `--out PATH` option (default unchanged).
- Run the protocol (perf-track section 3.2), the profile, and `bench-p9` with
  `--out crates/summer4-py/bench/results-p9-phase-a.json`.
- Write `docs/results/perf-phase-a.md`: the perf-track section 3.3 tables; the targets of section
  5 met or missed; the run statistics of the P9 index arrays; and what Phase B's full spec should
  take from the numbers.

---

## 12. Coordination with S-J (jump times)

S-J changes `crates/summer4-solve` (the controller), collects breakpoints from interpolation
knots, and adds run options. Phase A:
- doesn't touch `crates/summer4-solve`, `run.rs`, `diagnostics.rs` or `tape/{interp,hermite}.rs`;
- doesn't change the `Interp`, `TableInterp`, `HermiteInterp`, `KnotDerivs` or `Lookup` variants,
  their operand layouts or their lowering (`Em::interp`, `table_interp`, `hermite_interp`,
  `knot_derivs`, `lower_interp`, `lower_hermite`);
- edits `lower_epi.rs` only in the mixing block of `lower_foi` and in two new `Em` methods;
- edits `lower.rs` in `lower_model`'s signature, `Lowerer::{new, walk, align}`,
  `Walked::into_lowered` and a new `Em::flow_accum`;
- changes `CompileOptions` (a new field), not `RunSpec`.

If S-J needs breakpoints from the tape (for example by scanning `Interp` operands), it reads the
same variants with the same fields. Phase B1 and B4 do touch `summer4-solve` and wait for S-J.
