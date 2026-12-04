# Spec: performance Phase C, cheaper instructions (exact)

Status: implementation spec, 2026-12-05. Plan: [perf-track.md](perf-track.md) section 7.
Measurements it builds on: [perf-phase-a.md (results)](../results/perf-phase-a.md),
[perf-phase-b.md (results)](../results/perf-phase-b.md), and a `tape-profile` ranking run made for
this spec (section 1.1). Numerics: perf-track section 4 (default exact against the reference;
anything else opt-in, D-perf-2) within decision 0005.

"Exact" means what the equivalence harness checks: `a.to_bits() == b.to_bits()`, or both NaN
(`same_bits` in `tests/tape_equiv.rs` and `tests/tape_equiv_e2e.rs`). Every Phase C default meets
it. Card ids are new: the plan's outline C1 to C6 maps onto this spec as section 1.2 says.

---

## 1. What Phase C changes

| Item | What | Default | Switch | Expected, P9-linear 64 states (from 1.167 ms) |
|---|---|---|---|---|
| **C1** activity index | `Tape::slot_active` in O(1) from prefix counts of the activity array, instead of scanning every element of the slot on each reverse call | on, exact | `TapeOptions::activity_index` | 4-6% (about 55 ns per reverse sweep) |
| **C2** multiply chains | A run of `Binary(Mul)` instructions, each optionally followed by its `MaskSelect` (a flow's scale and `Multiply` adjustments, and the `shedding x contact` product before them), becomes one `MulChain` instruction with one loop per factor. Exact, including the reference's zero contributions on unmasked lanes: this is D-perf-7's "exact fusion of parameter adjustment factors" | on, exact | `TapeOptions::fuse_mul_chains` | 3-5%; step tape 16 to 13 instructions |
| **C3** register-blocked `MatVecT` | For a mixing side `k` of 2 to 16, the forward column sweeps and the reverse row sweeps accumulate in a `[S; K]` array (const generic `K`), so the accumulator stays in registers | on, exact | `TapeOptions::matvec_blocked` | 2-4% |
| **C4** measure | Six interleaved arms, keep-or-revert call per item, results doc | | | |

Together: P9-linear 64 states from 1.167 ms (B5, strict) to about 1.00-1.06 ms (9-15%), every
result bitwise equal to the reference (`TapeOptions::reference()`), identical step sequences,
identical inference. C1 and C3 grow with `k^2` (the mixing side), so they matter more at 64 states
than at 16; C2 saves about the same nanoseconds at every size, so it matters more at 16 states.

| Cell (B5 default ms) | C1 | C2 | C3 | Phase C, estimate |
|---|---:|---:|---:|---:|
| P7 (0.045) | 0 (tiny-tape fallback) | 0 (not run on tiny tapes) | 0 (no mixing) | 1.00 |
| linear 16 states (0.576) | about 1% | 6-9% | about 1% | 8-11% |
| linear 32 (0.681) | 2-3% | 5-8% | 1-2% | 8-13% |
| linear 64 (1.167) | 4-6% | 3-5% | 2-4% | 9-15% |
| smooth 64 (1.066) | 4-6% | 3-5% | 2-4% | 9-15% |

No order-changing rewrite clears the bar at P9 (section 7); Phase C ships none, and section 7.2
fixes the acceptance protocol for when a model brings one back (D-perf-9).

### 1.1 Where the time goes now (from the code and the measurements)

**Shares.** B5 (strict) gives the default P9-linear 64-state gradient as 1.167 ms with a tape share
of about 0.78. B5's `p9_rhs` (indicative) gives 252 ns per forward sweep (`rhs`) and 369 ns per
reverse sweep (`rhs_vjp_after_rhs`), over 2058 + 211 = 2269 forward and 1058 reverse sweeps per
gradient (B5's sweep formulas; the profile's `Interp` counts confirm them). The step tape is 16
instructions:

```
Zero(dy) | SegmentSum(I) SegmentSum(N) Div MatVecT | Interp Unary(exp) Mul(beta0 x exp)
| Mul(shed x beta) Mul(x susc_young) MaskSelect(young) Mul(x SUSC_OLD factor) | FlowAccum x 4
```

(`lower.rs` `walk` emits the fused `dy` `Zero` first; `lower_epi.rs` `lower_foi` emits the segment
sums, the division and `MatVecT`, then lowers `contact_rate` (the beta chain) and multiplies;
`apply_adjustments` emits the young-band `Mul` + `MaskSelect` and B2's constant-factor `Mul`.)

**Profile.** `scripts/laptop.sh test --release -p summer4-model --features tape-profile --test
perf_p9 p9_scaling -- --ignored --nocapture`, run for this spec on 2026-12-05 (a build, not a
bench; the laptop did not answer, so `laptop.sh` ran it through the session machine's devq queue).
Absolute times are inflated by the timers; use ratios and per-call differences. P9-linear 64
states, per gradient, default arm:

| Kind | fwd calls | fwd ns/call | rev calls | rev ns/call | share of profiled instruction time |
|---|---:|---:|---:|---:|---:|
| `FlowAccum` | 8232 | 36.7 | 4232 | 42.6 | 34.6% |
| `Binary.Mul` | 8247 | 19.1 | 4247 | 21.6 | 17.9% |
| `MatVecT` | 2058 | 60.5 | 1058 | 106.3 | 17.0% |
| `SegmentSum` | 4116 | 21.3 | 2116 | 19.1 | 9.2% |
| `Interp` | 2058 | 18.7 | 1058 | 25.1 | 4.7% |
| `Binary.Div` | 2058 | 18.1 | 1058 | 23.1 | 4.5% |
| `MaskSelect` | 2058 | 18.1 | 1058 | 22.6 | 4.4% |
| `Unary` | 2058 | 17.6 | 1058 | 18.1 | 4.0% |
| `Zero` | 2058 | 17.9 | 1058 | 15.3 | 3.8% |

`Zero`'s reverse does nothing (it is never active; the fast reverse returns at the
`instr_active` check), so about 15 ns per call is the profiler's own floor; the forward floor is
about 11 ns (the 16 profiled forward costs sum to 417 ns against 252 ns unprofiled). Net of the
floors, one forward sweep is roughly: `FlowAccum` 4 x 26 ns (41%), `MatVecT` 50 ns (20%), `Mul`
4 x 8 ns, `SegmentSum` 2 x 10 ns, the five small kinds about 7 ns each; one reverse sweep:
`FlowAccum` 4 x 28 ns, `MatVecT` 91 ns, `Mul` 4 x 7 ns, the rest 3-10 ns each, plus about 100 ns
outside the instructions (`zero_active_adj` over 386 active elements in 7 ranges, the `dy` seed
copy, the `y_bar`/`h_bar` accumulation).

**Finding 1 (C1): the reverse pays an O(len) activity scan per operand.** `Tape::slot_active`
(`tape/plan.rs`) is `self.info.slot_active[s.range()].iter().any(|a| *a)`, and the fast reverse
calls it for every operand of every instruction (`act` in `reverse_one_fast`, and
`flow_operand_passes` for rate, `y` and weight). An active slot returns at its first element; an
**inactive** slot is scanned to the end. Per P9-64 reverse sweep the inactive operands are the
static mixing matrix `m` of `MatVecT` (256 elements), the ageing flow's constant rate (60, B2's
folded constant), the `SUSC_OLD` factor (16) and two length-1 rates: about 330 elements. The
profile shows it: `MatVecT` reverse/forward per call is 1.03 at `k = 4`, 1.62 at `k = 8` and 1.76
at `k = 16`, although the reverse's arithmetic (one `x` pass; `m` is inactive) equals the
forward's. The excess, about 46 ns at `k = 16`, grows like `k^2` at about 0.17 ns per scanned
element. Estimate: 55-60 ns per reverse sweep at 64 states, 1058 sweeps, about 60 us, **4-6%** of
the gradient (about 2.5% at 32 states, 1% at 16).

**Finding 2 (C2): per-instruction setup, not arithmetic, is most of a short elementwise
instruction.** B5's ablation: B2 removed two forward instruction executions (a 60-element `Mul`, a
16-element `MaskSelect`) and one reverse (`MaskSelect`) per sweep and gained 20-25 us per gradient
at every size, about 4 ns per removed forward execution and 4-7 ns per removed reverse. At 16
states (`p9_rhs`: 128 ns forward, 181 ns reverse for the same 16 instructions with almost no
work) the setup is about 5 ns forward and 7 ns reverse per instruction. The chain
`Mul(shed, beta) -> Mul(., susc_young) -> MaskSelect -> Mul(., factor)` costs about 31 ns forward
and 27 ns reverse; one `MulChain` with one loop per factor should cost about 14 and 15: about
17 ns per forward and 12 ns per reverse sweep, **3-5%** at 64 states (about 50 us), 6-9% at 16
states.

**Finding 3 (C3): `MatVecT` runs its inner loops with a runtime trip count.** The forward
(`o.fill(0)`, then `o += mt_col * x_j` for 16 columns) and the reverse `x` pass (`t += m_row * v_i`
for 16 rows) re-load and re-store the 16-element accumulator per column or row and pay the
vector-loop prologue each time. With `K` a compile-time constant the accumulator fits in 8 NEON
(or 8 SSE2) registers. Estimate 10-15 ns per forward and per reverse at `k = 16`: **2-4%**.

### 1.2 What the plan proposed that this spec drops or reshapes, and why

The bar: an item is dropped when its estimated gain at every P9 cell is below 2% of the gradient
and it is not cheap; an order-changing item additionally needs measured gains (D-perf-2).

| Plan item | Decision | Why |
|---|---|---|
| C1 superinstructions: a general `Fused { prog }` micro-program over 8-16-lane chunks with rematerialisation | **Reshaped** into C2 (`MulChain`, a fixed kernel for the one chain shape the lowering emits) | The memory traffic that fusion saves in XLA is nil here (P9's step workspace, 993 `f64`, sits in L1). What a fused instruction can save is the per-instruction setup (Finding 2), and a micro-program interpreter keeps most of it per op (operand resolution, `match` on the op, loop prologue) and adds a register file that must be initialised. P9 has two elementwise runs: the `Mul`/`MaskSelect` chain (C2 takes it, with a dedicated kernel) and the scalar `exp -> Mul(beta0)` pair (one instruction saved, about 1.4%) |
| C2 CSE and algebraic identities (`x * 1`, all-true masks, double negation) | **Dropped** | P9's tapes have none (B2 already folds constants; `lowering_fold.rs` checks no all-constant `Unary`/`Binary` remains on the corpus). Zero gain at P9 |
| C3 multi-output fused reductions (I and N segment sums in one pass; weighted segment sum) | **Dropped** | The two `SegmentSum`s read the same `y` with different codes; merging them saves one instruction setup per sweep: about 2269 x 5 ns + 1058 x 4 ns = 16 us, 1.4%. P9 has no infectiousness weights, so the weighted form gains nothing |
| C4 buffer assignment: liveness-based slot reuse; "first adjoint write assigns" so the reverse needs no zeroing | **Dropped for Phase C; zeroing measured in C4** | Slot reuse: the workspace is 8 KB and in L1; nothing to gain. Assign-first adjoints need an "assign" variant of every reverse kernel, and must still produce `+0.0 + x` (not `x`) to stay bitwise exact for `-0.0`. What it would remove is `zero_active_adj` (386 elements, 7 ranges, per reverse sweep). Its cost is not resolved by any measurement so far: C4 times it (`zero_ns`, section 9.1) so a later phase can decide on a compact layout (constants first, one active range) if it exceeds 3% |
| C5 compartment layout permutation | **Dropped** (opt-in, section 7) | P9 is state-major: every flow's source and destination list is already one or a few contiguous runs (`idx_runs` present for every index array at or above 8 entries; `code_runs` 2/2). No target model with fragmented lists is measured. It changes the solver norm's summation order, so it would also need 0005 |
| C6 reassociated reductions | **Dropped** (opt-in, section 7) | The longest serial reductions per P9 sweep are 16 lanes (the broadcast adjoints of `beta` and `susc_young` in the reverse) and the solver's 64-element error norm per attempt: about 10-15 ns per reverse sweep plus 10 us per gradient, about 1-2%. Reassociating the norm also changes step control |
| D-perf-7 opt-in hoists: (a) parameter adjustment factors to the run tape (P9's `susc_young`), (b) run-stage flow-rate chains, (c) `RowNormalize` of a run-stage matrix | **Not implemented in Phase C** (D-perf-9) | (a): after C2 the young-band factor is one loop inside `MulChain`; hoisting it would save one more 16-lane loop per sweep, under 1%. (b): P9's only run-stage rate chain was the constant ageing `Mul`, which B2 folds exactly; zero. (c): P9's matrix is static with `MixingNormalize::None`; zero. All three change the parameter gradient's association, so each would need the full 0005 acceptance (section 7.2) for gains below 1% |
| (new) `Zero(dy)` merged into the first `FlowAccum` | **Dropped** | Not exact: the first flow would assign `-mass` where the reference computes `0.0 - mass` (`+0.0` vs `-0.0` for a zero mass), and elements no flow touches still need zeroing. About 7 ns per forward sweep anyway (1.4%) |
| (new) one loop for a `FlowAccum`'s `minus` and `plus` scatters | **Dropped** | Exact only when no compartment is both a source and a destination of the flow; the ageing chain is not such a flow. About 2-3 ns per call on three flows: under 2% |

### 1.3 Shapes on the P9 step tape after Phase C

| Phase B (16) | Phase C (13) |
|---|---|
| `Zero`, `SegmentSum` x 2, `Div`, `MatVecT`, `Interp`, `Unary(exp)`, `Mul(beta0 x exp)` | unchanged (`MatVecT` runs the blocked kernel) |
| `Mul(shed x beta)` (the `foi` capture), `Mul(x susc_young)`, `MaskSelect(young)`, `Mul(x SUSC_OLD factor)` | one `MulChain`: `x` = the `MatVecT` output, factors `[(beta, -), (susc_young, young), (factor, -)]`, `mids` = `[foi capture, young-adjusted rate]`, `out` = the infection rate |
| `FlowAccum` x 4 | unchanged |

---

## 2. Rules for every Phase C card

- **Same arithmetic, same order.** Every value is computed by the same operations, with the same
  operands, in the same order as the reference; every adjoint receives the same additions in the
  same order. Rust never contracts to FMA or reassociates, so a loop that keeps each element's
  sequence gives the same bits.
- **Generic kernels.** Forward kernels stay generic over `Scalar` (`f64` and `Dual64`); reverse
  kernels are `f64`, as today.
- **The reference stays verbatim.** `TapeOptions::reference()` turns every Phase C switch off;
  `tape/reference.rs`'s existing arms do not change (C2 adds an arm for the new instruction).
- **No `unsafe`.** Bounds checks leave loops by slicing, `zip` and fixed-size arrays.
- **No allocation** in `forward`, `reverse` or `zero_active_adj` (`tests/tape_noalloc.rs`).
- **Clippy `-D warnings`**, Rust 2024, `cargo fmt`. Public items get doc comments that say they
  are exact.
- **Stop, don't loosen.** If an equivalence assertion fails, the card stops and reports the case,
  the element and both values. No tolerance is introduced anywhere in Phase C.
- **Narrow checks only.** Each card runs its own filters (section 10) plus
  `scripts/laptop.sh quick`, never a whole crate's or the workspace's tests or the wide parity
  groups (unless the card names one as its proof, or a failure needs it to diagnose; then say
  why). The orchestrator runs the wide suite (section 8.4).
- **Tracked jobs only.** Long jobs (builds, tests, benches through `scripts/laptop.sh`) run as
  tracked background tasks that report when they end; never end a turn waiting on a detached job.
  Benches go through `LAPTOP_BENCH=1 LAPTOP_BENCH_WAIT=1200 scripts/laptop.sh …` (which queues
  `devq bench --strict --opportunistic --wait 1200`) and are re-queued on exit 75; a bench queued
  without a wait holds the machine's gate.
- **Workers don't commit or push.** The orchestrator merges, runs the wide checks and commits.

---

## 3. The switches (card C0)

### 3.1 `TapeOptions` (`crates/summer4-model/src/model.rs`)

Three public booleans; `Default` sets them `true`, `reference()` sets them `false`:

```rust
    /// Fast reverse: answer `Tape::slot_active` from prefix counts of the activity array (O(1))
    /// instead of scanning the slot (spec perf-phase-c.md section 4). Exact: same boolean.
    pub activity_index: bool,
    /// Lower each run of `Binary(Mul)` instructions (each optionally followed by its
    /// `MaskSelect`) to one `MulChain` (spec perf-phase-c.md section 5). Exact.
    pub fuse_mul_chains: bool,
    /// Fast `MatVecT` forward and `MatVec`/`MatVecT` reverse `x` pass with a register-resident
    /// accumulator for a side of 2 to 16 (spec perf-phase-c.md section 6). Exact.
    pub matvec_blocked: bool,
```

The struct's doc comment changes its first sentence to "Lowering, interpreter and solver
switches of the performance track (specs perf-phase-a.md, perf-phase-b.md and perf-phase-c.md)."
Tests set fields on a value (`let mut o = TapeOptions::default(); o.fuse_mul_chains = false;`).

### 3.2 `Tape` fields and `with_instrs` (`crates/summer4-model/src/tape/plan.rs`)

`Tape` gains two crate-private switches (it already has the crate-private `tiny_fallback`, so no
code outside the crate builds a `Tape` literal and nothing public changes):

```rust
    /// Card C1: `slot_active` uses `active_prefix` (default `true`).
    pub(crate) activity_index: bool,
    /// Card C3: the blocked `MatVecT` kernels run for sides 2 to 16 (default `true`).
    pub(crate) matvec_blocked: bool,
```

`TapeBuilder::finish` sets both `true` (hand-built unit tapes exercise the new paths, as with
`fast_kernels`). A new crate-private constructor replaces the body of `prefix`:

```rust
impl Tape {
    /// A tape over `instrs` with this tape's layout, pools and switches, and `info` (and every
    /// other derived table) recomputed. `prefix` and the Phase C lowering passes build tapes
    /// with it.
    pub(crate) fn with_instrs(&self, instrs: Box<[Instr]>) -> Tape;

    pub fn prefix(&self, n: usize) -> Tape {
        self.with_instrs(self.instrs[..n].into())
    }
}
```

`with_instrs` clones `layout` and `pools`, copies `fast_kernels`, `tiny_fallback`,
`activity_index`, `matvec_blocked`, and sets `info = analyse(&instrs, &self.layout)`.

### 3.3 Lowering (`crates/summer4-model/src/lower.rs`)

- `Walked::into_lowered`: after `full.fast_kernels` and `full.tiny_fallback` are set, set
  `full.activity_index = l.opts.activity_index; full.matvec_blocked = l.opts.matvec_blocked;`
  and the same on `run`. (`prefix` carries them to the step tape.)
- `lower_model`'s card-A6 block (`am.pmap.size() < FAST_KERNELS_MIN_STATES`) also sets
  `opts.fuse_mul_chains = false`, so tiny models keep the reference instruction stream.

C0 changes no behaviour: the switches have no reader until C1 to C3 land.

---

## 4. C1: activity index (card C1, `tape/plan.rs` only)

### 4.1 Data

```rust
    /// Card C1: `active_prefix[i]` is the number of active elements in `[0, i)` of the
    /// workspace (length `layout.len + 1`), built from `info.slot_active` whenever `info` is.
    pub(crate) active_prefix: Box<[u32]>,

/// Prefix counts of an activity array: `out[0] = 0`, `out[i + 1] = out[i] + active[i] as u32`.
fn active_prefix(active: &[bool]) -> Box<[u32]>;
```

`TapeBuilder::finish` and `Tape::with_instrs` set `active_prefix = active_prefix(&info.slot_active)`
right after computing `info`. (`info` is a public field but nothing assigns it after construction;
the doc comment of `active_prefix` says it must be rebuilt with `info`.)

### 4.2 `slot_active`

```rust
    pub fn slot_active(&self, s: Slot) -> bool {
        if self.activity_index {
            debug_assert_eq!(self.active_prefix.len(), self.layout.len + 1);
            let (a, b) = (s.off as usize, (s.off + s.len) as usize);
            self.active_prefix[b] > self.active_prefix[a]
        } else {
            self.info.slot_active[s.range()].iter().any(|a| *a)
        }
    }
```

An empty slot gives `false` either way. The doc comment adds "O(1) with `activity_index`".
Exactness: the result is the same boolean, so every reverse runs the same additions; nothing
numeric changes. No caller changes.

### 4.3 Test (in `plan.rs`, `#[cfg(test)] mod tests`)

`slot_active_index_matches_scan`: build a tape with `TapeBuilder` (inputs `Time` 1, `State` 6;
constants of lengths 1, 3 and 8 interleaved with `Unary`, `Binary`, `Sum`, `Gather` outputs so the
activity array has at least four runs of each value); for every `(off, len)` with
`off + len <= layout.len` and `len <= 12`, assert `slot_active` with `activity_index = true`
equals it with `false`. Also assert `t.prefix(k).active_prefix.len() == t.layout.len + 1` for
every `k`, and that `active_prefix[layout.len]` equals the number of `true` in
`info.slot_active`.

---

## 5. C2: multiply chains (card C2)

### 5.1 The instruction (`tape/instr.rs`)

```rust
/// One factor of a [`Instr::MulChain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChainFactor {
    /// The factor: one value per lane, or one value for every lane (length 1).
    pub f: Slot,
    /// Lanes the factor applies to; `None` means every lane.
    pub mask: Option<MaskId>,
}

/// Most factors one `MulChain` holds.
pub const MAX_CHAIN_FACTORS: usize = 8;
```

New variant, after `MaskedScale` in the elementwise group:

```rust
    /// A chain of multiplications over `E = out.len` lanes (perf-phase-c.md section 5): with
    /// `p_0 = x` and `K = factors.len()`, for `k` in `0..K`:
    /// `p_{k+1}[e] = mask_k[e] ? p_k[e] * f_k[e or 0] : p_k[e]` (every lane when `mask_k` is
    /// `None`). `p_1 .. p_{K-1}` are written to `mids[0 .. K-1]`, `p_K` to `out`. Exactly equal,
    /// forward and reverse, to the `Binary(Mul)` and `MaskSelect` instructions it replaces;
    /// the replaced `Mul` outputs of masked factors are not written.
    MulChain {
        /// `p_0` (length `E`).
        x: Slot,
        /// The factors, in order (2 or more instructions' worth; at most
        /// [`MAX_CHAIN_FACTORS`]).
        factors: Box<[ChainFactor]>,
        /// `p_1 .. p_{K-1}` (each length `E`, ascending offsets).
        mids: Box<[Slot]>,
        /// `p_K` (length `E`).
        out: Slot,
    },
```

`for_each_operand`: `f(*x)`, then `f(fac.f)` for every factor. `for_each_output`: every `mids`
slot, then `out`. `rw`: `None`. `tape/mod.rs` re-exports `ChainFactor` and `MAX_CHAIN_FACTORS`
next to `Instr`. `profile.rs` `kind_name`: `"MulChain"`.

### 5.2 Layout invariant (`tape/analysis.rs`)

The general rule ("every operand ends at or before the lowest output") does not hold: B2's
constant factor is allocated after `p_1`. For `MulChain`, `fast_ok` is instead:

```text
with p_0 = x, p_{k+1} = mids[k] (k < K-1) or out (k = K-1):
  for every k: p_k and factors[k].f end at or before p_{k+1}.off
  the output slots (mids, out) are pairwise disjoint
  every factor slot is disjoint from x and from every output slot
```

Write it as `fn mul_chain_ok(x: Slot, factors: &[ChainFactor], mids: &[Slot], out: Slot) -> bool`
in `analysis.rs`, used in `analyse` in place of the general rule for this variant only. Activity
needs no special case (operands and outputs come from `for_each_operand`/`for_each_output`).

### 5.3 Forward (`tape/forward.rs`, fast arm; generic over `S`)

```rust
            Instr::MulChain { x, factors, mids, out } => {
                let n = out.n();
                let k_last = factors.len() - 1;
                for (k, fac) in factors.iter().enumerate() {
                    let src = if k == 0 { *x } else { mids[k - 1] };
                    let dst = if k == k_last { *out } else { mids[k] };
                    let (lo, o) = split_out(ws, dst);
                    let pv = &lo[src.range()];
                    let fa = arg(lo, fac.f, n);
                    match fac.mask {
                        None => binary_fast(BinaryOp::Mul, Arg::Full(pv), fa, o),
                        Some(mid) => {
                            let mask = &p.masks[mid.0 as usize];
                            match fa {
                                Arg::Full(fv) => {
                                    for (((o, &m), &pe), &fe) in
                                        o.iter_mut().zip(mask.iter()).zip(pv).zip(fv)
                                    {
                                        *o = if m { pe * fe } else { pe };
                                    }
                                }
                                Arg::Splat(fs) => {
                                    for ((o, &m), &pe) in o.iter_mut().zip(mask.iter()).zip(pv) {
                                        *o = if m { pe * fs } else { pe };
                                    }
                                }
                            }
                        }
                    }
                }
            }
```

Exactness: the replaced `Mul` computes `pe * fe` on every lane (`binary_fast`'s `|x, y| x * y`,
equal to `apply_binary(Mul)`), and `MaskSelect` keeps it on masked lanes and `pe` elsewhere. The
chain computes the same product on masked lanes and copies `pe` elsewhere: same values (for
`Dual64` too: the discarded products never reach a kept lane).

`tape/reference.rs` `forward_one_ref` gets the plain form:

```rust
            Instr::MulChain { x, factors, mids, out } => {
                let k_last = factors.len() - 1;
                for (k, fac) in factors.iter().enumerate() {
                    let src = if k == 0 { *x } else { mids[k - 1] };
                    let dst = if k == k_last { *out } else { mids[k] };
                    for e in 0..out.n() {
                        let pe = ws[src.at(e)];
                        let keep = match fac.mask { Some(m) => !p.masks[m.0 as usize][e], None => false };
                        ws[dst.at(e)] = if keep { pe } else { pe * ws[fac.f.bi(e)] };
                    }
                }
            }
```

### 5.4 Reverse (`tape/reverse.rs`, fast arm; `tape/reference.rs`, reference arm)

What the replaced instructions do in reverse, per factor `k` from `K-1` down to `0`, with `v` the
(final) adjoint of `p_{k+1}`, `tp` the adjoint of `p_k`, `tf` the adjoint of `f_k`, and `m` the
replaced `Mul` output, whose adjoint slot was zeroed to `+0.0`:

- masked factor (`MaskSelect` then `Mul`, in that order):
  1. `MaskSelect` (fast arm `acc_sel`): `adj_m[e] += mask[e] ? v[e] : -0.0` (so
     `adj_m[e] = 0.0 + v[e]` on masked lanes and `+0.0` elsewhere), and, if `p_k` is active,
     `tp[e] += mask[e] ? -0.0 : v[e]`;
  2. `Mul` (fast arm `bin_pass`, partials of `binary(Mul, p, f) = (p f, f, p)`): if `p_k` is
     active, `tp[e] += adj_m[e] * f[e or 0]`; if `f_k` is active, `tf[e] += adj_m[e] * p_k[e]`
     (full), or one sequential sum `s = tf[0]; for e ascending { s += adj_m[e] * p_k[e] };
     tf[0] = s` (length 1).
- unmasked factor (`Mul` alone, its output is `p_{k+1}`): as step 2 with `adj_m = v`.

Unmasked lanes therefore add `+0.0 * f` to `tp` and `+0.0 * p` to `tf`: `+-0.0` (a bitwise no-op
on an adjoint, which is never `-0.0`) or NaN when `f` or `p` is infinite or NaN. The chain
reproduces these additions literally. Fast arm:

```rust
            Instr::MulChain { x, factors, mids, out } => {
                let n = out.n();
                let k_last = factors.len() - 1;
                for k in (0..factors.len()).rev() {
                    let fac = factors[k];
                    let src = if k == 0 { *x } else { mids[k - 1] };
                    let dst = if k == k_last { *out } else { mids[k] };
                    let mask = fac.mask.map(|m| &p.masks[m.0 as usize][..]);
                    let (lo, hi) = adj.split_at_mut(dst.off as usize);
                    let v = &hi[..n];
                    let pv = &ws[src.range()];
                    let fa = arg(ws, fac.f, n);
                    // The adjoint the replaced Mul output would hold.
                    let am = |e: usize| match mask {
                        Some(mk) => if mk[e] { 0.0 + v[e] } else { 0.0 },
                        None => v[e],
                    };
                    if act(src) {
                        let t = &mut lo[src.range()];
                        match mask {
                            Some(mk) => {
                                for e in 0..n {
                                    t[e] += if mk[e] { -0.0 } else { v[e] };
                                    t[e] += am(e) * at(&fa, e);
                                }
                            }
                            None => {
                                for e in 0..n {
                                    t[e] += v[e] * at(&fa, e);
                                }
                            }
                        }
                    }
                    if act(fac.f) {
                        let t = &mut lo[fac.f.range()];
                        if is_splat(fac.f, n) {
                            let mut s = t[0];
                            for e in 0..n {
                                s += am(e) * pv[e];
                            }
                            t[0] = s;
                        } else {
                            for e in 0..n {
                                t[e] += am(e) * pv[e];
                            }
                        }
                    }
                }
            }
```

(`src` and `f` lie below `dst`, by the invariant of section 5.2, so both are in `lo`; they are
disjoint, so the two passes borrow `lo` one at a time. Write the loops with `zip` and slices where
it removes bounds checks; the order of additions per element must stay as above.)

Reference arm (`reverse_one_ref`), the same additions element by element:

```rust
            Instr::MulChain { x, factors, mids, out } => {
                let k_last = factors.len() - 1;
                for k in (0..factors.len()).rev() {
                    let fac = factors[k];
                    let src = if k == 0 { *x } else { mids[k - 1] };
                    let dst = if k == k_last { *out } else { mids[k] };
                    for e in 0..out.n() {
                        let v = adj[dst.at(e)];
                        let am = match fac.mask {
                            Some(m) => {
                                if p.masks[m.0 as usize][e] { 0.0 + v } else {
                                    adj[src.at(e)] += v;
                                    0.0
                                }
                            }
                            None => v,
                        };
                        adj[src.at(e)] += am * ws[fac.f.bi(e)];
                        adj[fac.f.bi(e)] += am * ws[src.at(e)];
                    }
                }
            }
```

The two arms agree on every active adjoint: per target element they make the same additions in
the same order (`src` and `f` are disjoint, so interleaving per element or passing per operand is
the same; the fast arm's `+= -0.0` on masked lanes is a bitwise no-op).

**Exactness against the unfused tape.** For every adjoint that the unfused fast reverse computes:
`p_k` (`k >= 1`) is a `mids` slot, zeroed by `zero_active_adj` like the replaced `MaskSelect` or
`Mul` output was, and receives the same additions; `x` and the factor slots receive the same
additions in the same order, because the chain's instructions were consecutive (nothing else ran
between them in either direction) and the chain processes factors in reverse instruction order;
`adj_m` is computed exactly as the zeroed `m` slot would have held it. The forward values of `p_k`
and `f_k` that the reverse reads are the same values.

### 5.5 The pass (`tape/chain.rs`, new)

```rust
//! Card C2 (spec perf-phase-c.md section 5): the multiply-chain pass.

/// Replace every multiply chain of `tape` (section 5.5's pattern) with one `Instr::MulChain`.
/// `protected` are slots read from outside the tape (layouts, captures, saves); `boundary` is
/// the step tape's length inside a save tape (`tape.instrs.len()` when there is no save
/// suffix). Returns the new tape (built with `Tape::with_instrs`) and the new boundary. A chain
/// never spans `boundary`.
pub(crate) fn fuse_mul_chains(tape: &Tape, protected: &[Slot], boundary: usize) -> (Tape, usize);
```

`tape/mod.rs`: `mod chain;` and `pub(crate) use chain::fuse_mul_chains;`.

**Readers.** Before matching, collect every read of the tape: for each instruction `j`, every slot
from `for_each_operand` and its `rw` slot, as `(j, slot)`.

**A link** at instruction `j` with current value slot `p` (length `E`):

1. `instrs[j]` is `Binary { op: Mul, a, b, out: m }` with `a == p`, `m.n() == E`,
   `b.n() == 1 || b.n() == E`, `b` disjoint from `p` (no shared element), and
   `info.fast_ok[j]`.
2. It is a **masked link** when `instrs[j + 1]` exists, is on the same side of `boundary` as `j`,
   and is `MaskSelect { mask, new, prev, out: q }` with `new == m`, `prev == p`,
   `pools.masks[mask].len() == E`, `info.fast_ok[j + 1]`, and `m` is **private**: the only read
   of any element of `m` in the whole tape is `(j + 1, m)` (as `new`), and `m` overlaps no
   `protected` slot. Then the factor is `ChainFactor { f: b, mask: Some(mask) }`, the next `p` is
   `q`, and the link spans two instructions.
3. Otherwise it is an **unmasked link**: `ChainFactor { f: b, mask: None }`, next `p` is `m`, one
   instruction.

**A chain** starts at any instruction `i` that is `Binary { op: Mul, a, .. }` satisfying link
condition 1 with `p = a` and `a.n() == E` (the length of its output). From `i`, take links while
the next instruction is a link with the current `p`, is on the same side of `boundary`, and the
chain has fewer than `MAX_CHAIN_FACTORS` factors. Then check the chain:

- the slots `x`, every `p_k` (`k >= 1`, the link outputs that are kept: `q` of masked links,
  `m` of unmasked ones) and every factor slot `f_k`: each factor slot is disjoint from `x`, from
  every kept `p_k` and from every private `m` of the chain;
- the chain spans at least **2** instructions (one masked link, or two links).

If the check passes, emit `MulChain { x, factors, mids: [p_1 .. p_{K-1}], out: p_K }` in place of
the chain's instructions; continue scanning after the chain. If it fails, keep instruction `i`
unchanged and try again from `i + 1`. Kept `p_k` may be read anywhere else (they stay in the
workspace); only the private `m` slots disappear.

The new boundary is the number of emitted instructions that came from old indices below
`boundary`. Build the result with `tape.with_instrs(new_instrs)`; the caller keeps the other
fields.

### 5.6 Wiring (`lower.rs`, `Walked::into_lowered`)

After the C0 switches are set on `full`:

```rust
let (full, n_step) = if l.opts.fuse_mul_chains && full.takes_fast_path() {
    let protected = protected_step_slots(&step_layout, &l.saves);
    let boundary = if l.extras.is_some() { l.n_step } else { full.instrs.len() };
    crate::tape::fuse_mul_chains(&full, &protected, boundary)
} else {
    (full, l.n_step)
};
```

then use `n_step` where `l.n_step` was used for `full.prefix(…)`. With

```rust
/// Every step-workspace slot read from outside the step and save tapes: `dy`, the flow masses,
/// the captures, the mixing checks' matrices and populations, and the save requests.
fn protected_step_slots(step: &StepLayout, saves: &IndexMap<Arc<str>, SaveSlot>) -> Vec<Slot>;
```

The run tape is not passed through the pass (it runs once per gradient).

### 5.7 What the pass does on P9

Chain at `Mul(shed, beta)`: link 1 unmasked (`b = beta`, length 1; its output is the `foi`
capture, kept); link 2 `Mul(foi, susc_young)` + `MaskSelect(young, m, foi)`, masked (`m` is read
only by the `MaskSelect`); link 3 `Mul(q, SUSC_OLD factor)`, unmasked; the next instruction is a
`FlowAccum`, so the chain ends. `K = 3`, `mids = [foi capture, q]`, `out` = the infection rate.
The `exp -> Mul(beta0)` pair is not a chain (`Mul(beta0, exp)`'s next instruction is
`Mul(shed, beta)`, whose `a` is not its output). Step tape 16 to 13; the save tape's prefix is the
same 13.

---

## 6. C3: register-blocked `MatVecT` (card C3)

### 6.1 Kernels (`tape/matvec.rs`, new; `mod matvec;` in `tape/mod.rs`)

```rust
//! Card C3 (spec perf-phase-c.md section 6): `MatVecT` forward and the `MatVec`/`MatVecT`
//! reverse `x` pass with the accumulator in a fixed-size array. Same operations, same order as
//! the slice loops in `forward.rs` and `reverse.rs`.

/// `o[i] = sum_j mt[j*k + i] * x[j]`, `j` ascending from `S::cst(0.0)`, for `k` in `2..=16`.
/// Returns `false` (and does nothing) for any other `k`.
pub(super) fn matvec_t_fwd<S: Scalar>(mt: &[S], x: &[S], o: &mut [S], k: usize) -> bool;

/// `t[j] += sum_i m[i*k + j] * v[i]` with `t[j]`'s additions in ascending `i`, for `k` in
/// `2..=16`. Returns `false` (and does nothing) for any other `k`.
pub(super) fn matvec_rev_x(m: &[f64], v: &[f64], t: &mut [f64], k: usize) -> bool;

fn fwd_k<S: Scalar, const K: usize>(mt: &[S], x: &[S], o: &mut [S]) {
    let mut acc = [S::cst(0.0); K];
    for (col, &xj) in mt.chunks_exact(K).zip(x) {
        for (a, &c) in acc.iter_mut().zip(col) {
            *a += c * xj;
        }
    }
    o.copy_from_slice(&acc);
}

fn rev_x_k<const K: usize>(m: &[f64], v: &[f64], t: &mut [f64]) {
    let mut acc = [0.0f64; K];
    acc.copy_from_slice(t);
    for (row, &vi) in m.chunks_exact(K).zip(v) {
        for (a, &mij) in acc.iter_mut().zip(row) {
            *a += mij * vi;
        }
    }
    t.copy_from_slice(&acc);
}
```

The dispatchers are a `match k` with one arm per `K` in `2..=16` calling `fwd_k::<S, K>` /
`rev_x_k::<K>` and returning `true`, and `_ => false`. Exactness: today's forward fills `o` with
`S::cst(0.0)` and adds `c * xj` column by column; today's reverse adds `mij * vi` into `t` row by
row. The blocked forms make the same additions to each element in the same order, with the same
operand order in each product; only where the partial sums live changes.

### 6.2 Call sites

- `forward.rs`, `Instr::MatVecT` arm: before today's loop,
  `if self.matvec_blocked && matvec::matvec_t_fwd(mts, xs, o, k) { return; }`.
- `reverse.rs`, the `Instr::MatVec | Instr::MatVecT` arm, the `if act(*x)` block: before today's
  loop, `if self.matvec_blocked && matvec::matvec_rev_x(ms, v, t, k) { } else { today's loop }`.
  The `m` pass and `MatVec`'s forward (row dot products) are unchanged.

### 6.3 Confirm the accumulator stays in registers (report, don't assert)

`cargo rustc --release -p summer4-model -- --emit asm` (through `scripts/laptop.sh`), and look in
`fwd_k::<f64, 16>` for one load and no store of the accumulator per column. Note the finding in
the card report.

---

## 7. Order-changing rewrites

### 7.1 None in Phase C (D-perf-9)

| Candidate | Gain at P9 (estimate) | Why below the bar |
|---|---|---|
| Hoist parameter adjustment factors to the run tape (D-perf-7a) | under 1% after C2 | C2 already computes the young-band factor in one loop of `MulChain`; the hoist would replace that loop and the scalar sum into `susc_young` per reverse sweep with a per-edge `H` entry |
| Hoist run-stage flow-rate chains (D-perf-7b) | 0 | P9's only one was the constant ageing `Mul`, folded exactly by B2 |
| Hoist `RowNormalize` of a run-stage matrix (D-perf-7c) | 0 | P9's matrix is static, `MixingNormalize::None`, already `MatVecT` over a constant transpose |
| Compartment layout permutation (old C5) | 0 | P9's index lists are already runs |
| Reassociated reductions (old C6) | 1-2% | 16-lane broadcast adjoint sums; the solver norm (64 elements, 151 attempts) also steers step control |

Each would change the association of the parameter gradient (or, for C5 and C6, of the solver's
norm) and therefore need the full 0005 acceptance below for a gain under 2%. They stay recorded
here and in D-perf-7; a model that shows one of them above 2% in an A/B arm (for example a large
model with run-stage rate chains or a parameter-valued mixing matrix) brings it back as its own
card with the protocol of section 7.2.

### 7.2 Acceptance protocol for an opt-in flag (for when one returns)

An order-changing rewrite ships as a `TapeOptions` field, default off, not set by `reference()`.
It is accepted (and may be switched on by default, by the maintainers) only when all of the
following pass with the flag on, `CompileOptions { tape: o, .. }` where
`let mut o = TapeOptions::default(); o.<flag> = true;`:

1. **Structure.** `parity_l0` is unaffected (the flag must not touch the actualized model); the
   card's own lowering test shows the rewrite fired on the model that motivated it.
2. **Accuracy against the truth (0005 items 2 and 3).** A variant of `equiv_l3.rs`'s
   `check_case` that compiles with `o` (a `check_case_with(case, &CompileOptions)` the card adds,
   with `check_case` calling it with the default) runs every case of `equiv_l3.rs` and
   `tape_equiv_e2e.rs`'s L3 list, including `P9_linear_jumps`, with the same
   `assert_equivalent(label, rust, jax, truth, width, jax_err, &Envelope::solver(rtol, atol))`.
   In addition, per saved column: `err_flag <= max(1.5 * err_default, atol + rtol * |truth|)`,
   with `err` the maximum absolute error against the truth (`column_errors`).
3. **Gradients (0005 item 4).** `gradients.rs`'s `gradient_case` gains a `gradient_case_with(case,
   &CompileOptions)`; with `o` it passes for P2, P3, P5a, P5b, P5b_adjust, P6 (both), P7,
   P9_linear, P9_linear_jumps and P9_smooth: the same finite-difference and JAX-envelope
   assertions as today. `p9_likelihood.rs`'s FD gradient checks pass with
   `p9::load_with(case, &o)`.
4. **Inference (0005 item 5).** `inference_p7.rs` and `inference_p9.rs` gain a `_with(&o)` form of
   their check; with `o`: IS efficiency `>= 0.99` and every site's weighted mean shift
   `<= 0.05` posterior sd, for P7, P9_linear, P9_smooth and P9_linear_jumps. Report also
   `max |ll_flag - ll_default|` over the draws.
5. **Measured gain (D-perf-2).** An extra `perf_p9` arm with the flag on shows at least 2% on the
   motivating model's cell (strict bench), and no P9 cell slower by more than 1%.

---

## 8. Tests

### 8.1 Model crate, unit (`crates/summer4-model/src/tape/`)

**`chain_tests.rs`** (new, card C2; `#[cfg(test)] mod chain_tests;` in `tape/mod.rs`). Each case
builds an unfused tape `T` with `TapeBuilder` (inputs: `State` for `x`'s source, `Params` or
`Hoisted` for scalar factors, constants for per-lane factors), computes
`(F, nb) = fuse_mul_chains(&T, &protected, boundary)`, and runs `assert_chain_matches(&T, &F,
seed)`:

- **forward:** `f64` and `Dual64` (random tangents on inputs) workspaces of `T` and `F` from the
  same inputs are bitwise equal on every element except the private `m` slots (which `F` never
  writes);
- **fast reverse** (`fast_kernels = true` on both): with the same random adjoint seeded on every
  non-input slot active in `F` (and nothing on the private `m` slots), after `zero_active_adj` and
  the seeding, adjoints are bitwise equal on every slot active in both tapes;
- **reference reverse** (`fast_kernels = false` on both, full zeroing): bitwise equal on every
  element except the private `m` slots;
- `testkit::assert_fast_matches_reference(&F, …)` passes, and `testkit::check(&F, …, fd = true,
  …)` (finite differences) passes on the cases without infinities.

Cases (`E` lanes; `x` from `Unary(Exp)` of the state so it is active, or from the state directly):

| Case | Chain | Expect |
|---|---|---|
| `masked_scalar_then_const` | `E = 16`: `Mul(x, s)` + `MaskSelect(mask)`, then `Mul(., c16)` | one `MulChain`, 2 factors, 1 mid |
| `p9_shape` | `E = 16`: `Mul(x, b1)` (b1 length 1), masked `Mul(., s)`, `Mul(., c16)`; the first output is `protected` | one `MulChain`, 3 factors; `mids[0]` is the protected slot |
| `long_odd` | `E = 37`, four links mixing masked/unmasked, scalar/full factors | one `MulChain`, 4 factors |
| `one_lane` | `E = 1`, two unmasked links | one `MulChain` |
| `special_values` | `masked_scalar_then_const` with `x` containing `0.0`, `-0.0`, `inf`, `-inf`, `NaN`, and `s = inf` in a second draw | bitwise (NaN = NaN), forward and both reverses |
| `same_factor_twice` | `Mul(x, s)`, `Mul(., s)` (same scalar slot twice) | one `MulChain`, exact |
| `m_read_twice` | `Mul(x, c16)`, then `Mul(., s)` + `MaskSelect(mask)` whose `m` is also read by a later `Sum` | one `MulChain` with 2 unmasked factors (`out` is that `m`); the `MaskSelect` and the `Sum` remain; exact |
| `m_protected` | as `m_read_twice` without the `Sum`, `m` in `protected` | same as `m_read_twice`; exact |
| `factor_is_x` | `Mul(x, x)` | no chain |
| `boundary_split` | a 4-link chain with `boundary` after link 2 | two `MulChain`s, none spanning; returned boundary = index after the first |
| `max_factors` | 10 unmasked links | chains of 8 and 2 |
| `single_unmasked` | one `Mul` alone | no chain (fewer than 2 instructions) |

**`plan.rs` tests** (card C1): section 4.3.

**`matvec.rs` tests** (card C3, `#[cfg(test)] mod tests` in the file): for every `k` in `1..=17`,
random `m` (row-major `k x k`), its transpose `mt`, `x`, `v` and a random starting `t`: the blocked
forward (where it returns `true`) equals today's loop bitwise for `f64` and `Dual64`; the blocked
`rev_x` equals today's `x` pass bitwise; for `k` in `{1, 17}` the dispatchers return `false`.

**`fast_fwd_tests.rs` / `fast_rev_tests.rs`:** unchanged and must pass.

### 8.2 Model crate, integration (`crates/summer4-model/tests/`)

**`lowering_mul_chain.rs`** (new, card C2):
- P9 linear `n_age` 16, `CompileOptions::default()`: the step tape has **13** instructions and
  no `MaskSelect`; exactly one `MulChain`, with 3 factors: factor 0 a length-1 slot with
  `mask: None`, factor 1 a length-1 slot inside the step tape's `Hoisted` input region with
  `mask: Some(_)` whose mask is `true` exactly on the infection edges whose source age band is in
  `young` (from `groups(16)`), factor 2 a constant slot of length 16 equal bitwise to the
  `SUSC_OLD` factor (`susc_old_factor` as in `lowering_fold.rs`) with `mask: None`;
  `mids.len() == 2`, `mids[0] == cm.step_layout().captures["foi"].1`; `out` equals the infection
  `FlowAccum`'s `rate`; `x` is the `MatVecT`'s `out`.
- Same with `fuse_mul_chains = false`: 16 instructions, no `MulChain`. P9 smooth `n_age` 16: 13.
- P9 planned with a save plan (`SavePlan::everything().with("compartments", comp(None))
  .with("onset", flow_mass("onset"))`): `save_tape().tape.instrs[..k]` equals the step tape's
  instructions (compare `format!("{:?}")`), `k` the step tape's length.
- P7 (`ladder_cases` "P7"), default: no `MulChain` (tiny model).
- Every model of `tape_equiv.rs`'s corpus, default: every `MulChain` on the step and save tapes
  satisfies section 5.2 (its index in `info.fast_ok` is `true`) and has `factors.len() >= 2` or a
  masked factor.
- If a count differs from the numbers above, the card stops and reports the tape listing; it does
  not change the expected numbers.

**Changed by C2** (keep their Phase A/B meaning by turning only C2 off):
- `lowering_fold.rs` `p9_step_tape_folds_constants`: `default` is compiled with
  `fuse_mul_chains = false` (other switches default); the expected 16 / 18 / 27, the single
  `MaskSelect`, the factor `Mul` and the ageing rate checks stay. Add: the all-default compile
  has 13.
- `lowering_fused.rs` `p9_step_tape_is_fused`: `fused` is compiled with `fuse_mul_chains = false`;
  its 16 / 18 / 27 stay. Add: the all-default compile has 13.
- `tape_noalloc.rs`: `big_tape` gains a masked two-link chain built by hand as a `MulChain`
  (`x` the existing `u`, factors `(s, Some(mask))` and a length-4 constant with `None`), so the
  no-allocation check covers its forward (`f64`, `Dual64`) and reverse.
- `tape_equiv.rs`: add `p9_default_tapes_have_phase_c`: for P9 at 4 and 8 age bands, the default
  step tape contains exactly one `MulChain`. (`check_model` itself is unchanged: part 2 now runs
  `MulChain`'s fast and reference arms against each other; part 3 compares the default compile,
  with all Phase C switches on, against `TapeOptions::reference()`.)

**Unchanged and must pass:** `tests/gradients.rs` (FD and dual, including
`grad_p9_linear_jumps`), `tests/jumps.rs`, `tests/lowering.rs`, `tests/save_tape.rs`,
`tests/param_mixing.rs`, `tests/equiv_l3.rs`, the `port_*` suites, `--lib tape`.

### 8.3 End to end (`crates/summer4-outputs/tests/`)

`tape_equiv_e2e.rs` needs no change: L3 (saves, steps, statistics, `p_bar` through
`SavedModel::vjp`), L4 and L5 compare the default compile against `TapeOptions::reference()`, which
now includes every Phase C switch. `inference_p7.rs`, `inference_p9.rs`, `p9_likelihood.rs` (FD
gradients), `vjp_p7.rs`, `parity_l4.rs`, `parity_l5.rs` are unchanged and pass because Phase C is
exact.

### 8.4 The orchestrator's wide run (unchanged tests, default options)

- `summer4-solve`: all tests.
- `summer4-model`: `--lib tape`, `gradients`, `jumps`, `parity_l0`, `parity_l1_y0`,
  `parity_l1l2`, `equiv_l3`, `save_tape`, `lowering`, `lowering_fused`, `lowering_fold`,
  `lowering_mul_chain`, `param_mixing`, the `port_*` suites, `tape_noalloc`, `tape_equiv`
  (release).
- `summer4-outputs`: `parity_l4`, `parity_l5`, `p9_likelihood`, `vjp_p7`, `post_tape`,
  `tape_equiv_e2e` (release), and in release `inference_p7` and `inference_p9`.
- `summer4-py`: `test-py`.

A failure is a bug, not a tolerance problem.

---

## 9. Timing protocol (cards C4a and C4)

As perf-track section 3 and B5: build first under devq, warm, then strict benches; the in-process
interleaved A/B is the primary measure.

### 9.1 `crates/summer4-model/tests/perf_p9.rs` (card C4a)

- Arms (`ARM_NAMES`, in this order), all compiled from the same model and plan:

  | Arm | `TapeOptions` |
  |---|---|
  | `reference` | `TapeOptions::reference()` |
  | `phase_b` | default with `activity_index`, `fuse_mul_chains`, `matvec_blocked` false |
  | `no_c1` | default with `activity_index = false` |
  | `no_c2` | default with `fuse_mul_chains = false` |
  | `no_c3` | default with `matvec_blocked = false` |
  | `default` | `TapeOptions::default()` |

  `phase_a_opts` becomes `phase_b_opts`; `Cell::step_instrs` holds (default, phase_b, reference).
- `print_grad_cell`: `PERF gain <key> phase_c <phase_b/default> c1 <no_c1/default>
  c2 <no_c2/default> c3 <no_c3/default> vs_ref <reference/default>` (ratios of medians);
  `PERF step_instrs <key> default <> phase_b <> reference <>`; the `PERF diag` line adds
  `mul_chains <count of MulChain in the default step tape>`.
- Slopes for `default` and `phase_b` (replacing `phase_a`).
- `p9_rhs`: `time_rhs` for the `phase_b` and `default` arms (rename `time_rhs_default` to
  `time_rhs(c, arm)`), each giving `fwd_ns`, `vjp_ns`, `rev_ns`; and for `default`, `zero_ns`:
  after one `rhs`, 20 batches of 100 calls of `prep.model().step_tape().zero_active_adj(&mut
  ws.adj)`, median ns per call. Print `PERF rhs <key> <arm> fwd_ns … vjp_ns … rev_ns … grad_ms …
  tape_share …` (B5's formula) and `PERF zero <key> zero_ns … active_elems … active_ranges …
  zero_share <zero_ns x (7A + S) / grad_ns>`.
- Cells unchanged: P7; P9-linear `n_age` 4, 8, 16; P9-smooth 16; `linear_16_jumps`.
- `p7_attr` unchanged.

### 9.2 `timing_p9` (`crates/summer4-outputs/tests/p9_likelihood.rs`, card C4a)

Three arms interleaved through `Problem` (`p9::load_with`, `common::load_p7_with`): `reference`,
`phase_b`, `default`; print medians and `phase_b/default` for log-likelihood and gradient.

### 9.3 Commands and ETAs (card C4)

| Step | Command | ETA |
|---|---|---|
| build | `scripts/laptop.sh test --release -p summer4-model --test perf_p9 --no-run` and `scripts/laptop.sh test --release -p summer4-outputs --test p9_likelihood --no-run` | 5-10 min |
| warm | the bench commands below without `LAPTOP_BENCH=1` | 5 min |
| bench | `LAPTOP_BENCH=1 LAPTOP_BENCH_WAIT=1200 scripts/laptop.sh test --release -p summer4-model --test perf_p9 -- --ignored --nocapture --test-threads=1 p9_scaling` | about 4 min |
| bench | `LAPTOP_BENCH=1 LAPTOP_BENCH_WAIT=1200 scripts/laptop.sh test --release -p summer4-model --test perf_p9 -- --ignored --nocapture --test-threads=1 p9_rhs` | about 3 min |
| bench | `LAPTOP_BENCH=1 LAPTOP_BENCH_WAIT=1200 scripts/laptop.sh test --release -p summer4-outputs --test p9_likelihood timing_p9 -- --ignored --nocapture` | about 1 min |
| profile (not a bench) | `scripts/laptop.sh test --release -p summer4-model --features tape-profile --test perf_p9 p9_scaling -- --ignored --nocapture` | about 5 min |
| JAX comparison | `scripts/laptop.sh -e pyparity develop`, then `LAPTOP_BENCH=1 LAPTOP_BENCH_WAIT=1200 scripts/laptop.sh -e pyparity bench-p9 --out crates/summer4-py/bench/results-p9-phase-c.json` | 10-15 min |

Run every step as a tracked background job. Exit 76, or "macOS scanners were busy", means the
timings are suspect: rerun. Exit 75: no quiet window, re-queue later. Record every run's exit and
warnings, as B5 did. Run `p9_scaling` twice; the tables use the run without a quietness warning.

### 9.4 `docs/results/perf-phase-c.md` (card C4)

Perf-track section 3.3's tables for every cell and arm; the per-item gains (`c1`, `c2`, `c3`)
against section 1's estimates; step-tape instruction counts (default 13 / phase_b 16 /
reference 27 on P9; P7 11 / 11 / 11); sweep counts (unchanged from B5); per-RHS ns for `phase_b`
and `default`; `zero_ns` and its share; the profile's ranking before (section 1.1) and after,
including the `MulChain` row and `MatVecT`'s reverse/forward ratio at `k` = 4, 8, 16 (C1 should
bring it near 1); the P7 guardrail (`reference/default` within 0.95-1.05, and `phase_b/default`
within 0.97-1.03, since nothing in Phase C runs on P7); the jumps-on cell; the same-run
`bench-p9` comparison with JAX; the equivalence result (exact, no exceptions expected).

**Keep-or-revert per item:** if `no_cX/default` is below 1.01 on every P9 cell of the strict run,
recommend switching item X's default off (it adds code without a measurable gain). Give the
recommendation; the orchestrator and maintainers decide.

---

## 10. Cards

At most two cards run at once, each in its own worktree, with disjoint files. Workers don't
commit; the orchestrator merges, runs the wide checks (section 8.4) and commits.

| Card | Files | Depends on | Runs with | Expected gain (P9-64) | ETA |
|---|---|---|---|---|---|
| **C0 switches** | `crates/summer4-model/src/model.rs` (3 fields), `src/tape/plan.rs` (2 `Tape` fields, `with_instrs`, `prefix`, `finish`), `src/lower.rs` (`into_lowered` switches, `lower_model` A6 block) | none | none | 0 (plumbing) | 1 h |
| **C1 activity index** | `crates/summer4-model/src/tape/plan.rs` only (`active_prefix`, `slot_active`, tests) | C0 | C2 | 4-6% | 1-2 h |
| **C2 multiply chains** | `crates/summer4-model/src/tape/{instr,mod,forward,reverse,reference,analysis,profile}.rs`, new `src/tape/chain.rs`, new `src/tape/chain_tests.rs`, `src/lower.rs` (`into_lowered`, `protected_step_slots`), `tests/{lowering_fold,lowering_fused,tape_noalloc,tape_equiv}.rs`, new `tests/lowering_mul_chain.rs` | C0 | C1 | 3-5% | 1 session |
| **C3 blocked MatVecT** | new `crates/summer4-model/src/tape/matvec.rs`, `src/tape/{mod,forward,reverse}.rs` (the `MatVecT` / `MatVec` arms only) | C2 merged (shares `mod.rs`, `forward.rs`, `reverse.rs`) | C4a | 2-4% | half a session |
| **C4a harness** | `crates/summer4-model/tests/perf_p9.rs`, `crates/summer4-outputs/tests/p9_likelihood.rs` (`timing_p9`) | C0 merged | C3 | | half a session |
| **C4 measure and write up** | new `docs/results/perf-phase-c.md`, new `crates/summer4-py/bench/results-p9-phase-c.json` | all merged | none | | build 15 min, benches 30-40 min |

Order: **wave 0** C0 alone. **Wave 1** C1 with C2 (`plan.rs` against the rest of `tape/` and
`lower.rs`: disjoint). **Wave 2** C3 with C4a (`tape/` against the two bench files: disjoint).
**Wave 3** C4.

Implementers: C0, C1, C3 and C4a are fully specified and mechanical. C2 needs care with the pass's
conditions and the reverse's order of additions; it is the one card where a fix round from review
is likely.

### C0: switches

Section 3. No behaviour change.
- Narrow checks: `scripts/laptop.sh test -p summer4-model --test lowering`,
  `… --test lowering_fused`, `… --test lowering_fold`, `… --lib tape`, `scripts/laptop.sh quick`.
- Acceptance: everything compiles with the three fields; `TapeOptions::reference()` sets them
  `false`; existing tests unchanged and passing.

### C1: activity index

Section 4.
- Narrow checks: `scripts/laptop.sh test -p summer4-model --lib tape::plan`,
  `… --lib tape`, `… --release --test tape_equiv`, `… --test tape_noalloc`,
  `scripts/laptop.sh quick`.
- Acceptance: 4.3's test; `tape_equiv` exact on the corpus.

### C2: multiply chains

Section 5; tests 8.1 (`chain_tests.rs`) and 8.2.
- Narrow checks: `scripts/laptop.sh test -p summer4-model --lib tape::chain_tests`,
  `… --lib tape`, `… --test lowering_mul_chain`, `… --test lowering_fold`,
  `… --test lowering_fused`, `… --test tape_noalloc`, `… --release --test tape_equiv`,
  `… --test gradients grad_p9`, `scripts/laptop.sh test -p summer4-outputs --release --test
  tape_equiv_e2e`, `scripts/laptop.sh quick`.
- Acceptance: every 8.1 and 8.2 assertion; exact default against reference at L2 to L5
  (`tape_equiv`, `tape_equiv_e2e`), including `P9_linear_jumps`.

### C3: blocked MatVecT

Section 6; tests 8.1 (`matvec.rs`).
- Narrow checks: `scripts/laptop.sh test -p summer4-model --lib tape::matvec`, `… --lib tape`,
  `… --test param_mixing`, `… --release --test tape_equiv`, `… --test tape_noalloc`,
  `scripts/laptop.sh quick`.
- Acceptance: exact in every `k`; 6.3's report.

### C4a: harness

Sections 9.1 and 9.2. Build-check only: `scripts/laptop.sh test --release -p summer4-model --test
perf_p9 --no-run` and `scripts/laptop.sh test --release -p summer4-outputs --test p9_likelihood
--no-run`, then one unbenched run of `p9_scaling` to confirm the output parses.

### C4: measure and write up

Section 9.3 and 9.4.
- Acceptance: the results doc, with the exit of every bench run, and the keep-or-revert call per
  item.

---

## 11. Decisions for the maintainers

Provisional ids; real numbers are taken on `main` when they land.

- **D-perf-8: Phase C's public additions.** `TapeOptions` gains `activity_index`,
  `fuse_mul_chains` and `matvec_blocked` (public, default on, off in `reference()`), like D-perf-1
  and D-perf-5. `summer4_model::tape` gains `Instr::MulChain` (`Instr` is already
  `#[non_exhaustive]`), the public struct `ChainFactor` (`#[non_exhaustive]`) and the constant
  `MAX_CHAIN_FACTORS`. One observable change: with `fuse_mul_chains`, the `Mul` output of a
  masked factor is no longer written to the step workspace; every slot a layout names
  (`StepLayout`, `RunLayout`, `SaveLayout`, captures, masses, mixing checks) is still written.
  *Recommendation:* adopt as public (the integration tests and the A/B harness need the switches;
  the instruction is part of the public tape like `FlowAccum`). `#[doc(hidden)]` on the three
  fields is an acceptable alternative.
- **D-perf-9: no order-changing rewrite in Phase C.** D-perf-7's three hoists, the compartment
  permutation and reassociated reductions each gain under 2% at P9 (section 7.1), the hoist of
  parameter factors under 1% once C2 is in; each would cost the full 0005 acceptance. They stay
  recorded and come back, one card each, when a model shows one above 2% in an A/B arm; section
  7.2 is their acceptance protocol. D-perf-7's exact part (fusion of parameter adjustment factors)
  is C2. *Recommendation:* adopt.

---

## 12. Coordination

- Phase C touches no solver code (`summer4-solve`), so jump times and Phase B's adjoint are
  unchanged. `tests/jumps.rs`, `grad_p9_linear_jumps` and the `P9_linear_jumps` equivalence tests
  guard them.
- Card A6's tiny-model fallback stays: `fuse_mul_chains` is off below
  `FAST_KERNELS_MIN_STATES` states and skipped when `tiny_fallback` is set; C1 and C3 act only in
  the fast interpreter. P7 runs the same instructions and interpreter as in Phase B.
- `summer4-outputs`'s post tape builds `Tape`s with `TapeBuilder`; it gets `activity_index` and
  `matvec_blocked` on by default (exact) and never runs the chain pass.
- Phase D candidates, from C4's numbers: the adjoint zeroing (if `zero_share` is above 3%, a
  compact layout with constants first and one active range), the `FlowAccum` setup (41% of a
  forward sweep), and any opt-in rewrite a larger model motivates (section 7).
