# Performance track: Phase A measurement (card A5)

Date: 2026-12-04. Harness: `crates/summer4-model/tests/perf_p9.rs` (ignored tests
`p9_scaling` and `p9_rhs`), with default against `TapeOptions::reference()` interleaved in the
same process. Protocol: [perf-track.md](../specs/perf-track.md) section 3. Spec:
[perf-phase-a.md](../specs/perf-phase-a.md), card A5. Baseline: [perf-baseline.md](perf-baseline.md).

Code measured: Phase A complete (slice kernels, `FlowAccum`, `MatVecT`, activity-pruned reverse,
identity-gather elision). Default = all `TapeOptions` on; reference = all off.

## Status of the numbers: indicative

| Run | Instrument | `devq bench --strict` exit | Notes |
|---|---|---|---|
| 1 | `p9_scaling` | 76 (tainted) | macOS scanners busy; discarded |
| 2 | `p9_scaling` | 0 | "machine not fully quiet" (background app ~98% CPU) |
| 3 | `p9_rhs` | 0 | same "not fully quiet" warning |

Absolute times below are from runs 2 and 3 and are **indicative**. In-process ratios (fast vs
reference) agree across the tainted and clean-exit runs to about 0.02 and are the primary result.
No fresh `bench-p9` against JAX in this card; JAX medians cited below are from the committed
`crates/summer4-py/bench/results-p9.json` (card B9, itself indicative).

Setup: as A0 (P9 export params and Tsit5 run, daily saves 0..=210 of compartments and onset), plus
P7 (`new_infections`). Per cell: 3 interleaved warm-ups, then 15 interleaved timed pairs
(reference, default, …). `p9_rhs`: 20 batches of 100 calls, interleaved.

## Gradient time (run 2)

| Cell | States | Ref median / min ms | Fast median / min ms | Speed-up (ref/fast) |
|---|---:|---:|---:|---:|
| P7 | 3 | 0.059 / 0.053 | 0.076 / 0.068 | 0.78 |
| linear, n_age 4 | 16 | 0.902 / 0.865 | 0.798 / 0.784 | 1.13 |
| linear, n_age 8 | 32 | 1.538 / 1.504 | 0.914 / 0.882 | 1.68 |
| linear, n_age 16 | 64 | 2.918 / 2.890 | 1.566 / 1.537 | 1.86 |
| smooth, n_age 16 | 64 | 2.664 / 2.634 | 1.469 / 1.438 | 1.81 |

Solver statistics match the baseline (same RHS / accepted / rejected / saves). Step-tape
instruction count: **27 → 18** on every P9 cell; P7 **11 → 7**.

### Slopes (log-log of median gradient ms against state count)

| Fit | Reference | Fast |
|---|---:|---:|
| linear n_age 4, 8, 16 (states 16→32→64) | 0.85 | 0.49 |
| linear n_age 8, 16 (states 32→64) | 0.92 | 0.78 |
| linear states 16→64 (two-point) | 0.85 | 0.49 |

The Phase A exit target uses the 16→64 slope. Fast **0.49 ≤ 0.80** (met). The 8→16 slope (0.78)
is the fairer "runs pay" figure: at n_age 4 no index-array runs are stored (see below).

### Against JAX (committed B9 medians)

| Cell | Fast native (this run) | JAX (`results-p9.json`) | Speed-up (JAX/fast) |
|---|---:|---:|---:|
| linear 64 states | 1.566 ms | 2.018 ms | 1.29 |
| smooth 64 states | 1.469 ms | 1.713 ms | 1.17 |

Both meet the Phase A exit bar of **≥ 1.0× JAX** at 64 states (cross-file comparison, not a
same-run `bench-p9`).

## Per-RHS cost and tape share (run 3)

Tape share uses the corrected formula from the baseline
(`(fwd_ns × (forward − reverse) + vjp_ns × reverse) / gradient_ns`).

| Cell | Ref `rhs` / `rhs_vjp` ns | Fast `rhs` / `rhs_vjp` ns | Fwd / VJP speed-up | Tape share ref / fast |
|---|---:|---:|---:|---:|
| linear, n_age 4 | 184 / 423 | 152 / 363 | 1.21 / 1.17 | 0.92 / 0.89 |
| linear, n_age 8 | 346 / 746 | 165 / 429 | 2.10 / 1.74 | 0.98 / 0.85 |
| linear, n_age 16 | 592 / 1322 | 276 / 687 | 2.15 / 1.93 | 0.88 / 0.83 |
| smooth, n_age 16 | 590 / 1355 | 299 / 756 | 1.98 / 1.79 | 0.88 / 0.87 |

Tape share stays about **0.83 to 0.89** on the fast path (still most of the gradient). Per-RHS
work roughly halves at 64 states; at 16 states the gain is smaller (~1.2×), matching the smaller
gradient speed-up there.

## The n_age 4 finding

An earlier indicative run after the fast forward kernels alone reported the 16-state cell slower
than the A0 baseline (about 1.15 ms vs 0.80) while 64 states improved. **In-process A/B does not
reproduce a fast-slower-than-reference regression at n_age 4:** fast is **1.13×** the reference
(0.798 vs 0.902 ms). The 1.15-vs-0.80 comparison was cross-run drift against A0's indicative
absolute times (A0 itself drifted 2.9–4.6 ms at 64 states between runs).

Evidence for why the speed-up is small at n_age 4:

| Cell | `idx_runs` present | `code_runs` present | ws_len | active_ranges |
|---|---|---|---:|---:|
| P7 | 0 / 3 | 0 / 2 | 15 | 2 |
| linear n_age 4 | 0 / 6 | 1 / 2 | 190 | 7 |
| linear n_age 8 | 4 / 6 | 2 / 2 | 414 | 7 |
| linear n_age 16 | 4 / 6 | 2 / 2 | 1054 | 7 |

`index_runs` returns `None` unless `idx.len() >= 8`. At n_age 4 every flow edge list has length 4,
so gathers and scatters inside `FlowAccum` take the indexed path; only the FoI `N` segment-sum
codes (length 16) get runs. The remaining Phase A wins at this size are the fewer instructions
(27 → 18) and the slice kernels without run specialisation. No per-call allocation and no
recomputed run decompositions showed up: runs live in the pools, and `tape_noalloc` still covers
forward/reverse/`zero_active_adj`.

**No code fix.** The n_age 4 path is faster than reference. A small exact change (for example
lowering the run threshold from 8 to 4) might widen the 1.13× a little but is a spec change, not a
bugfix.

### P7 guardrail

P7 is the real small-model regression: fast **0.78×** reference (0.076 vs 0.059 ms). No index or
code runs, workspace length 15, seven instructions. The fast interpreter's per-instruction
overhead (layout/`fast_ok` checks, `Arg` matching, activity tests, multi-pass reverse) outweighs
the work. Track exit target "no slower than baseline + 5%" is **missed** against the in-process
reference (and against A0's ~0.050 ms indicative baseline). No small bitwise-exact fix presents
itself without a policy switch (for example "use the reference arm when N is tiny").

## Phase A exit targets

| Target | Result | Met? |
|---|---|---|
| Single gradient, P9-linear 64 states, ≥ 1.0× JAX | 1.29× vs committed JAX 2.018 ms | yes (indicative, cross-file) |
| P9-smooth 64 states, ≥ 1.0× JAX | 1.17× vs committed JAX 1.713 ms | yes (indicative, cross-file) |
| Native log-log slope, 16→64 states, ≤ 0.80 | 0.49 (8→16: 0.78) | yes |
| P7 gradient no slower than baseline + 5% | 0.78× reference (~+29%); fixed in card A6 to ~1.00× | **no** (A5); **yes** after A6 |
| Numerics exact against reference | `tape_equiv` 16/16 pass | yes |

Phase A still merges under the track rule "If Phase A misses the first row, it still merges when
exact and faster": here the first rows are met; the A5 miss was the P7 guardrail (closed in A6).

## What Phase B should take from this

- Tape share remains ~85%: B1 (drop 847 forward recomputes) and B4 (solver loops) still matter,
  but A already cut per-element cost enough that 64-state native beats the committed JAX numbers.
- The 16→64 slope of 0.49 is flattered by the weak n_age 4 point; plan Phase B targets against the
  8→16 slope (~0.78) or re-measure after any run-threshold change.
- P7's cheap-path policy is in card A6 (tiny-workspace reference fallback); B2's constant folding
  may still shrink the P7 tape further.
- A same-run `bench-p9` (`--out crates/summer4-py/bench/results-p9-phase-a.json`) should confirm
  the JAX comparison when a quiet window is available.

## Card A6: P7 small-model regression

Date: 2026-12-04. Fix for the P7 guardrail miss above. Attribution via `p7_attr` in
`crates/summer4-model/tests/perf_p9.rs` (each variant against `TapeOptions::reference()`,
interleaved). First attribution run exited 76 (scanners); ratios are the result.

### Attribution (P7, speed-up = ref/variant)

| Variant | Speed-up | Step instrs | Note |
|---|---:|---:|---|
| default (all on) | 0.78 | 7/11 | the regression |
| `fast_kernels` only | 0.70 | 11/11 | main cost |
| `fuse_flows` only | 1.19 | 7/11 | helps alone |
| `matvec_transpose` only | ~1.02 | 11/11 | no effect on P7 |
| `elide_identity_gather` only | ~1.00 | 11/11 | no effect on P7 |
| all but `fuse_flows` | 0.70 | 11/11 | same as fast alone |
| all but `fast_kernels` | 1.20 | 7/11 | lowering wins, reference interpreter |
| fast + fuse | 0.80 | 7/11 | fuse only partly offsets fast |
| `zero_active_adj` → full `fill` | ~0.80 | 7/11 | range zeroing is negligible on ws_len 15 |

The loss is the fast interpreter's per-instruction overhead on a 15-element, 7–11-instruction
tape (layout / `fast_ok` / `Arg` / activity), not fused flows or active-only zeroing. Quiet
re-measures with fuse kept and the interpreter falling back still sat about 0.94×: one-element
`FlowAccum`s are then slightly dearer than `FlowMass` + scatters.

### Fix (bitwise exact)

1. `Tape::tiny_fallback` (set in `into_lowered` when `fast_kernels` and `layout.len < 32`):
   `forward` / `reverse` / `zero_active_adj` take the reference path. `TapeOptions::fast_kernels`
   stays true so equivalence tests still see the flag; hand-built unit tapes leave the flag clear
   and keep exercising the slice kernels.
2. `lower_model`: when `n_states < 8`, force `fuse_flows` and `matvec_transpose` off so the tiny
   fallback uses the same instruction stream as the reference compile.

### Re-measure (`p9_scaling`)

Exit 0, "machine not fully quiet" — absolute times indicative; in-process ratios primary.

| Cell | States | Ref median / min ms | Fast median / min ms | Speed-up |
|---|---:|---:|---:|---:|
| P7 | 3 | 0.059 / 0.052 | 0.058 / 0.053 | 1.00 |
| linear, n_age 4 | 16 | 0.971 / 0.930 | 0.879 / 0.851 | 1.11 |
| linear, n_age 8 | 32 | 1.575 / 1.551 | 0.932 / 0.920 | 1.69 |
| linear, n_age 16 | 64 | 3.008 / 2.924 | 1.622 / 1.526 | 1.86 |
| smooth, n_age 16 | 64 | 2.679 / 2.555 | 1.466 / 1.392 | 1.83 |

P7 step instrs are again **11 / 11**. P9 cells keep the A5 instruction counts (18 / 27) and
speed-ups within run-to-run noise of the A5 table (absolute ms drift with the busy window).
Guardrail **P7 ≥ 0.95× reference: met** (1.00×).
