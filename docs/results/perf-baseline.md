# Performance track: Rust-only baseline (card A0)

Date: 2026-12-04. Harness: `crates/summer4-model/tests/perf_p9.rs` (ignored tests `p9_scaling`
and `p9_rhs`). Protocol: [perf-track.md](../specs/perf-track.md) section 3. Spec:
[perf-phase-a.md](../specs/perf-phase-a.md), card A0.

Code measured: the tape interpreter before any Phase A change (the reference behaviour that
`TapeOptions::reference()` will preserve).

## Status of the numbers: indicative

The strict window was not clean, so treat every absolute time below as **indicative**. The ratios
(tape share, slope, sweep counts) agree across runs and are the result.

| Run | `devq bench --strict` exit | Notes | P9-linear 64-state gradient, median ms |
|---|---|---|---:|
| 1 | 76 (tainted) | macOS scanners busy during the bench | 3.337 |
| 2 | 0 | "machine not fully quiet" warning | 4.597 |
| 3 | 0 | "machine not fully quiet" warning (lighter) | 2.895 |

Run 3 is the table below (lowest interference, so closest to the quiet-machine time). Run 2 shows
how far the absolute time drifts on the shared build machine (up to 1.6x between runs); the
in-process ratios moved by about 0.05 or less. The warm run that the protocol puts before the
bench (step 3) was not done as a separate untimed invocation; run 1 played that part (it was
discarded as tainted) and runs 2 and 3 followed it. The first run of a new binary under
`--warmup` would be cleaner: card A5 should pass `--warmup` through `laptop.sh` or run the binary
once before the strict bench.

Setup: P9 (`summer4_parity::p9::p9`), parameters and Tsit5 run (rtol/atol, t 0 to 210) from the
first run of the P9 export, daily saves 0..=210 of `compartments` and `onset`, 3 warm-up and 30
timed calls of `prepare` + `run_with_tape` + `vjp` (all-ones save cotangents) per cell.

## Gradient time (run 3)

| Cell | States | Median ms | Min ms | RHS evals | Accepted | Rejected | Forward sweeps | Reverse sweeps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear, n_age 4 | 16 | 0.799 | 0.784 | 1035 | 124 | 48 | 3193 | 1079 |
| linear, n_age 8 | 32 | 1.423 | 1.350 | 909 | 120 | 31 | 3011 | 1051 |
| linear, n_age 16 | 64 | 2.895 | 2.714 | 909 | 121 | 30 | 3025 | 1058 |
| smooth, n_age 16 | 64 | 2.642 | 2.486 | 735 | 108 | 14 | 2669 | 967 |

Sweeps: forward = RHS evals + 14 x accepted + 2 x saves; reverse = 7 x accepted + saves (211
saves). The linear n_age 16 counts equal the P9P profile's (3025 and 1058).

Log-log slope of gradient time against states, linear: **0.93 over n_age 4, 8, 16** (1.03 over 8
to 16). Runs 1 and 2 gave 0.90 / 0.99 and 0.88 / 0.995. (The 64-state slope in perf-track
section 1, 0.96, is over 16 to 64 states.) Gradient time is therefore close to linear in
states: per-element work, not dispatch, dominates.

## Per-RHS cost and tape share (run 3)

| Cell | `rhs` ns | `rhs_vjp` ns | Tape share, spec formula | Tape share, without double count |
|---|---:|---:|---:|---:|
| linear, n_age 4 | 160 | 389 | 1.13 | 0.92 |
| linear, n_age 8 | 303 | 714 | 1.18 | 0.95 |
| linear, n_age 16 | 512 | 1486 | 1.10 | 0.91 |
| smooth, n_age 16 | 604 | 1481 | 1.17 | 0.94 |

`rhs` and `rhs_vjp` are medians of 20 batches of 100 calls at t = 50, y = y0.

The spec's formula, `(fwd_ns x forward sweeps + vjp_ns x reverse sweeps) / gradient_ns`, gives
values above 1. It double counts: `rhs_vjp` re-runs the step tape forward before each reverse
sweep (and `save_vjp` does the same for the save tape), so every reverse sweep already contains a
forward sweep, and the 14 x accepted term in the forward count includes those 7 x accepted
recomputes. The column "without double count" removes them
(`(fwd_ns x (forward - reverse) + vjp_ns x reverse) / gradient_ns`).

**Tape share of one gradient: about 0.90 to 0.95**, with the solver's stage combinations, error
norm, dense output and the per-gradient setup making up the remaining 5 to 10%. This is an upper
bound on the real share: the microbenchmark repeats one `(t, y)` with hot caches, and a save
evaluation is counted as one RHS sweep. Per-gradient tape time at 64 states is about 2.6 ms of
2.9 ms; that is `3025 x 512 ns` of forward-only plus `1058 x 1486 ns` of reverse, minus the
double count.

Reading Phase A's expected gain from this: if Phase A halves tape time, the gradient falls to
about 55% of baseline (a 1.8x speed-up, 2.9 to about 1.6 ms), the upper end of perf-track's
"about 1.8-2.2 ms" window. The window assumed a tape share of 60 to 80%.

## Instruction profile (`--features tape-profile`, indicative, not a bench)

`p9_scaling` with the feature prints per-instruction-kind call counts and time and a summary line.
Run in the same strict-bench mode (exit 0, "not fully quiet" warning). Per gradient at n_age 16
(linear):

| Kind | Forward calls | Forward us | Reverse calls | Reverse us |
|---|---:|---:|---:|---:|
| Binary.Mul | 15140 | 416 | 5305 | 399 |
| ScatterAdd | 24200 | 586 | 8464 | 201 |
| FlowMass | 12100 | 360 | 4232 | 211 |
| MatVec | 3025 | 226 | 1058 | 94 |
| SegmentSum | 6050 | 245 | 2116 | 74 |
| Binary.Div | 3025 | 124 | 1058 | 51 |
| MaskSelect | 6050 | 108 | 2116 | 40 |
| Interp | 3025 | 72 | 1058 | 20 |
| Gather, Unary, Zero | 3025 each | 50 each | 1058 each | 16-19 each |

Instruction calls per gradient: about 110 000 (115 000 at n_age 4, 98 000 for smooth). The
profiled gradient took 6.4 ms against 2.9 ms unprofiled, and the profiler's own timer cost (two
clock reads per call, 31 ns measured) times the call count is 3.4 ms. That is the whole
inflation. So **the profile gives no usable absolute share**: raw instruction time is 54% of the
profiled wall time, and subtracting the measured timer cost leaves about zero. Use it for the
ranking only: `ScatterAdd`, `Binary.Mul`, `FlowMass`, `MatVec` and `SegmentSum` carry the time
(these are the instructions Phase A targets). The per-RHS microbenchmark above is the tape-share
measurement. Timer overhead: about 31 ns per instruction call, which is more than the cost of
most instructions at n_age 4 (160 ns per RHS for 27 instructions, about 6 ns each).

## What the measurements say about the plan

- Tape share is about 90%, higher than perf-track section 1's inferred 60 to 80%. Phase A's tape
  work therefore bounds the gradient gain at about 1.8x for a halved tape, and Phase B's
  solver-side items (B4, 5 to 10% of the gradient in the plan) are at most 5 to 10% by this
  measurement.
- The spec's tape-share formula double counts; the A5 write-up should use the corrected form (or
  the harness should print only it).
- Slope 0.93 to 1.0 confirms the plan's reading: per-element work dominates, and the instruction
  count is constant across n_age (27 per RHS sweep).
- The baseline ms here (2.9 at 64 states) is below perf-track's table (3.1); both are indicative
  given the drift above.
