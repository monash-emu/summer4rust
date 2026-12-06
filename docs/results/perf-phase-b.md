# Performance track: Phase B measurement (card B5)

Date: 2026-12-05. Harness: `crates/summer4-model/tests/perf_p9.rs` (ignored tests
`p9_scaling` and `p9_rhs`) and `timing_p9` in `crates/summer4-outputs/tests/p9_likelihood.rs`.
Six arms interleaved in one process (`reference`, `phase_a`, `no_b1`, `no_b2`, `no_b4`,
`default`). Protocol: [perf-track.md](../specs/perf-track.md) section 3. Spec:
[perf-phase-b.md](../specs/perf-phase-b.md) section 8. Phase A numbers:
[perf-phase-a.md](perf-phase-a.md).

Code measured: Phase B complete (adjoint stage reuse, constant folds / literal masked multiply,
vectorised solver loops), with Phase A still on. `phase_a` = default with the three Phase B
switches off; ablation arms turn one Phase B switch off.

## Status of the numbers

| Run | Instrument | `devq bench --strict` exit | Notes | Status |
|---|---|---|---|---|
| 1 | `p9_scaling` | 0 | "machine not fully quiet" | discarded for tables (ratios agree) |
| 2 | `p9_scaling` | 0 | no quietness warning; load average ~5 | **strict** (tables below) |
| 1 | `p9_rhs` | 0 | "machine not fully quiet" | **indicative** |
| 1 | `timing_p9` | 0 | no quietness warning | **strict** |
| profile | `p9_scaling` + `tape-profile` | build (not a bench) | Interp fwd calls = formula | report only |
| 1–2 | `bench-p9` → `results-p9-phase-b.json` | 76 both | scanners busy | **indicative** |

In-process ratios are the primary Phase B result. Absolute ms from run 2 of `p9_scaling` and
from `timing_p9` are treated as strict; `p9_rhs` and `bench-p9` are indicative.

Setup: as A5 (P9 export params and Tsit5 run, daily saves 0..=210 of compartments and onset),
plus P7 (`new_infections`), plus **P9-linear n_age 16 with `Jumps::Auto`** (`linear_16_jumps`).
Per cell: 3 interleaved warm-up rounds, then 15 timed rounds over the six arms.

## Gradient time (`p9_scaling` run 2, strict)

| Cell | States | reference med/min | phase_a med/min | default med/min | phase_a/default |
|---|---:|---:|---:|---:|---:|
| P7 | 3 | 0.054 / 0.054 | 0.055 / 0.055 | 0.045 / 0.045 | 1.21 |
| linear, n_age 4 | 16 | 0.852 / 0.842 | 0.746 / 0.740 | 0.576 / 0.571 | 1.29 |
| linear, n_age 8 | 32 | 1.457 / 1.439 | 0.869 / 0.850 | 0.681 / 0.663 | 1.28 |
| linear, n_age 16 | 64 | 2.716 / 2.697 | 1.499 / 1.476 | 1.167 / 1.148 | 1.28 |
| smooth, n_age 16 | 64 | 2.463 / 2.447 | 1.411 / 1.395 | 1.066 / 1.050 | 1.32 |
| linear_16_jumps | 64 | 2.762 / 2.743 | 1.603 / 1.586 | 1.169 / 1.157 | 1.37 |

Headline: P9-linear 64 states **1.167 ms** default (phase_a 1.499 ms). Spec hoped for about
1.2–1.3 ms from A5's indicative 1.57 ms; measured Phase B is at the fast end of that window and
about **1.28×** phase_a in process.

### Per-item gains (ratios of medians)

| Cell | b1 (`no_b1`/default) | b2 (`no_b2`/default) | b4 (`no_b4`/default) | vs_ref |
|---|---:|---:|---:|---:|
| P7 | 1.20 | 1.00 | 0.98 | 1.20 |
| linear 16 | 1.23 | 1.05 | 1.01 | 1.48 |
| linear 32 | 1.21 | 1.03 | 1.03 | 2.14 |
| linear 64 | 1.22 | 1.02 | 1.04 | 2.33 |
| smooth 64 | 1.22 | 1.03 | 1.05 | 2.31 |
| linear_16_jumps | 1.22 | 1.06 | 1.05 | 2.36 |

Against the spec's P9-64 estimates (section 1): **B1 ~22%** (estimate 12–17%, model upper bound
was ~17%); **B2 ~2–4.5%** (estimate 2–4%); **B4 ~1–5%** (estimate 3–7%, least certain). B1
outperforms the time model; B4 sits at the low end but clears the keep bar (below).

### Ablation medians (ms) used for the ratios

| Cell | no_b1 | no_b2 | no_b4 | default |
|---|---:|---:|---:|---:|
| P7 | 0.055 | 0.045 | 0.045 | 0.045 |
| linear 16 | 0.707 | 0.603 | 0.583 | 0.576 |
| linear 32 | 0.827 | 0.699 | 0.700 | 0.681 |
| linear 64 | 1.428 | 1.190 | 1.208 | 1.167 |
| smooth 64 | 1.304 | 1.095 | 1.117 | 1.066 |
| linear_16_jumps | 1.421 | 1.236 | 1.232 | 1.169 |

### Slopes (log-log of median gradient ms against state count)

| Fit | phase_a | default |
|---|---:|---:|
| linear n_age 4, 8, 16 (states 16→32→64) | 0.50 | 0.51 |
| linear n_age 8, 16 (states 32→64) | 0.79 | 0.78 |
| linear states 16→64 (two-point) | 0.50 | 0.51 |

Phase B does not change the slope much vs phase_a (as expected: removing sweeps helps every size
equally). The 8→16 slope stays near A5's ~0.78.

### Against JAX

Cross-file vs committed B9 medians in `crates/summer4-py/bench/results-p9.json` (themselves
indicative):

| Cell | default native (`p9_scaling` strict) | JAX committed | Speed-up (JAX/native) |
|---|---:|---:|---:|
| linear 64 states | 1.167 ms | 2.018 ms | 1.73 |
| smooth 64 states | 1.066 ms | 1.713 ms | 1.61 |

Same-run `bench-p9` (two exit-76 runs; file
`crates/summer4-py/bench/results-p9-phase-b.json` is the faster second run, **indicative**):

| Cell | rust_native median | summer4_jit median | Speed-up |
|---|---:|---:|---:|
| linear 64 | 1.806 ms | 2.439 ms | 1.35 |
| smooth 64 | 1.464 ms | 1.961 ms | 1.34 |

Both beat the track's Phase A exit bar of ≥ 1.0× JAX; the same-run ratios are lower than the
cross-file comparison because this `bench-p9` window also inflated the JAX side less than B9's
committed medians (and more than the native `perf_p9` path).

## Sweep counts and profile cross-check

Solver statistics match Phase A on the jumps-off cells. Forward-sweep formulas
(reference `R+14A+2S`, default `R+7A−C+2S` with `C = A−1−jumps`):

| Cell | R | A | S | jumps | C | Fwd reference | Fwd default |
|---|---:|---:|---:|---:|---:|---:|---:|
| P7 | 248 | 38 | 61 | 0 | 37 | 902 | 599 |
| linear 16 | 1035 | 124 | 211 | 0 | 123 | 3193 | 2202 |
| linear 32 | 909 | 120 | 211 | 0 | 119 | 3011 | 2052 |
| linear 64 | 909 | 121 | 211 | 0 | 120 | **3025** | **2058** |
| smooth 64 | 735 | 108 | 211 | 0 | 107 | 2669 | 1806 |
| linear_16_jumps | 874 | 124 | 211 | 14 | 109 | 3032 | 2055 |

Reverse sweeps unchanged: `7A+S` (1058 at linear 64). Spec expectation at P9-64 jumps-off:
**3025 → 2058**; measured exactly.

With `--features tape-profile`, forward `Interp` call counts per gradient equal the default
forward-sweep formula on every P9 cell (2202 / 2052 / **2058** / 1806 / 2055). P7 has no
`Interp` on the step tape (0 vs formula 599); report only, as the spec says.

Step-tape instruction counts: P9 **default 16 / phase_a 18 / reference 27**; P7 **11 / 11 / 11**
(A6 tiny-model path; B2 does not shrink P7 further).

## Per-RHS cost and tape share (`p9_rhs`, indicative)

Default arm: `rhs`, full `rhs_vjp`, and reverse-alone (`rhs` once then `rhs_vjp_after_rhs`).
Tape share
`(fwd_ns × (R+S+7A−C) + vjp_ns × S + rev_ns × 7A) / grad_ns`:

| Cell | `rhs` / `rhs_vjp` / `rev` ns | Tape share | Grad ms (interleaved) |
|---|---:|---:|---:|
| linear 16 | 128 / 313 / 181 | 0.81 | 0.59 |
| linear 32 | 151 / 374 / 222 | 0.78 | 0.69 |
| linear 64 | 252 / 613 / 369 | 0.78 | 1.16 |
| smooth 64 | 260 / 675 / 386 | 0.80 | 1.07 |

Tape share after Phase B is about **0.78–0.81** (A5 fast path was ~0.83–0.89). Absolute
microbenchmark ns are lower than A5's (B2 + smaller workspace); the share drop matches removing
whole forward sweeps from the adjoint.

## `timing_p9` through `Problem` (strict)

Three arms interleaved (`reference`, `phase_a`, `default`):

| Case | reference grad ms | phase_a grad ms | default grad ms | phase_a/default |
|---|---:|---:|---:|---:|
| P7 | 0.052 | 0.053 | 0.043 | 1.22 |
| P9_linear | 2.707 | 1.460 | 1.136 | 1.29 |
| P9_smooth | 2.477 | 1.374 | 1.062 | 1.29 |

Same Phase B gain shape as `p9_scaling` (~1.22–1.29× over phase_a).

## P7 guardrail

Phase B does not re-litigate A6. Default is **faster** than phase_a and reference on P7
(~1.20× vs reference in `p9_scaling`; ~1.22× phase_a/default in `timing_p9`). B1 shows up even
on the tiny model; B2/B4 are noise there (ratios ≈ 1.00 / 0.98).

## Jumps-on cell

`linear_16_jumps`: 14 jump restarts, `C = 109`, forward sweeps 3032 → 2055. Phase B gain
**1.37×** over phase_a (slightly larger than jumps-off 1.28×). FSAL reuse correctly skips the
14 post-jump last stages. Equivalence covers this path (`l3_p9_jumps`, `l5_p9_linear_jumps`).

## B4 keep-or-revert

Spec: if `no_b4/default` is below 1.01 on **every** P9 cell, revert (default the switch off).
Measured `no_b4/default` (run 2):

| Cell | b4 gain |
|---|---:|
| linear 16 | 1.012 |
| linear 32 | 1.028 |
| linear 64 | 1.035 |
| smooth 64 | 1.048 |
| linear_16_jumps | 1.054 |

All ≥ 1.01. **Keep `solver_vector_loops` default on.** Gain is real but at the low end of the
3–7% estimate (about 1–5% of the gradient).

## Equivalence

Exact bitwise against `TapeOptions::reference()`: `tape_equiv` 16/16 and `tape_equiv_e2e` 19/19
(release), including `P9_linear_jumps`. No exceptions; no tolerances introduced.

## What Phase C should take from this

- Default P9-linear 64-state gradient is about **1.17 ms** native (`perf_p9`); tape share ~0.78.
  Remaining headroom is mostly per-instruction work (C1 superinstructions, C2 more folds) and
  opt-in non-exact hoists (D-perf-7).
- B1 delivered more than the hot-cache time model (~22% vs 12–17%); the seven stage workspaces
  did not eat the win.
- B4 is worth keeping but is not a large lever; do not spend Phase C effort on further loop
  interchanges of the same kind without a stronger measurement.
- Same-run `bench-p9` still needs a quiet window for a non-indicative JAX comparison; ratios
  already clear 1.3× in the tainted runs.
