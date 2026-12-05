# Performance track: Phase C measurement (card C4)

Date: 2026-12-05. Harness: `crates/summer4-model/tests/perf_p9.rs` (ignored tests
`p9_scaling` and `p9_rhs`) and `timing_p9` in `crates/summer4-outputs/tests/p9_likelihood.rs`.
Six arms interleaved in one process (`reference`, `phase_b`, `no_c1`, `no_c2`, `no_c3`,
`default`). Protocol: [perf-track.md](../specs/perf-track.md) section 3. Spec:
[perf-phase-c.md](../specs/perf-phase-c.md) section 9. Phase B numbers:
[perf-phase-b.md](perf-phase-b.md).

Code measured: Phase C complete (O(1) activity index, `MulChain` fusion, register-blocked
`MatVecT`), with Phase A and B still on. `phase_b` = default with the three Phase C switches
off; ablation arms turn one Phase C switch off.

## Status of the numbers

| Run | Instrument | `devq bench --strict` exit | Notes | Status |
|---|---|---|---|---|
| 1 | `p9_scaling` | 0 | no quietness warning; load average ~2 | **strict** (tables below) |
| 2 | `p9_scaling` | 0 | no quietness warning; load average ~4 | agrees with run 1 |
| 1 | `p9_rhs` | 0 | no quietness warning | **strict** |
| 1 | `timing_p9` | 0 | no quietness warning | **strict** |
| profile | `p9_scaling` + `tape-profile` | build (not a bench) | Interp fwd calls = formula | report only |
| 1–2 | `bench-p9` → `results-p9-phase-c.json` | 76 both | scanners busy | **indicative** |

In-process ratios are the primary Phase C result. Absolute ms from run 1 of `p9_scaling`,
`p9_rhs`, and `timing_p9` are treated as strict; `bench-p9` is indicative.

Setup: as B5 (P9 export params and Tsit5 run, daily saves 0..=210 of compartments and onset),
plus P7 (`new_infections`), plus **P9-linear n_age 16 with `Jumps::Auto`** (`linear_16_jumps`).
Per cell: 3 interleaved warm-up rounds, then 15 timed rounds over the six arms.

## Gradient time (`p9_scaling` run 1, strict)

| Cell | States | reference med/min | phase_b med/min | default med/min | phase_b/default |
|---|---:|---:|---:|---:|---:|
| P7 | 3 | 0.056 / 0.051 | 0.048 / 0.043 | 0.047 / 0.043 | 1.01 |
| linear, n_age 4 | 16 | 0.937 / 0.911 | 0.672 / 0.657 | 0.607 / 0.584 | 1.11 |
| linear, n_age 8 | 32 | 1.594 / 1.506 | 0.779 / 0.752 | 0.666 / 0.651 | 1.17 |
| linear, n_age 16 | 64 | 2.946 / 2.722 | 1.242 / 1.174 | 1.036 / 0.984 | 1.20 |
| smooth, n_age 16 | 64 | 2.622 / 2.528 | 1.133 / 1.044 | 0.957 / 0.922 | 1.18 |
| linear_16_jumps | 64 | 2.932 / 2.661 | 1.241 / 1.201 | 1.034 / 0.982 | 1.20 |

Headline: P9-linear 64 states **1.036 ms** default (phase_b 1.242 ms). Spec hoped for about
1.00–1.06 ms from B5's 1.167 ms; measured Phase C lands in that window and is about **1.20×**
phase_b in process (~20% wall-clock, above the 9–15% estimate — see keep-or-revert).

### Per-item gains (ratios of medians)

| Cell | c1 (`no_c1`/default) | c2 (`no_c2`/default) | c3 (`no_c3`/default) | vs_ref |
|---|---:|---:|---:|---:|
| P7 | 1.020 | 1.005 | 0.974 | 1.170 |
| linear 16 | 1.032 | 1.053 | 1.019 | 1.544 |
| linear 32 | 1.041 | 1.053 | 1.051 | 2.393 |
| linear 64 | 1.035 | 1.036 | 1.100 | 2.843 |
| smooth 64 | 1.029 | 1.031 | 1.092 | 2.739 |
| linear_16_jumps | 1.039 | 1.033 | 1.107 | 2.837 |

Against the spec's P9-64 estimates (section 1): **C1 ~3.5%** (estimate 4–6%); **C2 ~3.6%**
(estimate 3–5%); **C3 ~10%** (estimate 2–4%). C3 is the surprise: register-blocked `MatVecT`
delivers far more than the arithmetic estimate. At 16 states C2 leads (~5%), as expected.

### Ablation medians (ms) used for the ratios

| Cell | no_c1 | no_c2 | no_c3 | default |
|---|---:|---:|---:|---:|
| P7 | 0.048 | 0.048 | 0.046 | 0.047 |
| linear 16 | 0.626 | 0.639 | 0.618 | 0.607 |
| linear 32 | 0.693 | 0.701 | 0.700 | 0.666 |
| linear 64 | 1.072 | 1.073 | 1.140 | 1.036 |
| smooth 64 | 0.985 | 0.987 | 1.046 | 0.957 |
| linear_16_jumps | 1.074 | 1.068 | 1.145 | 1.034 |

### Slopes (log-log of median gradient ms against state count)

| Fit | phase_b | default |
|---|---:|---:|
| linear n_age 4, 8, 16 (states 16→32→64) | 0.44 | 0.39 |
| linear n_age 8, 16 (states 32→64) | 0.67 | 0.64 |
| linear states 16→64 (two-point) | 0.44 | 0.39 |

Phase C lowers the 8→16 slope slightly vs phase_b (C1 and C3 grow with `k^2`). The 16→64
two-point slope is **0.39**, well under the track-end target of 0.70.

### Against JAX

Cross-file vs committed B9 medians in `crates/summer4-py/bench/results-p9.json` (themselves
indicative):

| Cell | default native (`p9_scaling` strict) | JAX committed | Speed-up (JAX/native) |
|---|---:|---:|---:|
| linear 64 states | 1.036 ms | 2.018 ms | 1.95 |
| smooth 64 states | 0.957 ms | 1.713 ms | 1.79 |

Same-run `bench-p9` (two exit-76 runs; file
`crates/summer4-py/bench/results-p9-phase-c.json` is the faster second run, **indicative**):

| Cell | rust_native median | summer4_jit median | Speed-up |
|---|---:|---:|---:|
| linear 64 | 1.157 ms | 2.047 ms | 1.77 |
| smooth 64 | 1.003 ms | 1.722 ms | 1.72 |

Both beat the track's Phase A exit bar of ≥ 1.0× JAX and the track-end bar of ≥ 1.3× (cross-file
and same-run).

## Sweep counts and profile cross-check

Solver statistics match Phase B on every cell. Forward-sweep formulas unchanged
(reference `R+14A+2S`, default `R+7A−C+2S` with `C = A−1−jumps`):

| Cell | R | A | S | jumps | C | Fwd reference | Fwd default |
|---|---:|---:|---:|---:|---:|---:|---:|
| P7 | 248 | 38 | 61 | 0 | 37 | 902 | 599 |
| linear 16 | 1035 | 124 | 211 | 0 | 123 | 3193 | 2202 |
| linear 32 | 909 | 120 | 211 | 0 | 119 | 3011 | 2052 |
| linear 64 | 909 | 121 | 211 | 0 | 120 | **3025** | **2058** |
| smooth 64 | 735 | 108 | 211 | 0 | 107 | 2669 | 1806 |
| linear_16_jumps | 874 | 124 | 211 | 14 | 109 | 3032 | 2055 |

Reverse sweeps unchanged: `7A+S` (1058 at linear 64).

With `--features tape-profile`, forward `Interp` call counts per gradient equal the default
forward-sweep formula on every P9 cell (2202 / 2052 / **2058** / 1806 / 2055). P7 has no
`Interp` on the step tape (0 vs formula 599); report only.

Step-tape instruction counts: P9 **default 13 / phase_b 16 / reference 27**; P7 **11 / 11 / 11**
(A6 tiny-model path; C2 does not run on tiny tapes). Default step tape has exactly one
`MulChain` on every P9 cell (`PERF diag … mul_chains 1`).

## Per-RHS cost, zeroing, and tape share (`p9_rhs`, strict)

`phase_b` and `default` arms: `rhs`, full `rhs_vjp`, and reverse-alone (`rhs` once then
`rhs_vjp_after_rhs`). Tape share
`(fwd_ns × (R+S+7A−C) + vjp_ns × S + rev_ns × 7A) / grad_ns`. `zero_ns` is median ns per
`zero_active_adj` call on the default arm after one `rhs`.

| Cell | Arm | `rhs` / `rhs_vjp` / `rev` ns | Tape share | Grad ms |
|---|---|---:|---:|---:|
| linear 16 | phase_b | 140 / 378 / 224 | 0.82 | 0.68 |
| linear 16 | default | 129 / 324 / 189 | 0.81 | 0.60 |
| linear 32 | phase_b | 160 / 428 / 266 | 0.78 | 0.78 |
| linear 32 | default | 145 / 359 / 219 | 0.78 | 0.68 |
| linear 64 | phase_b | 265 / 681 / 420 | 0.80 | 1.24 |
| linear 64 | default | 215 / 535 / 332 | 0.77 | 1.02 |
| smooth 64 | phase_b | 279 / 716 / 447 | 0.81 | 1.16 |
| smooth 64 | default | 229 / 575 / 355 | 0.79 | 0.95 |

| Cell | `zero_ns` | active_elems | active_ranges | `zero_share` |
|---|---:|---:|---:|---:|
| linear 16 | 22 | 106 | 8 | 0.039 |
| linear 32 | 19 | 194 | 8 | 0.030 |
| linear 64 | 30 | 370 | 8 | 0.031 |
| smooth 64 | 31 | 402 | 8 | 0.031 |

Tape share after Phase C is about **0.77–0.81**. `zero_share` is about **3%** at 32–64 states
(and ~4% at 16): at the Phase D threshold the spec named for a compact adjoint layout.

## Profile ranking (before and after)

Before (spec section 1.1, Phase B default, P9-linear 64): `FlowAccum` 34.6%, `Binary.Mul` 17.9%,
`MatVecT` 17.0%, `SegmentSum` 9.2%, then `Interp` / `Div` / `MaskSelect` / `Unary` / `Zero`.
`MatVecT` reverse/forward per-call ratio: **1.03 / 1.62 / 1.76** at `k` = 4 / 8 / 16.

After (this card's `tape-profile` run, default arm, P9-linear 64; ratios and differences only —
timers inflate absolute ns):

| Kind | fwd calls | fwd us | rev calls | rev us | share of profiled instruction time |
|---|---:|---:|---:|---:|---:|
| `FlowAccum` | 8232 | 301.7 | 4232 | 173.7 | 44.3% |
| `SegmentSum` | 4116 | 87.3 | 2116 | 41.7 | 12.0% |
| `MulChain` | 2058 | 46.4 | 1058 | 55.9 | 9.5% |
| `MatVecT` | 2058 | 46.5 | 1058 | 27.3 | 6.9% |
| `Interp` | 2058 | 38.8 | 1058 | 24.4 | 5.9% |
| `Binary.Div` | 2058 | 36.5 | 1058 | 25.6 | 5.8% |
| `Binary.Mul` | 2073 | 35.3 | 1073 | 23.0 | 5.4% |
| `Unary` | 2058 | 35.9 | 1058 | 19.0 | 5.1% |
| `Zero` | 2058 | 37.7 | 1058 | 16.1 | 5.0% |

`MatVecT` reverse/forward per-call ratio after C1+C3: **1.09 / 1.10 / 1.14** at `k` = 4 / 8 / 16
(near 1, as hoped). The three former `Mul`/`MaskSelect` instructions are one `MulChain` row;
remaining `Binary.Mul` is the scalar `beta0 × exp` (and run-tape work).

## `timing_p9` through `Problem` (strict)

Three arms interleaved (`reference`, `phase_b`, `default`):

| Case | reference grad ms | phase_b grad ms | default grad ms | phase_b/default |
|---|---:|---:|---:|---:|
| P7 | 0.055 | 0.047 | 0.047 | 1.00 |
| P9_linear | 2.989 | 1.283 | 1.056 | 1.21 |
| P9_smooth | 2.695 | 1.182 | 0.979 | 1.21 |

Same Phase C gain shape as `p9_scaling` (~1.21× over phase_b on P9).

## P7 guardrail

Nothing in Phase C runs on P7 (tiny-model path: no `MulChain`, no blocked `MatVecT` work that
matters, activity index on a 14-element workspace). Measured `phase_b/default` = **1.007** in
`p9_scaling` and **0.995** in `timing_p9` — inside the 0.97–1.03 band. `reference/default` =
**1.17**, same shape as B5 (~1.20): the post-A6 tiny path is already faster than the reference
interpreter, so the spec's 0.95–1.05 band for `reference/default` does not describe the
post-A6/B baseline (see contradictions).

## Jumps-on cell

`linear_16_jumps`: 14 jump restarts, `C = 109`, forward sweeps 3032 → 2055. Phase C gain
**1.20×** over phase_b (same as jumps-off). Equivalence covers this path (`l3_p9_jumps`,
`l5_p9_linear_jumps`).

## Keep-or-revert per item

Spec: if `no_cX/default` is below 1.01 on **every** P9 cell of the strict run, set that item's
`TapeOptions` field default off (keep the code). Measured `no_cX/default` (run 1):

| Cell | c1 | c2 | c3 |
|---|---:|---:|---:|
| linear 16 | 1.032 | 1.053 | 1.019 |
| linear 32 | 1.041 | 1.053 | 1.051 |
| linear 64 | 1.035 | 1.036 | 1.100 |
| smooth 64 | 1.029 | 1.031 | 1.092 |
| linear_16_jumps | 1.039 | 1.033 | 1.107 |

All ≥ 1.01 on every P9 cell. **Keep `activity_index`, `fuse_mul_chains`, and `matvec_blocked`
default on.** No `TapeOptions` default change in this card.

## Equivalence

Exact bitwise against `TapeOptions::reference()`: `tape_equiv` 17/17 and `tape_equiv_e2e` 19/19
(release), including `P9_linear_jumps`. No exceptions; no tolerances introduced. Step sequences
and inference unchanged (Phase C is exact).

## What the measurements contradict in the spec

- **Total Phase C gain at P9-64:** estimated 9–15%; measured ~**20%** (`phase_b/default` 1.20).
  Absolute default 1.036 ms still sits in the 1.00–1.06 ms window because phase_b in this run
  (1.242 ms) is a little above B5's 1.167 ms.
- **C3 estimate:** 2–4% at 64 states; measured ~**10%**. The blocked accumulator is a much
  larger lever than the 10–15 ns/sweep sketch.
- **C1 estimate:** 4–6% at 64 states; measured ~**3.5%** (still clears the keep bar; profile
  confirms the reverse/forward `MatVecT` ratio fell from 1.76 to ~1.14).
- **P7 `reference/default` band 0.95–1.05:** not meaningful after A6; measured ~1.17 as in B5.
  The operative Phase C guardrail is `phase_b/default` ≈ 1, which holds.
- **`zero_share`:** about 3% at P9-64 — at the threshold the spec named for a later compact
  layout decision.

## What Phase D should take from this

- Default P9-linear 64-state gradient is about **1.04 ms** native (`perf_p9`); tape share ~0.77.
- `FlowAccum` is now ~44% of profiled instruction time — the largest remaining lever inside the
  tape.
- Adjoint zeroing is ~3% (`zero_share`); a compact layout (constants first, one active range) is
  worth measuring if a later phase needs another few percent.
- C3's outsized gain suggests further register-resident kernels (for example `FlowAccum` over a
  fixed small `K`) are the natural next exact moves; order-changing rewrites still need section
  7.2 of the Phase C spec.
