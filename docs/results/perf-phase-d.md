# Performance track: Phase D measurement (cards D4 / D5)

Date: 2026-12-05. Harness: `crates/summer4-model/tests/perf_p9.rs` (ignored tests
`p9_scaling`, `p9_rhs`, `p9_lanes_probe`) and `timing_p9` in
`crates/summer4-outputs/tests/p9_likelihood.rs`. Arms interleaved in one process
(`reference`, `phase_c`, `default`, `obs_cot`, `obs_saves`, `grid`). Protocol:
[perf-track.md](../specs/perf-track.md) section 3. Spec:
[perf-phase-d.md](../specs/perf-phase-d.md) sections 5.6, 7.1, 8. Phase C numbers:
[perf-phase-c.md](perf-phase-c.md).

Code measured: Phase D complete (sliced save tape default-on; opt-in frozen step
grid; D2 probe arms; lanes probe). `phase_c` = default with `slice_save_tape =
false`.

## Status of the numbers

| Run | Instrument | `devq bench --strict` exit | Notes | Status |
|---|---|---|---|---|
| 1 | `p9_scaling` (laptop) | 76 then 76 | scanners (XProtect) | indicative |
| 2 | `p9_scaling` (laptop) | 0 | no quietness warning; load ~2.2 | **strict** (tables below) |
| 1 | `p9_rhs` (laptop) | 0 | no quietness warning | **strict** |
| 1 | `p9_lanes_probe` | 0 / 76 | not fully quiet on both machines | **indicative** |
| 1 | `timing_p9` | 0 with not-fully-quiet | both machines | **indicative** |
| 1 | `bench-p9` → `results-p9-phase-d.json` | 0 with not-fully-quiet | | **indicative** |
| E3 | `roughness_p9` | build (not a bench) | | report |
| E5 | `inference_p9` grid | build (not a bench) | | report |
| E4 | NUTS split/grid | build (not a bench) | local fallback (laptop SSH flaky) | report |

In-process ratios from the strict `p9_scaling` / `p9_rhs` runs are the primary Phase D
result. Absolute ms from those two are treated as strict; everything else is labelled
indicative or report-only.

## Gradient time (`p9_scaling` run 2, strict)

| Cell | States | reference med/min | phase_c med/min | default med/min | grid med/min | phase_c/default |
|---|---:|---:|---:|---:|---:|---:|
| P7 | 3 | 0.052 / 0.051 | 0.044 / 0.044 | 0.042 / 0.041 | 0.039 / 0.039 | 1.057 |
| linear, n_age 4 | 16 | 0.850 / 0.837 | 0.560 / 0.557 | 0.484 / 0.476 | 0.432 / 0.429 | 1.155 |
| linear, n_age 8 | 32 | 1.446 / 1.430 | 0.638 / 0.621 | 0.549 / 0.530 | 0.515 / 0.499 | 1.161 |
| linear, n_age 16 | 64 | 2.720 / 2.697 | 0.995 / 0.979 | 0.860 / 0.848 | 0.806 / 0.789 | 1.158 |
| smooth, n_age 16 | 64 | 2.474 / 2.441 | 0.926 / 0.919 | 0.788 / 0.767 | 0.754 / 0.739 | 1.176 |
| linear_16_jumps | 64 | 2.767 / 2.743 | 1.012 / 1.005 | 0.878 / 0.866 | 0.840 / 0.823 | 1.153 |

Headline: P9-linear 64 states **0.860 ms** default (phase_c 0.995 ms). Spec hoped for about
0.89–0.93 ms from C4's 1.036 ms; measured Phase D default is about **1.16×** phase_c in
process (~14% wall-clock, in the 10–14% estimate). Absolute default is below C4's 1.036 ms
because this machine/run is faster; the in-process ratio is the keep/revert signal.

### Per-item gains (ratios of medians)

| Cell | phase_d (`phase_c`/default) | obs_cot | obs_saves | vs_ref | grid (`default`/grid) |
|---|---:|---:|---:|---:|---:|
| P7 | 1.057 | n/a | n/a | 1.248 | 1.054 |
| linear 16 | 1.155 | 1.023 | 1.061 | 1.755 | 1.120 |
| linear 32 | 1.161 | 1.011 | 1.065 | 2.632 | 1.066 |
| linear 64 | 1.158 | 1.018 | 1.084 | 3.164 | 1.066 |
| smooth 64 | 1.176 | 1.027 | 1.079 | 3.141 | 1.045 |
| linear_16_jumps | 1.153 | 1.016 | 1.067 | 3.153 | 1.045 |

D2 (sliced save) delivers **15–18%** on P9 (estimate 10–14%). Grid at the recording point
saves **3–12%** (estimate 2–5%; P7 and 16-state linear are at the high end). Every
`default/grid >= 0.99` (speed go criterion).

### Probe / grid medians (ms) used for the ratios

| Cell | obs_cot | obs_saves | grid | default |
|---|---:|---:|---:|---:|
| linear 16 | 0.474 | 0.456 | 0.432 | 0.484 |
| linear 32 | 0.543 | 0.516 | 0.515 | 0.549 |
| linear 64 | 0.845 | 0.793 | 0.806 | 0.860 |
| smooth 64 | 0.767 | 0.730 | 0.754 | 0.788 |
| linear_16_jumps | 0.864 | 0.823 | 0.840 | 0.878 |

### Slopes (log-log of median gradient ms against state count)

| Fit | phase_c | default |
|---|---:|---:|
| linear n_age 4, 8, 16 (states 16→32→64) | 0.415 | 0.414 |
| linear n_age 8, 16 (states 32→64) | 0.642 | 0.647 |
| linear states 16→64 (two-point) | 0.415 | 0.414 |

### Against JAX

Same-run `bench-p9` (exit 0 with not-fully-quiet; file
`crates/summer4-py/bench/results-p9-phase-d.json`, **indicative**):

| Cell | rust_native median | summer4_jit median | Speed-up |
|---|---:|---:|---:|
| linear 64 | 0.984 ms | 2.092 ms | 2.13 |
| smooth 64 | 0.851 ms | 1.769 ms | 2.08 |

Cross-file vs strict `p9_scaling` default: linear 64 **0.860 ms** / committed B9 JAX 2.018 ms
≈ 2.35× (cross-file). Track-end bar ≥ 1.3× is cleared on both.

## Sweep counts and save-tape sizes

Solver statistics match Phase C on every cell. Save-tape instruction counts:

| Cell | default save instrs | phase_c save instrs |
|---|---:|---:|
| P7 | 5 | 11 |
| every P9 plan (`compartments`+`onset`) | **1** | 13 |

P9 default save tape is exactly one `FlowAccum` (spec 4.3).

| Cell | R | A | rejected | S | jumps | C | Fwd default |
|---|---:|---:|---:|---:|---:|---:|---:|
| P7 | 248 | 38 | 3 | 61 | 0 | 37 | 599 |
| linear 16 | 1035 | 124 | 48 | 211 | 0 | 123 | 2202 |
| linear 32 | 909 | 120 | 31 | 211 | 0 | 119 | 2052 |
| linear 64 | 909 | 121 | 30 | 211 | 0 | 120 | **2058** |
| smooth 64 | 735 | 108 | 14 | 211 | 0 | 107 | 1806 |
| linear_16_jumps | 874 | 124 | 17 | 211 | 14 | 109 | 2055 |

## Per-RHS cost and save share (`p9_rhs`, strict)

| Cell | Arm | `rhs` / `rhs_vjp` / `rev` ns | Tape share | Grad ms | `save_ns` / `save_vjp_ns` | save share |
|---|---|---:|---:|---:|---:|---:|
| linear 16 | phase_c | 121 / 305 / 172 | 0.82 | 0.56 | 117 / 311 | 0.206 |
| linear 16 | default | 115 / 305 / 171 | 0.94 | 0.47 | 19 / 49 | 0.038 |
| linear 32 | phase_c | 138 / 347 / 235 | 0.81 | 0.65 | 135 / 357 | 0.205 |
| linear 32 | default | 146 / 345 / 212 | 0.94 | 0.56 | 22 / 68 | 0.042 |
| linear 64 | phase_c | 206 / 511 / 316 | 0.77 | 0.99 | 219 / 548 | 0.211 |
| linear 64 | default | 205 / 516 / 314 | 0.88 | 0.86 | 29 / 101 | **0.039** |
| smooth 64 | phase_c | 215 / 542 / 335 | 0.78 | 0.92 | 220 / 567 | 0.232 |
| smooth 64 | default | 237 / 537 / 333 | 0.95 | 0.79 | 29 / 99 | 0.042 |

Save share of the gradient falls from about **21%** (phase_c) to about **4%** (default) at
P9-64: the slice removes almost all of the save-tape work, as designed.

## `timing_p9` through `Problem` (indicative)

Local retry (exit 0, not-fully-quiet warning; ratios agree with strict `p9_scaling`):

| Case | reference grad ms | phase_c grad ms | default grad ms | grid grad ms | phase_c/default | default/grid |
|---|---:|---:|---:|---:|---:|---:|
| P7 | 0.057 | 0.048 | 0.047 | 0.044 | 1.033 | 1.055 |
| P9_linear | 3.038 | 1.073 | 0.913 | 0.862 | 1.176 | 1.059 |
| P9_smooth | 2.750 | 0.992 | 0.838 | 0.807 | 1.184 | 1.038 |

## P7 guardrail

`phase_c/default` = **1.057** in strict `p9_scaling` and **1.033** in indicative
`timing_p9` — inside the 0.97–1.10 band. D2's slice shortens P7's save tape (11→5) but the
infection flow still needs the FoI, so the gain is small as expected.

## Jumps-on cell

`linear_16_jumps`: 14 jump restarts, phase_d gain **1.153×**, grid gain **1.045×**. Same
shape as jumps-off.

## Keep-or-revert for D2

Spec: if `phase_c/default` is below 1.01 on **every** P9 cell of the strict run, switch
`slice_save_tape` off by default (keep the code). Measured (strict run 2):

| Cell | phase_c/default |
|---|---:|
| linear 16 | 1.155 |
| linear 32 | 1.161 |
| linear 64 | 1.158 |
| smooth 64 | 1.176 |
| linear_16_jumps | 1.153 |

All ≥ 1.01. **Keep `slice_save_tape` default on.** No `TapeOptions` default change.

## D2 probe / D-perf-13 (accumulator states)

Gate: if `default / obs_saves < 1.05` on P9-linear 64 states in the strict run, close the
accumulator design for performance.

Strict linear 64: `default / obs_saves` = **1.084** (≥ 1.05). Every other P9 cell is also
above 1.05 (1.061–1.079). **D-perf-13 stays open for a maintainer modelling decision** (exact
integrals vs summer4's trapezoid); the remaining speed case after D2 is about 6–8% upper
bound before accumulator-state cost.

## Roughness scan (E3)

`P9_linear_jumps`, centre = summer4 posterior mean, 2001 points on `u ∈ [-0.5, 0.5]` in three
directions.

| Direction | Adaptive step flips (of 2000) | Adaptive `m2` / largest `|d2|` | Grid `m2` / largest `|d2|` | Spikes (`|d2| > 100 m2`) |
|---|---:|---:|---:|---|
| `beta0` | 78 | 5.89e-4 / 2.18e-3 | 5.89e-4 / 2.18e-3 | 0 / 0 |
| `rw_z_07` | 32 | 6.13e-5 / 1.21e-4 | 6.13e-5 / 1.21e-4 | 0 / 0 |
| random | 72 | 1.76e-4 / 4.04e-4 | 1.76e-4 / 4.04e-4 | 0 / 0 |

Largest adaptive discontinuity ≈ **0.002** log-density units (≪ 1, and five-plus orders below
numpyro's divergence threshold of 1000). Step flips happen, but they do not move the
log-density enough to explain divergences. Grid mode has no step-change spikes (asserted).
Away from the recording point the grid reports many over-tolerance solves
(`calls_over_tol/calls` ≈ 0.74 over the three scans; `max_err_norm` up to ≈ 3.7).

## Inference under the grid (E5)

`p9_linear_jumps_grid_inference_is_unchanged`: IS efficiency **0.999998**, worst mean shift
**1.09e-4** posterior sd (bound 0.05). Passes. Over the 800 draws:
`calls_over_tol/calls = 800/800 = 1.0`, `max_err_norm ≈ 91`. So a grid recorded at the
posterior mean is still a valid importance-sampling proposal for the adaptive target, but
almost every other draw exceeds the recording tolerances — accuracy/inference of the
*sampled* density under a frozen grid is a different question (E4).

## NUTS divergences (E4)

P9-linear with jump times, 600+800, 4 vectorized chains, dense mass, target_accept 0.95,
max tree depth 8, `likelihood="rust"`. Control = `P9_SPLIT=1`; grid = `P9_GRID=1` (implies
split). Split control reproduces SJ6's single-call counts (seed 0: 48; seed 1: 27).

Because `calls_over_tol/calls ≈ 1.0` at `P9_GRID_SCALE=1.0`, the grid arm was rerun at
`P9_GRID_SCALE=0.5` before the verdict (spec 5.6). Primary verdict uses scale 0.5; scale 1.0
is reported for completeness.

### Control (`P9_SPLIT=1`)

| | seed 0 | seed 1 |
|---|---|---|
| wall (s) | 334 | 303 |
| divergences | **48** of 3200 | **27** of 3200 |
| per chain | 21, 1, 17, 9 | 0, 7, 9, 11 |
| max-depth hits | 27 (19, 2, 4, 2) | 36 (36, 0, 0, 0) |
| mean leapfrog steps | 101.4 | 102.8 |
| final step size | 0.030, 0.039, 0.053, 0.049 | 0.031, 0.042, 0.045, 0.050 |
| min ESS / max r-hat | 486 / 1.0032 | 510 / 1.0056 |
| posterior assertions | pass | pass |

`Dc = 48 + 27 = 75` of 6400.

### Grid, scale 1.0

| | seed 0 | seed 1 |
|---|---|---|
| grid steps | 122 | 123 |
| wall (s) | 302 | 289 |
| divergences | 30 of 3200 | **258** of 3200 |
| per chain | 11, 0, 4, 15 | 0, 5, 18, **235** |
| max-depth hits | 23 | 45 |
| mean leapfrog steps | 101.4 | 97.8 |
| min ESS / max r-hat | 446 / 1.0037 | **25 / 1.160** |
| `calls_over_tol/calls` | 1.000 | 1.000 |
| posterior assertions | pass | **fail** (divergences, ESS, r-hat) |

### Grid, scale 0.5 (verdict arm)

| | seed 0 | seed 1 |
|---|---|---|
| grid steps | 136 | 134 |
| wall (s) | 309 | 296 |
| divergences | **29** of 3200 | **38** of 3200 |
| per chain | 11, 1, 13, 4 | 3, 8, 14, 13 |
| max-depth hits | 20 (19, 1, 0, 0) | 37 (34, 2, 1, 0) |
| mean leapfrog steps | 101.5 | 104.1 |
| final step size | same as control (warmup) | same as control |
| min ESS / max r-hat | 635 / 1.0035 | 455 / 1.0047 |
| `calls_over_tol/calls` | 0.998 | 0.999 |
| posterior assertions | pass | pass |

`Dg = 29 + 38 = 67` of 6400.

### Divergence verdict

| Criterion | Value | Holds? |
|---|---|---|
| supported: `Dg ≤ 0.6 Dc` and `Dg ≤ 40` | 67 ≤ 45? 67 ≤ 40? | no |
| refuted: `Dg ≥ 0.8 Dc` | 67 ≥ 60 | **yes** |

**Verdict: refuted.** A frozen step grid does not explain (or remove) P9-linear's divergence
excess. E3's magnitudes already predicted this (largest flip ≈ 0.002 ≪ 1000). At scale 1.0
seed 1 the grid made sampling *worse* (one chain with 235 divergences); scale 0.5 restores
posterior health but leaves `Dg ≈ Dc`. **D-perf-12 (frozen-grid sampling protocol) is not
recommended** as the P9-linear default; keep the API opt-in (D-perf-11). Over-tolerance stays
near 100% even at scale 0.5: away from the recording point the frozen discretisation routinely
exceeds `rtol`/`atol`, which matters for accuracy of the sampled density even when IS at the
posterior mean (E5) looks fine.

## D3 lanes probe and gate

`p9_lanes_probe` (**indicative**; projected_L4 is a fit of in-process ns, load-sensitive in
level but not in the ≥ 0.25 call):

| Source | `fixed_share` | `projected_L2` | `projected_L4` |
|---|---:|---:|---:|
| laptop (not quiet) | 0.658 | 0.329 | 0.493 |
| local retry (exit 76) | 0.570 | 0.285 | 0.427 |

Gate (section 7.1), all three required:

| # | Condition | Outcome |
|---|---|---|
| 1 | D1 mechanics + inference (E5; E4 grid posterior assertions) | mechanics and E5 pass; E4 at scale 0.5 passes assertions (scale 1.0 seed 1 does not). Shared grid is usable for lockstep at scale 0.5 |
| 2 | `projected_L4 ≥ 0.25` | **holds** (0.43–0.49 indicative) |
| 3 | a workload where chains outnumber free cores is named | **not named** in this card |

**D3 does not start** (D-perf-14): gate 3 is unmet, and the divergence verdict is refuted so
D3's case would rest on throughput alone pending a named core-bound workload and maintainer
confirmation.

## Equivalence

D2 exact bitwise against `TapeOptions::reference()` / `slice_save_tape = false`: checked by
`tape_equiv` and `tape_equiv_e2e` after this write-up (release). No exceptions expected on the
corpus; grid remains opt-in and is judged by 0005 (E5 / E4), not bitwise parity away from the
recording point.

## What the measurements contradict in the spec

- **Absolute default ms at P9-64:** estimate 0.89–0.93 from C4's 1.036; strict default here is
  **0.860 ms** (machine faster than C4's). The in-process `phase_c/default = 1.158` matches the
  10–14% estimate.
- **D2 gain:** estimate 10–14%; measured **~16%** at P9-64 (and up to ~18% on smooth).
- **Grid gain at the recording point:** estimate 2–5%; measured **4.5–12%** depending on cell
  (rejected-attempt share).
- **Divergence hypothesis:** predicted "no change" / likely refuted; measured **refuted**
  (`Dg/Dc ≈ 0.89` at scale 0.5). Scale 1.0 can be harmful (seed 1 blow-up).
- **Over-tolerance:** expected to report; measured ≈ **100%** of sampling solves even at
  `P9_GRID_SCALE=0.5`, so a frozen grid is a different (and often looser) discretisation for
  almost every leapfrog point.
- **Accumulator probe:** estimate "net 0–3%" after D2; measured upper bound
  `default/obs_saves = 1.084` (≈ 8%) on linear 64 — clears the 5% gate, so D-perf-13 is not
  closed for performance.

## Decisions applied

| Id | Rule | Outcome |
|---|---|---|
| D-perf-10 / D2 default | off if `phase_c/default < 1.01` on every P9 cell | **keep on** |
| D-perf-12 | frozen-grid protocol only if verdict "supported" | **not recommended** (refuted) |
| D-perf-13 | accumulators only if probe ≥ 5% | probe **1.084** → open for modelling choice |
| D-perf-14 | lanes only if all three gates hold | **do not start** (gate 3 unmet) |

No `TapeOptions` default was changed.
