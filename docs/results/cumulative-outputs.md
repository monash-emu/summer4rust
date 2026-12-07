# Exact cumulative observation outputs: measurement (card X5)

Date: 2026-12-07. Harness: `crates/summer4-model/tests/perf_p9.rs` (`p9_scaling`,
`exact` / `exact_daily` arms) and `timing_p9_exact` in
`crates/summer4-outputs/tests/p9_likelihood.rs` (arms `trapezoid`, `exact`,
`exact_full`). Accuracy prints from `p9_exact`; IS report from
`inference_p9` (`p9_exact_vs_trapezoid_report`). Protocol:
[perf-track.md](../specs/perf-track.md) section 3. Spec:
[cumulative-outputs.md](../specs/cumulative-outputs.md) sections 4, 6.4, 6.5, 7.
Phase D context: [perf-phase-d.md](perf-phase-d.md).

Code measured: Phase 5 exact observation integrals default-on, with the
observation-path save narrowing (`narrow_saves(true)` by default).

Deviation from the spec's harness layout: §7 puts the trapezoid / exact /
exact_full arms in `timing_p9`; they live in a separate ignored test
`timing_p9_exact` so Phase D's `timing_p9` stays reproducible. Run it with
`--exact` (so `timing_p9` is not selected).

## Status of the numbers

| Run | Instrument | `devq bench --strict` exit | Notes | Status |
|---|---|---|---|---|
| 1 | `p9_scaling` (laptop) | 0 with not-fully-quiet | mediaanalysisd ~83%; absolute times ~1.8× run 3 (e.g. `linear_16` default 1.588 ms vs 0.866 ms) | indicative |
| 2 | `p9_scaling` (laptop) | 0 with not-fully-quiet | mediaanalysisd ~82%; absolute times ~1.8× run 3 (e.g. `linear_16` default 1.585 ms vs 0.866 ms) | indicative |
| 3 | `p9_scaling` (laptop) | 0 | no quietness warning | **strict** (tables below) |
| 1 | `timing_p9_exact` (laptop) | 0 | no quietness warning (~15 min quiet wait) | **strict** |
| — | `p9_exact` | build (not a bench) | | report |
| — | `inference_p9` exact | build (not a bench) | | report |

That absolute-time drift between runs 1–2 and run 3 is why only run 3 counts as
strict. In-process ratios from the strict `p9_scaling` and `timing_p9_exact`
runs are the primary X5 result.

Headline gate (spec §7): on `P9_linear` (64 states) through `timing_p9_exact`,
`trapezoid / exact` = **0.985** (not below 0.98). No maintainer flag for that
threshold. The §4 estimate of about 5% faster (range 3–8%) is **not** met:
through `Problem::log_likelihood_and_grad`, the result is parity within
run-to-run noise; no speedup of the estimated 3–8%. Spread of
`trapezoid/exact`: strict 0.985 / 0.985 / 1.008 (`P9_linear` /
`P9_linear_jumps` / `P9_smooth`) versus unbenched 0.988 / 0.971 / 1.038;
`trapezoid/exact < 1` in 2 of 3 cases, and smooth flips size between runs.
Separately, `linear_16_jumps` `default/exact` in `p9_scaling` is 0.964–0.970
across the three runs, and unbenched `P9_linear_jumps` `trapezoid/exact` was
0.971 — near the 0.98 threshold.

## Gradient time (`p9_scaling` run 3, strict)

Medians / mins in ms. Arms of interest for X5: `default` (daily trapezoid-era
saves of compartments + onset), `obs_saves` (same at observation days only),
`exact` (three group totals on obs days), `exact_daily` (same totals on daily
saves).

| Cell | default med/min | obs_saves med/min | exact med/min | exact_daily med/min |
|---|---:|---:|---:|---:|
| `linear_4` (16 states) | 0.496 / 0.489 | 0.476 / 0.464 | 0.504 / 0.498 | 0.519 / 0.517 |
| `linear_8` (32 states) | 0.570 / 0.542 | 0.524 / 0.500 | 0.565 / 0.543 | 0.593 / 0.567 |
| `linear_16` (64 states) | 0.866 / 0.858 | 0.805 / 0.785 | 0.878 / 0.871 | 0.929 / 0.922 |
| `smooth_16` (64 states) | 0.791 / 0.769 | 0.716 / 0.698 | 0.782 / 0.764 | 0.838 / 0.826 |
| `linear_16_jumps` (64 states) | 0.870 / 0.860 | 0.809 / 0.799 | 0.897 / 0.881 | 0.946 / 0.939 |

### PERF exact ratios (medians)

| Cell | default/exact | obs_saves/exact | default/exact_daily |
|---|---:|---:|---:|
| `linear_4` (16 states) | 0.984 | 0.946 | 0.954 |
| `linear_8` (32 states) | 1.009 | 0.926 | 0.962 |
| `linear_16` (64 states) | **0.987** | 0.918 | 0.932 |
| `smooth_16` (64 states) | 1.012 | 0.916 | 0.944 |
| `linear_16_jumps` (64 states) | 0.970 | 0.902 | 0.920 |

On `linear_16` (64 states), exact (obs-day totals) is within 1.3% of default.
`obs_saves/exact` = 0.918 and `default/exact_daily` = 0.932 are from strict
run 3; across runs 1–2 the same ratios were `obs_saves/exact` 0.889 / 0.851
and `default/exact_daily` 0.936 / 0.906. Exact is about 9% slower than
`obs_saves` alone on run 3 (1 / 0.918).

`exact_daily` is only an upper bound on accumulator cost: it saves the three
totals and no compartments/onset, while `default` still saves both daily. Spec
§4 estimated about 2–3% accumulator cost; this bound implies about 7% on run 3
(`default/exact_daily` = 0.932). A hypothesis for the miss against the §4
speedup is that the three extra states plus the `SegmentSum` offset the
observation-path save savings; that is not measured here. Attribute it with the
`PROFILE` output (`tape-profile` feature on the timing harness).

## `timing_p9_exact` through `Problem` (strict)

`Problem::log_likelihood_and_grad` at the L5 truth point: `trapezoid` =
`Observation::Trapezoid`; `exact` = `Observation::Exact` with the observation
path; `exact_full` = Exact with `narrow_saves(false)`.

| Case | trapezoid grad ms | exact grad ms | exact_full grad ms | trapezoid/exact | exact_full/exact |
|---|---:|---:|---:|---:|---:|
| `P9_linear` | 0.854 | 0.867 | 0.932 | **0.985** | 1.075 |
| `P9_linear_jumps` | 0.883 | 0.896 | 0.957 | 0.985 | 1.067 |
| `P9_smooth` | 0.794 | 0.787 | 0.859 | 1.008 | 1.091 |

Narrowing pays: `exact_full/exact` is 1.067–1.091 (about 7–9% for the full daily
exact path versus the observation path). Against trapezoid, the observation
path is parity within run-to-run noise (see headline spread), not a 3–8%
speedup.

## Estimate against measured

| Quantity (`linear_16` / `P9_linear`, 64 states) | Spec §4 estimate | Measured (strict) |
|---|---|---|
| `Problem` gradient, trapezoid → exact | about 5% faster (3–8%); ratio ≈ 1.03–1.08 | `trapezoid/exact` = **0.985** (parity within run-to-run noise; no speedup of the estimated 3–8%) |
| save-side upper bound after D2 | `default/obs_saves` ≈ 1.084 | `default/obs_saves` = 1.075 (`p9_scaling` run 3) |
| accumulator cost alone | about 2–3% | upper bound only: run-3 `default/exact_daily` = 0.932; `obs_saves/exact` = 0.918 (runs 1–2: 0.936 / 0.906 and 0.889 / 0.851) |
| weekly case shift | 0.1–0.5% | largest relative `cases_*` change 0.48–0.60% (`p9_exact_report`) |
| IS efficiency (exact vs trapezoid) | near 0.99 | **0.99974411** |
| posterior mean shift | about 0.02–0.05 sd | worst **3.365e-3** sd |

The speed estimate is the miss. Accuracy and inference match the estimate.
`p9_scaling`'s `default/exact` near parity (0.987 on run 3) is **not**
like-for-like with the Problem path: `p9_scaling` `default` saves
compartments+onset daily with no post tape, while `exact` saves three totals;
the Problem path includes the daily post tape that Exact's observation path
drops.

## Accuracy (`p9_exact`, report)

`err_exact` / `err_trapezoid` are the max absolute error of the exact /
trapezoid `cases_*` (or log-likelihood) against the Simpson truth of spec §5.2,
over the observation weeks in that group (or the scalar ll); `ratio` =
`err_exact / err_trapezoid`. `prior_median` is far from the data, so both
errors are large there. `P9_linear` without jumps is printed not asserted
(kink exemption). Asserted cases (`P9_linear_jumps`, `P9_smooth`) passed.

### `P9_linear` (asserted: false)

| Point | Group | err_exact | err_trapezoid | ratio |
|---|---|---:|---:|---:|
| truth | 0_19 | 1.31e-1 | 6.49e-1 | 2.020e-1 |
| truth | 20_59 | 3.81e-1 | 1.80e0 | 2.117e-1 |
| truth | 60p | 1.59e-1 | 7.39e-1 | 2.156e-1 |
| truth | ll | 5.96e-4 | 1.64e-2 | 3.630e-2 |
| near | 0_19 | 2.29e-1 | 5.55e-1 | 4.122e-1 |
| near | 20_59 | 5.93e-1 | 1.52e0 | 3.916e-1 |
| near | 60p | 2.51e-1 | 6.54e-1 | 3.843e-1 |
| near | ll | 1.80e-2 | 6.60e-4 | 2.721e1 |
| prior_median | 0_19 | 1.96e-3 | 3.47e0 | 5.659e-4 |
| prior_median | 20_59 | 4.86e-3 | 8.08e0 | 6.020e-4 |
| prior_median | 60p | 2.11e-3 | 3.44e0 | 6.119e-4 |
| prior_median | ll | 1.83e-4 | 6.84e0 | 2.669e-5 |

The `near` ll row (ratio 2.721e1: exact worse than trapezoid) is flagged as a
suspected kink / cancellation effect in this unasserted case, not measured.

### `P9_linear_jumps` (asserted: true)

| Point | Group | err_exact | err_trapezoid | ratio |
|---|---|---:|---:|---:|
| truth | 0_19 | 5.91e-4 | 5.24e-1 | 1.127e-3 |
| truth | 20_59 | 2.08e-3 | 1.44e0 | 1.448e-3 |
| truth | 60p | 9.24e-4 | 5.87e-1 | 1.573e-3 |
| truth | ll | 5.56e-6 | 1.70e-2 | 3.272e-4 |
| near | 0_19 | 4.14e-4 | 6.40e-1 | 6.473e-4 |
| near | 20_59 | 1.20e-3 | 1.63e0 | 7.352e-4 |
| near | 60p | 6.14e-4 | 6.84e-1 | 8.970e-4 |
| near | ll | 4.55e-6 | 1.88e-2 | 2.423e-4 |
| prior_median | 0_19 | 1.86e-3 | 3.47e0 | 5.361e-4 |
| prior_median | 20_59 | 4.57e-3 | 8.08e0 | 5.653e-4 |
| prior_median | 60p | 1.95e-3 | 3.44e0 | 5.658e-4 |
| prior_median | ll | 1.13e-3 | 6.84e0 | 1.657e-4 |

### `P9_smooth` (asserted: true)

| Point | Group | err_exact | err_trapezoid | ratio |
|---|---|---:|---:|---:|
| truth | 0_19 | 1.35e-3 | 4.99e-1 | 2.707e-3 |
| truth | 20_59 | 5.09e-3 | 1.37e0 | 3.712e-3 |
| truth | 60p | 2.26e-3 | 5.61e-1 | 4.035e-3 |
| truth | ll | 2.77e-7 | 1.53e-2 | 1.816e-5 |
| near | 0_19 | 9.08e-4 | 6.04e-1 | 1.504e-3 |
| near | 20_59 | 2.21e-3 | 1.54e0 | 1.433e-3 |
| near | 60p | 9.05e-4 | 6.47e-1 | 1.398e-3 |
| near | ll | 8.97e-5 | 1.92e-2 | 4.669e-3 |
| prior_median | 0_19 | 1.96e-3 | 3.47e0 | 5.659e-4 |
| prior_median | 20_59 | 4.86e-3 | 8.08e0 | 6.020e-4 |
| prior_median | 60p | 2.11e-3 | 3.44e0 | 6.119e-4 |
| prior_median | ll | 1.83e-4 | 6.84e0 | 2.669e-5 |

With jumps or a smooth beta, the group rows at truth are about 250–890× closer
to the Simpson truth than trapezoid (ratios 1.127e-3–4.035e-3), in line with
the "about 1000×" estimate. Without jumps on `P9_linear`, kinked-step error
dominates both modes (printed only).

### `p9_exact_report` (ll and case shifts)

| Case / point | ll_exact − ll_trapezoid | largest relative `cases_*` change |
|---|---:|---:|
| `P9_linear` / truth | -1.702000e-2 | 5.036e-3 |
| `P9_linear` / near | +1.861852e-2 | 4.791e-3 |
| `P9_linear` / prior_median | -6.839254e0 | 5.976e-3 |
| `P9_linear_jumps` / truth | -1.698516e-2 | 5.036e-3 |
| `P9_linear_jumps` / near | +1.877553e-2 | 4.791e-3 |
| `P9_linear_jumps` / prior_median | -6.838204e0 | 5.976e-3 |
| `P9_smooth` / truth | -1.525083e-2 | 5.195e-3 |
| `P9_smooth` / near | +1.911781e-2 | 4.927e-3 |
| `P9_smooth` / prior_median | -6.839254e0 | 5.976e-3 |

## Inference IS (`p9_exact_vs_trapezoid_report`)

`P9_linear_jumps` over 800 summer4 posterior draws; `delta = ll_exact -
ll_trapezoid`. Asserted only `LogLikStatus::Ok` for every draw.

| Quantity | Value |
|---|---|
| IS efficiency | **0.99974411** |
| max \|delta\| | 7.396e-2 |
| worst \|mean shift\| | **3.365e-3** posterior sd (`rw_z_03`) |

| Site | mean shift (sd) | posterior sd |
|---|---:|---:|
| beta0 | +2.493e-3 | 5.1432e-2 |
| rw_sigma | -2.152e-3 | 4.1695e-2 |
| rw_z_01 | +1.156e-3 | 8.6288e-1 |
| rw_z_02 | -3.338e-3 | 6.8231e-1 |
| rw_z_03 | -3.365e-3 | 6.4705e-1 |
| rw_z_04 | -1.046e-3 | 6.6942e-1 |
| rw_z_05 | +1.686e-3 | 6.9888e-1 |
| rw_z_06 | -3.478e-4 | 6.5480e-1 |
| rw_z_07 | -2.192e-4 | 6.2743e-1 |
| rw_z_08 | +5.383e-4 | 6.4178e-1 |
| rw_z_09 | +1.052e-4 | 6.6311e-1 |
| rw_z_10 | +1.110e-3 | 6.2576e-1 |
| rw_z_11 | +6.516e-5 | 6.1658e-1 |
| rw_z_12 | +9.255e-4 | 6.3905e-1 |
| rw_z_13 | -5.800e-4 | 6.5613e-1 |
| rw_z_14 | +2.932e-3 | 6.5848e-1 |
| rw_z_15 | -9.596e-4 | 9.2740e-1 |
| rho | -2.380e-3 | 7.8981e-2 |
| susc_young | -1.516e-3 | 2.3272e-2 |
| nb_phi | +2.276e-4 | 4.1415e0 |

Shifts are well below the 0.02–0.05 sd sketch in §4; IS efficiency is above the
"near 0.99" expectation. The two observation models are close as importance
sampling targets on this posterior.

## What the measurements contradict in the spec

- **Speed on `P9_linear` (64 states) through `Problem`:** estimate about 5%
  faster; measured `trapezoid/exact` = **0.985** (parity within run-to-run
  noise; no speedup of the estimated 3–8%). The gate at 0.98 is not crossed.
  Strict spread 0.985 / 0.985 / 1.008 versus unbenched 0.988 / 0.971 / 1.038;
  `linear_16_jumps` `default/exact` 0.964–0.970 across `p9_scaling` runs sits
  near the threshold.
- **Accuracy / IS:** match the estimate (group rows at truth about 250–890×
  closer with jumps or smooth beta; IS 0.99974411; mean shifts ≪ 0.05 sd).
