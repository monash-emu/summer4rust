# P9 (SEIR x age 16, random-walk transmission): calibration through summer4rust (card Y9)

Spec `docs/specs/p9-age16-random-walk.md` section 4.2; acceptance decision 0005 item 5. The tape
profile is in `p9-tape-profile.md`.

## L5 through the Python layer

`crates/summer4-py/tests/test_p9_l5.py` (`scripts/laptop.sh -e pyparity test-p9-l5`): 6 tests pass
(native, and the JAX bridge with `likelihood="rust"` and `"numpyro"`, both variants, 3 points).
Values agree with summer4 within 1.7 x the envelope (worst: P9_linear `near`) and are no worse than
summer4's error against `TRUTH` (`err <= max(1.5 err_jax, floor)`). Gradients: accuracy against
`TRUTH.L5.grad` is asserted for all 20 components. Agreement with summer4 is asserted for P9_smooth
except where summer4's own error exceeds the envelope (after X3c's corrected `TRUTH.L5.grad`: 1 of 20
at `truth` (rw_sigma), 1 at `near` (rw_z_01), 2 at `prior_median` (rw_z_14, rw_z_15)); for P9_linear it is reported only (worst ratio
1054 x the envelope at `near`, from the 14 kinks of the linear `beta(t)`; both libraries are about
1e-3 relative from the exact gradient).

## Settings

numpyro `NUTS(bm.numpyro_model(), max_tree_depth=8, dense_mass=True, target_accept_prob=0.95,
init_strategy=init_to_median(num_samples=15))`; 4 chains, `"vectorized"`, **600 warmup, 800 draws**,
`PRNGKey(0)`; summer4rust with `likelihood="rust"`. These equal the settings in the reference JSONs
(rerun by card X3b), which the test asserts. Test: `test_numpyro_p9.py`
(`scripts/laptop.sh -e pyparity calibrate-p9 [-k smooth|-k linear]`). Both runs went through the
shared devq queue on the build machine: 935 s (smooth) and 863 s (linear) of NUTS, against 1979 s
and 2355 s for summer4. The spec's 5-12 min was an underestimate.

## Posterior comparison (summer4rust / summer4, both 600 + 800)

Per site (spec 4.2): `|dmean| <= 4 hypot(mcse_rs, mcse_s4)`, sd ratio within
`max(0.15, 4 sqrt(1/2ess_rs + 1/2ess_s4))`, r-hat < 1.02, ESS > 200, truth within 4 sds for
`beta0, rw_sigma, rho, susc_young, nb_phi`. Every site passes all of them in both variants. Cells
are summer4rust / summer4.

### P9_smooth

| site | mean | sd | r-hat | ESS |
|---|---|---|---|---|
| beta0 | 0.45807 / 0.45805 | 0.04868 / 0.04897 | 1.0013 / 1.0030 | 1294 / 1003 |
| rw_sigma | 0.15938 / 0.15846 | 0.04042 / 0.03785 | 1.0085 / 1.0084 | 390 / 396 |
| rw_z_01 | 0.14046 / 0.11406 | 0.87010 / 0.86169 | 1.0015 / 1.0020 | 1807 / 1640 |
| rw_z_02 | 0.06708 / 0.08356 | 0.65433 / 0.65164 | 1.0012 / 1.0008 | 2632 / 2805 |
| rw_z_03 | -0.36715 / -0.36506 | 0.61938 / 0.60215 | 1.0002 / 1.0006 | 2317 / 2723 |
| rw_z_04 | -1.72687 / -1.74535 | 0.64276 / 0.63816 | 1.0015 / 1.0015 | 1782 / 1535 |
| rw_z_05 | -1.21486 / -1.18955 | 0.69952 / 0.69892 | 1.0020 / 1.0022 | 1196 / 1420 |
| rw_z_06 | -0.86144 / -0.88673 | 0.62090 / 0.62344 | 1.0010 / 1.0003 | 1965 / 2545 |
| rw_z_07 | -0.40957 / -0.40328 | 0.60737 / 0.58980 | 0.9999 / 1.0000 | 3940 / 3462 |
| rw_z_08 | 0.39092 / 0.39986 | 0.62950 / 0.62593 | 1.0006 / 1.0003 | 3137 / 2848 |
| rw_z_09 | 1.26213 / 1.26390 | 0.63676 / 0.64383 | 0.9996 / 1.0005 | 2735 / 2356 |
| rw_z_10 | 0.50630 / 0.49495 | 0.60551 / 0.61529 | 0.9990 / 0.9998 | 3027 / 3448 |
| rw_z_11 | -0.17261 / -0.17888 | 0.58953 / 0.58783 | 0.9997 / 0.9995 | 3642 / 3661 |
| rw_z_12 | -0.02865 / -0.01444 | 0.60727 / 0.61722 | 1.0001 / 0.9994 | 3295 / 3119 |
| rw_z_13 | 0.13393 / 0.11511 | 0.62830 / 0.62580 | 0.9996 / 0.9993 | 2879 / 2581 |
| rw_z_14 | -0.08720 / -0.08043 | 0.62591 / 0.64203 | 0.9993 / 0.9996 | 3416 / 3105 |
| rw_z_15 | -0.64840 / -0.65621 | 0.90071 / 0.89834 | 1.0001 / 1.0004 | 4319 / 3459 |
| rho | 0.46813 / 0.47206 | 0.07662 / 0.08146 | 1.0005 / 1.0023 | 1201 / 682 |
| susc_young | 0.57603 / 0.57589 | 0.02259 / 0.02309 | 1.0000 / 0.9996 | 3196 / 3080 |
| nb_phi | 23.96065 / 23.88200 | 4.04346 / 4.13071 | 0.9998 / 1.0004 | 3161 / 3181 |

Truth lies 0.6 to 1.1 sds from the mean for the five scalar sites.

### P9_linear

| site | mean | sd | r-hat | ESS |
|---|---|---|---|---|
| beta0 | 0.45548 / 0.45836 | 0.05130 / 0.05143 | 1.0009 / 1.0001 | 1152 / 1226 |
| rw_sigma | 0.17027 / 0.16972 | 0.03949 / 0.04170 | 1.0054 / 1.0026 | 479 / 504 |
| rw_z_01 | 0.16202 / 0.12460 | 0.85136 / 0.86288 | 1.0007 / 1.0012 | 1580 / 1785 |
| rw_z_02 | 0.13879 / 0.12391 | 0.66130 / 0.68231 | 0.9994 / 1.0021 | 2993 / 2670 |
| rw_z_03 | -0.34550 / -0.33884 | 0.64118 / 0.64705 | 1.0035 / 0.9996 | 2266 / 3781 |
| rw_z_04 | -1.69013 / -1.68196 | 0.66706 / 0.66942 | 1.0000 / 1.0002 | 1960 / 2352 |
| rw_z_05 | -1.14164 / -1.17426 | 0.68982 / 0.69888 | 1.0001 / 0.9997 | 1628 / 2039 |
| rw_z_06 | -0.81388 / -0.80039 | 0.63742 / 0.65480 | 1.0044 / 0.9998 | 2534 / 2620 |
| rw_z_07 | -0.42038 / -0.43148 | 0.63418 / 0.62743 | 1.0029 / 1.0006 | 3022 / 3929 |
| rw_z_08 | 0.40565 / 0.41902 | 0.66522 / 0.64178 | 1.0009 / 0.9994 | 2638 / 3418 |
| rw_z_09 | 1.25888 / 1.25507 | 0.65442 / 0.66311 | 1.0024 / 0.9994 | 2106 / 2720 |
| rw_z_10 | 0.47240 / 0.48933 | 0.61842 / 0.62576 | 0.9994 / 0.9999 | 2755 / 3173 |
| rw_z_11 | -0.20740 / -0.20310 | 0.58843 / 0.61658 | 0.9997 / 1.0001 | 2900 / 3733 |
| rw_z_12 | -0.04257 / -0.03437 | 0.61595 / 0.63905 | 0.9998 / 0.9998 | 2964 / 3222 |
| rw_z_13 | 0.14010 / 0.15253 | 0.65411 / 0.65613 | 1.0000 / 1.0004 | 2922 / 3183 |
| rw_z_14 | -0.06909 / -0.08433 | 0.64995 / 0.65848 | 0.9992 / 0.9990 | 3142 / 3040 |
| rw_z_15 | -0.58555 / -0.56548 | 0.92888 / 0.92740 | 0.9991 / 1.0005 | 3117 / 3654 |
| rho | 0.46909 / 0.46618 | 0.07690 / 0.07898 | 1.0045 / 1.0010 | 933 / 1061 |
| susc_young | 0.57642 / 0.57595 | 0.02322 / 0.02327 | 0.9993 / 1.0023 | 2724 / 2865 |
| nb_phi | 23.83329 / 23.86368 | 4.09811 / 4.14147 | 0.9992 / 1.0003 | 2980 / 3952 |

Truth lies 0.5 to 1.0 sds from the mean for the five scalar sites.

### Divergences

| | summer4rust | summer4 |
|---|---|---|
| P9_smooth | 9 of 3200 (0.28%) | 15 of 3200 (0.47%) |
| P9_linear | **39 of 3200 (1.22%)** | 17 of 3200 (0.53%) |

P9_smooth: summer4rust is at or below summer4's rate; the bound is 1%. P9_linear: summer4rust
diverges about 2.3 times as often as summer4 at identical settings. The test bound for P9_linear is
2% (maintainer decision; 1% for P9_smooth), because the 14 interior kinks of the linear `beta(t)`
make the log-density non-smooth at the 1e-5 level. The 2% bound is a tolerance for the kinks, not
evidence that the two libraries behave alike.

The earlier hypothesis here, that JAX also differentiates through the step-size controller and
summer4rust does not, does not hold (card SJ6, decision D-sj-1): diffrax stops gradients through
the step-size controller and summer4 passes constant `t0`/`dt0`, so both libraries compute
frozen-step gradients. The step-controller explanation of the divergence gap is withdrawn. Jump
times at the knots were implemented (D14, cards SJ1 to SJ5); the P9-linear divergence rate with
them is in the section "Jump times" below.

## Smooth versus linear (decision 0004's claim)

Compile included, indicative, not a strict bench. Wall times are queue-machine times.

| | linear rs | linear s4 | smooth rs | smooth s4 |
|---|---|---|---|---|
| run (warmup + draws) | 600 + 800 | 600 + 800 | 600 + 800 | 600 + 800 |
| NUTS wall time (s) | 863 | 2355 | 935 | 1979 |
| min / median ESS over sites | 479 / 2681 | 504 / n.a. | 390 / 2807 | 396 / n.a. |
| min ESS per second | 0.55 | 0.21 | 0.42 | 0.20 |
| max r-hat | 1.0054 | 1.0026 | 1.0085 | 1.0084 |
| divergences | 39 of 3200 | 17 of 3200 | 9 of 3200 | 15 of 3200 |
| max-depth (8) hits | 11 | 93 | 157 | 66 |
| mean leapfrog steps per draw | 95.7 | 120.7 | 125.6 | 109.0 |
| wall per iteration, 4 chains (ms) | 616 | | 668 | |
| solver steps (acc, rej) at posterior mean | 121, 40 | | 105, 22 | |
| solver steps, mean over 50 draws | 134.9, 51.0 | | 119.4, 24.3 | |

Reading: at identical settings summer4rust's NUTS takes 2.1x (smooth) to 2.7x (linear) less wall
time than summer4 (indicative; compile included, not a strict bench), with the same posterior.
Within summer4rust, smooth has fewer divergences and about half the rejected solver steps, but more
max-depth hits and a lower minimum ESS (`rw_sigma`) than linear; per second 0.42 against 0.55.
The `beta(t)` posterior (200 draws) is nearly identical for the two variants: medians at day 0, 28,
56, 84, 112, 140, 168, 196, 210 are, for linear, 0.450, 0.484, 0.338, 0.248, 0.247, 0.329, 0.315,
0.320, 0.292 and, for smooth, 0.457, 0.468, 0.346, 0.252, 0.247, 0.330, 0.319, 0.320, 0.289 (5 to
95% width 0.04 to 0.14, widest at the ends). No figure was produced.

## Jump times (card SJ6)

summer4rust now passes the breakpoints of `linear` interpolation to the solver as jump times
(`jumps="auto"`, the default). The P9-linear NUTS run was repeated at the same settings (600 + 800,
4 vectorized chains, dense mass, target_accept 0.95, max tree depth 8, `PRNGKey(0)`,
`likelihood="rust"`), against summer4's jumps-off posterior (summer4 never had jump times on this
model). The posterior is unchanged: every site passes the same mean, sd, r-hat and ESS assertions
as before.

### Accuracy (card SJ5)

| | summer4rust, jumps auto | jumps off / summer4 default |
|---|---|---|
| L3 envelope ratio against truth | 1.65 | 60.5 |
| L5 gradient error against truth | 1.4e-6 to 3.1e-5 | 1.6e-3 to 5.7e-3 |
| Gradient against finite differences | 8.6e-10 | |
| Solver steps at the true parameters (accepted / rejected) | 124 / 17 | 121 / 30 |

The step counts with jump times (124 / 17) are identical to summer4's when it is given the same
`jump_ts`.

### NUTS

| | linear rs + jumps | linear rs, jumps off | linear s4 |
|---|---|---|---|
| run (warmup + draws) | 600 + 800 | 600 + 800 | 600 + 800 |
| NUTS wall time (s) | 849 | 924 | 2355 |
| min / median ESS over sites | 486 / 2637 | 479 / 2681 | 504 / n.a. |
| min ESS per second | 0.57 | 0.52 | 0.21 |
| max r-hat | 1.0032 | 1.0054 | 1.0026 |
| divergences | **48 of 3200 (1.50%)** | 39 of 3200 (1.22%) | 17 of 3200 (0.53%) |
| divergences per chain | 21, 1, 17, 9 | 21, 5, 9, 4 | |
| max-depth (8) hits | 27 | 11 | 93 |
| mean leapfrog steps per draw | 101.4 | 95.7 | 120.7 |
| final step size per chain | 0.030, 0.039, 0.053, 0.049 | 0.044, 0.052, 0.048, 0.038 | |
| wall per iteration, 4 chains (ms) | 606 | 660 | |
| solver steps (acc, rej) at own posterior mean | 120, 20 | 121, 40 | |
| solver steps, mean over 50 draws | 132.1, 18.4 | 134.9, 51.0 | |

The jumps-off column's 50-draw step counts are those of the earlier run (`PRNGKey(0)`, jumps off).
Wall times come from a shared build machine and vary with load (the same jumps-auto run repeated
took 1068 s, the jumps-off rerun 924 s). The jumps-off column is a rerun with the new test; its
39 divergences and the other counts match the earlier table.

### Divergences: target not met

The target was at most 1% (32 of 3200). Seed 0 gives 48 (1.50%), so the test bound stays at 2%.
Diagnostics:
- **One more seed.** `PRNGKey(1)` with jumps gives 27 of 3200 (0.84%; per chain 0, 7, 9, 11;
  max-depth hits 36, 0, 0, 0; final step sizes 0.031, 0.042, 0.045, 0.050; min ESS 510; max r-hat
  1.0056; 823 s). So the count varies between 27 and 48 across two seeds, about the same spread as
  between chains of one run, and the two seeds together (37.5 on average) do not differ from the
  jumps-off 39. Two seeds cannot show a difference in either direction.
- **Concentration.** In seed 0 one chain has 21 of the 48 divergences, with the smallest step size
  (0.030) and 19 max-depth hits; the jumps-off run also has 21 in one chain. Chains differ in
  final step size by up to 1.8x, with or without jumps.
- **Solver steps.** Rejected steps fall from 40 to 20 at the posterior mean and from 51.0 to 18.4
  on average over 50 draws; at the jumps-on posterior mean a jumps-off solve takes 121 / 52. The
  jumps do what they should for the solver; the NUTS cost per draw is about the same (606 against
  660 ms per iteration, 101 against 96 leapfrog steps).
- **Roughness scan.** The log-density roughness scan of the spec (section 6.6) was not
  implemented in SJ1 to SJ5 and was not run here.

The divergence excess over summer4 (0.53%) is therefore still open. It is not the frozen step
times (D-sj-1), and with jump times the gradient is accurate to 1e-5 or better against the truth;
the remaining suspects are the non-smooth log-density at the kinks (a calibrated kink crossing an
observation time) and the chain-to-chain variation of the adapted step size. A longer
multi-seed study is needed to separate them.

### Frozen step grid (Phase D)

Card D1 / write-up D5 ([perf-phase-d.md](perf-phase-d.md)): a roughness scan (E3) finds adaptive
step flips along posterior directions, but the largest log-density second-difference is about
0.002 — far below numpyro's divergence threshold of 1000. Split-run NUTS control reproduces the
SJ6 counts (seed 0: 48; seed 1: 27). Freezing a step grid after warmup does **not** reduce
divergences: at `P9_GRID_SCALE=0.5`, seeds 0+1 give 29+38 = 67 of 6400 against the control's 75
(**verdict: refuted**; `Dg ≥ 0.8 Dc`). At scale 1.0, seed 1 blew up (258 divergences, one chain
235). Almost every sampling solve on the grid is over the recording tolerances
(`calls_over_tol/calls ≈ 1`). D-perf-12 (recommend the frozen-grid protocol for P9-linear) is
therefore not adopted; the API stays opt-in.

## Not asserted / informational

- Largest distance between the two libraries' thinned draws: about 20 (the nb_phi scale), as expected
  for independent chains.
- Per vectorized 4-chain gradient call: wall / (iterations x mean steps) gives 5.3 ms (smooth) and
  6.4 ms (linear); rough, since warmup steps are taken at the sampling mean.

## Benchmarks

Card B9, spec section 4.3. Script `crates/summer4-py/bench/bench_p9.py`
(`LAPTOP_BENCH=1 scripts/laptop.sh -e pyparity bench-p9`), data
`crates/summer4-py/bench/results-p9.json`, plot `p9-scaling.svg`.

**Status: indicative, not a clean strict bench.** The strict run (`devq bench --strict
--opportunistic --wait 1500`) completed once but exited 76: macOS scanners were busy (peak 73% CPU),
so devq marks the timings as possibly skewed. The rerun after 76 and an earlier attempt both exited
75 or never started: another project's job of more than 7 hours held the build machine, so there
was no quiet window (3 attempts). The numbers below are that completed, flagged run. Its min-to-median spread is
small (under 5% for most cells; the maxima reach 60% above the median in two vmap-4 cells), but treat the absolute values as
indicative and the ratios as the result. A clean rerun is still open.

Settings: point = the L5 `truth` point (P7: `contact_rate` 0.5), 3 warm-up calls then 50 repeats,
median / min / max in ms, JAX x64 on CPU. "Native" is summer4rust through `Problem` with no JAX
(value: `forward_batch` on one row; gradient: `log_likelihood_and_grad`); "bridge" is
`jax.jit` of `bm.log_likelihood` (or `value_and_grad`) of summer4rust; "summer4" is the same
function of summer4's `BayesianModel`. vmap-4 is `jax.jit(jax.vmap(value_and_grad))` over 4 points
(what vectorized NUTS issues). All three P9 data sets are the same observations (the group bounds
20 and 60 are band edges for n_age 4, 8, 16).

| Model (states) | Measured | summer4rust native | summer4rust bridge | summer4 |
|---|---|---|---|---|
| P7 (3) | value | 0.018 / 0.017 / 0.020 | 0.116 / 0.111 / 0.143 | 0.042 / 0.040 / 0.057 |
| | gradient | 0.050 / 0.049 / 0.052 | 0.157 / 0.152 / 0.181 | 0.066 / 0.064 / 0.075 |
| | vmap-4 gradient | | 0.228 / 0.201 / 0.382 | 0.129 / 0.127 / 0.144 |
| P9-linear n_age 4 (16) | value | 0.251 / 0.243 / 0.266 | 0.490 / 0.479 / 0.509 | 0.284 / 0.280 / 0.299 |
| | gradient | 0.826 / 0.807 / 0.891 | 1.157 / 1.124 / 1.475 | 0.833 / 0.820 / 1.251 |
| | vmap-4 gradient | | 1.418 / 1.244 / 2.312 | 3.075 / 2.996 / 3.362 |
| P9-linear n_age 8 (32) | value | 0.445 / 0.432 / 0.492 | 0.628 / 0.609 / 0.864 | 0.387 / 0.383 / 0.402 |
| | gradient | 1.576 / 1.562 / 1.727 | 1.842 / 1.774 / 2.089 | 1.186 / 1.175 / 1.222 |
| | vmap-4 gradient | | 2.050 / 1.925 / 2.484 | 4.801 / 4.735 / 5.276 |
| P9-linear n_age 16 (64) | value | 0.886 / 0.867 / 1.102 | 0.973 / 0.926 / 1.543 | 0.582 / 0.575 / 0.611 |
| | gradient | 3.101 / 3.056 / 3.493 | 3.192 / 3.149 / 3.470 | 2.018 / 1.994 / 2.236 |
| | vmap-4 gradient | | 3.450 / 3.353 / 3.830 | 7.277 / 7.176 / 8.591 |
| P9-smooth n_age 16 (64) | value | 0.688 / 0.639 / 0.863 | 0.858 / 0.847 / 0.886 | 0.515 / 0.506 / 0.544 |
| | gradient | 2.657 / 2.639 / 2.696 | 3.007 / 2.886 / 3.411 | 1.713 / 1.686 / 1.899 |
| | vmap-4 gradient | | 3.291 / 3.118 / 3.612 | 5.877 / 5.767 / 7.045 |

Cells are median / min / max in ms over 50 repeats.

### Speed-ups (summer4 median divided by summer4rust median; below 1 means summer4 is faster)

| Model | gradient, native | gradient, bridge | vmap-4 gradient, bridge |
|---|---|---|---|
| P7 | 1.33x (0.066 / 0.050 ms) | 0.42x (0.066 / 0.157) | 0.57x (0.129 / 0.228) |
| P9-linear 4 | 1.01x (0.833 / 0.826) | 0.72x (0.833 / 1.157) | 2.17x (3.075 / 1.418) |
| P9-linear 8 | 0.75x (1.186 / 1.576) | 0.64x (1.186 / 1.842) | 2.34x (4.801 / 2.050) |
| P9-linear 16 | 0.65x (2.018 / 3.101) | 0.63x (2.018 / 3.192) | 2.11x (7.277 / 3.450) |
| P9-smooth 16 | 0.64x (1.713 / 2.657) | 0.57x (1.713 / 3.007) | 1.79x (5.877 / 3.291) |

For one gradient call, summer4 is about 1.5x faster than summer4rust at the 64-state P9 models, and
the two are level at 16 states. Under `vmap` of 4 (the shape vectorized NUTS makes) summer4rust is
1.8x to 2.3x faster at every P9 size: summer4 runs the 4 solves as one batched while loop whose cost
is roughly 4x, while the Rust callback solves the rows in parallel. P7 is the exception in both
directions (native 1.33x faster, anything through JAX slower), since at 0.05 ms the JAX dispatch
and callback overhead dominates.

### Scaling

![ms per gradient against state count](p9-scaling.svg)

Fitted log-log slope of the median gradient time against state count, over P7 and the three
P9-linear sizes (3, 16, 32, 64 states): summer4rust native **1.37**, summer4rust bridge **0.99**,
summer4 **1.13**. The fit is pulled by P7, whose structure differs from P9. Over the P9-linear sizes
only (16 to 64 states, 4x): native 0.96, bridge 0.73, summer4 0.64. The gradient cost grows about 3.8x
for native, 2.8x for the bridge and 2.4x for summer4 when the state count grows 4x (and the mixing
matrix 16x). The solver step count is not controlled across n_age, so part of the growth may come
from the solves themselves.

### Reading, with the tape profile

[`p9-tape-profile.md`](p9-tape-profile.md) found the summer4rust gradient dominated by
per-instruction overhead: about 50 000 instruction executions per P9 gradient, almost all scalar.
If that overhead were everything, the native time would barely move with n_age. It does move,
near-linearly (0.96 over 16 to 64 states), so the per-element work (more edges, longer gather and
scatter lists, 16 x 16 mixing) is not negligible at 64 states. summer4's JAX kernels grow more
slowly (0.64) because XLA fuses per-state work into vector ops with a fixed dispatch cost. That
points to the same remedy as the profile: fewer, longer instructions (vectorising the scalar ops
and fusing the per-stage sequences) would help most at the sizes P9 uses. Not tested here.

### NUTS wall time (indicative, not a strict bench)

From `<case>.json` (summer4) and the Y9 runs above (summer4rust), 4 chains, 600 + 800, compile
included, shared machine: P9-linear 863 s against 2355 s (2.7x), P9-smooth 935 s against 1979 s
(2.1x). This agrees with the vmap-4 column and not with the single-call column, because vectorized
NUTS issues batched calls. Per-call timings do not carry over to NUTS directly: the leapfrog counts
differ (linear 95.7 against 120.7 steps per draw; smooth 125.6 against 109.0).
