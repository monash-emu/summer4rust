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

Hypothesis, not a finding: summer4rust's discrete adjoint treats the accepted step times as fixed,
while JAX also differentiates through the step-size controller. At the linear kinks summer4rust's
gradient is then slightly inconsistent with its own log-density, which costs energy conservation
in HMC and shows up as extra divergences. P9_smooth has no kinks and no excess. The planned
remedy is jump times at the knots (D14, card S-J); the P9_linear divergence rate should be
re-measured after it.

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

## Not asserted / informational

- Largest distance between the two libraries' thinned draws: about 20 (the nb_phi scale), as expected
  for independent chains.
- Per vectorized 4-chain gradient call: wall / (iterations x mean steps) gives 5.3 ms (smooth) and
  6.4 ms (linear); rough, since warmup steps are taken at the sampling mean.

## Benchmarks

(Card B9.)
