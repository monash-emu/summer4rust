# MVP acceptance: numpyro calibration of P7 through Rust (card Y5)

Decision 0005 item 5: end-to-end NUTS through summer4rust matches summer4's own run.

## Settings (both runs)

numpyro `NUTS` (max tree depth 10) on the P7 `BayesianModel` (`Uniform(0.1, 1.5)` on
`contact_rate`, `Poisson("sum")` on 8 at-times `new_infections` observations, true
`contact_rate = 0.5`); 4 chains, `chain_method="vectorized"`, 500 warmup, 1000 draws,
`PRNGKey(0)`. summer4rust uses the default `likelihood="rust"` path (one `pure_callback` per
batched gradient call). summer4 reference: `parity/refs/posterior/P7.json` (summer4 v0.3.0a6,
JAX 0.6.2, x64, CPU). Test: `crates/summer4-py/tests/test_numpyro_p7.py`
(`scripts/laptop.sh -e pyparity calibrate-p7`).

## Posterior comparison

| site | mean (rust) | mean (summer4) | abs diff | allowed (4 sqrt(mcse_rs^2 + mcse_s4^2)) | sd (rust) | sd (summer4) | sd ratio | r-hat | ESS |
|---|---|---|---|---|---|---|---|---|---|
| contact_rate | 0.504324 | 0.504328 | 4.4e-06 | 3.7e-04 | 0.002544 | 0.002532 | 1.005 | 1.0010 | 1580 |

Divergences 0 of 4000. The true value 0.5 lies 1.70 posterior sds from the mean (summer4:
the same). Informational, not asserted: the largest distance between the two runs' thinned
draws is 1.7e-2 (about 7 sds, so the chains do not stay together draw by draw); a sequential
50-draw repeat differs from the vectorized chain 0 by at most 8.3e-3.

Assertions (all pass): mean within the MCSE band; sds within 15 %; r-hat < 1.01; ESS > 400;
divergences <= 1 % of draws; truth within 4 posterior sds.

## Timings

**INDICATIVE, not a strict devq bench.** NUTS wall time, one run each, compile included,
taken while other jobs ran on the build machine: summer4rust 5.1 s (test run), summer4 7.5 s
(from the reference export, a different run and machine load). Speed-up about 1.46x.

Per-call times (log-likelihood plus gradient, native, through the JAX bridge, and summer4's
jitted `value_and_grad`): **not measured yet.** The strict bench (`bench_p7.py`) never got
the machine: it queued behind long jobs from other projects, and then the build laptop went
to sleep. No per-call number or per-call speed-up is claimed here.

## Caveats

- Both NUTS runs include XLA compilation; P7 is a 3-compartment, 60-day model, so JAX
  overhead and the callback cost dominate and the gap to summer4 is small.
- The two wall times are not from the same quiet machine, so treat the 1.46x as indicative.

## Open items

- Strict bench when the laptop is awake: `LAPTOP_BENCH=1 scripts/laptop.sh -e pyparity bench-p7`
  (writes `crates/summer4-py/bench/results-p7.json`; retry once on exit 75, rerun once on 76).
  `bench_p7.py` also runs standalone: `pixi run -e pyparity python crates/summer4-py/bench/bench_p7.py`.
