# Where NUTS wall time goes (card N0)

Question: in a numpyro NUTS run through summer4rust, how much wall time is the Rust gradient, and how much is numpyro, JAX and callback overhead? All numbers are **indicative**: single runs on a shared build laptop, not strict benches, compile included.

## Method

`SUMMER4_PROFILE=1`, read when `summer4rust.jax.rust_function` builds the bridge, wraps the host callbacks and the native `*_batch` calls with `perf_counter` and counts calls and rows. Off, nothing is wrapped. `summer4rust.jax.profile_report` prints one `NUTS_PROFILE` line, with warmup and sampling timed as two calls. Settings: 4 vectorized chains, 300 warmup + 300 samples, seed 0, dense mass, max tree depth 8 (P9) or 10 (P7). The P9 pass/fail assertions fail at these short lengths (they are written for 600 + 800); the timings are unaffected.

- callback = host function entry to return, including numpy conversion in and out.
- native = the batched Rust call alone.
- numpyro/JAX/dispatch = total minus callback.

## Split

| Run | Total (s) | Warmup / sampling (s) | Calls | Rows per call | Callback (s) | Native (s) |
|---|---|---|---|---|---|---|
| P9-linear | 397.5 | 256.1 / 141.4 | 107,788 | 4.0 | 367.0 | 365.8 |
| P9-linear (repeat) | 448.1 | 278.6 / 169.4 | 107,788 | 4.0 | 411.6 | 409.8 |
| P9-smooth | 435.3 | 275.9 / 159.4 | 111,884 | 4.0 | 399.1 | 397.4 |
| P7 | 3.7 | 2.7 / 1.0 | 3,076 | 4.0 | 0.62 | 0.59 |

| Run | native / total | marshalling (callback - native) / total | numpyro, JAX, dispatch (total - callback) / total |
|---|---|---|---|
| P9-linear | 92.0% | 0.3% | 7.7% |
| P9-linear (repeat) | 91.5% | 0.4% | 8.1% |
| P9-smooth | 91.3% | 0.4% | 8.3% |
| P7 | 15.9% | 0.7% | 83.4% (mostly JIT compile; the run is 3.7 s) |

Mean ms per call (indicative):

| Run | Total / call | Callback | Native | Marshalling | numpyro/JAX/dispatch |
|---|---|---|---|---|---|
| P9-linear | 3.69 | 3.41 | 3.39 | 0.011 | 0.28 |
| P9-smooth | 3.89 | 3.57 | 3.55 | 0.015 | 0.32 |
| P7 | 1.21 | 0.20 | 0.19 | 0.008 | 1.01 |

Before Phases A-D one 4-chain call cost about 5.3-6.4 ms of wall time. It is now about 3.7-3.9 ms, and 92% of that is the Rust call.

Per-row compute: a separate single-row `forward_grad_batch` at the last theta seen took 2.8 ms (P9-linear), 2.4 ms (smooth) and 0.11 ms (P7). A 4-row batch took 3.4 ms, so the rows run in parallel with little loss. These single-row times are 3-5x the 0.86 ms of the Phase D bench, because NUTS draws visit thetas that need more solver steps; the single-row figure also varied between repeat runs (2.8 vs 4.2 ms), so treat it as rough.

## Instrumentation overhead

The control (profiling off, `P9_SPLIT=1`, same settings) took 374.9 s and 485.6 s on two runs; the profiled runs took 397.5 s and 448.1 s. Run-to-run noise on the shared laptop (about 13%) is larger than any effect we could resolve, so the under-2% target is **not demonstrated empirically**. By construction the cost is two `perf_counter` calls, a few dict updates and a one-row copy per callback, a few microseconds against 3.7 ms per call (well under 1%).

## Ceiling on a native NUTS speed-up

If numpyro, JAX and callback overhead went to zero, with a small per-step cost of 2% of today's total kept for a native sampler (Amdahl: total / (native + 0.02 x total)):

| Run | Overhead-free limit (total / native) | With 2% per-step cost |
|---|---|---|
| P9-linear | 1.09x | 1.06x |
| P9-smooth | 1.10x | 1.07x |
| P7 | 6.3x (mostly compile time on a 3.7 s run) | 4.0x |

## Verdict

For P9-class models a native Rust NUTS (nuts-rs) would not pay for itself on speed: the Rust gradient is about 92% of wall time, and removing every other cost would save under 10%. A speed-up would have to come from the gradient itself (the solver steps per gradient that NUTS draws need, the step-grid ideas already on the plan). For small models like P7 the overhead share is large, but that run lasts seconds and the bulk is JIT compile, so the absolute saving is small. A native sampler may still be worth building for other reasons (step-grid re-adaptation inside trajectories, no JAX dependency, prebuilt wheels), but not for the callback and numpyro overhead measured here.
