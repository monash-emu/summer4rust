# F. Enzyme probe (lane 1d)

Question: does Rust's `std::autodiff` (Enzyme) work on RHS code written the way our tape kernels
will be, and do the earlier spike's failures (wrong early in the time range, state leaking between
calls, NaNs) reproduce? Short answer: on this toolchain every probe matches the hand-written VJP
to rounding, including every pattern the spike was suspected of tripping on. The spike's failures
were not reproduced. Enzyme is not faster than a hand-written VJP here.

## Toolchain setup that worked

conda-forge has no `rustup` package (`pixi search "*rustup*"` finds nothing), so the `enzyme` pixi
environment (no conda packages; tasks only) bootstraps a **private** rustup:

- `pixi run -e enzyme enzyme-setup` (`experiments/enzyme-probe/scripts/setup.sh`) downloads
  `rustup-init` from static.rust-lang.org, installs it with `RUSTUP_HOME` and `CARGO_HOME` under
  `.pixi/enzyme-rust/` (`--no-modify-path`; a user's own rustup is never read or changed), then
  installs `nightly-2026-11-25` (rustc 1.102.0-nightly, commit 739adecd4, 2026-11-24, LLVM 23.1.6)
  with `--profile minimal` and the **`enzyme`** component (`enzyme-aarch64-apple-darwin`). It is
  idempotent. The `enzyme-preview` fallback in the script was not needed.
- Platform: aarch64-apple-darwin. The same nightly's manifest also lists Enzyme for
  x86_64-unknown-linux-gnu (not run).
- `default` and `parity` environments are unchanged.
- Tasks: `enzyme-setup`, `enzyme-test`, `enzyme-test-printperf`, `enzyme-test-generic-direct`,
  `enzyme-bench-build`, `enzyme-bench`, `enzyme-compile-time`. Run with
  `scripts/laptop.sh -e enzyme <task>`; benchmarks with `LAPTOP_BENCH=1`.

## The crate (`experiments/enzyme-probe/`)

Own Cargo workspace (not a member of the stable one), `lto = "fat"`, `codegen-units = 1`,
`panic = "abort"`, `-Zautodiff=Enable` in the crate's `.cargo/config.toml`, no dependencies. The
target dir is the repository's top-level `target.noindex/enzyme-probe` so that the laptop sync's
`--delete` does not wipe it. Correctness probes are a plain binary (`probe`) rather than
`cargo test`, so that fat LTO applies for certain. Derivative-function conventions on this nightly:
`Duplicated` arguments become `(x, dx)` pairs, the shadow of `out` is the cotangent seed, shadows
accumulate; for `Active` returns the derivative function takes a trailing seed and returns
`(primal, active gradients...)`. All signatures compiled first time.

## Results

Tolerances are errors scaled by the largest reference value. FD is central differences.

| Probe | Result | Detail |
|---|---|---|
| P-a SIR rhs, 144 states, 11 params, 288-edge gather, scatter-add into `out`, `sin(t)` forcing | **pass** | Enzyme vs hand 2.2e-15 worst over 200 random points; Enzyme vs FD 4.8e-7 (same as hand vs FD, so FD-limited) |
| P-b1 global `static` tables read directly | **pass** | 3.2e-16 over 20000 random points |
| P-b1 same tables as `Const` slices | **pass** | 3.2e-16 |
| P-b2 interpolation with binary search, static tables, `t` before/after/on knots | **pass** | 8.1e-16 |
| P-b2 interpolation, knot values differentiated (branch selects between active values) | **pass** | 2.5e-12 (see note) |
| P-b2 `d interp/dt` with `t` an `Active` scalar through the branch | **pass** | exact (0 abs error) at 2024 points incl. every knot |
| P-b3 reuse of persistent shadows, 10^5 random calls, zeroing each call: P-a, interp x2, statics | **pass** | no failing call; max error 4.8e-15 (P-a), 9.6e-16, 1.2e-11 (interp with differentiated values), 3.6e-16; 0 NaN calls |
| P-b3 same, never zeroing (each call must add exactly the hand VJP) | **pass** | max error 2.0e-12, 5.9e-13, 3.3e-10, 3.9e-14; 0 NaN calls |
| P-b3 seed shadow after a call | zeroed | the shadow of `out` (the seed) is all zero after every call (0 of 10^5 calls nonzero), so it must be refilled every call |
| P-b4 `Active` scalars by value; `Duplicated` scalars by reference; primal returned | **pass** | 4.1e-16 each |
| P-b4 unit-returning fn with `Active` `t` and `Duplicated` `out` | **pass** | 4.3e-15 |
| P-b5 `copy_from_slice` and by-value array copies inside the differentiated fn | **pass** | 4.2e-14 |
| P-c generic over a `Scalar` trait (trait method `exp`), via an f64 wrapper | **pass** | 6.3e-15 |
| P-c `#[autodiff_reverse]` placed directly on the generic fn (`enzyme-test-generic-direct`, called as `d_f::<f64>`) | **pass** | 6.3e-15 |

Note on the 2.5e-12 / 1.2e-11 / 3.3e-10 figures: the knot-value gradient is a signed sum over 32
terms with cancellation, and Enzyme and the hand code sum in different orders, so these are
rounding noise from conditioning, not a logic difference (the same structure with static tables
gives 1e-15). I set the single-point tolerance for that case to 1e-10 for this reason; I did not
separately prove the cancellation explanation, for example by compensated summation.

`-Zautodiff=Enable,PrintPerf` (`enzyme-test-printperf`) printed two messages, both about
`drop_glue` of the probe's own case structs ("Instruction could write forcing ... to not be marked
readonly_or_throw"), i.e. in harness code, not in any differentiated kernel. All probes passed in
that build too.

### Timings (P-d)

SIR rhs above, 200000 calls x 9 repeats, one input pool of 64 cycled, shadows zeroed each call
(the zeroing is included in the VJP time). Median, with min to max in brackets:

| | ns per call |
|---|---|
| forward rhs | 1002 (999 to 1024) |
| VJP, hand-written | 1263 (1257 to 1281) |
| VJP, Enzyme | 1419 (1402 to 1434) |

Enzyme is about 1.12x the hand VJP (hand is 1.26x and Enzyme 1.42x the forward pass). Spread
within a run is about 2%, but **this run was not a strict bench**: the strict job
(`LAPTOP_BENCH=1`, `devq bench --strict --opportunistic`) never got the machine, because it
deferred for over an hour behind a long external build, so I cancelled it and ran the same binary
as a normal queued job (`devq build`) while two other builds were active. Treat the absolute
numbers as indicative and the 12% Enzyme-vs-hand difference as plausible but not established; rerun
with `LAPTOP_BENCH=1` before quoting. The hand VJP here recomputes the forward pass and has no
special tuning, so a tuned hand VJP could be faster; the spike saw Enzyme 22% faster on one model
and slower on another, which this one data point neither confirms nor contradicts.

### Compile time (P-d)

Clean fat-LTO release build of the whole probe crate (library, two binaries, all probes): 2.35 s
and 2.33 s (two runs), 2.37 s for a rebuild after touching `sir.rs`. cargo reports 2.2 to 2.9 s in
the normal test runs. This crate is tiny (a few hundred lines, no dependencies) and was timed in a
normal queued build, not an exclusive one, so it says only that fat LTO plus Enzyme adds no large
fixed cost; it says nothing about a 100k-statement generated function, where the spike measured
over 25 minutes.

## Hypotheses (B-autodiff section 1.5)

| Hypothesis | Verdict | Evidence |
|---|---|---|
| Global `static` tables break Enzyme | **refuted** on this nightly | P-b1 direct statics and P-b2 static knot tables all match hand VJP to 1e-15 over 10^4 to 10^5 random calls |
| Branching on `t` (binary search, clamping) gives wrong gradients | **refuted** | P-b2: values, knot-value gradients and `d/dt` correct before the first knot, after the last, on every knot, and between |
| Needs runtime activity | **not testable here** | this nightly rejects `-Zautodiff=...RuntimeActivity`; its settings are Enable, Print*, NoPostopt, LooseTypes, Inline, NoTT. The branch cases passed without it |
| Stale shadow memory leaks state between calls | **refuted for the shadows**, with one trap confirmed | 10^5 calls with persistent shadows: zeroing each call gives no failure and no NaN; not zeroing gives exact accumulation. The trap: shadows accumulate (the caller must zero `ct_p` and `ct_y`, or rely on accumulating), and the seed shadow of `out` is zeroed by the call and must be refilled every call |
| Untyped `memcpy` (the spike rewrote copies as float arithmetic) | **refuted** | P-b5 with `copy_from_slice` and array copies inside the differentiated function is correct |
| `Active` vs `Duplicated` scalars | both work | P-b4 |
| Generic functions and trait methods | work | P-c, both through a wrapper and with the attribute on the generic fn |

What this does not rule out: the spike's models were generated code with thousands of statements,
many tables and `+0.0` rewrites; their failure could be tied to a specific construct that these
small probes do not contain, or to the older toolchain it ran on. Untested here: `RuntimeActivity`
(flag absent), the interpreter-style op-list loop, Linux, debug builds, `f32`, and iterator
adaptors (`map`, `windows`; upstream reports debug/release mismatches there).

## Recommendation

Keep Enzyme, but as an **optional second oracle and a benchmark comparison** in its own `enzyme`
environment, as D4 already proposes; do not put it on the default build path and do not drop it.

- As an oracle it earned its place: it agreed with the hand-written VJP to rounding on every
  pattern we will use (gathers, scatter-add, tables, time branching, generics), and its setup is
  one idempotent task. A CI job that runs `enzyme-test` against our kernels is cheap (about 3 s
  to build and run) and can stay allowed-to-fail.
- As a performance path it is not demonstrated: about 12% slower than a straightforward hand VJP on
  P-a in a non-strict timing. Revisit only after a strict bench and on a real model.
- Rules that came out of the probes: zero shadows (or design for accumulation) on every call;
  refill the seed shadow of `out` every call; check each new kernel against the hand VJP on
  random inputs rather than trusting a single point; pin the nightly date and re-run `enzyme-test`
  when moving it.
