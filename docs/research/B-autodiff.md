# Track B: automatic differentiation in Rust

Research only (web and reading). Nothing here was built or run; every measurement below is a proposal. All web sources were accessed on 2026-12-03 unless stated otherwise. Crate figures come from the crates.io API on that date.

## Executive summary

1. **Enzyme is now shipped with nightly Rust.** `std::autodiff` (`#[autodiff_forward]` / `#[autodiff_reverse]`, feature `autodiff`) is nightly-only and experimental. The Enzyme backend installs as a rustup component (`rustup +nightly component add enzyme`), including `aarch64-apple-darwin` and `x86_64-unknown-linux-gnu`. No custom toolchain build is needed any more. It still needs `lto = "fat"`, `RUSTFLAGS="-Zautodiff=Enable"` and the `enzyme`-capable toolchain.
2. **Enzyme is still research-grade.** Open upstream issues include debug-vs-release mismatches, silent zero gradients in some constructs, ICEs on slices and pointers, and failures with global variables. Upstream says reliability comes before any stabilisation talk, and there is no stabilisation date. The earlier spike's "wrong early in the time range" result is consistent with this. It is plausibly a use of global `static` tables or a branch on time that needs runtime activity (hypotheses only, section 1.5).
3. **Conda/pixi cannot provide Enzyme-enabled Rust.** conda-forge has a stable `rust` package (1.100.1, with some `.dev` builds listed) and no Enzyme package; the only Enzyme conda package found is a 2021 personal-channel Linux build. Provision it with rustup (pinned nightly date) inside a pixi task, or via a `rust-toolchain.toml`.
4. **Rust-native options are real but none fits our workload out of the box.** `num-dual` (forward, mature, 224k recent downloads) and `ad_trait` / `echidna` (reverse tapes) work on scalar code. Tensor frameworks (burn) are built for NN-sized ops and per-call graph construction, not 10^5 vector-field calls.
5. **Our structure gives us the best option: we own the rate-expression tree and the index-array ops.** The operation set is small (arithmetic, a few elementwise functions, gather, scatter / segment sum, matvec, interpolation). Hand-written JVP and VJP rules per op, evaluated by an interpreter or a generated flat program, are exact, allocation-free and easy to test against finite differences.
6. **At 10-300 parameters and 40-1500 states, use a discrete adjoint, not forward sensitivities.** Forward sensitivities add N x P states (up to about 450k at the extreme) and P JVPs per RHS call. A discrete adjoint costs one forward solve plus one backward sweep with one VJP per stage, independent of P. The spike confirmed that discrete adjoints work and continuous ones don't.
7. **diffsol is not reusable as our solver or AD engine.** It is active (0.20.3 on 2026-12-01) and has forward, continuous-adjoint and discrete sensitivities. But its derivatives come from DiffSL (Enzyme/LLVM) or user-supplied Jacobian-vector closures, and the spike found continuous adjoints unstable. It is useful as a reference for checkpointing design and its closure traits.
8. **Recommended prototypes:** (A) hand-derived op-level JVP/VJP rules over our expression program plus a hand-written RK discrete adjoint; (B) model code generic over a `Scalar` trait, run on `f64`, `num-dual` (forward oracle and forward sensitivities) and optionally a reverse tape; (C) Enzyme `autodiff_reverse` on the same RHS as an optional, feature-gated performance comparison and second oracle.
9. **Constraint on representation:** A wants an interpreted or generated op-program; B wants generic code; C wants plain Rust functions with no `dyn`. A single generic `Scalar` interpreter over the op-program can serve A and B, and C can differentiate the interpreter's inner loop if it behaves.
10. **Experiment:** a stratified SEIR (about 100-200 states, about 20 parameters) with a mixing matrix. First on fixed-step Tsit5, where gradients must match JAX to near machine precision. Then adaptive, compared with finite differences and `jax.grad` through diffrax. See section 4.

---

## 1. Enzyme in Rust (late 2026)

### 1.1 Status and API

- `std::autodiff` is a **nightly-only, experimental** feature (`#![feature(autodiff)]`, tracking issue rust-lang/rust#124509, marked B-experimental: no RFC accepted, documentation tasks still open). The std docs are for 1.102.0-nightly. Source: https://doc.rust-lang.org/nightly/std/autodiff/index.html and https://github.com/rust-lang/rust/issues/124509
- Macros: `#[autodiff_forward(name, ...)]` and `#[autodiff_reverse(name, ...)]`. They generate a derivative function `name` from the annotated function. Several can be stacked on one function, and forward-over-reverse nesting is possible for higher derivatives. The standalone `EnzymeAD/rust` fork was **archived on 2026-11-07** because the functionality now lives upstream. Source: https://github.com/EnzymeAD/rust
- Per-argument **activity annotations**: `Const` (not differentiated), `Active` (scalar by value, differentiated; the derivative is returned), `Duplicated` (reference plus a shadow argument into which the derivative is **accumulated**), `Dual` (forward-mode pair). Return-value activity is also given. Mismatched activity on reference or pointer arguments produces an internal error, not a silent wrong answer. Source: the std docs above, and https://doc.rust-lang.org/nightly/nightly-rustc/src/rustc_builtin_macros/autodiff.rs.html
- Supported: generic functions, trait methods and impls, nested functions, differentiating w.r.t. structs through a shadow struct. **Not supported:** `dyn Trait` arguments, custom derivatives (waiting on better Enzyme docs), reliable debug builds. Source: std docs, and the Rust Project Goals update https://goals.rust-lang.org/blog-post-2025-12.html

### 1.2 How to enable it

- Install: `rustup +nightly component add enzyme` (update rustup first if the component is unknown). Build with `RUSTFLAGS="-Zautodiff=Enable" cargo +<toolchain> build --release`. Source: https://rustc-dev-guide.rust-lang.org/autodiff/installation.html
- **`lto = "fat"` is required**; builds without it are unsupported. The long-term plan to replace this with embedded bitcode is described as tricky and affecting only compile time. Sources: installation page above and the December 2025 goals update.
- **`-Zautodiff=Enable` changes the pipeline.** It compiles with vectorisation and loop unrolling off, runs Enzyme, then re-optimises the whole module with them on. Other flags: `PrintPerf` (performance warnings), `LooseTypes` (continue when type information is missing, **can produce incorrect gradients**), `RuntimeActivity`, `Inline`, `NoPostopt`, and `Print*` IR dumps. Source: https://rustc-dev-guide.rust-lang.org/autodiff/flags.html
- Enzyme is `dlopen`ed at compile time (landed late 2025), so it ships without growing rustc itself. Source: December 2025 goals update.

### 1.3 Targets

- The rustup `enzyme` component lists **`aarch64-apple-darwin`, `x86_64-apple-darwin`, `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`**, plus two Windows llvm-mingw targets. Source: installation page above. No macOS- or aarch64-specific caveats are documented there.
- Autodiff builds run in upstream rust-lang CI for all major OSes ("Enable autodiff in ci for all major os", PR #152768, found through search results; not read in full). Source: https://rust.googlesource.com/rust/+/1d21fd39aeaf1d8fa384498abdaa10b0bfddfe4f
- A toolchain pinned by date is available (the dev guide shows a nightly-2026-06-23 example). Pin the exact nightly in `rust-toolchain.toml` and update deliberately. Wheels built on nightly are ordinary binaries, so end users need no Rust toolchain.

### 1.4 Provisioning through pixi / conda-forge

- conda-forge `rust` is **1.100.1 (stable)**, with osx-arm64 and linux-64 builds, and its page lists some `.dev` builds (for example 1.101.0.dev20261024). Nothing there indicates Enzyme is included. Source: https://prefix.dev/channels/conda-forge/packages/rust
- No conda-forge Enzyme package was found. The only match was a personal-channel `libenzyme` from December 2021 (linux-64 only). Source: https://anaconda.org/ivanyashchuk/libenzyme. Enzyme is distributed through Homebrew, Spack and AUR per its README.
- **Practical route:** pixi provides Python, maturin and a C toolchain, and a pixi task bootstraps rustup, then `rustup toolchain install nightly-YYYY-MM-DD --component enzyme`. I did not confirm that conda-forge ships `rustup` (the page checks were inconclusive); verify before relying on it. CI on x86_64-linux uses the same rustup route.

### 1.5 Known correctness and robustness issues (relevant to the spike)

Open `F-autodiff` issues on rust-lang/rust (page one of three, read 2026-12-03). Source: https://github.com/rust-lang/rust/issues?q=is%3Aissue+label%3AF-autodiff

| Issue | Summary |
|---|---|
| #152724 | Debug and release builds differ, and forward and reverse disagree, on iterator code (`map`, `windows`); wrong values in debug, reverse-mode type-deduction failures. Release was correct in all reported cases. Open as of mid-May 2026; root cause unconfirmed, a maintainer suspects Enzyme or insufficient type info in Rust IR. https://github.com/rust-lang/rust/issues/152724 |
| #159268 | Silent zero gradient through coroutines/generators in debug mode |
| #154822 | Fails in debug builds with global variables |
| #159267, #165470 | ICEs in Enzyme on `Active` references/pointers and by-value arrays of tuples |
| #166890, #166161, #160470, #160635 | ICEs: vector arguments, a regression on latest nightly, integer slice-length arguments, a gemm microkernel |
| #160567, #161110 | Higher-order derivatives fail; forward-over-reverse in wasm |

The dev guide says release builds are "usually much more likely to work" and gives a flow for minimising reproducers. Source: https://rustc-dev-guide.rust-lang.org/autodiff/debugging.html. The 2026 goals page expects "more bugs" than in `std::offload`, says reliability must improve before stabilisation is discussed, and gives no timeline. Source: https://goals.rust-lang.org/2026/high-level-ml.html

**Reading of the spike's symptoms** (hypotheses to test, not conclusions):

- The spike's generated RHS reads large `static` tables (`static RHSF_F640: [f64; N]`, many of them) inside the differentiated function. Global-variable handling is an open bug class (#154822). Passing the tables as `Const` slice arguments instead of statics is a cheap test.
- "Wrong early in the time range" suggests code that branches on `t`, such as interpolation or `searchsorted` with clamping. A branch that selects between differently-active values may need Enzyme's **runtime activity** (`-Zautodiff=Enable,RuntimeActivity`). Test with the flag, and with `LooseTypes` **off** (it can hide type failures behind wrong gradients).
- "State leaking between calls" is consistent with uninitialised or stale shadow memory. Enzyme **accumulates** into shadows. The spike did zero the shadow buffers it allocated, so check the remaining ones (`out`, any scratch) and any `static mut` or thread-local scratch inside the model.
- The `-Zautodiff=Enable` pipeline turns off vectorisation and unrolling for the pre-AD pass and re-enables them afterwards. Different floating-point reassociation could also explain small drifts, but not NaNs.
- Cheap guard: a per-call finite-difference or reference-VJP self-test (random cotangent, dot-product test) run in CI and optionally at runtime on the first call.

---

## 2. Rust-native options

Figures from the crates.io API (2026-12-03): total / recent downloads, latest version and date.

### 2.1 Forward mode: dual and hyper-dual numbers

| Crate | Version / date | Downloads (total / recent) | Notes |
|---|---|---|---|
| `num-dual` | 0.16.0, 2026-11-17 | 465k / 224k | Generic dual numbers: `Dual`, `Dual2`, `Dual3`, `DualVec` (gradients/Jacobians), `Dual2Vec` (Hessians), hyper-duals; static and dynamic sizes. Built around nalgebra. A `DualNum` trait enables generic code, `implicit_derivative` helpers exist. No SIMD mention in docs. https://docs.rs/num-dual/latest/num_dual/ |
| `hyperdual` | 1.5.0, 2026-05-25 | 117k / 19k | Older sibling; fixed-size second-order duals |
| `hyperjet` | 1.15.0, 2026-09-13 | 7.7k / 5.9k | Stack-allocated jets up to third-order tensors |
| `dual_num` | 0.2.7, 2019 | 16.5k / 80 | Effectively unmaintained |
| `ad_trait` (forward types) | 0.3.1, 2026-05-23 | 59k / 13k | `adfn<N>` and a SIMD `ForwardADMulti` type that computes several tangents together. https://docs.rs/ad_trait/latest/ad_trait/ |

- **Cost model:** a `DualVec` with P tangents costs roughly P+1 times the primal (about 21x for 20 params, about 300x for 300). Dynamic sizes mean heap allocation per scalar in generic code, so use fixed-size chunks (seed directions in blocks of 4 or 8).
- **Fit for us:** excellent as a correctness oracle and for forward sensitivities with few parameters or few directions. Poor as the main engine at P = 100-300 for a scalar log-likelihood.

### 2.2 Reverse-mode tape crates (scalar)

| Crate | Version / date | Downloads (total / recent) | Notes |
|---|---|---|---|
| `ad_trait` (reverse `adr`) | 0.3.1, 2026-05-23 | 59k / 13k | One `AD` scalar trait with `f64` implementing it, so generic code runs at plain speed when no derivatives are wanted. Implements nalgebra and ndarray traits. No benchmark numbers on the docs page. |
| `echidna` | 0.15.0, 2026-07-11 | 20.5k / 4.5k | Pre-1.0 (README states breaking changes between minors), created 2026-02-23. Adept-style reverse tape (`Reverse<f64>` is `Copy`, 12 bytes), a re-evaluable `BytecodeTape` with CSE/DCE, sparse Jacobians and Hessians, checkpointing, Taylor mode with an ODE Taylor step, optional GPU. Its own README benchmark (Rosenbrock gradient, M4 Pro, n=100): echidna reverse 11 µs, `ad_trait` reverse 20 µs, `num-dual` 149 µs. A vendor benchmark, not independent. https://github.com/Entrolution/echidna |
| `autodiff` | 0.7.0, 2023-03-29 | 113k / 17k | Older forward/reverse; no release in over 3 years |
| `peroxide` (`-ad`) | 0.43.1, 2026-08-02 | 1.5M / 190k | Scientific toolbox with its own dual-number AD; `peroxide-ad` proc macro last released 2021 |
| `tang-ad`, `tpt-math-autodiff-rev`, `numra-autodiff`, `rlx-autodiff` | various, low downloads | under 2k each | Young or niche; not worth evaluating before the above |
| `dfdx` | 0.13.0, 2023-07-27 | 126k / 8k | Tensor library, effectively stalled |

- **Cost model:** scalar tapes record one node per arithmetic op on every evaluation. For a vector field with about 10^3 to 10^4 scalar ops per call that is tens of µs per VJP plus memory traffic for the tape, against about 1-2 µs for a tight hand-written VJP (the spike's baseline was a few hundred ns for a small model). A re-evaluable `BytecodeTape` removes recording overhead but adds dispatch overhead and requires data-independent control flow (we have `where`/min/max and time-dependent lookups, which need select ops).
- **Fit for us:** a useful baseline and second oracle, and the only reverse-mode option that needs no nightly compiler. Unlikely to be the fastest.

### 2.3 Tensor-framework autodiff (burn, candle)

- `burn-autodiff` (0.22.1 stable, 0.23.0-pre.3 on 2026-11-30; 2.46M total downloads) is a backend decorator that builds a dynamic graph of tensor ops. `burn-candle` is listed as **deprecated** on crates.io. Candle was not researched in depth; from memory it has `index_select`/`scatter_add` ops with backward rules but is oriented to NN workloads.
- Why unsuitable as the core: per-op graph nodes and tensor-handle overhead are sized for ops costing microseconds to milliseconds, while our RHS is thousands of small ops called 10^5 to 10^6 times per gradient. Backends are aimed at GPU and NN layers. Differentiating through the whole unrolled ODE solve would store every stage (high memory) and would not exploit the discrete-adjoint structure.
- Possible niche: the likelihood or observation model after the ODE solve, if it grows complex. Not for the solver.

### 2.4 Generic-over-scalar design

Write rate expressions, flow gathers and the RHS once against a `Scalar` trait (an `ad_trait`-style trait or `num_traits::Float` plus the few extra ops we need, such as `powf`, `exp`, `ln`, `select`, `min`/`max`), and instantiate with:

- `f64` (production forward solve, no overhead);
- `Dual<f64, N>` from `num-dual` (forward oracle, JVP, Hessian-vector checks);
- a reverse-tape scalar (baseline);
- a SIMD lane type (`wide`/`std::simd`) for primal evaluation across multiple parameter sets (useful for batched chains).

Pros: one source of truth for the model, correct by construction on all modes. Cons: the interpreter path needs arrays of `S`, so heap-backed `Vec<S>` for non-`Copy` scalars; generic code cannot use hand-tuned VJPs unless the trait exposes array-level ops; compile times grow with instantiations. Enzyme (section 1) differentiates generic functions too, so a generic RHS can feed Approach C unchanged.

### 2.5 Source/structure-level differentiation that we control

summer4's vector field is a composition of a small closed set of array ops: elementwise arithmetic and math, gather by index array, scatter-add or segment-sum by index array, small dense matvec (mixing matrix), time-function interpolation, and parameter scalars. For that op set:

- **JVP rules** and **VJP rules** are a few lines each (add/mul/div/pow/exp/log/where/min/max, gather <-> scatter-add are mutual adjoints, matvec <-> transposed matvec).
- Evaluate through a flat **program** (a topologically ordered list of ops over array registers), compiled once at model-build time from the expression tree. The reverse sweep runs the program backwards with pre-allocated adjoint registers: no heap allocation per call, no tape recording, activity known statically (parameters and state are active; index arrays and constants are not).
- Derivative programs can be **generated** at build time (a "symbolic" differentiation of the tree into a second program) or **interpreted** with the VJP rules (reverse sweep over the same program). The second avoids code blow-up and is simpler; the first allows CSE and fusion later.
- Correctness testing: finite differences per op, dot-product test `<J v, w> = <v, J^T w>` on random vectors, and JAX `jax.vjp` as a reference for the full vector field.
- Maintenance burden: adding an op means adding eval, JVP and VJP rules, small and tractable, and this is exactly the cost the spike hit in an uncontrolled form (every new model needed new emitter features, because it translated arbitrary jaxprs). Here the op set is ours.

### 2.6 ODE-specific sensitivity support: diffsol

- Active: 0.20.3 on 2026-12-01 (71 versions; releases roughly monthly; 149k total / 53k recent downloads). https://crates.io/crates/diffsol, https://github.com/martinjrobins/diffsol
- Solvers: BDF, SDIRK/ESDIRK and explicit RK (Tsit45). Backends: nalgebra and faer, sparse via KLU. Events, dense output, quadrature of outputs.
- **Sensitivities:** forward sensitivities, continuous adjoint (with checkpointing and Hermite interpolation per the docs.rs overview), and what the README calls discrete "discretise-then-optimise" reverse-mode AD. Adjoint results land in `StateRef::sg`. https://docs.rs/diffsol/latest/diffsol/
- **Where derivatives come from:** (a) DiffSL, a DSL compiled by LLVM or Cranelift, with **Enzyme used for Jacobians and sensitivity/adjoint equations on the LLVM backend** (feature flags `diffsl-llvm15` to `diffsl-llvm21`, needing a matching LLVM install, which complicates packaging); (b) Rust closures where **you supply J(x)v and, for sensitivities, the related products yourself**; (c) an `autodiff` feature using `std::autodiff` for `*_autodiff` builder methods.
- **Python:** `pydiffsol` exists (PyO3, DiffSL models, forward sensitivities and a few adjoint solves in some versions), no JAX integration found. https://pydiffsol.readthedocs.io/en/latest/api.html
- **Reusability for us:** the closure-based interface could host our hand-written JVP/VJP, and the checkpointing/adjoint design is worth reading. But (1) matching diffrax's Tsit5 + PID controller step sequences within tolerance needs control we'd want in our own code; (2) the spike found **continuous adjoints unstable and slower** on these models; (3) its discrete reverse mode would still need our VJPs; (4) LLVM packaging overhead. Treat diffsol as a design reference and a possible independent oracle (BDF for stiff cases), not as a dependency.

---

## 3. Comparison and recommendation

### 3.1 Table

Ratings are relative expectations for our workload, not measurements. P = parameters, N = states.

| Approach | Mode | Toolchain | Maturity | Expected cost per RHS-VJP (relative to primal) | Handles P=300 | Allocation per call | Model representation it requires | Main risk |
|---|---|---|---|---|---|---|---|---|
| A. Hand op-level JVP/VJP over our op-program + hand discrete adjoint | reverse (and forward JVP) | stable Rust | ours; the spike's adjoint worked | about 2-4x | yes | none (pre-allocated) | interpreted or generated op-program | maintenance of rules (small, testable) |
| B1. Generic `Scalar` + `num-dual` | forward | stable | mature | (P+1)x via duals | poor above about 30 | heap if dynamic | generic code or generic interpreter | cost at large P |
| B2. Generic `Scalar` + reverse tape (`ad_trait`, `echidna`) | reverse | stable | young, pre-1.0 | about 10-50x (tape recording), less for replayed bytecode | yes | tape growth per call | generic code | per-call tape overhead; control flow |
| C. Enzyme `autodiff_reverse` on RHS | reverse (and forward) | pinned nightly + `enzyme` component, fat LTO | experimental, open correctness bugs | about 3-6x (spike: 218 vs 172 ns on one model; 22% faster on another) | yes | none | plain Rust fns; no `dyn` | silent wrong gradients; nightly drift |
| D. Tensor-framework autodiff (burn) | reverse | stable | active, NN-oriented | graph per call | yes | graph per call | tensor ops | overhead per op |
| E. diffsol sensitivities | forward / continuous adjoint / discrete | stable (+LLVM for DiffSL) | active | depends on derivative source | adjoint yes | n/a | DiffSL or closures | continuous adjoint instability; step matching to diffrax |

### 3.2 Forward sensitivities vs discrete adjoint at our sizes

- **Forward sensitivities** solve N(1+P) states. At N=160, P=20 that is about 3.4k (with the Jacobian-vector products as sparse, structured ops: roughly P+1 times the RHS cost). At P=300, N=1500 it is 450k states and P JVPs per RHS call. Error control on the sensitivity states is optional in diffsol (`sens_atol`/`sens_rtol`) and normally changes step sizes; in diffrax, JAX forward-mode through the solver differentiates the discretisation.
- **Discrete adjoint (discretise-then-optimise)** costs one forward solve plus one backward sweep with, per stage, one VJP and a few axpy-style updates: cost independent of P; the parameter gradient is accumulated into a P-sized buffer by each VJP (a `ct_r` accumulate, as in the spike). It reproduces the exact derivative of the discrete forward solution, which is what `jax.grad` through diffrax's `RecursiveCheckpointAdjoint` also computes, so it is the right target for matching JAX within tolerance (assuming the same step sequence).
- **Crossover:** forward is competitive when P is roughly under 5-10 and N is small; adjoint wins clearly beyond that. At our 10-300 parameters, adjoint is the default; forward mode remains valuable as an oracle and for models with few parameters.
- **Checkpointing and memory:** stage-level storage is N x stages x steps doubles (for example 1500 x 7 x 10^4 is about 1 GB). Store only the step-start states (N x steps, about 120 MB in that example) and recompute stages during the backward sweep; the spike found "reading stored intermediates back is slower than recomputing". For very long runs, store every k-th step and recompute segments (binomial/revolve is probably unnecessary at these step counts). Adaptive step rejection: store accepted steps only, replay the accepted sequence. How diffrax treats the step-size controller in the backward pass (differentiated or not) must be checked in its source before claiming gradient parity; see open question 6.

### 3.3 How the AD choice constrains the model representation

- **A (hand rules):** model must be an op-program (interpreted, or compiled to a flat instruction list at build time). Index arrays and constants live in data, not code. No Rust compilation per model, which fits "users never need a Rust toolchain".
- **B (generic scalar):** model can be Rust code or a generic interpreter. Generic Rust code means per-model compilation (bad for the Python user story) unless the models are fixed templates compiled into the wheel.
- **C (Enzyme):** needs the RHS as compiled Rust with a stable, `dyn`-free shape. If the interpreter is differentiated, Enzyme sees a loop over an op list with data-dependent dispatch: likely slow and fragile. In practice Enzyme only pays off on generated (monomorphic, straight-line) Rust or on fixed hand-written model families. The spike's generated-code path hit seven emitter features per model and rustc compile times of over 25 minutes for a 100k-statement function, which argues against per-model code generation for large models.
- **Conclusion:** an interpreted op-program (A) is the representation that makes AD, Python integration and compile time easiest. B and C then act as oracles, and as optional performance comparisons for fixed model families.

### 3.4 Recommendation

Prototype first, in order:

1. **A: op-program with hand JVP/VJP + hand discrete adjoint of Tsit5 (and the diffrax-style PID controller).** Reuse the spike's solver and adjoint structure as a starting point. This is the likely production path.
2. **B1: the same op-program generic over `Scalar`, instantiated with `f64` and `num-dual`.** This gives a free forward-mode oracle, JVPs, forward sensitivities for small P, and a cheap internal gradient check that is independent of the hand rules.
3. **C: Enzyme `autodiff_reverse` on a plain-Rust RHS for the benchmark model**, behind a cargo feature and pinned nightly, to quantify what Enzyme would add and to give a second independent check. Test the Section 1.5 hypotheses (statics as `Const` slice arguments, `RuntimeActivity`, no `LooseTypes`, release only, dot-product self-test) before judging it.

Defer: B2 reverse tapes (`echidna`, `ad_trait`) to a short baseline if time permits (they are easy once code is generic); diffsol, burn, candle only as references.

---

## 4. Experiment plan (dev scale, minutes)

### 4.1 Model

Stratified SEIR with mixing: for example 16 age groups x 5 compartments (S, E, I, R and one extra, 80 states) up to 3 x 16 x 4 (about 200 states). Frequency-dependent force of infection through a dense mixing matrix, a time-varying transmission modifier (piecewise-linear interpolation, to exercise a `t`-dependent branch), about 20 parameters (transmission, latent and infectious periods, age-specific susceptibility, a few interpolation knots). Loss: Poisson log-likelihood of daily notifications at about 30 observation times (scalar).

### 4.2 What to export from Python (JAX summer4 side)

Per parameter vector (5-10 random draws plus a nominal point), as `npz`/JSON:

1. Model spec: index arrays for each gather/scatter/segment-sum, flow lists (source, sink, rate-expression id), mixing matrix, strata maps, constants, knot arrays; the rate-expression tree in a documented JSON form.
2. Parameters `theta`, initial state `y0`, observation times, observed data, solver settings (rtol, atol, `max_steps`).
3. **Vector-field reference:** `f(t, y; theta)` at ~20 sample points, and `jax.vjp(f)` results (random cotangents) w.r.t. `y` and `theta`, plus `jax.jvp` results. This isolates the AD of the RHS from the solver.
4. **Fixed-step reference:** a Tsit5 fixed-step run (`ConstantStepSize`) with matching grid and `jax.grad` through it. Both sides compute the same discrete map, so gradients should agree to near 1e-10 relative.
5. **Adaptive reference:** diffrax Tsit5 + `PIDController`, accepted/rejected step counts, saved states, loss, `jax.grad` (default `RecursiveCheckpointAdjoint`), and its runtime per gradient on a fixed warm-up protocol (JIT compile time reported separately).
6. **Finite-difference reference:** central differences in float64 at tight tolerance (rtol/atol around 1e-12 on the fixed-step grid or a very fine adaptive grid), over all 20 parameters; this is the independent truth.

### 4.3 Rust-side measurements

For each shortlisted approach (A, B1, C; B2 if added):

| Metric | How |
|---|---|
| Gradient correctness | max relative error vs FD, vs JAX fixed-step (target under 1e-8), vs JAX adaptive (target within solver tolerance, about 1e-5 to 1e-3 relative) |
| RHS VJP correctness | dot-product test and error vs `jax.vjp` at the 20 sample points |
| ns per RHS-VJP | microbenchmark, warm, many calls, through the project's benchmark discipline for shared machines |
| ms per full gradient | fixed-step and adaptive, forward solve plus backward sweep, same tolerances as JAX |
| Peak memory | per run (step-start storage, recompute stages) |
| Compile time | cold and incremental builds of the AD-bearing crate |
| Code complexity | lines for ops/rules vs generic model, number of model-specific code paths |
| Robustness | Enzyme: repeat each call 10^5 times with random `t`, including early times and extrapolated knots; check for drift, NaNs and cross-call state, using the `PrintPerf` flag; compare with `RuntimeActivity` on/off and statics vs `Const` slices |

Estimated effort: each approach for this model should build and run in minutes; the Enzyme build with fat LTO is the slowest piece. Run builds and benchmarks through the project's shared-machine job queue and never benchmark outside it.

### 4.4 Acceptance for choosing

- A is acceptable if gradients match JAX fixed-step to 1e-8 and ms per gradient is at or below JAX on CPU for the stated sizes.
- C is worth keeping only if it is correct across the robustness sweep **and** at least 1.3x faster than A per VJP on the generic form of the RHS.
- B1 is accepted as an oracle regardless of speed.

---

## 5. Open questions for the user

1. **Nightly dependency:** is a pinned nightly + `enzyme` component acceptable for release builds (users get wheels), or must the default build be stable Rust only, with Enzyme strictly optional?
2. **Model representation:** is an interpreted/generated op-program (no per-model Rust compile) acceptable as the primary representation, or are fixed, ahead-of-time compiled model families (in Rust) desired for peak speed?
3. **Which gradients matter:** is the target `jax.grad` of a scalar log-likelihood only, or also Hessian-vector products (for NUTS mass-matrix adaptation, Riemannian methods, Laplace approximations)? That affects whether forward-over-reverse (supported by `num-dual` and by Enzyme with open bugs) is a requirement.
4. **Tolerance for parity:** what gradient agreement with JAX is required: matching the same discrete step sequence (about 1e-8), or within solver tolerance (about 1e-4)?
5. **Stiff models:** the spike found Kiribati-like models stability-bound and tried ROCK4. Do we need implicit solvers (and their sensitivities) in the MVP, or only explicit Tsit5 first?
6. **Verify in the diffrax source:** whether the PID controller's step size depends differentiably on parameters in `RecursiveCheckpointAdjoint`'s backward pass. If yes, exact parity with a hand adjoint requires reproducing that dependence; if it is stop-gradient'ed, the simple adjoint matches. This needs a careful reading of the installed diffrax version, not done here.
7. **Python integration shape:** gradients through `jax.pure_callback` / `custom_vjp` (keeps numpyro unchanged), or a native-sampler path (as in the spike, `nuts-rs`)? Impacts whether per-call overhead or whole-gradient time dominates.
8. **Independent oracle:** is it fine to depend on `num-dual` (forward) in tests and as an optional feature?

---

## Sources

- std::autodiff docs: https://doc.rust-lang.org/nightly/std/autodiff/index.html (accessed 2026-12-03)
- Tracking issue #124509: https://github.com/rust-lang/rust/issues/124509 (2026-12-03)
- rustc dev guide: installation https://rustc-dev-guide.rust-lang.org/autodiff/installation.html, flags https://rustc-dev-guide.rust-lang.org/autodiff/flags.html, debugging https://rustc-dev-guide.rust-lang.org/autodiff/debugging.html (2026-12-03)
- Rust Project Goals 2026, high-level ML: https://goals.rust-lang.org/2026/high-level-ml.html; December 2025 update: https://goals.rust-lang.org/blog-post-2025-12.html (2026-12-03)
- rust-lang/rust issue #152724: https://github.com/rust-lang/rust/issues/152724; label list: https://github.com/rust-lang/rust/issues?q=is%3Aissue+label%3AF-autodiff (2026-12-03)
- EnzymeAD/rust (archived): https://github.com/EnzymeAD/rust (2026-12-03)
- conda-forge rust: https://prefix.dev/channels/conda-forge/packages/rust; personal-channel libenzyme: https://anaconda.org/ivanyashchuk/libenzyme (2026-12-03)
- crates.io API (crates, versions, downloads): https://crates.io/api/v1/crates/num-dual, /diffsol, /ad_trait, /echidna, and search queries for "autodiff", "dual number", "hyperdual", "automatic differentiation" (2026-12-03)
- num-dual docs: https://docs.rs/num-dual/latest/num_dual/; ad_trait docs: https://docs.rs/ad_trait/latest/ad_trait/; echidna: https://github.com/Entrolution/echidna (2026-12-03)
- diffsol: https://docs.rs/diffsol/latest/diffsol/, https://github.com/martinjrobins/diffsol; pydiffsol: https://pydiffsol.readthedocs.io/en/latest/api.html (2026-12-03)
- Spike lessons: the project's earlier spike write-up and its Enzyme variant harness (read locally; not linked).
