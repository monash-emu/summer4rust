# Track D: Python interop, calibration integration, pixi build environment

Status: research report (no code built or run). Access date for all URLs: 2026-12-03.
Claims marked **[unverified]** come from my own knowledge or inference, not a fetched source; items under "Proposed experiments" are the way to verify them.

## Executive summary

1. **Bindings:** use PyO3 0.29 + maturin + `numpy` (rust-numpy) 0.29. Build `abi3` wheels for the minimum Python; free-threaded Python is supported by PyO3 (3.14t and later) and is the default in 0.28+, so the extension should be written thread-safe from day one.
2. **MVP calibration path:** a Rust-backed `jax.custom_vjp` function, with forward and VJP each exposed through `jax.pure_callback` (`vmap_method="sequential"` first, `"expand_dims"`/`"broadcast_all"` once the Rust side accepts a batch axis). This is the spike's approach, but with a PyO3 module instead of ctypes plus an on-the-fly cargo build, so the model is a normal Python wheel. numpyro priors and likelihood stay in Python; only the ODE solve (and its adjoint) is Rust.
3. **Fast path (later):** an XLA FFI custom call (`jax.ffi`) implemented as a thin C-ABI shim in Rust. No maintained Rust crate wraps `xla/ffi/api` (I found none); the C API header (`c_api.h`) is plain C and can be bound with `bindgen`/hand-written declarations. This removes the Python callback re-entry and GIL acquisition per call, and works under `jit`/`vmap`/multi-chain `vectorized`/`parallel`.
4. **Alternative fast path:** run NUTS natively in Rust (`nuts-rs` 0.18; nutpie wraps it). Fastest and removes JAX from the loop, but duplicates priors/likelihood in Rust; adopt only for models where JAX-side cost dominates and only with a parity test against the numpyro definition.
5. **numpyro with a non-JAX potential:** a Python-only `potential_fn` cannot run (NUTS is a jitted `lax.while_loop` program), so the Rust call must be wrapped in a JAX primitive (callback or FFI). Confirmed by design, not by a fetched doc **[unverified, see experiment E1]**.
6. **pixi:** the stable Rust toolchain comes from conda-forge (`rust` ~1.100.x, `rust-src`, per-target `rust-std-*`), so default and CI environments need no rustup. Nightly + Enzyme is **not** on conda-forge; the Enzyme component is distributed through rustup (`rustup +nightly component add enzyme`, nightly-only, macOS aarch64 and Linux supported). Put it in a separate `enzyme` environment that installs `rustup` from conda-forge **[package presence unverified]** and runs `rustup` into a project-local `RUSTUP_HOME`/`CARGO_HOME`, via a pixi task.
7. **Build the extension with `maturin develop` in a pixi task** for development; consider `pixi-build-python` (which auto-adds the Rust compiler when `maturin` is in `build-system.requires`) only for building a conda package later. Both pixi-build backends are still a preview feature.
8. **Wheels:** `PyO3/maturin-action` (manylinux/macOS/Windows) for abi3 wheels; pixi is for dev/CI, wheels for users. This resolves the spike's "users need a Rust toolchain" blocker.
9. **CI:** `prefix-dev/setup-pixi` with a matrix over pixi environments; cache keyed on `pixi.lock`; `sccache` in the build environment.
10. **Biggest open decision:** whether the Python-facing API is a drop-in `summer4` backend (model structure built in Python, handed to Rust) or Rust-native model definitions with Python only for calling; see the questions at the end.

---

## 1. Bindings

### 1.1 PyO3 and friends (current as of 2026-12)

| Component | Current | Notes |
|---|---|---|
| PyO3 | 0.29.x (0.29.0 on 2026-06-11; patches to 0.29.3 on 2026-09-30) | Adds PEP 803 `abi3t` (stable ABI for both GIL and free-threaded builds); Python 3.15 beta support; drops Python 3.7 and 3.13t, keeps 3.14t and later. |
| PyO3 0.28 | 2026-02-01 | Free-threaded support is opt-out, not opt-in (modules may declare `#[pymodule(gil_used = true)]` to opt out); MSRV Rust 1.83. |
| PyO3 0.26 | 2025-08-29 | `Python::allow_threads` renamed `Python::detach`; `Python::with_gil` renamed `Python::attach`. |
| rust-numpy (`numpy` crate) | 0.29.0, tracks PyO3 minor versions | Requires Rust >= 1.83. |
| maturin | current via conda-forge/PyPI (not version-checked) | |
| pyo3-stub-gen | current (version not shown on the page I read) | Min Python 3.10. |

Sources: https://pyo3.rs/main/changelog ; https://github.com/PyO3/pyo3/releases ; https://docs.rs/crate/numpy/latest ; https://github.com/Jij-Inc/pyo3-stub-gen

**abi3 and free-threading.** Changelog guidance (as summarised by the search result): ship an `abi3` wheel for the minimum supported Python, a separate wheel for 3.14t, and from 3.15 an `abi3t` wheel. For a numerical library the abi3 performance cost is negligible because the hot path is pure Rust. Recommendation: `abi3-py311` (or whatever floor the user picks; summer4 itself pins Python 3.13 in its pixi features) as the primary wheel; add 3.14t later. JAX's own free-threaded support is a separate matter and not researched here.

### 1.2 Zero-copy arrays and the GIL

- `numpy::PyReadonlyArray1<f64>` / `PyArray1<f64>` give borrowed views into NumPy memory (`as_slice()` for contiguous arrays; check `is_c_contiguous`, otherwise copy). Outputs: allocate with `PyArray1::zeros` or `into_pyarray` (hand over a `Vec`, no copy). This is the standard, documented rust-numpy pattern.
- Release the GIL around the solve with `py.detach(|| ...)` (0.26+ name). Inputs must be copied into Rust-owned slices or borrowed `ArrayView`s obtained *before* detaching; `PyReadonlyArray` itself is not `Send`-friendly across `detach` in all cases, so the simplest robust pattern is: borrow, take `as_slice()`, call `detach` with `&[f64]` captured (the slice is `Send`) **[detail unverified; check at implementation, see E2]**.
- Releasing the GIL matters when (a) numpyro chains are run in threads, or (b) a Rust-native sampler (nuts-rs) calls back into Python. It is irrelevant to a single-threaded `pure_callback`, which holds the GIL on entry anyway unless the callback detaches.
- Batching in Rust: accept parameter arrays shaped `(batch, n_params)` and solve the batch inside Rust with `rayon` (GIL released). This is what makes `vmap_method="expand_dims"`/`"broadcast_all"` pay off (see 2.1).

### 1.3 Error mapping

PyO3 converts `PyResult<T>` and any `Result<T, E>` where `E: Into<PyErr>` into Python exceptions. Plan: one Rust error enum (`thiserror`) implementing `From<Error> for PyErr`, mapping to a small family of Python exceptions created with `create_exception!` (e.g. `SolverError(RuntimeError)`, `StepSizeUnderflow`, `InvalidModel(ValueError)`). Panics become `pyo3_runtime.PanicException` (derives from `BaseException`); the spike built with `panic = "abort"`, which would kill the Python process, so for the extension use `panic = "unwind"` (default) and keep panics for bugs only. **Important for calibration:** a failed solve for a sampled parameter vector should return `NaN`/`-inf` log-density (so the sampler rejects the proposal), not raise; make that an explicit result code from the Rust side, with exceptions reserved for programming errors.

### 1.4 Type stubs

`pyo3-stub-gen` (Jij-Inc): annotate with `#[gen_stub_pyfunction]` / `#[gen_stub_pyclass]`, add a `stub_gen` bin, run `cargo run --bin stub_gen`; maturin picks up the generated `.pyi`. Needs manual overrides for edge types (numpy arrays: use `override_type`). Works for mixed Python/Rust layouts. Alternative: hand-maintained `.pyi` (small API surface at MVP, fine). Recommendation: hand-write stubs at MVP; adopt pyo3-stub-gen once the API exceeds ~20 functions, and check the stubs in CI with `mypy.stubtest`/`pyright --verifytypes` (pyo3-stub-gen documents stubtest caveats: needs `--ignore-missing-stub`, no nested submodules).

### 1.5 Alternatives

- **cffi/ctypes + C ABI (spike):** no build dependency on PyO3, trivially loadable, and it is also what XLA FFI requires anyway (a C-ABI symbol exported from a shared library). Keep a `extern "C"` layer *for the FFI fast path* only. Downsides as the primary binding: manual array marshalling, manual lifetime/error handling, no exceptions, poor ergonomics.
- **nanobind/pybind11 (C++):** the JAX FFI docs show a nanobind capsule route, but only because the handlers are C++. Not appropriate for a Rust project.
- **uniffi / cxx:** not relevant.

Recommendation: PyO3 for the public API; a small `extern "C"` module for the XLA FFI handlers (registered via a PyO3 function returning a `PyCapsule`).

---

## 2. JAX / numpyro integration

### 2.0 Context in summer4

summer4's calibration defines a `Posterior` protocol with `numpyro_model()`, `potential_fn()`, `log_density(unconstrained)`, `constrain`, `unconstrain`, `site_priors` (file `src/summer4/epi/calibration/posterior.py`), and runs `MCMC(NUTS(post.numpyro_model()), ...)` with a `chain_method` resolved per device (`workflow/mcmc.py`). Therefore the integration point is *inside the model*: a JAX-callable `simulate(params) -> outputs` that numpyro's likelihood calls. Priors, transforms and likelihoods remain unchanged and stay in sync for free (option a/b below). Options (d) are the ones that fork the definition.

### 2.1 (a) `jax.pure_callback` + `jax.custom_vjp` (spike approach)

- `vmap_method` options (current docs): `"sequential"` (`lax.map`, callback once per batch element), `"sequential_unrolled"`, `"expand_dims"` (leading size-1 axis added to unbatched inputs, one call), `"broadcast_all"` (inputs tiled to the full batch, one call). Leaving it unset currently falls back to `"sequential"` but that fallback is deprecated and will become an error: set it explicitly. Source: https://docs.jax.dev/en/latest/_autosummary/jax.pure_callback.html
- Differentiation: `pure_callback` is not differentiable by itself, so wrap in `jax.custom_vjp` with a second callback for the backward pass (adjoint). The forward function must emit residuals; either recompute inside the VJP (spike found storing intermediates and reading them back was slower than recomputing for its split-VJP experiment) or return the solver tape as a callback output (opaque residual array).
- Overheads: the spike's FINDINGS report that callback overhead "mattered" but give no per-call number in the summary I read. My estimate is tens of microseconds per callback on CPU (device-to-host staging is a no-op on CPU, but there is a Python re-entry, argument conversion to NumPy, GIL acquisition, and result conversion) **[unverified, see E3]**. For ODE solves of milliseconds (Kiribati: ~20 ms gradient) this is under 1%; for tb_acf-class models (2.5 ms gradient) it is a few percent. So callback overhead is acceptable for the MVP; the spike's problem was more that the whole-posterior emitter did not scale, which this design avoids.
- Under `vmap` of chains (`chain_method="vectorized"`), `"sequential"` runs chains serially in the callback; `"expand_dims"` plus an internal rayon loop gives parallel chains inside one callback. Under `chain_method="parallel"` (pmap, one chain per host device) each device calls the callback independently; with the Rust call releasing the GIL this parallelises across threads. Behaviour under `pmap` and CPU "devices" via `XLA_FLAGS=--xla_force_host_platform_device_count=N` should be tested (E4).
- Limitations: callbacks serialise through the XLA runtime's host-callback machinery and are opaque to XLA's scheduler; no `jit` cross-call fusion (irrelevant; the ODE solve is the cost).

### 2.2 (b) XLA FFI custom calls via `jax.ffi`

- API: `jax.ffi.register_ffi_target(name, capsule, platform="cpu", api_version=1)`, then `jax.ffi.ffi_call(name, result_shape_dtypes, ...)(*args, **static_attrs)`. Handlers are written against the XLA FFI headers `xla/ffi/api/c_api.h` (stable C API) and `xla/ffi/api/ffi.h` (header-only C++ convenience layer, shipped with JAX since 0.4.29). Registration obtains a `PyCapsule` of the handler symbol via `jax.ffi.pycapsule(...)` (ctypes) or a nanobind/pybind11 module returning a capsule. Sources: https://docs.jax.dev/en/latest/ffi.html ; https://docs.jax.dev/en/latest/_autosummary/jax.ffi.register_ffi_target.html ; https://openxla.org/xla/custom_call
- **Rust support:** I found no Rust crate that implements XLA FFI handlers. Existing Rust+XLA crates (`xla`, `xla-sys`, `noxla`, `ryft`) wrap *XLA as a client/compiler*, which is the opposite direction (Rust calling XLA, not XLA calling Rust). Therefore a Rust handler needs either (i) a hand-written FFI layer over the C API (`c_api.h`: `XLA_FFI_Handler` is `XLA_FFI_Error* (*)(XLA_FFI_CallFrame*)`; the handler decodes buffers, attributes and the result error from the call frame with versioned structs), generated by `bindgen` from the header shipped in the `jaxlib` wheel, or (ii) a very thin C++ shim using `ffi.h` that forwards `(inputs, outputs, attrs)` as raw pointers to a Rust `extern "C"` function. (ii) is faster to get right (the C++ binding does the call-frame decoding and type checking) but adds a C++ compiler to the build (conda-forge compilers are available in pixi; wheels need the manylinux toolchain, fine). (i) keeps the project pure Rust but takes on the struct-versioning risk; the C API is designed to be forward compatible via struct sizes. Recommend (ii) first, then (i) if the C++ dependency bothers the user.
- **Registration from PyO3:** a `#[pyfunction]` returning `PyCapsule::new(py, ptr, Some(name))` with the handler address, the capsule name being `"xla._CUSTOM_CALL_TARGET"` per JAX's convention **[capsule name convention unverified; mirror `jax.ffi.pycapsule` at implementation, E5]**.
- **Batching and AD:** `ffi_call`'s own `vmap_method` argument (same options as callbacks) is deprecated in current docs; the recommended replacement is a HiJAX primitive (`HiPrim`) defining `expand`, `jvp`, `vjp_fwd`/`vjp_bwd_retval`, and `batch` rules. The docs example supports only first-order AD and notes composing transforms requires each internal FFI call to be its own primitive with a `batch` rule. For us: first-order reverse mode (NUTS) is all that is needed; `custom_vjp` around two `ffi_call`s (forward, adjoint) is still the simplest route and is what current stable JAX supports **[whether `custom_vjp` + `ffi_call(vmap_method=...)` stays supported on the JAX version we pin needs checking; E6]**. Handlers can take a leading batch dimension and loop/parallelise internally (rayon), as in the RMS-norm example ("all leading axes as batch dimensions").
- **Overhead:** no Python re-entry, no GIL, runs inside the XLA CPU executable's thread pool; per-call overhead is on the order of microseconds **[unverified; E3]**. The gain over callbacks is largest for many fast calls (e.g. small models, or many batched chains).
- **Threading hazard:** the XLA CPU runtime runs handlers on its own pool; Rust handlers must not assume a Python thread and must not touch Python. Fine for a pure-Rust solver.

### 2.3 (c) numpyro with a non-JAX potential

`NUTS(potential_fn=...)` is an accepted way to give numpyro a hand-written potential (negative log density), and `initialize_model` returns one for a model (https://num.pyro.ai/en/stable/tutorials/other_samplers.html and forum/blackjax examples found in search). The docs I fetched do not state that the function must be traceable. From numpyro's design (the HMC/NUTS transition kernel and the tree builder are `jit`-compiled `lax.while_loop`/`fori_loop` programs, and multi-chain vectorized mode uses `vmap`) a pure-Python NumPy potential cannot work **[unverified by a doc; E1 confirms with a 10-line test]**. Hence option (a)/(b) rather than passing a NumPy function. Gradients: `jax.grad(potential_fn)` is called inside the kernel, so the custom_vjp is mandatory.

### 2.4 (d) Running NUTS natively in Rust

- `nuts-rs` (current 0.18.x on docs.rs; examples show a user struct implementing a `logp(position, gradient)` method wrapped in `CpuMath`); nutpie (pymc-devs) is a Python wrapper around it, compiling PyMC models (numba or `backend="jax"`) or Stan models (via bridgestan). nutpie's `from_pyfunc(ndim, make_logp_fn, make_expand_fn, expanded_dtypes, expanded_shapes, expanded_names, ...)` accepts a Python logp factory and an expand function (source: https://github.com/pymc-devs/nutpie, `python/nutpie/compiled_pyfunc.py`); the logp function's return contract (value plus gradient) is not shown in the part I read **[verify, E7]**. This means a *Python* logp+grad function (for example a `jax.jit`-compiled `value_and_grad` of the numpyro potential with the Rust ODE inside) can be sampled by nutpie's Rust NUTS with no numpyro MCMC loop, at the cost of a GIL-held Python call per leapfrog step, but with the sampler overhead in Rust and chains in threads.
- Fully native (spike's `native_main.rs`): the log density and gradient are Rust; priors and likelihood must be re-implemented in Rust. Fastest (spike: report-grade tb_acf posterior in 70 s vs 288 s JAX dev pipeline) but forks the model definition.
- **Keeping definitions in sync** if going native: (1) generate the Rust prior/likelihood from the numpyro model's declarative description (summer4's `site_priors` and likelihood spec are already structured objects: investigate whether they can be serialised, e.g. to JSON, and consumed by a Rust `Posterior`), or (2) keep priors/likelihood in Python/JAX and call them from Rust through a JAX-exported function (`jax.export` serialisation; heavier), or (3) write a parity test comparing `log_density` and gradient at random unconstrained points between Rust and numpyro to ~1e-9 relative. (3) is needed regardless.

### 2.5 Recommendation

- **MVP:** (a), `custom_vjp` + `pure_callback`, via a PyO3 module exposing `solve(params, ...) -> (outputs)` and `solve_vjp(params, cotangents, ...) -> grads`, with batch-aware signatures. Parity: Rust vs JAX reference outputs and gradients via the `parity` pixi environment. No change to numpyro model code in summer4 beyond selecting a backend (the spike's `NativeBackend` plugged into summer4's `SolverBackend`).
- **Later fast path:** (b) FFI custom call, same Rust kernel; swap the callback for `ffi_call` behind the same Python function so it is an internal change.
- **Optional:** nutpie `from_pyfunc` for a Rust sampler with Python logp (no sync problem), and fully native NUTS only if profiling shows it is worth the fork.

---

## 3. pixi

### 3.1 Rust toolchain on conda-forge

- conda-forge has `rust` (page shows 1.100.1 for osx-arm64, depending on `rust-std-aarch64-apple-darwin ==1.100.1`), `rust-src` (1.97.1 shown on a differing listing; versions move with each Rust release, check with `pixi search rust`), and per-target `rust-std-<triple>` packages (so cross-targets such as `wasm32` or `x86_64-apple-darwin` are separate packages). Sources: https://prefix.dev/channels/conda-forge/packages/rust ; https://prefix.dev/channels/conda-forge/packages/rust-src
- Whether `rust` includes cargo, rustfmt and clippy: the page text did not say. **[unverified: from memory the conda-forge `rust` package ships `cargo`, `rustfmt`, `clippy` and `rustdoc` binaries; confirm with `pixi search`/`pixi add rust && pixi run cargo clippy --version`, E8.]**
- The conda-forge channel lags upstream stable by days to weeks, and has one version per release, so no "pin to 1.84.0 plus an extra component" flexibility; pin in `pixi.toml` (`rust = "1.100.*"`) and treat the pinned stable as the project's toolchain, with MSRV checked separately (PyO3 0.29/rust-numpy require >= 1.83).
- rustup route: not needed for stable. It would let `rust-toolchain.toml` work, but then pixi no longer owns the compiler, which defeats the mandate. Use conda-forge for default.

### 3.2 Nightly and Enzyme

- `std::autodiff` (Enzyme) is nightly-only. As of 2026-05 a merged rust-lang/rust PR (#154754) put an `enzyme` component into rustup's nightly manifest; install with `rustup +nightly component add enzyme` (rustup must be recent: `rustup self update`). Supported prebuilt hosts per the rustc dev guide: Linux x86_64/aarch64 (GNU), macOS aarch64/x86_64, Windows x86_64/aarch64 (llvm-mingw). Use requires `lto = "fat"` in the Cargo profile and `RUSTFLAGS="-Zautodiff=Enable"`; the guide uses `cargo +enzyme` for a toolchain built from source and linked by that name. Sources: https://rustc-dev-guide.rust-lang.org/autodiff/installation.html ; https://github.com/rust-lang/rust/pull/154754 (as reported by search, not fetched directly).
- I found **no conda-forge `rust-nightly`** or Enzyme-enabled package, and no known custom channel; the search surfaced nothing. **[unverified; check `pixi search rust-nightly` and prefix.dev channel search before concluding, E9.]**
- Recommended: a separate pixi environment `enzyme`, feature `enzyme`, containing `rustup` (conda-forge, **presence unverified**; alternatively require a system rustup) plus a task `enzyme-setup` that does, with a project-local home so it does not touch the user's:
  `RUSTUP_HOME=$PIXI_PROJECT_ROOT/.rustup CARGO_HOME=$PIXI_PROJECT_ROOT/.cargo-enzyme rustup toolchain install nightly-<date> --profile minimal -c enzyme -c rust-src`,
  and `[feature.enzyme.activation.env]` entries setting those variables and `RUSTFLAGS=-Zautodiff=Enable`. Pin a dated nightly (the dev guide's Nix example pins `nightly-2026-06-23` with the `enzyme` component, a known-good data point) for reproducibility, since nightly can break. If `pixi-build` is not involved, tasks `cargo +nightly-<date> build` work.
- Cost/benefit note: the spike found Enzyme slower than the JAX-derived VJP on tb_acf and wrong early in the time range on Kiribati (state leaking, NaNs), so the enzyme environment should be an isolated, optional feature that CI treats as allowed-to-fail until another track shows value.
- Keep the Enzyme-using code behind a cargo feature (`autodiff`) so stable builds do not see `#![feature(autodiff)]`.

### 3.3 pixi build backends vs `maturin develop`

- **`pixi-build-python`** (https://pixi.prefix.dev/latest/build/backends/pixi-build-python/): builds a conda package from a `pyproject.toml`; if `maturin` is in `build-system.requires` it automatically adds a Rust compiler. Options: `env`, `extra-input-globs`, `compilers`, `noarch = false` for compiled extensions. Needs `preview = ["pixi-build"]` in the workspace (still a preview feature as of the docs I read).
- **`pixi-build-rust`** (https://pixi.prefix.dev/latest/build/backends/pixi-build-rust/): builds Rust binaries/crates into conda packages (via `cargo install`); auto-detects `sccache` and sets `RUSTC_WRAPPER`; not for PyO3 extensions.
- **`maturin develop`** in a pixi task: simplest, fastest incremental loop, editable install into the pixi environment; this is what I recommend for development and CI tests. `maturin develop --release` (or a `profile` with `opt-level=3`, `lto="thin"`) for benchmarks.
- Use `pixi-build-python` only if the user wants to distribute a conda-forge package (a feedstock would build with maturin on conda-forge's own infrastructure anyway), so it is not an MVP need.

### 3.4 Environments

| Environment | Features | Purpose |
|---|---|---|
| `default` | stable rust, python, maturin, numpy, pytest | build the extension, unit tests, clippy/fmt |
| `parity` | python (pinned), jax, diffrax, numpyro, summer4 at a pinned version (PyPI) + the built extension | generate reference outputs and run parity tests Rust vs JAX |
| `enzyme` | rustup + pinned nightly with `enzyme` (see 3.2) | optional autodiff experiments |
| `bench` | `default` + `pytest-benchmark`, pinned jax | benchmarks, run under `devq bench` |

Conda vs PyPI for JAX: summer4's own `pixi.toml` takes `jax`, `diffrax`, `numpyro` from `[pypi-dependencies]` with conda `python`, and defines `jax06` (`jax>=0.6,<0.7`, numpyro 0.18) and `jaxlatest` features. Mirror that: put `python` from conda-forge, and JAX stack from PyPI in the `parity` feature, and consider two parity environments (`parity-jax06`, `parity-latest`) matching summer4's matrix so the Rust extension is parity-tested against both.

### 3.5 sccache and CI

- `sccache` from conda-forge in the default feature; `RUSTC_WRAPPER=sccache` in `[activation.env]`; the build laptop may already use a machine-wide sccache via its cargo config, so do **not** also set `RUSTC_WRAPPER` in the manifest on the build machine: make it a CI-only variable. In CI, use GitHub Actions cache backend (`SCCACHE_GHA_ENABLED=true`) or the cache action keyed on `Cargo.lock`; note that `maturin develop` builds with build isolation off, so sccache works normally.
- GitHub Actions: `prefix-dev/setup-pixi` (examples pin `@v0.11.3` and `pixi-version: v0.66.0`; pre-v1 versioning, so pin exactly). Inputs: `environments: default parity` (space-separated; only `default` is installed otherwise), `cache: true` (keyed on `pixi.lock`), `locked: true` (default when lockfile exists), `activate-environment`, `cache-write` limited to `main` to stay under the 10 GB cache. Matrix over `environment: [default, parity-jax06, parity-latest]`. Source: https://github.com/prefix-dev/setup-pixi
- Runners: `macos-14` (Apple silicon) + `ubuntu-latest`; `windows-latest` if summer4's `platforms` (osx-arm64, linux-64, win-64) are mirrored.

### 3.6 Wheels

- `PyO3/maturin-action` builds manylinux (`manylinux2014` or `_2_28`), macOS (universal2 or arm64 + x86_64), and Windows wheels from a `pyproject.toml` with `[tool.maturin]`; `abi3` makes one wheel per platform cover all CPython >= floor. Free-threaded needs its own wheel (3.14t). `cibuildwheel` is the alternative but offers little for a maturin project. Publish with trusted publishing to PyPI. If a C++ FFI shim is added (section 2.2), cibuildwheel/manylinux images already contain a compiler. Source: https://pyo3.rs/main/changelog (abi3 guidance); maturin-action is from my knowledge **[URL not fetched]**.
- Users then `pip install summer4rust` without Rust. Cargo `target-cpu=native` (the spike used it) must **not** be used in wheels (portable baseline, `x86-64-v2` or default; on Apple silicon, default is fine).

---

## 4. Draft `pixi.toml` (illustrative; not created)

```toml
[workspace]
name = "summer4rust"
channels = ["conda-forge"]
platforms = ["osx-arm64", "linux-64"]   # add win-64 if parity with summer4 is wanted
# preview = ["pixi-build"]              # only if/when using pixi-build-python

# ---------------------------------------------------------------- default
[dependencies]
python = "3.13.*"
rust = "1.100.*"          # check `pixi search rust`; MSRV >= 1.83 (pyo3/rust-numpy)
rust-src = "*"            # for rust-analyzer; version should match rust
maturin = ">=1.9"
numpy = ">=2"
pytest = ">=8"
sccache = "*"
# clippy/rustfmt: expected to be in `rust`; if not, add the separate packages. (verify, E8)

[activation.env]
# target dir: target.noindex/ is set in .cargo/config.toml (project convention), not here
# On shared build machines sccache comes from ~/.cargo/config.toml; set RUSTC_WRAPPER only in CI.

[tasks]
fmt     = { cmd = "cargo fmt --all", description = "Format Rust" }
fmt-check = { cmd = "cargo fmt --all -- --check" }
clippy  = { cmd = "cargo clippy --workspace --all-targets -- -D warnings" }
check   = { depends-on = ["fmt-check", "clippy"] }
develop = { cmd = "maturin develop --release", description = "Build and install the extension into this env" }
build   = { cmd = "maturin build --release --out dist", description = "Build a wheel" }
test-rust = { cmd = "cargo test --workspace" }
test-py = { cmd = "pytest python/tests -q", depends-on = ["develop"] }
test    = { depends-on = ["test-rust", "test-py"] }
stubs   = { cmd = "cargo run --bin stub_gen", description = "Regenerate .pyi (if using pyo3-stub-gen)" }

# ---------------------------------------------------------------- parity (JAX reference)
[feature.parity.dependencies]
python = "3.13.*"

[feature.parity.pypi-dependencies]
jax = ">=0.6,<0.7"
jaxlib = ">=0.6,<0.7"
diffrax = ">=0.7.2,<0.8"
numpyro = ">=0.18,<0.19"
equinox = "*"
# pin a released summer4 (or a git rev). Do not follow main without a pin.
summer4 = "==0.2.0a5"          # placeholder: choose the version/rev to be the reference

[feature.parity.tasks]
parity-ref  = { cmd = "python parity/generate_reference.py --out parity/reference", description = "Write JAX/diffrax reference outputs + gradients (JSON/npz) for each model" }
parity-test = { cmd = "pytest parity -q", depends-on = ["develop"], description = "Compare Rust vs stored references and live JAX" }

# ---------------------------------------------------------------- bench
[feature.bench.dependencies]
pytest-benchmark = "*"

[feature.bench.tasks]
# run via: devq bench --strict --warmup 'pixi run -e bench bench-warm' -- pixi run -e bench bench
bench-warm = { cmd = "cargo bench --no-run && maturin develop --release" }
bench      = { cmd = "cargo bench && pytest benches -q --benchmark-only" }

# ---------------------------------------------------------------- enzyme (nightly, optional)
[feature.enzyme.dependencies]
rustup = "*"             # conda-forge presence/version unverified (E9)

[feature.enzyme.activation.env]
RUSTUP_HOME = "$PIXI_PROJECT_ROOT/.rustup-enzyme"
CARGO_HOME  = "$PIXI_PROJECT_ROOT/.cargo-enzyme"
RUSTFLAGS   = "-Zautodiff=Enable"

[feature.enzyme.tasks]
enzyme-setup = { cmd = "rustup toolchain install nightly-2026-06-23 --profile minimal -c enzyme -c rust-src -c clippy -c rustfmt", description = "Install pinned nightly with Enzyme into project-local rustup" }
enzyme-test  = { cmd = "cargo +nightly-2026-06-23 test --features autodiff --profile enzyme", depends-on = ["enzyme-setup"] }
# Cargo.toml needs: [profile.enzyme] inherits = "release"; lto = "fat"

[environments]
default = { features = [], solve-group = "default" }
parity  = { features = ["parity"], solve-group = "parity" }
bench   = { features = ["bench"], solve-group = "default" }
enzyme  = { features = ["enzyme"], no-default-feature = true }   # no stable rust: rustup supplies the toolchain
```

Notes on the draft:
- Environment `parity` inherits the default feature (rust, maturin) so that it can `maturin develop` into the same environment that has JAX. `maturin develop` needs a virtualenv/conda env; pixi environments qualify (`maturin` detects `CONDA_PREFIX`).
- `[environments]` detail: whether `no-default-feature` plus a feature-local `python` is enough for the enzyme environment depends on the final feature set; adjust at implementation.
- CI YAML skeleton:

```yaml
jobs:
  test:
    strategy: { matrix: { os: [ubuntu-latest, macos-14], env: [default, parity] } }
    runs-on: ${{ matrix.os }}
    steps:
      - uses: actions/checkout@v4
      - uses: prefix-dev/setup-pixi@v0.11.3     # pin exactly; check for newer
        with:
          pixi-version: v0.66.0                  # as in the action's README example
          environments: ${{ matrix.env }}
          cache: true
      - run: pixi run -e ${{ matrix.env }} check
      - run: pixi run -e ${{ matrix.env }} test
      - if: matrix.env == 'parity'
        run: pixi run -e parity parity-test
```

---

## 5. Proposed experiments (not run; the repo is for the shared build machine, so queue through devq)

- **E1** 10-line numpyro test: `NUTS(potential_fn=py_numpy_fn)` fails under jit; the same with a `pure_callback`+`custom_vjp` wrapper runs. Confirms 2.3.
- **E2** PyO3 spike: `solve(np.ndarray)->np.ndarray` with `py.detach`; verify borrowed-slice GIL-release pattern compiles and a 4-thread numpyro `chain_method="parallel"` run scales.
- **E3** Overhead micro-benchmarks, same trivial Rust kernel (e.g. `y = a*x`, then an ODE of size 40 and one of size 160): (i) direct PyO3 call, (ii) `pure_callback` (`jit`), (iii) `pure_callback` under `vmap` with each `vmap_method`, (iv) `ffi_call`. Report time per call at N = 1, 4, 64 batch, for forward and for `grad`. Under `devq bench --strict`.
- **E4** Multi-chain: numpyro `chain_method` in `{sequential, parallel, vectorized}` with 4 chains over callback and FFI, with and without the GIL released.
- **E5** XLA FFI "hello": C shim + Rust `extern "C"` function; register via capsule returned from PyO3; call under jit/vmap/grad (custom_vjp); check which `jaxlib` versions it runs on (summer4 supports 0.6 to latest).
- **E6** Check `jax.ffi.ffi_call` `vmap_method` deprecation timeline and the HiJAX `HiPrim` stability on the pinned JAX; decide how to avoid depending on an unstable API.
- **E7** nutpie `from_pyfunc` with a jitted `value_and_grad` numpyro potential: confirm the contract and timing vs numpyro NUTS.
- **E8** `pixi search rust clippy rustfmt rust-analyzer` on osx-arm64 and linux-64; `pixi add rust` in a scratch workspace, check `cargo clippy --version`, `rustfmt --version`.
- **E9** `pixi search rustup`, `pixi search rust-nightly`; in a scratch dir, `rustup toolchain install nightly-<date> -c enzyme` with project-local `RUSTUP_HOME` on osx-arm64, then compile a `std::autodiff` hello world.

---

## 6. Open questions for the user

1. **Python API shape:** should Python users keep building models with summer4 (structure in Python, solved by Rust through a `SolverBackend`), or define models in Rust (or a data file the Rust side reads)? This determines how much of the model (graph of flows, strata, time-varying functions) must cross the language boundary, and whether parity is "same outputs for a summer4 model object" or "same outputs for a hand-ported model".
2. **Floor versions:** minimum Python (3.11? 3.13 as in summer4's pixi?), JAX range to support (0.6 only, or 0.6 to latest), and whether free-threaded Python 3.14t matters now.
3. **Is a C++ shim acceptable** for the XLA FFI fast path (adds a C++ compiler to the build), or must it be pure Rust (hand-binding `c_api.h`)?
4. **Native NUTS:** is a Rust-native sampler in scope (a fork of the model definition for speed), or must calibration remain numpyro, with nutpie as a possible Python-logp sampler?
5. **Enzyme environment:** should it block CI, be allowed-to-fail, or live outside CI? Is a rustup-in-pixi hybrid acceptable (the nightly is not from conda-forge)?
6. **Distribution:** PyPI wheels only, or also a conda-forge package (pixi-build-python / feedstock)? Which OS/arch targets (osx-arm64, linux-64, win-64)?
7. **Reference pinning:** which summer4 version/commit is the parity reference (summer4 main moves; the spike's target tb-nh-joint-calibration pinned 0.2.0a5), and do reference outputs get committed (small JSON/npz) or regenerated in CI?
8. **Error policy:** a failed or non-finite solve during sampling returns NaN/-inf (sampler rejects) versus raising: which does the user want as default?
9. **sccache:** the build laptop may have a machine-wide sccache in its cargo config; should the manifest stay agnostic and let CI set `RUSTC_WRAPPER`? (This report assumes yes.)

## Sources (all accessed 2026-12-03)

- PyO3 changelog: https://pyo3.rs/main/changelog ; releases: https://github.com/PyO3/pyo3/releases
- rust-numpy: https://docs.rs/crate/numpy/latest
- pyo3-stub-gen: https://github.com/Jij-Inc/pyo3-stub-gen
- JAX FFI: https://docs.jax.dev/en/latest/ffi.html ; https://docs.jax.dev/en/latest/_autosummary/jax.ffi.register_ffi_target.html ; https://docs.jax.dev/en/latest/_autosummary/jax.ffi.ffi_call.html
- JAX pure_callback: https://docs.jax.dev/en/latest/_autosummary/jax.pure_callback.html
- XLA custom calls: https://openxla.org/xla/custom_call
- Rust+XLA crates (client side, not handlers): https://docs.rs/crate/xla/latest/source ; https://docs.rs/crate/noxla/0.4.0/source/README.md ; https://github.com/eaplatanios/ryft
- numpyro: https://num.pyro.ai/en/stable/tutorials/other_samplers.html
- nuts-rs: https://docs.rs/nuts-rs ; nutpie: https://github.com/pymc-devs/nutpie ; https://pymc-devs.github.io/nutpie/pymc-usage.html
- Rust autodiff install: https://rustc-dev-guide.rust-lang.org/autodiff/installation.html ; https://github.com/rust-lang/rust/pull/154754
- conda-forge rust: https://prefix.dev/channels/conda-forge/packages/rust ; https://prefix.dev/channels/conda-forge/packages/rust-src
- pixi build backends: https://pixi.prefix.dev/latest/build/backends/pixi-build-python/ ; https://pixi.prefix.dev/latest/build/backends/pixi-build-rust/
- setup-pixi: https://github.com/prefix-dev/setup-pixi
- summer4 (reference): https://github.com/monash-emu/summer4 (calibration code in `src/summer4/epi/calibration/`; `pixi.toml`)
