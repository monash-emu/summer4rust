# Track E: labelled arrays and dataframes in Rust, and their gradient-friendliness

Research only (web and reading). Nothing here was built or run; every performance statement is either a vendor number (named as such) or an estimate to be measured. Web sources were accessed on 2026-12-03. Crate versions, dates and download counts come from the crates.io API on that date. summer4 code references are to v0.3.0a6 (`src/summer4/...`).

## Executive summary

1. **summer4's "labelled array" is much smaller than xarray.** An `Output` is `times` + a dense `values` array with dims drawn from `{"time", "compartment" | "edge" | "group"}` (`results/output.py`). Everything except time is **one flat strata axis** whose labels live in a `PropertyMap` (`jax/propertydata.py`, "last axis aligned with a PropertyMap"). So the data is at most `time x rows`; the "labels" are a row table. There are no general N-d coordinate arrays.
2. **Every output op is a gather, a segment sum or a banded linear map along time,** plus elementwise arithmetic/ufuncs. `select` = row gather; `sum_by` = segment sum by precomputed group ids; `at_times` = two-point lerp with host-built `(idx, w)`; `cumsum`, `rolling` (cumsum difference), `midpoint`, `integrate_intervals` (trapezoid/Simpson) are fixed sparse matrices built on the host from the concrete time axis. These have trivial exact VJPs (the transpose map).
3. **No Rust crate gives labelled arrays and reverse-mode AD together in a form we can use.** Labelled-array crates (`xarray-rs`, `annoray`, `labeledarray`) are days to months old, have 0 stars, and no AD. The one crate with both named tensors and AD, `easy-ml` 2.3.0, is single-maintainer, self-described as unoptimised textbook code, and has runtime dimension *names* only (no coordinate labels, no segment sums).
4. **Dataframes (Polars, `arrow-rs`, DataFusion) have no AD** and cannot join the gradient path (no AD support found in their docs or crate descriptions; consistent with their design as columnar kernels). They are for data loading, target preparation, and result export, all of which sit outside the gradient.
5. **AD tensor frameworks are the wrong granularity and carry heavy dependencies.** burn (0.22.1; 0.23 pre-release), candle (0.11.1), `tch` (0.27.0, libtorch) are dynamic-graph NN frameworks. `dfdx` (last release July 2023, "pre-alpha") is effectively unmaintained but is the only one with compile-time shapes. `luminal` on crates.io is stale (0.2.0, 2024) and is now an inference compiler. None has per-property named axes.
6. **Our post stage is tiny next to the ODE solve** (about 10^3 to 10^4 f64 values per output, a dozen op kinds), so the AD engine for it can be the simplest one: an `Output` type owned by summer4rust, with post-tape instructions that each carry a hand-written VJP, as research B already proposes for the other tapes.
7. **Compile-time typed dims buy little for property values** (properties are run-time data, often defined from Python) but **typestate on axis kind** (timed vs time-free, compartment vs edge vs group) is cheap and turns summer4's runtime errors (`at_times` on a time-free output, `sum_by` on an edge output without `side`) into compile errors for Rust-authored code. Names and labels stay run-time, checked once when the post tape is compiled.
8. **Interop needs no dataframe crate in the model.** Return `numpy` arrays (`rust-numpy`, ownership moves in without a copy) plus label vectors, and build xarray/pandas/Polars in a thin Python layer. If an Arrow table is wanted, `pyo3-arrow` exports via the Arrow PyCapsule interface without copying numeric buffers. At our sizes (up to a few MB) zero-copy is nice to have, not decisive.
9. **Recommendation: own small `Output` type, ndarray-free storage (`Vec<f64>` + metadata, optional `ndarray` views), our tape AD; Polars/Arrow only at the edges, behind features; do not adopt any labelled-array or AD-tensor crate.** Revisit `echidna` (reverse tape, `ndarray` feature) only as a test oracle.
10. **Open questions** are in section 8: the NaN-masked rolling window, the `-1e30` sentinel, whether `Output` values need to be `Scalar`-generic for forward mode, how much of `to_frame`'s column naming is contract, and whether data loading stays in Python.

---

## 0. What summer4 actually needs (from the source)

Read: `results/output.py` (`Output`), `results/outputset.py`, `results/targets.py`, `jax/propertydata.py`, and Track A sections 2.6, 3.7, 3.10 to 3.11.

| Output feature | summer4 implementation | Linear in the values? | Rust tape form |
|---|---|---|---|
| `select(sel)` | gather of columns by `pmap.select(sel)` | yes | `GatherCols(idx)` |
| `sum_by(props..., side)` | `PropertyData.sum_by` over `group_ids(...)` (a row to group index, `-1` = absent); edges via `sum_by_edge` | yes | `SegSum(group_ids, n_groups)` |
| `sum_by()` (no props) | `sum(axis=-1)` | yes | `SegSum` with one group |
| ratios, `+ - * / **`, `np.*` ufuncs | broadcast by dim names (`_broadcast_named`) then elementwise | no (nonlinear) | `Binary(op, bcast)`, `Unary(op)` |
| `at_times(ts)` | `idx, w = times.weights_for(ts)`; `w0*left + w1*right` | yes | `Lerp(idx, w)`; a no-op gather when targets were merged into the save grid (diffrax path) |
| `at(when)`, `between` | exact index / slice | yes | `GatherRows` / `SliceRows` |
| `cumsum`, `cumulative_integral` | cumulative sum with optional window | yes | `Cumsum(range)` |
| `rolling(window, how=sum or mean, center, min_periods)` | cumsum difference with host-built `lo, hi`; **`where(valid, filled, nan)`** | yes (plus NaN mask) | `Rolling(lo, hi, counts, valid)` |
| `midpoint` | `(f[i] + f[i-1]) / 2`, first row copied | yes | banded map |
| `integrate_intervals`, `integrate` | trapezoid `(f[i]+f[i+1]) dt/2`, or Simpson panels | yes | banded map with fixed `dt` weights |
| `reduce_by`, `resample` | calendar grouping, sum or mean | yes | segment sum over time |
| `to_frame`, `to_pandas` | wide Polars frame with columns `time` + one per row label, then pandas | n/a | export, not on the tape |
| Targets | `at_times` then optional sum/mean over non-time axes, then numpyro `Normal`, `Poisson`, `NegativeBinomial2` log-prob, averaged over observations | tail is nonlinear | `Lerp`, `SegSum`, then likelihood instruction |

Two facts shape the design:

- **All structural information (indices, weights, group ids, window bounds) is concrete at compile time.** summer4 builds them with NumPy on the host precisely so the traced program is "one gather" (comment in `_apply_rolling`). The Rust tape compiler does the same; the label algebra runs once, at tape-compile time, and the tape holds only index arrays.
- **The time axis and its edges are not differentiated.** Save times and target times are constants, so `Lerp` weights are constants. Gradients flow only through the values.

---

## 1. Labelled N-d arrays in Rust

### 1.1 What exists

| Crate | Version / date | Recent downloads | Notes |
|---|---|---|---|
| `xarray-rs` | 0.1.0, 2026-11-10 | 13 | Named dims, index and non-index coords, attrs, `sel`/`isel` with nearest/pad lookups, single-key `groupby`; README claims 360 ops checked against Python xarray 2026.9.0. MSRV 1.91. **0 stars, 2 commits.** No AD. Multi-key groupby, MultiIndex, vectorised indexing unsupported. [repo](https://github.com/DaniilPak/xarray-rs), [crates.io](https://crates.io/api/v1/crates/xarray-rs) |
| `annoray` | 0.0.1-pre6, 2026-11-06 | 177 | "Units-aware, xarray-like", named dims, coords, `groupby`, `resample`, `rolling`, `interp`, pure-Rust netCDF/HDF5/Zarr I/O, units checks. "Pre-1.0: the API is unstable." 0 stars, 86 commits. No AD. [repo](https://github.com/sunipkm/annoray), [crates.io](https://crates.io/api/v1/crates/annoray) |
| `labeledarray` | 0.4.1, 2025-11-15 | 8 | Labelled dims over `ndarray` 0.15 for geospatial work. Only about 8% documented. [crates.io](https://crates.io/api/v1/crates/labeledarray), [docs](https://docs.rs/crate/labeledarray/0.4.1) |
| `spatialarray` | 0.2.0 | n/a | Same design, `ndarray` 0.15, optional `rayon`. [docs](https://docs.rs/crate/spatialarray/latest) |
| `xarray` (the older crate) | 0.1.1, 2024-07 | 301 | "XArray with copy-on-write"; dormant. [crates.io](https://crates.io/api/v1/crates?q=xarray&per_page=10) |
| `easy-ml` | 2.3.0, 2026-10-18 | 419 | Matrices and **named tensors** (dimension names at run time, rank in the type: `Tensor<f64, 2>`), with forward (`Trace`) and reverse (`Record`, `WengertList`, `RecordTensor`) AD. 25 stars, one owner, 690 commits; the README says its code is "more or less textbook mathematical definitions" with no extensive optimisation. [repo](https://github.com/Skeletonxf/easy-ml), [AD docs](https://docs.rs/easy-ml/latest/easy_ml/differentiation/index.html) |
| `dimensionals`, `mdarray`, `nd-arrow-array` | n/a | n/a | Typed or Arrow-flavoured arrays; no named coordinates in the results I read. |
| `ndarray` | 0.17.2, 2026-01-10 | 40M | The substrate everything above builds on. Element type generic, so it can hold dual numbers. [crates.io](https://crates.io/api/v1/crates/ndarray) |

### 1.2 Typed dimensions at compile time

- `dfdx` has them: `Tensor<(usize, Const<10>)>`, `Tensor<Rank2<5, 10>>`, mixed run-time and compile-time dims, and the backward pass is type-checked (omitting `.traced()` fails to compile). Shapes are positional, up to 6 dims on GPU. But the latest release is **0.13.0 from 2023-07-27**, the README says "pre-alpha ... next few releases are planned to be breaking," and the 2022 announcement said some functionality sat behind `generic_const_exprs` (nightly). I could not confirm recent maintenance. [repo](https://github.com/coreylowman/dfdx), [crates.io](https://crates.io/api/v1/crates?q=dfdx&per_page=5), [announcement](https://coreylowman.github.io/2022/07/13/announcement.html)
- `tenferro-rs` (a Rust tensor and AD stack for tensor-network physics, announced on the Rust forum) offers an optional typed layer `TypedTensor<T, R>` that encodes **rank** only. Early-stage; stability unknown. [forum post](https://users.rust-lang.org/t/tenferro-rs-a-scientific-tensor-runtime-for-rust/141873)
- `easy-ml`: rank in the type, names at run time.
- **Nothing encodes named axes as types** (an `Age` marker, say) in any crate found. Const-generic tensors give positional rank and size, not meaning.

### 1.3 Verdict

The xarray-like crates are very young, single-author, and pitched at geoscience grids (coordinates, units, netCDF). None is generic over a differentiable scalar, so none can carry gradients without being forked, and the feature set we need (a flat strata axis with a label table, group ids, time-linear maps) is a few hundred lines, which we would otherwise have to wrap and fight. Nothing here is a good dependency for the core.

---

## 2. Dataframes

| Library | Version / date | Role | AD? |
|---|---|---|---|
| Polars (Rust) | 0.55.2, 2026-08-06; 4.2M recent downloads | Columnar DataFrame/LazyFrame over Arrow, expression engine | No |
| `arrow` (arrow-rs) | 60.2.0, 2026-11-21; 31M recent | Arrow arrays, IPC, FFI (C data interface) | No |
| DataFusion | 56.0.0, 2026-11-24; 9.3M recent | SQL/DataFrame query engine over Arrow | No |

Sources: [polars](https://crates.io/api/v1/crates/polars), [arrow](https://crates.io/api/v1/crates/arrow), [datafusion](https://crates.io/api/v1/crates/datafusion).

I found no differentiation support in any of them; their expression engines are columnar kernels over nullable, typed columns with no tape or dual numbers. The expected answer holds: they cannot sit on the gradient path. A Polars expression cannot be turned into a tape instruction without re-implementing it.

What they are good for here:

- **Data loading and target preparation** (CSV/Parquet case counts, date handling, joins of observations to save times): do this in Python or in a Rust data crate, and hand the model plain `Vec<f64>` target values and times. Data is constant with respect to the gradient, so it never needs AD.
- **Result export** as an Arrow `RecordBatch` (section 5).
- **Not the output algebra.** Polars compile times and binary size are large (Polars is a heavy dependency; I did not measure it here), and a model library should not require it. Keep it behind a cargo feature (`export-arrow`).

---

## 3. Array and tensor libraries with AD

All per-op overhead numbers marked "est." are my estimates and should be measured in the prototype (section 6). The only measured numbers I found are echidna's own benchmark and burn's release post, both quoted as published.

| Library | AD mode | Stable Rust | Named / typed dims | Small-array overhead | Maintenance (2026-12-03) |
|---|---|---|---|---|---|
| **burn** [0.22.1 / 0.23.0-pre.3](https://crates.io/api/v1/crates/burn) | Reverse. Dynamic graph recorded per tensor at run time (0.22: "autodiff is runtime context carried by tensors"); `backward()` consumes the graph, no `retain_graph`; checkpointing strategies `Balanced` / `Disabled`. [guide](https://burn.dev/books/burn/building-blocks/autodiff.html) | Yes (MSRV 1.95 on the pre-release) | None (rank in type, shape at run time) | Per-op graph node plus backend dispatch. The 0.21 release post reports up to 8x lower framework overhead and measures a small (1,8,8,8) shape, but for fusion, not autodiff specifically. Est. low microseconds per op. [0.21 post](https://burn.dev/blog/release-0.21.0/) | Very active (1.25M recent downloads). LibTorch backend deprecated in 0.22. |
| **candle-core** [0.11.1](https://crates.io/api/v1/crates/candle-core) | Reverse (`Var`, `backward`, `GradStore`; from background knowledge, not confirmed by the pages I read) | Yes | None | Est. low microseconds per op; aimed at inference ("Serverless (on CPU), small and fast deployments") | Active (5.3M recent downloads); gaps in backward coverage possible, unchecked |
| **dfdx** [0.13.0](https://crates.io/api/v1/crates/dfdx) | Reverse, tape type-checked | Unclear (earlier versions needed nightly const-generic features) | **Compile-time shapes** (positional) | Est. small; allocation per op | **Last release 2023-07**; "pre-alpha" |
| **luminal** [0.2.0 on crates.io](https://crates.io/api/v1/crates/luminal) | README claims compiler-derived autograd; crates.io docs list it as planned | git dependency recommended | Symbolic dims `(s, 4096)` | Graph compile step; built for large-model inference (CUDA, Metal) | crates.io release stale (2024-03); GitHub active, repositioned as an inference compiler. [repo](https://github.com/luminal-ai/luminal) |
| **tch** [0.27.0](https://crates.io/api/v1/crates/tch) | Reverse (libtorch autograd) | Yes, but needs libtorch (hundreds of MB, ABI-pinned) | None in practice | Est. several microseconds per op through the C++ dispatcher | Active (3.3M recent downloads) |
| **ndarray + num-dual** [0.16.0](https://crates.io/api/v1/crates/num-dual) | Forward (hyper-dual numbers; `ndarray` is generic over element type) | Yes | None | N tangents per scalar op; 601 ns for a 2-input Rosenbrock gradient vs echidna reverse 184 ns, `ad-trait` forward 171 ns (published by echidna's authors) | Active (224k recent) |
| **echidna** [0.15.0, 2026-07-11](https://docs.rs/crate/echidna/latest) | Forward (`Dual`, `DualVec`), reverse (Adept-style tape, `Copy` 12-byte vars), bytecode tape (CSE/DCE), optional `ndarray` feature, Taylor mode, sparse Jacobians | Probably (MSRV 1.93) | None | 184 ns reverse gradient at n=2, 11 us at n=100 vs num-dual 149 us (published) | 16 releases since 2026-02; one owner; pre-1.0 |
| **Enzyme over ndarray code** | Forward/reverse at LLVM level | **Nightly only** | None | Near-native in release | Experimental; see [B-autodiff.md](B-autodiff.md) section 1.5 (ICEs on slices/pointers, global-variable and debug-build failures) |
| **faer** [0.24.4](https://crates.io/api/v1/crates/faer) | None | Yes | None | n/a | Active (2.0M recent). Dense/sparse linear algebra only; might hold a CSR for banded time maps but owns its own matrix types |
| **easy-ml** (above) | Forward `Trace`, reverse `Record` with `WengertList` tape; `RecordTensor` over named tensors | Yes | Run-time dim names, compile-time rank | Unoptimised by its own description | One maintainer |

Observations:

- **Dynamic-graph frameworks** allocate a node per op and consume the graph on `backward()`. For a calibration loop that evaluates thousands of gradients, a persistent compiled tape reused across calls is better. burn's "no `retain_graph`" is a poor match for a function we call repeatedly with fresh parameters, though each call would rebuild a graph anyway.
- **None of them offers segment sums with `-1` "absent" ids, banded time maps or `PropertyMap` labels.** We would write custom ops (burn and candle both support custom backward) and then still own all label logic.
- **A scalar tape (`echidna`) would work numerically** for the post stage: an output of 365 times x 20 groups is about 7,300 nodes per op at 12 bytes each. It would not change the solver's discrete adjoint, which needs vector-granular VJPs anyway (research B, point 8). It is a good oracle and a fallback, not the main path.

---

## 4. A summer4rust-owned `Output` with typed axes and post-tape VJPs

### 4.1 Representation

```rust
/// What the non-time axis indexes. Labels live in the PropertyMap, resolved at compile time.
pub enum StrataKind { Compartment, Edge { side: Option<Side> }, Group, None }

pub struct Axes {
    times: Option<Arc<TimeAxis>>,          // None once reduced over time
    strata: Strata,                        // Strata { kind, map: Arc<PropertyMap>, rows: usize }
}

/// Runtime form used inside the post tape: row-major [time x rows] f64 in the workspace.
pub struct OutputMeta { axes: Axes, name: Arc<str> }

/// Typed facade for Rust-authored code. Markers only record axis kind, never property values.
pub struct Output<T: TimeKind, S: StrataMarker> { meta: OutputMeta, values: Arc<[f64]>, _m: PhantomData<(T, S)> }
// TimeKind: Timed | Untimed.  StrataMarker: Compartments | Edges | Groups | NoStrata.
impl<S: StrataMarker> Output<Timed, S> {
    pub fn at_times(&self, ts: &[f64]) -> Output<Timed, S>;       // only exists when timed
    pub fn integrate(&self, m: Quad) -> Output<Untimed, S>;        // reduces time
}
impl Output<Timed, Compartments> { pub fn sum_by(&self, props: &[Property]) -> Output<Timed, Groups>; }
impl Output<Timed, Edges>        { pub fn sum_by(&self, props: &[Property], side: Side) -> Output<Timed, Groups>; }
```

- `Property`/`Trait` values stay run-time (they come from `PropertyMap`, may be defined from Python, and summer4 compares `Property` objects by traits, `_resolve_property`). A compile-time `Age` marker would force every model to be Rust-authored and would not remove the run-time label check.
- What the type system does buy: `sum_by` on an edge output requires `side` (summer4 raises at run time, `output.py:475`); `at_times` on a time-free output does not exist (summer4: "time-free output ... at_times() needs a 'time' axis"); `Timed x Untimed` binary ops are rejected until `at`/`cumsum` align them.
- The Python-facing and `OutputSet` path builds expressions from strings and objects at run time, so it uses `OutputMeta` and checks axis kinds with the same error text when the **post tape is compiled** (not at each evaluation). The typed facade is a thin layer over that, optional, and can be added later without changing the tape.

### 4.2 Post-tape instructions and VJPs

The post tape works on f64 slots in the workspace planned by research A/B. Index arrays are constants of the instruction.

| Instruction | Forward | VJP (given upstream `g`) |
|---|---|---|
| `GatherCols(idx)` (`select`) | `y[t, j] = x[t, idx[j]]` | scatter-add `gx[t, idx[j]] += g[t, j]` |
| `SegSum(gid, G)` (`sum_by`) | `y[t, g] += x[t, r]` for `gid[r] = g >= 0` | `gx[t, r] = g[t, gid[r]]` (zero where `gid[r] = -1`) |
| `GatherRows(idx)` / `Slice` (`at`, `between`) | pick rows | scatter-add rows |
| `Lerp(idx, w)` (`at_times`) | `y[i] = w0 x[idx0] + w1 x[idx1]` | `gx[idx0] += w0 g[i]; gx[idx1] += w1 g[i]` |
| `Cumsum(lo, hi)` | prefix sums over a window | reverse-order suffix sums of `g` |
| `Rolling(lo, hi, n, valid, mean/sum)` | `(cs[hi] - cs[lo]) / n`, masked | `g` masked, divided by `n`, then suffix-sum-difference scatter (transpose of the banded map) |
| `Midpoint`, `Trapezoid(dt)`, `Simpson(dt0)` | banded sums | transpose of the same bands (a few adds per row) |
| `ReduceTime(group_ids)` (`reduce_by`, `resample`) | segment sum/mean over time | broadcast back |
| `Binary(op, bcast)` (`+ - * / **`) | elementwise with dim-name broadcast resolved at compile time into stride/index tables | standard: `d(a/b) = g/b`, `-g a/b^2`; broadcast axes reduce by sum |
| `Unary(op)` (`exp log sqrt abs neg ...`, `np.*` ufuncs) | elementwise | `g * f'(x)` |
| `Reduce(mean, axis)` | mean over non-time axes (target `reduce`) | broadcast `g / n` |
| `LogProb(kind)` (Normal, Poisson, NB2) averaged | scalar | per-observation partials; NB2's concentration gradient needs digamma (a special-function dependency) |

All structural instructions are **linear**, so each VJP is the transposed index map and each JVP is the same map applied to tangents; a single `Scalar`-generic implementation (research B) gets forward mode (`Dual<f64, N>`) for free. Because linear maps are tested by `<Ax, y> = <x, A^T y>` on random vectors, correctness testing is cheap and does not need finite differences, which are kept for the nonlinear tail.

Checkpointing is not needed for the post tape: its intermediates are small and can be stored.

### 4.3 Gradient caveats found in the source

- `rolling` ends in `where(valid, filled, nan)`. Under JAX, `grad` through the unselected branch is fine only if the NaN does not feed back; with `min_periods` smaller than the window the NaN rows may reach a likelihood and poison the sum. In Rust, mask with a `valid` flag and a **zero** upstream gradient on invalid rows; whether to emit NaN in the forward value (parity) and treat it as "not observed" in the likelihood is an open question (section 8).
- `BayesianModel.log_likelihood` replaces failed solves and non-finite values with `-1e30` (A section 2.6). That is a constant, so its gradient is zero. Matching JAX means the Rust gradient must also be zero there, not NaN.
- `at_times` with target times merged into the save grid (diffrax path) is an exact gather; with Euler it is a lerp whose weights are constants. Neither differentiates the times.
- Poisson and Normal log-probs need only elementary partials; NB2 differentiates through `lgamma` of the concentration, which needs `digamma`. Use a small special-functions crate or our own implementation, checked against SciPy at reference points.

### 4.4 Own type vs adopt a crate

| Criterion | Own `Output` + tape VJPs | `xarray-rs` / `annoray` | `easy-ml` named tensors + `Record` | burn / candle + custom ops | `ndarray` + `echidna` / `num-dual` |
|---|---|---|---|---|---|
| Fits the label model (flat strata axis + `PropertyMap`) | Exactly | Needs adapter from `PropertyMap` rows to a coordinate | Names only | No labels | No labels |
| Gradient through all ops | Yes, by construction, hand VJPs | No | Scalar-tape through every element | Needs custom ops for segment sums | Yes, scalar-granular |
| Same engine as the solver's adjoint (one tape, one workspace) | Yes | No | No | No | Partly (scalar tape vs our vector tape) |
| Dependency and bus-factor risk | None | Very high (days old, 0 stars) | High (1 maintainer) | Medium (large deps, API churn) | Medium |
| Effort | About a dozen instructions plus metadata; in the tens to low hundreds of lines per op with tests | Wrap + fork to make generic over `Scalar` | Wrap | Custom ops and label code anyway | Glue code |
| Typed dims | Axis-kind typestate, optional | No | Rank only | Rank only | No |
| Python export | Direct | Needs conversion | Needs conversion | Needs conversion | Direct |

The own-type route has the smallest total cost because the labels are the part nobody else provides, and the AD part is the part we already need for the solver.

---

## 5. Interop: outputs back to Python

Facts:

- **numpy:** `rust-numpy` moves an owned `Vec<f64>` into a NumPy array without copying (`into_pyarray`). Labels (property names, trait names, times) go as small Python lists or a NumPy `float64` time array. xarray `DataArray(values, dims, coords)` and pandas `DataFrame` constructed from a contiguous NumPy array wrap it without copying in typical cases (a transposed or strided view may copy). Arrays are `time x rows` row-major; per-column Series from a row-major 2-D array are strided, so a Polars wide frame (summer4's `to_frame`) will copy each column once. That cost is small at our sizes. Whether summer4 performs the same copy today is unverified: its `to_frame` slices columns out of a NumPy array (`flat[:, j]`).
- **Arrow:** `pyo3-arrow` 0.21.0 (2026-11-04) exports Rust Arrow objects to Python through the **Arrow PyCapsule interface** ("zero-copy FFI conversions") via `to_arro3`, `to_pyarrow` (pyarrow >= 14), `to_nanoarrow`, or by implementing `__arrow_c_array__` / `__arrow_c_stream__` on your own class. Polars implements the PyCapsule interface from 1.3 and pandas 2.2+ consumes it, so a table built in Rust can be handed to either. Caveat from the docs: `PyTable` and `PyChunkedArray` materialise in memory, and Utf8View string imports are copies in at least one other binding crate. [pyo3-arrow docs](https://docs.rs/pyo3-arrow/latest/pyo3_arrow/), [arro3](https://github.com/kylebarron/arro3), [Polars Arrow docs](https://docs.pola.rs/user-guide/misc/arrow/)
- **pyo3-polars:** `pyo3-polars` 0.28.0 (2026-08-04) provides `PyDataFrame` / `PySeries` conversions and expression plugins. Its standalone GitHub repo is now archived with a note that it is vendored into the main Polars repo; I could not read the conversion details. From background knowledge (unverified here) it requires the Rust `polars` version to match the installed Python Polars closely, which is an ABI hazard for a wheel that is meant to work with whatever Polars the user has. The PyCapsule route avoids this. [crates.io](https://crates.io/api/v1/crates/pyo3-polars), [archived repo](https://github.com/pola-rs/pyo3-polars)
- **Label fidelity:** Arrow tables have flat string columns, so a multi-property label such as `age=0-4|state=S` becomes a column name or a dictionary-encoded column in long format. xarray with a `MultiIndex` over `(age, state)` preserves the product structure better; build that in Python from the label vectors Rust returns.

Recommended export surface, in order of preference:

1. `Output.to_numpy()` and `Output.coords()` (times, row labels as per-property trait vectors). Python wrapper builds `xarray.DataArray` / pandas.
2. `Output.to_arrow()` behind an `arrow` feature: long-format `RecordBatch` (`time`, one dictionary column per property, `value`), exported through PyCapsule; Polars/pandas/pyarrow read it without further glue.
3. No `pyo3-polars`, so the wheel does not pin a Polars version.

---

## 6. Prototype and measurement plan (not run)

1. Implement `GatherCols`, `SegSum`, `Lerp`, `Cumsum`, `Rolling`, `Trapezoid`, `Binary(div)` with forward and VJP; adjoint-identity test `<Ax,y> = <x,A^T y>` on random inputs; compare gradients of a composite (age-stratified incidence, ratio, `at_times`, Normal log-prob) with `num-dual` forward and finite differences.
2. Reference: JAX `jax.grad` on the same summer4 output expression, parity to about 1e-12 for the post stage alone (it is exact linear algebra; differences only from summation order).
3. Micro-benchmark per-instruction cost at 20 x 365 and 200 x 365 f64, against `echidna` reverse and `burn` (ndarray backend, autodiff) on one composite, using `devq bench --strict`. Expected: our tape in microseconds, burn and candle slower per op because of graph allocation; report measured values, not these expectations.
4. Export test: round-trip an `Output` to xarray, pandas and Polars through numpy and through PyCapsule; check buffer addresses for zero-copy where claimed.

---

## 7. Recommendation

1. **Own `Output`, `OutputSet`, `Axes`, post-tape instructions with VJP/JVP**, living in `summer4-outputs`, `Scalar`-generic like the rest of the interpreter (research B). Storage is `Arc<[f64]>` row-major `time x rows`; use `ndarray` only for views or tests.
2. **Axis-kind typestate** (`Timed`/`Untimed`, `Compartments`/`Edges`/`Groups`) in the Rust builder API; **run-time names and labels** on the tape path. This keeps summer4's semantics and error texts and gains compile-time safety where the model is Rust-authored. Record this as a decision (it departs from summer4's single `Output` class), per project rules.
3. **No adoption** of `xarray-rs`, `annoray`, `labeledarray`, `easy-ml`, burn, candle, tch, dfdx or luminal for the core. `echidna` and `num-dual` stay oracles for the post stage (forward and reverse scalar tapes give independent checks).
4. **Polars / arrow-rs / DataFusion only at the edges** and only behind features: data prep in Python by default; Rust export through numpy first, Arrow PyCapsule second. No `pyo3-polars` in the wheel.
5. **Revisit if** (a) the maintainers want the output algebra authored as Polars-style expressions, (b) `xarray-rs` or `annoray` grow a real user base and a scalar-generic core, or (c) post-stage cost ever shows up in profiles (it should be a rounding error next to the solve).

---

## 8. Open questions for the maintainers

1. **Rolling windows with `min_periods`:** summer4 emits NaN for short windows. Keep NaN in forward values for parity, with gradient zero on those rows, and have the likelihood skip NaN observations? Or return a mask alongside?
2. **`-1e30` sentinel:** is the zero gradient on failed solves (or non-finite log-likelihoods) the intended contract for gradient-based samplers (numpyro/NUTS divergences), or should the Rust path return an explicit failure flag instead?
3. **Typed facade:** is axis-kind typestate (section 4.1) welcome as a deliberate break from summer4's single `Output` class, or should the Rust API mirror the runtime-checked class exactly?
4. **Label contract:** how much of `to_frame()`'s column naming (`_column_labels`) and `to_pandas()`'s `DatetimeIndex` behaviour must be reproduced byte-for-byte, and should an xarray `MultiIndex` export be offered?
5. **Data loading:** do models ever read data (Parquet/CSV) from inside Rust, or is "targets are arrays handed in from Python" acceptable? That decides whether any Polars dependency is needed at all.
6. **Forward mode over outputs:** should `Output` be `Scalar`-generic (forward-over-reverse Hessians such as `laplace_metric`), or is f64-only plus the VJP rules enough for the MVP?
7. **Likelihood special functions:** may we add a small special-function dependency (`lgamma`, `digamma`) for NB2 gradients, or implement and verify our own?
8. **Output size limits:** what are the largest `time x rows` outputs in real models? This sets whether the zero-copy question matters at all, and whether a Polars wide frame (hundreds of columns) is acceptable.
