# Spec: Python bindings (`summer4-py`, Python package `summer4rust`)

> **Acceptance changed (2026-12-03):** decision 0005 replaces exact parity. Wherever this spec
> gives an L1–L5 tolerance or asserts step counts or bitwise equality against JAX, read it as the
> 0005 measure: accuracy against the high-accuracy reference (no worse than summer4), agreement
> within `10·(atol + rtol·|y|)`, gradient correctness, and the inference check. Exact comparisons
> become informational reports. Where JAX is less accurate (e.g. `betaln` for b ≥ 8), implement
> the accurate method and record the deviation.

Status: implementation spec, 2026-12-03 (phase 3). Builds on
[saves-outputs-likelihood.md](saves-outputs-likelihood.md) ("SOL" below),
[expr-model-tape.md](expr-model-tape.md), [conditions-and-hermite.md](conditions-and-hermite.md)
and research [D](../research/D-python-interop-pixi.md). summer4 references are `file:line` in
summer4 v0.3.0a6 (`src/summer4/...`).

Decisions in force: 0002 (a summer4-like Python API backed by Rust), 0003 (no Python inside a
model), 0004 (conditions), D6 (numpyro through a JAX `custom_vjp` whose forward and backward are
`pure_callback`s; priors and likelihoods stay in numpyro), D11 (Python ≥ 3.11, abi3; JAX 0.6 to
latest), D13 (results as numpy plus labels; Polars and pandas only in a thin Python layer).

## 0. Scope

MVP: build any model of the parity ladder (P1–P7) in Python with summer4's spelling, compile and run
it, read outputs as numpy with labels, score targets, and calibrate P7 with numpyro NUTS through the
Rust model. Every model evaluation stays in Rust (0003); Python runs only at build time and around
calls.

**Deferred** (listed so nobody builds them now): XLA FFI custom calls (the fast path); a native
NUTS (nuts-rs or nutpie); prebuilt wheels and `maturin-action`; free-threaded (3.14t, `abi3t`)
wheels; `Epoch` and calendar outputs (`resample`, `to_pandas` with a `DatetimeIndex`); `Data`
(pandas table loading); `defer`, `Transform`, `prepare_fn`, `OutputSet.function()`; summer4's
calibration workflow (`find_map`, `sample`, `PosteriorRuns`, tuning); `pyo3-stub-gen`; a residual
cache between the forward and backward callbacks.

---

## 1. Layout

```
crates/summer4-py/
  Cargo.toml  pyproject.toml
  src/lib.rs        module init; one `register(m)` call per file below
  src/errors.rs     error mapping (§4)                         [Y1]
  src/convert.rs    numpy and parameter conversions (§3)       [Y1]
  src/taxonomy.rs   Property, Trait, selectors, PropertyMap    [Y1]
  src/expr.rs       Expr, Param, Time, ops, conditions, Hermite, time-varying   [Y2]
  src/flows.rs      flows, adjustments, Split, InitialPopulation, ForceOfInfection, MixingMatrix, TraitChain  [Y2]
  src/model.rs      FlowModel, CompiledModel (compile)         [Y2]
  src/outputs.rs    quantities, SavePlan, SaveRequest, OutputSet, Output, PropertyData, Result, SolverInfo, run  [Y3]
  src/calibration.rs Target, TargetSet, likelihoods, Problem handle (forward/vjp batches)  [Y4]
  python/summer4rust/__init__.py   re-exports, summer4's names     [Y1, extended by Y2-Y4]
  python/summer4rust/hard.py       hard conditions                  [Y2]
  python/summer4rust/timevarying.py linear, step, sigmoidal, piecewise, gaussian_pulse  [Y2]
  python/summer4rust/frames.py     to_frame / to_pandas (lazy imports)  [Y3]
  python/summer4rust/epi.py        ForceOfInfection, MixingMatrix, BayesianModel, likelihoods, priors  [Y2, Y4]
  python/summer4rust/priors.py     Uniform, NormalPrior, LogNormal, TruncatedNormal, Beta, Gamma, NumpyroPrior  [Y4]
  python/summer4rust/jax.py        the JAX bridge (§6)              [Y4]
  python/summer4rust/py.typed, *.pyi                                [Y6]
  tests/  conftest.py, test_*.py (§8)
  bench/bench_p7.py                                                 [Y5]
```

### 1.1 `Cargo.toml`

```toml
[package]
name = "summer4-py"
version = "0.0.0"
publish = false
edition.workspace = true
rust-version.workspace = true
license.workspace = true

[lib]
name = "_native"
crate-type = ["cdylib"]

[dependencies]
pyo3 = { version = "0.29", features = ["abi3-py311"] }
numpy = "0.29"
rayon = "1"
indexmap = "2"
summer4-taxonomy = { path = "../summer4-taxonomy" }
summer4-expr = { path = "../summer4-expr" }
summer4-model = { path = "../summer4-model" }
summer4-solve = { path = "../summer4-solve" }
summer4-outputs = { path = "../summer4-outputs", features = ["parallel"] }
```

Follow PyO3 0.29's guide for extension-module linking: whatever it requires (the
`extension-module` feature or the `PYO3_BUILD_EXTENSION_MODULE` variable) is set by maturin only,
never as a default in `Cargo.toml`, so `cargo build --workspace`, `cargo test --workspace` and
clippy keep linking against the pixi Python. The crate has no Rust tests that need an
interpreter; its tests are pytest.

### 1.2 `pyproject.toml`

```toml
[build-system]
requires = ["maturin>=1.9,<2"]
build-backend = "maturin"

[project]
name = "summer4rust"
requires-python = ">=3.11"
license = "Apache-2.0"
dynamic = ["version"]
dependencies = ["numpy>=1.26"]

[project.optional-dependencies]
jax = ["jax>=0.6", "numpyro>=0.18"]
frames = ["polars>=1", "pandas>=2"]

[tool.maturin]
python-source = "python"
module-name = "summer4rust._native"
profile = "release"
```

### 1.3 pixi (`pixi.toml`, card Y1)

```toml
[feature.py.dependencies]
maturin = ">=1.9,<2"
numpy = ">=2"
pytest = "*"
pip = "*"
mypy = "*"            # stubtest (Y6)

[feature.py.tasks]
develop = { cmd = "maturin develop --release --manifest-path crates/summer4-py/Cargo.toml", description = "Build the extension and install it into this environment" }
test-py = { cmd = "pytest crates/summer4-py/tests -q -m 'not jax and not summer4 and not e2e'", depends-on = ["develop"], description = "Python tests (parity against parity/refs, no JAX)" }
stubtest = { cmd = "python -m mypy.stubtest summer4rust --allowlist crates/summer4-py/stubtest-allow.txt", depends-on = ["develop"] }

[feature.pyparity.tasks]
test-py-parity = { cmd = "pytest crates/summer4-py/tests -q -m 'jax or summer4'", depends-on = ["develop"], description = "Live comparison with summer4 and the JAX bridge" }
calibrate-p7 = { cmd = "pytest crates/summer4-py/tests/test_numpyro_p7.py -q -m e2e", depends-on = ["develop"], description = "numpyro NUTS on P7 through Rust; about 2 minutes" }
bench-p7 = { cmd = "python crates/summer4-py/bench/bench_p7.py", description = "P7 timing, Rust vs summer4 (run with LAPTOP_BENCH=1)" }

[environments]
parity = { features = ["parity"], no-default-feature = true }     # unchanged
enzyme = { features = ["enzyme"], no-default-feature = true }     # unchanged
py = { features = ["py"] }                                        # default + maturin, numpy, pytest
pyparity = { features = ["py", "parity", "pyparity"] }            # + summer4 v0.3.0a6, jax 0.6, numpyro 0.18
```

`pyparity` includes the default feature (Rust, Python 3.13), so `maturin develop` builds into it;
the `parity` feature's activation sets `JAX_ENABLE_X64=1` and `JAX_PLATFORMS=cpu`. The `parity`
environment itself stays Rust-free. Run on the build laptop: `scripts/laptop.sh -e py test-py`
(ETA: release build about 3 minutes cold, tests under a minute), `scripts/laptop.sh -e pyparity
test-py-parity` (a few minutes), `scripts/laptop.sh -e pyparity calibrate-p7` (about 2 minutes).

---

## 2. Python API surface (MVP)

Names, arguments and defaults are summer4's unless a row says otherwise. "Rust" names the backing
call. All native classes are `#[pyclass(frozen)]` holding `Arc`s, except the two builders
(`FlowModel`, `OutputSet`), which are mutable `#[pyclass]`es.

### 2.1 Taxonomy (`summer4rust`, `src/taxonomy.rs`)

| Python | Rust |
|---|---|
| `Property(name, traits)`; `.name`, `.traits`, `p["S"]` → `Trait`, `p.present()`, `p.absent()`, `p.isin(names)` | `summer4_taxonomy::Property::new`, `trait_named`, `present`, `absent`, `isin` |
| `Trait` (a selector): `.property`, `.name`; `&`, `|`, `~` | `Selector::Trait`; `And`, `Or`, `Not` |
| `Everything()`, `Nothing()`, `IsIn(prop, names)`, `Present(prop)`, `Absent(prop)`, `And`, `Or`, `Not` | the `Selector` variants |
| `Source(sel)`, `Dest(sel)` → `EdgeSelector`; `&`, `|`, `~` among edge selectors | `EdgeSelector` (B7). Combining a compartment selector with an edge selector raises `TypeError` (N28) |
| `PropertyMap.from_property(p)`, `.stratify(p, where=None)` (returns a new map), `.size`, `len()`, `.properties`, `.labels()`, `.codes` (int16 `ndarray`), `.select(sel)` (int32 `ndarray`), `.group_ids(*props)`, `==` | `PropertyMap` methods |
| `repr()` of every class | the `py_repr()` of the Rust type (summer4's repr) |

A Python `Selector` object wraps `enum PySel { Comp(Selector), Edge(EdgeSelector) }`; functions
that take a compartment selector raise `TypeError` for an edge one with summer4's message
(`TaxonomyError::EdgeSelectorOnCompartments`).

### 2.2 Rates (`summer4rust`, `summer4rust.hard`, `summer4rust.timevarying`; `src/expr.rs`)

One native class `Expr` wraps a `NodeRef`; its stage is computed on demand (B6's dynamic check for
Python-built trees). `OutputExpr` is an alias of `Expr` (one expression language, D1).

| Python | Rust |
|---|---|
| `Param(name)`; `Param("a.b")` is **not** a path; nested parameters come from nested dicts (§5.2) | `param(name)` |
| `Time()` | `time()` |
| numbers, `numpy` arrays (as constants) | `constant`, `array` |
| `+ - * / **`, unary `-`, `abs()`; reflected forms | `Binary`, `Unary` nodes |
| `np.exp, np.log, np.sqrt, np.tanh, np.abs/absolute, np.floor, np.sin, np.cos, np.maximum, np.minimum, np.negative, np.add, np.subtract, np.multiply, np.true_divide, np.power` through `__array_ufunc__` (method `"__call__"` only, else `NotImplemented`); `__array_priority__ = 1000` | the op enums (B2). Another ufunc: `TypeError` naming it |
| `exp, log, sqrt, tanh, floor, maximum, minimum, clip(x, lo, hi)` module functions | same |
| `Reduce(where=None, group_by=None)` | `reduce`, `reduce_by` |
| `FlowRef(name)`; `.sum_by()`; `.sum_by(p)`; `FlowModel.add_flow` returns one | `flow_ref(name, FlowReduce::{Identity, Sum, SumBy})` |
| `Capture(name, expr)` | `capture` |
| `TableInterp(times, values, over, arg=Time())`, `Lookup(table, index)` | `table_interp`, `lookup` |
| `timevarying.linear/step/sigmoidal/piecewise/gaussian_pulse` (`timevarying.py:45-160`) | the same-named Rust functions |
| `x.gt(at, width)`, `x.lt(at, width)` → `SoftCond`; `&`, `|`, `~`; `.weight()` | 0004 §2.1 |
| `where_(cond, a, b)`, `ramp(arg, at, width, order=2)`, `staircase(arg, times, levels, width, order=2)`, `window(arg, start, end, width, order=2)` | `cond.rs` |
| `hard.gt/ge/lt/le(a, b)` → `Cond`; `hard.where_(cond, a, b)` | `summer4::hard` (0004: no operator overloads for comparisons; `Expr.__gt__` etc. raise `TypeError("use x.gt(at, width) for a smooth condition or summer4rust.hard.gt(x, at) for a hard one")`) |
| `Hermite(order, derivs="flat" | "centred" | "spline" | "monotone")` → callable `h(arg, breakpoints, values)`; `.with_derivs(arg, breakpoints, values, derivs)`, `.table(times, values, over, arg=Time())` | `Hermite::new`, `call`, `call_with_derivs`, `table`; `rules::*` (`monotone` takes `eps_rel=1e-12`, conditions-and-hermite §3.3) |
| `expr.stage` (`"run"`, `"step"`, `"post"`), `repr(expr)` | `Node::py_repr` |

### 2.3 Flows and the model (`src/flows.rs`, `src/model.rs`)

| Python (summer4 source) | Rust |
|---|---|
| `TransitionFlow(name, source, dest, rate, *, split=None, adjust=(), pairing=None)` (`flows/types.py:25`) | `TransitionFlow::new` + split, adjustments, pairing |
| `EntryFlow(name, dest, rate, *, split=None, adjust=())`, `ExitFlow(name, source, rate, *, absolute=False, adjust=())` (`types.py:68-120`) | `EntryFlow`, `ExitFlow` |
| `split={prop: {"low": 1 - p, "high": p}}` | `SplitSpec` / `DynamicSplit` |
| `Multiply(value, where=None, precedence=None)`, `Overwrite(...)` (`rates.py:751-790`); `where` a compartment or edge selector | `Adjustment::multiply/overwrite` + `with_where(FlowWhere)` + `with_precedence` |
| `TraitChain(prop, pairs, rates=None)`, `TraitChain.from_breakpoints(...)`, `TraitMatrix(...)` (`join.py:594`) | `join.rs` |
| `ForceOfInfection(name, infectious, contact_rate, *, group_by=None, mixing=None, kind="frequency", denominator=None, infectiousness=(), normalize=None, exponent=None)` (`epi/infection.py:235`) | `ForceOfInfection::new` + `foi()` |
| `MixingMatrix(prop, matrix, normalize="rows", check_reciprocal=False)` (`epi/mixing.py:32`) | `MixingMatrix::from_array` / `from_expr` |
| `FlowModel(pmap)`; `.add_flow(flow) -> FlowRef`; `.stratify(prop, where=None)`; `.adjust_flow(name, *adjustments) -> FlowRef`; `.set_initial_population(base, splits=())`; `.flows`; `.pmap`; `.copy()` | `FlowModel` methods; `copy` = `Clone` |
| `InitialPopulation(base, splits=())`, `Split(prop, weights, *, by=(), where=None, normalize=False)`, `REMAINDER` (`flows/initial.py:38-83`) | `init.rs` |
| `model.compile(*, strict_pairing=True, params=None)` | `FlowModel::compile(&CompileOptions)`; `params` (an example dict) declares array-parameter shapes (N6). `prepare_fn`, `hoist`, `fuse_*`, `init` arguments raise `TypeError("... is not supported by summer4rust (decision 0003 / N15)")` |
| `CompiledModel`: `.pmap`, `.order`, `.edges(name)` → `EdgeMap` (`src_idx`, `dest_idx` int32 arrays, `labels()`), `.param_names()`, `.diagnostics()`, `.allow_hard_conditions()`, `.initial_state(params)` | `CompiledModel` |

### 2.4 Running and outputs (`src/outputs.rs`)

| Python | Rust |
|---|---|
| `Compartments(where=None, group_by=None)`, `FlowMass(flow, where=None, group_by=None)` (`group_by=(prop, "source"|"dest")`), `GroupedOutput(name)`, `SavedExpr(expr, over=None)`; equality and hashing; post-op chaining returns an `Expr` (`plan.py:24-89`) | `Quantity` and its checked constructors (SOL §2.1) |
| `SaveRequest(what, ts=None)`, `SavePlan(requests=None, ts=None)`, `EVERYTHING` | `SavePlan` (SOL §2.1). `dense=`/`solver_stats=` accepted only at their defaults (N23) |
| `cm.run(params, y0=None, *, t0, t1=None, dt, steps=None, save=None, solver=None, rtol=None, atol=None, max_steps=None, throw=None, outputs=None, jumps="auto") -> Result` (`compiled.py:1368`) | `RunSpec`/`SolverChoice` (SOL §2.6) + `CompiledModel::run`; with `outputs`, `outputs.evaluate(run(save=outputs.plan(save)), params)`. `solver` accepts `None`, `"euler"`, `"tsit5"` (others: SOL §2.6 errors); a backend object raises `TypeError`. `jumps="auto"\|"off"` is a summer4rust-only keyword (N36, D14, D-sj-1): `"auto"` passes the breakpoints of time interpolators and hard time switches to the adaptive controller as jump times, `"off"` takes summer4's step sequence; another string raises `ValueError`, a non-string `TypeError` (`jumps must be 'auto' or 'off', got ...`). `build_problem` takes it too, so `BayesianModel(run_kwargs={"jumps": "off"})` works. `throw=True` raises `RuntimeError` when the solve fails (N31). `epoch=` raises `NotImplementedError` (N25) |
| `Result`: `[key]`, `keys()`, `in`, `iter`, `.solver` (`SolverInfo`: `solver`, `num_steps`, `num_accepted_steps`, `num_rejected_steps`, `result_code`, `max_steps`, `ok`), `.times` (default grid), `.final_state` (`PropertyData`), `.final_time`, `.arrays` (empty in the MVP) | `RawResult`, `Evaluated` |
| `Output`: `.times` (`TimeAxis` with `.values` ndarray), `.values` (`PropertyData` with `.data`, `.pmap`, `__array__`; a plain read-only ndarray when the output has no labels), `.dims`, `.array()`, `.scalar()`, `.with_values(arr)`, `labels()`; eager `select`, `sum_by(*props, side=None)`, `at`, `at_times`, `cumsum`, `cumulative_integral`, `midpoint`, `integrate_intervals`, `integrate`, `rolling`; arithmetic with outputs, numbers and arrays; `to_frame()`, `to_pandas()` | SOL §4.5; frames in `frames.py` (§5.3) |
| `OutputSet(*, flow_values="rate", naming="X{prop}_{trait}")`: `[name] = value`, `set(name, value, *, keep=True)`, `[name]`, `in`, `iter`, `len`, `keys()`, `kept()`, `ref(name)`, `subset(names)`, `compartments`, `flow`, `aggregate`, `cumulative_integral`, `cumsum`, `fan_out`, `plan(base=None)`, `evaluate(result, params=None, *, names=None)` | SOL §6.2; `naming` may be a Python callable (called at build time only, under the GIL); `function()` raises `NotImplementedError` (N21) |

### 2.5 Calibration (`summer4rust.epi`, `src/calibration.rs`, `priors.py`, `jax.py`)

| Python | Backing |
|---|---|
| `Target(key, times, values, quantity=None, dispersion=None, reduce=None, likelihood=None)`; `TargetSet(targets)`: `.plan(base)`, `.keys()`, `.gather(result)`, `.residuals(result)`, `.log_likelihood(result, params=None)` (NumPy, eager) | SOL §6.4 |
| `NormalLikelihood(sd, aggregate="mean")` (+ `.from_tolerance`), `Poisson(aggregate="mean")`, `NegativeBinomial(dispersion, aggregate="mean")`, `AggregateHow`; a scale is a float, a prior (its name becomes `Param(name)` and a sample site) or a parameter-only `Expr` | SOL §5 |
| `Uniform(name, lo, hi)`, `NormalPrior(name, loc, scale)`, `LogNormal`, `TruncatedNormal`, `Beta`, `Gamma`, `NumpyroPrior(name, dist)`: pure Python, `to_numpyro()` as `priors.py:116-247` (with `validate_args=True`) | Python only (D6) |
| `BayesianModel(compiled, fixed_params, priors, targets, *, outputs=None, y0=None, run_kwargs=None, likelihood="numpyro")` | §6.4 |
| `summer4rust.jax.rust_function(problem)` | §6.2 |

---

## 3. Conversions between Python and Rust

### 3.1 Arrays

- **In**: parameter values, `y0`, target data, save times and constants are copied into Rust-owned
  `Vec<f64>` while the GIL is held (`PyReadonlyArray*::as_array().iter()` or `as_slice()` when
  contiguous). They are small (parameters, a few hundred observations), and copying before
  `detach` means no Python buffer is read while the GIL is released. Non-float64 input is cast with
  `numpy.asarray(x, dtype=float64)` on the Python side; complex or object arrays raise `TypeError`.
- **Out**: every array Rust produces (`Output` values, `final_state`, batches of the JAX bridge) is a
  `Vec<f64>` moved into numpy with `IntoPyArray::into_pyarray` (no copy), reshaped in place, and
  marked read-only (`setflags(write=False)`) so an `Output` cannot change under its metadata.
  Integer index arrays (`codes`, `select`, `src_idx`) likewise.
- A native `Output` keeps its `OutMeta` and the ndarray; eager post-ops borrow the ndarray
  (`as_slice`, contiguous by construction) and return a new `Output`.

### 3.2 Parameters

`params` is a `Mapping` (or a `NamedTuple`, via `_asdict`), possibly nested; a nested mapping
`{"D": {"migration": 1.0}}` gives the path `("D", "migration")`. Values are numbers or array-likes.
Conversion: walk the mapping in insertion order, flatten each value with `numpy.asarray(v,
float64)`, build `ParamValues`, then `ParamLayout::flatten(values, ExtraParams::Ignore)` (summer4
ignores extra names; N16 default). A missing path raises summer4's `KeyError`
(`Parameters have no field ('beta',).`).

### 3.3 Frames (`frames.py`, lazy imports)

`Output.to_frame()` returns a Polars `DataFrame` exactly as `output.py:873-906`: time-free → one row
`{"time": times[:1], <label>: …}`; 1-d series → `{"time", "value"}`; else `time` then one column per
label (`pmap.labels()`, or edge labels `state=S -> state=I` for an edge axis), or `v0, v1, …` when
the output has no labels. `to_pandas()` is `to_frame().to_pandas().set_index("time")` with the index
named `time` (`:908-922`); an epoch is not supported (N25). Missing `polars`: `ImportError("to_frame()
needs polars: pip install summer4rust[frames]")`.

---

## 4. Errors

| Rust | Python |
|---|---|
| `PyExc::ValueError` / `KeyError` / `TypeError` / `IndexError` from `py_exc()` of `TaxonomyError`, `ExprError`, `ModelError`, `OutputError` | `ValueError` / `KeyError` / `TypeError` / `IndexError`, message = `to_string()` (summer4's text, so `pytest.raises(..., match=...)` ports work) |
| `HardConditionsRefused` | `ValueError` |
| a solve that fails (`Status::MaxStepsReached`) | not an exception: `Result.solver.ok == False`, unreached saves `inf` (summer4 `throw=False`); `throw=True` → `RuntimeError` |
| `InvalidSpec` from the solve crate | `ValueError` |
| a Rust panic | `pyo3_runtime.PanicException` (a bug; the crate keeps `panic = "unwind"`) |

`src/errors.rs`: `trait AsPyErr { fn into_pyerr(self) -> PyErr; }` implemented for the four error
types via their `py_exc()`; every `#[pyfunction]`/`#[pymethods]` body returns `PyResult` and maps
with `.map_err(AsPyErr::into_pyerr)`. A test lists one error of each Rust variant reachable from
Python and checks class and message.

---

## 5. The GIL and threads

- Release the GIL (`py.detach(|| …)`) around every Rust call that can take more than a few
  microseconds: `compile`, `run`, `OutputSet.evaluate`, `Problem` calls, eager post-ops on outputs
  over 10⁴ values. Inputs are copied first (§3.1); the closure captures only Rust-owned data and
  `Arc`s (`Send`).
- `CompiledModel`, `SavedModel` and `Problem` are `Send + Sync` and shared by `Arc`; each call owns
  its workspaces, so calls from several Python threads (numpyro `chain_method="parallel"`) run in
  parallel.
- Batches (`forward_batch`, `vjp_batch`, §6.1) use rayon (`summer4-outputs` feature `parallel`)
  when the batch has more than one row; one row runs on the calling thread.
- The module is declared `#[pymodule(gil_used = false)]` and the classes are `Sync`, so a future
  free-threaded build needs no change; the MVP ships abi3 only.
- Python callables are called only at build time (`naming` callables), never inside `detach`.

---

## 6. The JAX bridge (`summer4rust.jax`, D6)

### 6.1 The native side

```rust
#[pyclass(frozen)] struct Problem(Arc<summer4_outputs::Problem>);
#[pymethods] impl Problem {
    #[getter] fn n_free(&self) -> usize;  #[getter] fn export_len(&self) -> usize;
    fn param_paths(&self) -> Vec<(Vec<String>, Vec<usize>)>;              // free entries, θ order, shapes
    /// thetas: (B, n_free) → (values (B, export_len), ok (B,) as 1.0/0.0)
    fn forward_batch(&self, py: Python<'_>, thetas: PyReadonlyArray2<f64>) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray1<f64>>)>;
    /// (thetas (B, n_free), cot (B, export_len)) → theta_bar (B, n_free)
    fn vjp_batch(&self, py: Python<'_>, thetas: PyReadonlyArray2<f64>, cot: PyReadonlyArray2<f64>) -> PyResult<Py<PyArray2<f64>>>;
    /// No JAX: (value, status, grad (n_free,)) with the failure rule (SOL §5.3).
    fn log_likelihood_and_grad(&self, py: Python<'_>, theta: PyReadonlyArray1<f64>) -> PyResult<(f64, String, Py<PyArray1<f64>>)>;
}
```
Shapes are checked (`thetas must have shape (B, {n}), got (…)`, `ValueError`). A failed solve is a
row with `ok = 0.0`, never an exception. `Problem` is built from Python by `BayesianModel` (§6.4)
or `summer4rust.jax.problem(compiled, *, outputs, names, targets, run_kwargs, fixed, y0,
export="outputs" | "targets" | "loglik")`.

### 6.2 `rust_function` (the `custom_vjp`)

```python
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)   # summer4 does the same on import (N30)

def rust_function(problem):
    """theta (n_free,) float64 -> (values (export_len,), ok ()) with a Rust VJP."""
    n_theta, n_out = problem.n_free, problem.export_len
    out_spec = (jax.ShapeDtypeStruct((n_out,), jnp.float64), jax.ShapeDtypeStruct((), jnp.float64))

    def _fwd_host(theta):
        th = np.asarray(theta, dtype=np.float64)
        batch = th.shape[:-1]
        vals, ok = problem.forward_batch(th.reshape(-1, n_theta))
        return vals.reshape(*batch, n_out), ok.reshape(batch)

    def _bwd_host(theta, cot):
        th = np.asarray(theta, dtype=np.float64)
        batch = th.shape[:-1]
        g = problem.vjp_batch(th.reshape(-1, n_theta), np.asarray(cot, np.float64).reshape(-1, n_out))
        return g.reshape(*batch, n_theta)

    @jax.custom_vjp
    def f(theta):
        return jax.pure_callback(_fwd_host, out_spec, theta, vmap_method="broadcast_all")

    def f_fwd(theta):
        return f(theta), theta

    def f_bwd(theta, cts):
        cot_vals, _cot_ok = cts                    # `ok` carries no gradient
        spec = jax.ShapeDtypeStruct(theta.shape, jnp.float64)
        return (jax.pure_callback(_bwd_host, spec, theta, cot_vals, vmap_method="broadcast_all"),)

    f.defvjp(f_fwd, f_bwd)
    return f
```

- **`vmap_method="broadcast_all"`**: under `vmap` every argument reaches the callback with the full
  batch shape, so the host code only flattens leading dimensions (nested `vmap` included) into one
  `(B, n)` batch and Rust runs it in parallel. `"sequential"` would call Rust once per chain;
  `"expand_dims"` would hand unbatched cotangents with size-1 axes to reshape case by case. Leaving
  `vmap_method` unset is deprecated in JAX and must not be done.
- **Recompute**: the backward callback re-solves with a tape (`Problem::vjp`), so a gradient costs a
  forward solve plus a taped solve and the adjoint. A cache of the last forward per θ is deferred.
- **f64**: `rust_function` raises `TypeError("summer4rust's JAX bridge needs float64: theta has
  dtype float32. Enable x64 before building arrays.")` when called on non-float64 `theta`; the
  module turns x64 on at import as summer4 does.
- `jit`, `grad`, `vmap`, `value_and_grad` and their compositions work; higher-order derivatives
  are not supported (the backward callback has no VJP; JAX raises its own error).

### 6.3 Batching over chains

| numpyro `chain_method` | What reaches Rust |
|---|---|
| `"sequential"` | one `(1, n)` batch per potential call |
| `"vectorized"` | one `(C, n)` batch per call (C chains); rayon over rows |
| `"parallel"` | one call per device; set `XLA_FLAGS=--xla_force_host_platform_device_count=C` on CPU; calls from different threads run concurrently (GIL released) |

The e2e test (§8.3) uses `"vectorized"` and repeats a short run with `"sequential"`.

### 6.4 `BayesianModel` and numpyro

```python
class BayesianModel:
    def __init__(self, compiled, fixed_params, priors, targets, *, outputs=None, y0=None,
                 run_kwargs=None, likelihood="numpyro"): ...
    save_plan: SavePlan                         # model.py:163-183
    def prior_names(self) -> tuple[str, ...]; def site_priors(self) -> tuple[Prior, ...]
    def merge_params(self, draws) -> dict       # model.py:185
    def check_params(self, params) -> None      # model.py:223-255, same messages
    def log_likelihood(self, draws, *, strict=False) -> jax.Array   # traceable
    def log_likelihood_and_grad(self, draws) -> tuple[float, dict[str, np.ndarray]]   # native, no JAX
    def numpyro_model(self) -> Callable[[], None]
```

- Constructor checks as summer4 (`model.py:128-161`): `preprocess=` → `TypeError`; `save` in
  `run_kwargs` → `ValueError` (`model.py:201`); duplicate priors (`_collect_priors`, `:75-97`).
  Sites = priors, then prior-valued likelihood scales, unique by name.
- The native `Problem` is built with `free` = **every** parameter path of the planned layout (so θ is
  the whole flat vector `p`) and `export = "targets"` (`likelihood="numpyro"`, the D6 default) or
  `"loglik"` (`likelihood="rust"`). Fixed values and draws are merged in JAX, so draws may override
  fixed values as in summer4 and gradients reach only the draws.
- `log_likelihood(draws, strict)`: `strict` → `check_params`; `params = merge_params(draws)`;
  `theta = jnp.concatenate([jnp.ravel(jnp.asarray(params_at(path))) for path in problem.param_paths()])`
  (missing → summer4's `KeyError`); `values, ok = f(theta)`; with `"targets"`: split `values` per
  target into `pred` (and the scale), score each with the numpyro distribution of SOL §5.1
  (`validate_args=False`), aggregate mean or sum, add over targets; with `"loglik"`: `ll =
  values[0]`. Then exactly `model.py:279-283`: `ll = jnp.where(ok > 0.5, ll, -1e30)`, then
  `jnp.nan_to_num(ll, nan=-1e30, posinf=-1e30, neginf=-1e30)`.
- `numpyro_model()`: `draws[p.name] = numpyro.sample(p.name, p.to_numpyro())` for each site, then
  `numpyro.factor("likelihood", self.log_likelihood(draws))` (`model.py:209-221`). Use it as
  `MCMC(NUTS(bm.numpyro_model()), …)`; `numpyro.infer.util.initialize_model(key, model)` gives a
  `potential_fn` through the same path.
- The hard-condition refusal (0004) is raised at construction.

---

## 7. Typing stubs (card Y6)

Hand-written `.pyi` files next to the package modules (`__init__.pyi`, `epi.pyi`, `hard.pyi`,
`timevarying.pyi`, `jax.pyi`, `_native.pyi`) plus `py.typed`. numpy arrays are
`numpy.typing.NDArray[numpy.float64]` (or `int16`/`int32`). Check with `pixi run -e py stubtest`
(`mypy.stubtest`, an allowlist file for dunder methods PyO3 generates). Revisit `pyo3-stub-gen` when
the API passes about 20 classes beyond the MVP (research D §1.4).

---

## 8. Tests

Markers: `summer4` (needs `import summer4`), `jax` (needs `jax`/`numpyro`), `e2e` (slow). In `py`
only unmarked tests run; `pyparity` runs `jax` and `summer4`; `calibrate-p7` runs `e2e`.
`conftest.py` provides `refs(case)` (reads `parity/refs/models/<case>/{meta.json, arrays.npz}`
with numpy; skips when absent) and the ladder model builders in Python (`models.py`, written with
summer4's spelling so the same function body builds the summer4 model in `pyparity`).

### 8.1 Unit and reference parity (`py` env, no JAX)

| File | Card | Assertions |
|---|---|---|
| `test_taxonomy.py` | Y1 | port of `tests/test_properties.py`, `test_selectors.py`, `test_propertymap.py` cases that are not jit-related; reprs equal summer4's strings (hard-coded from summer4 output); `B7` mixing error |
| `test_errors.py` | Y1–Y4 | one case per reachable error variant: class and message |
| `test_build.py` | Y2 | P1–P7 build through Python; L0 against `L0.*` arrays (exact); L1 `y0` and hoisted (rtol 1e-14); ufunc dispatch (`np.exp(Param("a"))` is `Unary(Exp)`); `hard` comparisons; `Expr.__gt__` raises |
| `test_run_parity.py` | Y3 | L3 and L4 for every case and run of SOL §9.1 through `cm.run(...)` and `OutputSet.evaluate`; `Result.solver` counts equal `meta.json` stats |
| `test_outputs.py` | Y3 | eager post-ops equal the `OutputSet` path; `to_frame` column names for P5a (compartments, groups) and P6 (edges); read-only arrays; zero-copy (`values.base` is not a copy: `np.shares_memory` between two reads) |
| `test_calibration.py` | Y4 | `Problem.log_likelihood_and_grad` at `L5.theta` vs `L5.log_likelihood` (rtol 1e-6) and `L5.grad` (rtol 1e-5); `"targets"` + numpyro-free NumPy scoring equals `"loglik"` (1e-12); failure rule with `max_steps=5` |
| `test_threads.py` | Y4 | 4 Python threads calling `log_likelihood_and_grad` agree with serial calls bitwise; wall times printed (the GIL is released; no timing assertion) |

### 8.2 Live comparison (`pyparity`, markers `summer4`, `jax`)

| File | Card | Assertions |
|---|---|---|
| `test_vs_summer4.py` | Y3 | for P2, P5a, P6: the same Python builder function run with `import summer4 as s4` and `import summer4rust as s4`; outputs agree at L4 tolerances; `to_frame()` columns and `to_pandas().index.name` identical; a list of 15 error cases (bad selector, unknown flow, `sum_by` without `side`, `at_times` on a time-free output, cycle in an `OutputSet`, missing target key, …) raise the same class with the same message |
| `test_jax_bridge.py` | Y4 | `jax.grad(bm.log_likelihood)` vs summer4's `jax.grad(BayesianModel.log_likelihood)` on P7 at 5 points (rtol 1e-5), `jit` and `vmap` over 4 points equal the loop, nested `vmap` (2×3) shape and values, float32 input raises `TypeError`, a failing solve gives `-1e30` and a zero gradient, `likelihood="rust"` equals `"numpyro"` (value 1e-12, grad 1e-10) |

### 8.3 numpyro end to end on P7 (`calibrate-p7`, marker `e2e`)

- Model: the P7 notebook (`docs/guide/08-calibration.ipynb` cells 2–6) in summer4rust spelling.
- Run: `MCMC(NUTS(bm.numpyro_model()), num_warmup=500, num_samples=1000, num_chains=4,
  chain_method="vectorized", progress_bar=False)`, `PRNGKey(0)`. ETA: well under a minute in Rust.
- Reference: `parity/refs/posterior/P7.json` from card X1 (`tools/export_posterior.py`, parity env):
  summer4's own `BayesianModel` with the same MCMC settings and key; stores per site `mean`, `sd`,
  `q05`, `q50`, `q95`, `mcse_mean` (numpyro `effective_sample_size`), `r_hat`, divergences, and
  wall time. ETA about 2 minutes on the laptop.
- Assertions: per site `|mean_rs − mean_s4| ≤ 4·sqrt(mcse_rs² + mcse_s4²)`; `|sd_rs/sd_s4 − 1| ≤ 0.15`;
  `r_hat < 1.01`; divergences ≤ 1 % of draws; the true `contact_rate = 0.5` within 4 posterior sds of the mean (not the 90 % interval: with one noisy dataset the truth falls outside it 10 % of the time; in the summer4 reference run it sits 1.7 sd away, just outside).
  Informational (printed, not asserted): the maximum absolute difference between the two runs'
  draws, since equal keys and near-equal gradients may keep the chains together for a while.
- A 50-draw repeat with `chain_method="sequential"` exercises the unbatched path; its draws are
  compared with the vectorized run's first 50 and the maximum difference is printed (not asserted:
  batched and unbatched XLA programs may round differently, and NUTS amplifies that).

### 8.4 Speed report (`bench-p7`, card Y5)

`bench/bench_p7.py` measures, after a warm-up call each: per-call time of (a) `Problem.log_likelihood_and_grad`
native, (b) `jax.jit(jax.value_and_grad(bm.log_likelihood))` through the bridge, (c) summer4's
jitted `value_and_grad` of its `BayesianModel.log_likelihood`; and the wall time of the e2e NUTS
run in both. Writes `bench/results-p7.json` (machine name omitted). Run with
`LAPTOP_BENCH=1 scripts/laptop.sh -e pyparity bench-p7` (devq bench, `--strict --opportunistic`);
build first with `develop`. This is the MVP's "measured speed-up over JAX".

---

## 9. Cards

At most two build at once. Workers run their own pytest files and `pixi run quick`, not the
wide suite.

| Card | Files | Depends on | Parallel with | Acceptance |
|---|---|---|---|---|
| **Y1 skeleton** | `Cargo.toml`, `pyproject.toml`, `src/{lib,errors,convert,taxonomy}.rs`, `python/summer4rust/__init__.py`, `tests/{conftest,test_taxonomy,test_errors}.py`, `pixi.toml` (features `py`, `pyparity`; environments; tasks) | phase 2 | SOL M5a, O1 | `pixi run -e py test-py` green; `pixi install` of both new environments works |
| **Y2 rates, flows, compile** | `src/{expr,flows,model}.rs`, `python/summer4rust/{hard,timevarying}.py`, `epi.py` (FOI, mixing only), `tests/{models.py,test_build.py}` | Y1 | SOL M5b, O3 | `test_build.py`: L0 and L1 for P1–P7 |
| **Y3 run and outputs** | `src/outputs.rs`, `python/summer4rust/frames.py`, `tests/{test_run_parity,test_outputs,test_vs_summer4}.py` | Y2, SOL O3 | SOL O4 | L3 and L4 for every case (§8.1); `test_vs_summer4.py` in `pyparity` |
| **Y4 calibration and the JAX bridge** | `src/calibration.rs`, `python/summer4rust/{priors,jax}.py`, `epi.py` (BayesianModel, likelihoods), `tests/{test_calibration,test_threads,test_jax_bridge}.py` | Y3, SOL O4 | Y6 | **L5** for P7 through Python, with and without JAX (§8.1, §8.2) |
| **Y5 numpyro P7 and speed** | `tests/test_numpyro_p7.py`, `bench/bench_p7.py` | Y4, SOL X1 (`posterior/P7.json`) | Y6 | §8.3 assertions; §8.4 report produced |
| **Y6 stubs** | `python/summer4rust/*.pyi`, `py.typed`, `stubtest-allow.txt` | Y4 | Y5 | `pixi run -e py stubtest` clean |

Order: Y1 → Y2 → Y3 (after SOL O3) → Y4 (after SOL O4) → (Y5 ∥ Y6). Y1 and Y2 can run alongside
SOL's M5 and O1–O3, since their files are disjoint.

**MVP check (plan §3)**: SOL L3–L5 plus Y3–Y5 green and the speed report written.

---

## 10. New API-break candidates (for the maintainers)

| # | summer4 behaviour | summer4rust behaviour | Recommendation |
|---|---|---|---|
| N28 | `Source(a) & b` builds a selector that fails only when used | Mixing compartment and edge selectors raises `TypeError` at construction (B7) | Adopt |
| N29 | `t > at` builds nothing (comparisons refused in rates) | `Expr.__gt__` etc. raise a `TypeError` pointing to `x.gt(at, width)` and `hard.gt` (0004) | Adopt |
| N30 | `import summer4` turns on JAX x64 | `import summer4rust` does not import JAX; `import summer4rust.jax` turns x64 on | Adopt |
| N31 | `throw=True` raises diffrax's (equinox) error | `RuntimeError` with the Rust status text | Adopt |
| N32 | `solver=` any diffrax solver or backend object; `set_default_solver`, `SUMMER4_SOLVER` | `None`, `"euler"`, `"tsit5"` (D7); no process default | Adopt for the MVP |
| N33 | `compile(prepare_fn=, hoist=, fuse_*=, init=)` | Refused with a `TypeError` naming the decision (0003, N15) | Adopt |
| N34 | `Output.values` is a JAX array, writable in user code | A read-only numpy array (or `PropertyData` over one) | Adopt |
| N35 | `BayesianModel.log_likelihood` runs the model in JAX | It calls Rust through `pure_callback`; first derivatives only | Adopt (D6) |
| N36 | `run` has no `jumps` argument (diffrax `jump_ts` only through a backend object) | `jumps="auto"` (default) or `"off"` on `run` and `build_problem`; `"off"` reproduces summer4's step sequence | Extension (D14, D-sj-1) |

## 11. Open questions for the maintainers

1. **Package name.** `summer4rust` as the import name, or also a `summer4.rust` namespace? (A
   drop-in `summer4` replacement would shadow the real package in environments that have both.)
2. **Default likelihood path.** D6 keeps likelihoods in numpyro (`likelihood="numpyro"`). The Rust
   path (`"rust"`) is one callback and no JAX likelihood code; make it the default once L5 parity
   holds?
3. **Posterior comparison bar** (§8.3): are the MCSE-based mean check and the 15 % sd band right for
   the MVP sign-off?
4. **`chain_method`**: should `BayesianModel` pick `"vectorized"` by default on CPU (one batched
   callback, Rust threads) instead of numpyro's own default?
5. **Error-message parity**: tested exactly for the 15 live cases in §8.2 and by prefix elsewhere.
   Enough?
