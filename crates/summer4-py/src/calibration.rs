//! Calibration (spec sections 2.5 and 6.1): `Target`, `TargetSet`, the native `Problem` and
//! `build_problem`.
//!
//! The likelihood classes (`NormalLikelihood`, `Poisson`, `NegativeBinomial`) and the priors are
//! Python (`summer4rust.epi`); a `Target` reads a likelihood through its `kind`, `scale` and
//! `aggregate` attributes. The `Problem` wraps `summer4_outputs::Problem`: every method forwards
//! to it, releases the GIL around the solves and runs a batch of thetas on scoped threads.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use summer4_expr::{Expr, ParamPath, ParamValues, Run, param};
use summer4_model::{End, RunSpec};
use summer4_outputs::likelihood::{Aggregate, Likelihood, LogLikStatus, Scale};
use summer4_outputs::{
    Export, OutputSet, Problem, ProblemBuilder, ReduceHow, Taped, Target, TargetSet,
};
use summer4_solve::Status;

use crate::convert::{array1, array2, f64_vec};
use crate::errors::AsPyErr;
use crate::expr::{PyExpr, node_of};
use crate::model::{PyCompiledModel, param_values};
use crate::outputs::{
    PyOutputSet, PySavePlan, jumps_of, observation_of, quantity_of, solver_of, type_name,
};

fn pe<E: AsPyErr>(e: E) -> PyErr {
    e.into_pyerr()
}

// ------------------------------------------------------------------------------------------
// Likelihoods read from Python objects
// ------------------------------------------------------------------------------------------

fn aggregate_of(obj: &Bound<'_, PyAny>) -> PyResult<Aggregate> {
    let s: String = obj.extract()?;
    match s.as_str() {
        "mean" => Ok(Aggregate::Mean),
        "sum" => Ok(Aggregate::Sum),
        other => Err(PyValueError::new_err(format!(
            "Unknown likelihood aggregate '{other}'. Known: 'mean', 'sum'."
        ))),
    }
}

/// A likelihood scale: a number, a parameter-only expression, or a prior (an object with a
/// string `name`; its name becomes `Param(name)`).
fn scale_of(obj: &Bound<'_, PyAny>) -> PyResult<Scale> {
    if let Ok(v) = obj.extract::<f64>() {
        return Ok(Scale::Fixed(v));
    }
    if obj.extract::<PyRef<'_, PyExpr>>().is_ok() {
        let e = Expr::<Run>::from_node(node_of(obj)?).map_err(pe)?;
        return Ok(Scale::Expr(e));
    }
    if let Ok(name) = obj.getattr("name").and_then(|n| n.extract::<String>()) {
        return Ok(Scale::Expr(param(&name)));
    }
    Err(PyTypeError::new_err(format!(
        "A likelihood scale must be a number, a prior or a parameter-only expression, got {}.",
        type_name(obj)
    )))
}

/// The Rust likelihood of a Python likelihood object (`kind`, `scale`, `aggregate`).
fn likelihood_of(obj: &Bound<'_, PyAny>) -> PyResult<Likelihood> {
    let kind: String = obj.getattr("kind")?.extract()?;
    let aggregate = aggregate_of(&obj.getattr("aggregate")?)?;
    let scale = || -> PyResult<Scale> { scale_of(&obj.getattr("scale")?) };
    match kind.as_str() {
        "normal" => Ok(Likelihood::Normal {
            sd: scale()?,
            aggregate,
        }),
        "poisson" => Ok(Likelihood::Poisson { aggregate }),
        "negbin" => Ok(Likelihood::NegativeBinomial {
            dispersion: scale()?,
            aggregate,
        }),
        other => Err(PyTypeError::new_err(format!(
            "Unknown likelihood kind '{other}'; use NormalLikelihood, Poisson or NegativeBinomial."
        ))),
    }
}

/// `Normal.from_tolerance` of summer4: the fixed sd for `data` at `tol_pct` percent.
#[pyfunction]
#[pyo3(signature = (data, tol_pct, aggregate="mean"))]
fn normal_tolerance_sd(data: &Bound<'_, PyAny>, tol_pct: f64, aggregate: &str) -> PyResult<f64> {
    let agg = aggregate_of(&aggregate.into_pyobject(data.py())?.into_any())?;
    match Likelihood::normal_from_tolerance(&f64_vec(data)?, tol_pct, agg).map_err(pe)? {
        Likelihood::Normal {
            sd: Scale::Fixed(v),
            ..
        } => Ok(v),
        _ => unreachable!("normal_from_tolerance gives a fixed sd"),
    }
}

// ------------------------------------------------------------------------------------------
// Target and TargetSet
// ------------------------------------------------------------------------------------------

/// Observations of one saved quantity or named output at some times, with a likelihood.
#[pyclass(frozen, skip_from_py_object, name = "Target", module = "summer4rust")]
pub struct PyTarget {
    inner: Target,
    likelihood: Option<Py<PyAny>>,
}

#[pymethods]
impl PyTarget {
    #[new]
    #[pyo3(signature = (key, times, values, quantity=None, reduce=None, likelihood=None))]
    fn new(
        key: &str,
        times: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
        quantity: Option<&Bound<'_, PyAny>>,
        reduce: Option<&str>,
        likelihood: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut t = Target::new(key, &f64_vec(times)?, &f64_vec(values)?).map_err(pe)?;
        if let Some(q) = quantity.filter(|q| !q.is_none()) {
            t = t.with_quantity(quantity_of(q)?);
        }
        match reduce {
            None => {}
            Some("sum") => t = t.with_reduce(ReduceHow::Sum),
            Some("mean") => t = t.with_reduce(ReduceHow::Mean),
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "Unknown Target.reduce '{other}'. Known: 'sum', 'mean'."
                )));
            }
        }
        let likelihood = match likelihood.filter(|l| !l.is_none()) {
            Some(l) => {
                t = t.with_likelihood(likelihood_of(l)?);
                Some(l.clone().unbind())
            }
            None => None,
        };
        Ok(PyTarget {
            inner: t,
            likelihood,
        })
    }

    /// The output name or save key the target is scored against.
    #[getter]
    fn key(&self) -> String {
        self.inner.key.to_string()
    }

    /// Observation times.
    #[getter]
    fn times<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        array1(py, self.inner.times.to_vec())
    }

    /// Observed values.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        array1(py, self.inner.values.to_vec())
    }

    /// The likelihood object, as given.
    #[getter]
    fn likelihood(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.likelihood.as_ref().map(|l| l.clone_ref(py))
    }

    fn __repr__(&self) -> String {
        format!(
            "Target(key='{}', n={})",
            self.inner.key,
            self.inner.times.len()
        )
    }
}

/// A static collection of targets.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "TargetSet",
    module = "summer4rust"
)]
pub struct PyTargetSet {
    inner: TargetSet,
    targets: Vec<Py<PyTarget>>,
}

#[pymethods]
impl PyTargetSet {
    #[new]
    fn new(py: Python<'_>, targets: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut objs = Vec::new();
        let mut inner = Vec::new();
        for t in targets.try_iter()? {
            let t = t?;
            let r = t.extract::<Py<PyTarget>>().map_err(|_| {
                PyTypeError::new_err(format!("TargetSet takes Targets, got {}.", type_name(&t)))
            })?;
            inner.push(r.borrow(py).inner.clone());
            objs.push(r);
        }
        Ok(PyTargetSet {
            inner: TargetSet::new(inner),
            targets: objs,
        })
    }

    /// The targets, in order.
    #[getter]
    fn targets<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.targets.iter().map(|t| t.clone_ref(py)))
    }

    /// The target keys, in order.
    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.keys().iter().map(|k| k.to_string()))
    }

    fn __len__(&self) -> usize {
        self.targets.len()
    }
}

// ------------------------------------------------------------------------------------------
// Problem
// ------------------------------------------------------------------------------------------

/// Run `f` on each of `n` rows, on scoped threads when there is more than one.
fn par_rows<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if n <= 1 {
        return (0..n).map(&f).collect();
    }
    let workers = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .clamp(1, n);
    let per = n.div_ceil(workers);
    let f = &f;
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                let (lo, hi) = (w * per, ((w + 1) * per).min(n));
                s.spawn(move || (lo..hi).map(f).collect::<Vec<_>>())
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("a batch worker panicked"))
            .collect()
    })
}

fn status_text(st: LogLikStatus) -> String {
    match st {
        LogLikStatus::Ok => "ok".into(),
        LogLikStatus::SolverFailed(Status::MaxStepsReached) => "max_steps_reached".into(),
        LogLikStatus::SolverFailed(Status::InvalidSpec(why)) => format!("invalid_spec: {why}"),
        LogLikStatus::SolverFailed(Status::Success) => "ok".into(),
        LogLikStatus::NonFinite => "non_finite".into(),
    }
}

fn check_shape(name: &str, got: &[usize], rows_cols: (Option<usize>, usize)) -> PyResult<()> {
    let ok = got.len() == 2 && got[1] == rows_cols.1 && rows_cols.0.is_none_or(|r| got[0] == r);
    if ok {
        Ok(())
    } else {
        let want = match rows_cols.0 {
            Some(r) => format!("({r}, {})", rows_cols.1),
            None => format!("(B, {})", rows_cols.1),
        };
        Err(PyValueError::new_err(format!(
            "{name} must have shape {want}, got ({}).",
            got.iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )))
    }
}

/// `(values (B, m), ok (B,))` of a forward batch.
type ForwardBatch<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>);

/// `(values (B, 1), ok (B,), grad (B, n_free))` of a loglik forward-and-gradient batch.
type ForwardGradBatch<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
);

/// Taped solves kept from `forward_taped_batch` for the `vjp_batch` that follows it.
///
/// Memoisation keyed by the exact bits of `theta`: a taped solve is a pure function of `theta`
/// and the current step grid, so a hit is always the right answer while the grid is unchanged
/// (freeze/clear clears the cache) and a miss only costs a second solve. Oldest entries are
/// dropped first.
struct TapeCache {
    cap: usize,
    entries: VecDeque<(Vec<u64>, Arc<Taped<'static>>)>,
}

impl TapeCache {
    fn key(theta: &[f64]) -> Vec<u64> {
        theta.iter().map(|x| x.to_bits()).collect()
    }

    fn get(&self, theta: &[f64]) -> Option<Arc<Taped<'static>>> {
        let k = Self::key(theta);
        self.entries
            .iter()
            .rev()
            .find(|(e, _)| *e == k)
            .map(|(_, t)| t.clone())
    }

    fn put(&mut self, theta: &[f64], t: Arc<Taped<'static>>) {
        let k = Self::key(theta);
        if self.entries.iter().any(|(e, _)| *e == k) {
            return;
        }
        while self.entries.len() >= self.cap {
            self.entries.pop_front();
        }
        self.entries.push_back((k, t));
    }
}

/// The compiled calibration unit: the model, its save plan, targets and free parameters as
/// functions of a flat `theta`. Thread-safe; share it freely.
///
/// The native problem is leaked (`Box::leak`) when built, so a taped solve (which borrows it)
/// can sit in the cache without `unsafe`; building a `Problem` therefore costs its compiled model
/// for the life of the process.
#[pyclass(frozen, skip_from_py_object, name = "Problem", module = "summer4rust")]
pub struct PyProblem {
    inner: &'static Problem,
    export: String,
    export_len: usize,
    cache: Mutex<TapeCache>,
}

impl PyProblem {
    /// The leaked native [`Problem`] (process-lifetime; see the type doc comment).
    pub(crate) fn problem(&self) -> &'static Problem {
        self.inner
    }

    fn cached(&self, thetas: &[f64], n: usize, b: usize) -> Vec<Option<Arc<Taped<'static>>>> {
        let cache = self.cache.lock().expect("tape cache poisoned");
        (0..b)
            .map(|i| cache.get(&thetas[i * n..(i + 1) * n]))
            .collect()
    }
}

#[pymethods]
impl PyProblem {
    /// Number of free parameter values (the length of `theta`).
    #[getter]
    fn n_free(&self) -> usize {
        self.inner.n_free()
    }

    /// Length of the export vector.
    #[getter]
    fn export_len(&self) -> usize {
        self.export_len
    }

    /// What `forward_batch` returns: `"loglik"`, `"targets"` or `"outputs"`.
    #[getter]
    fn export(&self) -> String {
        self.export.clone()
    }

    /// The free parameters in `theta` order, each as `(path, shape)`.
    fn param_paths<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let layout = self.inner.saved().params();
        let out = PyList::empty(py);
        for (path, _, _) in self.inner.free_names() {
            let shape = layout.get(&path).map_err(pe)?.shape.clone();
            let parts = PyTuple::new(py, path.parts().iter().map(|s| s.to_string()))?;
            out.append((parts, PyTuple::new(py, shape)?))?;
        }
        Ok(out)
    }

    /// `thetas` `(B, n_free)` to `(values (B, export_len), ok (B,))`, `ok` being 1.0 for a
    /// successful solve and 0.0 for a failed one. Rows run in parallel; the GIL is released.
    fn forward_batch<'py>(
        &self,
        py: Python<'py>,
        thetas: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<ForwardBatch<'py>> {
        let n = self.inner.n_free();
        check_shape("thetas", thetas.as_array().shape(), (None, n))?;
        let b = thetas.as_array().shape()[0];
        let flat: Vec<f64> = thetas.as_array().iter().copied().collect();
        let m = self.export_len;
        let problem = self.inner;
        let rows = py.detach(move || {
            par_rows(b, |i| {
                let mut out = vec![0.0; m];
                problem
                    .forward(&flat[i * n..(i + 1) * n], &mut out)
                    .map(|ok| (out, ok))
            })
        });
        let mut values = Vec::with_capacity(b * m);
        let mut ok = Vec::with_capacity(b);
        for r in rows {
            let (v, o) = r.map_err(pe)?;
            values.extend(v);
            ok.push(if o { 1.0 } else { 0.0 });
        }
        Ok((array2(py, values, b, m)?, array1(py, ok)?))
    }

    /// Like `forward_batch`, but each row is solved with the tapes the reverse pass needs and
    /// the tape is kept, so the `vjp_batch` at the same `thetas` does no solve (the JAX bridge's
    /// forward rule). The values equal `forward_batch`'s.
    fn forward_taped_batch<'py>(
        &self,
        py: Python<'py>,
        thetas: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<ForwardBatch<'py>> {
        let n = self.inner.n_free();
        check_shape("thetas", thetas.as_array().shape(), (None, n))?;
        let b = thetas.as_array().shape()[0];
        let flat: Vec<f64> = thetas.as_array().iter().copied().collect();
        let m = self.export_len;
        let problem = self.inner;
        let rows = py.detach(|| {
            par_rows(b, |i| {
                let taped = problem.run_taped(&flat[i * n..(i + 1) * n])?;
                let mut out = vec![0.0; m];
                taped.export(&mut out)?;
                Ok::<_, summer4_outputs::OutputError>((out, Arc::new(taped)))
            })
        });
        let mut values = Vec::with_capacity(b * m);
        let mut ok = Vec::with_capacity(b);
        {
            let mut cache = self.cache.lock().expect("tape cache poisoned");
            for (i, r) in rows.into_iter().enumerate() {
                let (v, taped) = r.map_err(pe)?;
                values.extend(v);
                ok.push(if taped.ok() { 1.0 } else { 0.0 });
                cache.put(&flat[i * n..(i + 1) * n], taped);
            }
        }
        Ok((array2(py, values, b, m)?, array1(py, ok)?))
    }

    /// `export="loglik"` only: `thetas` `(B, n_free)` to `(values (B, 1), ok (B,), grad (B,
    /// n_free))` from one taped solve per row: the value and the gradient together, so the JAX
    /// bridge needs no reverse callback (the backward scales `grad` by the cotangent). A failed
    /// solve gives `-1e30`, `ok = 0.0` and an exactly zero gradient.
    fn forward_grad_batch<'py>(
        &self,
        py: Python<'py>,
        thetas: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<ForwardGradBatch<'py>> {
        let n = self.inner.n_free();
        check_shape("thetas", thetas.as_array().shape(), (None, n))?;
        if self.export != "loglik" {
            return Err(PyValueError::new_err(format!(
                "forward_grad_batch needs export='loglik' (this problem exports '{}').",
                self.export
            )));
        }
        let b = thetas.as_array().shape()[0];
        let flat: Vec<f64> = thetas.as_array().iter().copied().collect();
        let problem = self.inner;
        let rows = py.detach(|| {
            par_rows(b, |i| {
                let taped = problem.run_taped(&flat[i * n..(i + 1) * n])?;
                let (v, g, _) = taped.log_likelihood_and_grad()?;
                Ok::<_, summer4_outputs::OutputError>((v, g, taped.ok()))
            })
        });
        let mut values = Vec::with_capacity(b);
        let mut ok = Vec::with_capacity(b);
        let mut grad = Vec::with_capacity(b * n);
        for r in rows {
            let (v, g, o) = r.map_err(pe)?;
            values.push(v);
            ok.push(if o { 1.0 } else { 0.0 });
            grad.extend(g);
        }
        Ok((
            array2(py, values, b, 1)?,
            array1(py, ok)?,
            array2(py, grad, b, n)?,
        ))
    }

    /// `(thetas (B, n_free), cot (B, export_len))` to `theta_bar (B, n_free)`: `Problem::vjp`
    /// of every export kind. A row whose `theta` was just given to `forward_taped_batch` reuses
    /// that solve; any other row solves again.
    fn vjp_batch<'py>(
        &self,
        py: Python<'py>,
        thetas: PyReadonlyArray2<'py, f64>,
        cot: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n = self.inner.n_free();
        check_shape("thetas", thetas.as_array().shape(), (None, n))?;
        let b = thetas.as_array().shape()[0];
        let m = self.export_len;
        check_shape("cot", cot.as_array().shape(), (Some(b), m))?;
        let flat: Vec<f64> = thetas.as_array().iter().copied().collect();
        let cots: Vec<f64> = cot.as_array().iter().copied().collect();
        let hits = self.cached(&flat, n, b);
        let problem = self.inner;
        let rows = py.detach(|| {
            par_rows(b, |i| {
                let mut bar = vec![0.0; n];
                let c = &cots[i * m..(i + 1) * m];
                match &hits[i] {
                    Some(t) => t.vjp(c, &mut bar),
                    None => problem.vjp(&flat[i * n..(i + 1) * n], c, &mut bar),
                }
                .map(|()| bar)
            })
        });
        let mut out = Vec::with_capacity(b * n);
        for r in rows {
            out.extend(r.map_err(pe)?);
        }
        array2(py, out, b, n)
    }

    /// No JAX: `(value, status, grad (n_free,))` with summer4's failure rule (`-1e30` and an
    /// exactly zero gradient when the solve fails or the density is not finite). Raises
    /// `ValueError` for a model with hard conditions that did not opt in.
    fn log_likelihood_and_grad<'py>(
        &self,
        py: Python<'py>,
        theta: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(f64, String, Bound<'py, PyArray1<f64>>)> {
        let th: Vec<f64> = theta.as_array().iter().copied().collect();
        let problem = self.inner;
        let (v, g, st) = py
            .detach(move || problem.log_likelihood_and_grad(&th))
            .map_err(pe)?;
        Ok((v, status_text(st), array1(py, g)?))
    }

    /// Record a step grid from the adaptive solve at `theta` (shape `(n_free,)`), tolerances
    /// scaled by `rtol_scale`, and use it for every later call; clears the tape cache. Returns
    /// the number of steps. Errors as `ValueError`.
    ///
    /// Set or clear the grid only between sampler runs, never while a batch is in flight (rows
    /// of one batch read the grid independently).
    #[pyo3(signature = (theta, rtol_scale = 1.0))]
    fn freeze_step_grid(
        &self,
        py: Python<'_>,
        theta: PyReadonlyArray1<'_, f64>,
        rtol_scale: f64,
    ) -> PyResult<usize> {
        let n = self.inner.n_free();
        let arr = theta.as_array();
        if arr.shape() != [n] {
            return Err(PyValueError::new_err(format!(
                "theta must have shape ({n},), got ({}).",
                arr.shape()
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        let th: Vec<f64> = arr.iter().copied().collect();
        let problem = self.inner;
        let grid = py
            .detach(move || problem.record_step_grid(&th, rtol_scale))
            .map_err(pe)?;
        let steps = grid.len();
        self.inner.set_step_grid(Some(grid));
        self.cache
            .lock()
            .expect("tape cache poisoned")
            .entries
            .clear();
        Ok(steps)
    }

    /// Go back to the adaptive solver; clears the tape cache.
    ///
    /// Set or clear the grid only between sampler runs, never while a batch is in flight (rows
    /// of one batch read the grid independently).
    fn clear_step_grid(&self) {
        self.inner.set_step_grid(None);
        self.cache
            .lock()
            .expect("tape cache poisoned")
            .entries
            .clear();
    }

    /// `{"steps": int | None, "calls": int, "calls_over_tol": int, "max_err_norm": float}`.
    fn step_grid_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let stats = self.inner.grid_stats();
        let d = PyDict::new(py);
        match self.inner.step_grid() {
            Some(g) => d.set_item("steps", g.len())?,
            None => d.set_item("steps", py.None())?,
        }
        d.set_item("calls", stats.calls)?;
        d.set_item("calls_over_tol", stats.calls_over_tol)?;
        d.set_item("max_err_norm", stats.max_err_norm)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "Problem(n_free={}, export='{}')",
            self.inner.n_free(),
            self.export
        )
    }
}

fn free_paths(free: &Bound<'_, PyAny>) -> PyResult<Vec<ParamPath>> {
    let mut out = Vec::new();
    for item in free.try_iter()? {
        let item = item?;
        let parts: Vec<String> = match item.extract::<String>() {
            Ok(s) => vec![s],
            Err(_) => item.extract()?,
        };
        out.push(ParamPath::new(parts).map_err(pe)?);
    }
    Ok(out)
}

/// Build a `Problem` (spec section 6.1): `compiled` run as the keyword arguments say (as
/// `CompiledModel.run`), scored by `targets`, with the `free` parameter paths as `theta`.
/// `export` is `"loglik"`, `"targets"` or `"outputs"` (then `export_names` lists the outputs).
/// `observation` is passed to `ProblemBuilder::observation` (same values as `CompiledModel.run`):
/// it sets the mode of the `outputs=` set for this call and has no effect when `outputs` is not
/// given.
#[pyfunction]
#[pyo3(signature = (compiled, targets, *, t0, dt, t1=None, steps=None, solver=None, rtol=None,
                    atol=None, max_steps=None, outputs=None, save=None, fixed=None, y0=None,
                    free=None, export="loglik", export_names=None, drop_unused_free=false, jumps=None, observation=None))]
#[allow(clippy::too_many_arguments)]
fn build_problem(
    py: Python<'_>,
    compiled: &Bound<'_, PyCompiledModel>,
    targets: &Bound<'_, PyTargetSet>,
    t0: f64,
    dt: f64,
    t1: Option<f64>,
    steps: Option<usize>,
    solver: Option<&Bound<'_, PyAny>>,
    rtol: Option<f64>,
    atol: Option<f64>,
    max_steps: Option<usize>,
    outputs: Option<&Bound<'_, PyAny>>,
    save: Option<&Bound<'_, PyAny>>,
    fixed: Option<&Bound<'_, PyAny>>,
    y0: Option<&Bound<'_, PyAny>>,
    free: Option<&Bound<'_, PyAny>>,
    export: &str,
    export_names: Option<Vec<String>>,
    drop_unused_free: bool,
    jumps: Option<&Bound<'_, PyAny>>,
    observation: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyProblem> {
    let observation = observation_of(observation)?;
    if t1.is_some() == steps.is_some() {
        return Err(PyValueError::new_err("Provide exactly one of t1 or steps."));
    }
    let spec = RunSpec {
        t0,
        end: match (t1, steps) {
            (Some(t), _) => End::T1(t),
            (None, Some(n)) => End::Steps(n),
            (None, None) => unreachable!("checked above"),
        },
        dt,
        solver: solver_of(solver, rtol, atol)?,
        max_steps,
        jumps: jumps_of(jumps)?,
    };
    let set: Option<OutputSet> = match outputs.filter(|o| !o.is_none()) {
        Some(o) => Some(
            o.extract::<PyRef<'_, PyOutputSet>>()
                .map_err(|_| {
                    PyTypeError::new_err(format!(
                        "outputs must be an OutputSet, got {}.",
                        type_name(o)
                    ))
                })?
                .inner
                .clone(),
        ),
        None => None,
    };
    let base = match save.filter(|s| !s.is_none()) {
        Some(s) => s
            .extract::<PyRef<'_, PySavePlan>>()
            .map_err(|_| {
                PyTypeError::new_err(format!("save must be a SavePlan, got {}.", type_name(s)))
            })?
            .0
            .clone(),
        None => Default::default(),
    };
    let values: ParamValues = match fixed.filter(|f| !f.is_none()) {
        Some(f) => param_values(f)?,
        None => ParamValues::default(),
    };
    let y0: Option<Vec<f64>> = match y0.filter(|y| !y.is_none()) {
        Some(y) => Some(f64_vec(y)?),
        None => None,
    };
    let cm = compiled.get().inner.clone();
    let paths = match free.filter(|f| !f.is_none()) {
        Some(f) => free_paths(f)?,
        None => cm
            .params()
            .entries()
            .map(|(p, _)| p.clone())
            .collect::<Vec<_>>(),
    };
    let exp = match export {
        "loglik" => Export::LogLik,
        "targets" => Export::Targets,
        "outputs" => Export::Outputs(
            export_names
                .ok_or_else(|| {
                    PyValueError::new_err("export='outputs' needs export_names (a list of names).")
                })?
                .iter()
                .map(|n| Arc::<str>::from(n.as_str()))
                .collect(),
        ),
        other => {
            return Err(PyValueError::new_err(format!(
                "export must be 'loglik', 'targets' or 'outputs', got '{other}'."
            )));
        }
    };
    let tset = targets.get().inner.clone();
    let problem = py
        .detach(move || {
            let mut b = ProblemBuilder::new(&cm, spec)
                .targets(&tset)
                .base(base)
                .free(paths)
                .fixed(values)
                .drop_unused(drop_unused_free)
                .export(exp)
                .observation(observation);
            if let Some(o) = &set {
                b = b.outputs(o);
            }
            if let Some(y) = y0 {
                b = b.y0(y);
            }
            b.build()
        })
        .map_err(pe)?;
    let export_len = problem.export_len().map_err(pe)?;
    Ok(PyProblem {
        inner: Box::leak(Box::new(problem)),
        export: export.to_string(),
        export_len,
        cache: Mutex::new(TapeCache {
            cap: 256,
            entries: VecDeque::new(),
        }),
    })
}

/// Add this file's classes and functions to the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTarget>()?;
    m.add_class::<PyTargetSet>()?;
    m.add_class::<PyProblem>()?;
    m.add_function(wrap_pyfunction!(build_problem, m)?)?;
    m.add_function(wrap_pyfunction!(normal_tolerance_sd, m)?)?;
    Ok(())
}
