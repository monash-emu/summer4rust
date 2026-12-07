//! Running and outputs (spec section 2.4): the save quantities (`Compartments`, `FlowMass`,
//! `GroupedOutput`, `SavedExpr`), `SaveRequest` and `SavePlan`, `Output` with its eager query
//! surface, `PropertyData`, `TimeAxis`, `OutputSet`, `Result` and `SolverInfo`, and the `run`
//! driver behind `CompiledModel.run`.
//!
//! Every method forwards to `summer4-model` or `summer4-outputs`; the only logic here is
//! argument conversion. The GIL is released around planning, the solve and `OutputSet`
//! evaluation; inputs are copied into Rust-owned values first (spec section 5). Arrays that go
//! out are read-only and cached per object, so two reads of `output.array()` share memory.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

use numpy::{IntoPyArray, PyArray1, PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::{
    PyAttributeError, PyKeyError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyNotImplemented, PyTuple};
use summer4_expr::post::Quantity;
use summer4_expr::{BinaryOp, Expr, ExtraParams, Node, Op, ParamValues, Post, UnaryOp};
use summer4_model::{
    CompiledModel, End, Jumps, PlanOptions, RunSpec, SavePlan, SaveSchedule, SavedModel,
    SolverChoice,
};
use summer4_outputs::axes::{AxisName, Labels, Strata};
use summer4_outputs::repr::{dims_repr, shape_repr};
use summer4_outputs::{FlowValues, Naming, Observation, OutMeta, Output, OutputSet, TimeAxis};
use summer4_solve::{Method, Status};
use summer4_taxonomy::{EdgeSelector, PropRef, Property, PropertyMap, Side, Trait};

use crate::convert::{f64_vec, freeze};
use crate::errors::AsPyErr;
use crate::expr::{PyExpr, bool_mask, node_of, quad_rule, rolling_how, side_of};
use crate::flows::comp_sel;
use crate::model::param_values;
use crate::taxonomy::{PyProperty, PyPropertyMap, PySel, PySelector, extract_sel, trait_to_py};

fn pe<E: AsPyErr>(e: E) -> PyErr {
    e.into_pyerr()
}

pub(crate) fn type_name(obj: &Bound<'_, PyAny>) -> String {
    obj.get_type()
        .name()
        .map(|n| n.to_string())
        .unwrap_or_else(|_| "object".into())
}

/// Python's `repr` of a list of strings: `['a', 'b']`.
fn str_list_repr<S: AsRef<str>>(items: &[S]) -> String {
    format!(
        "[{}]",
        items
            .iter()
            .map(|s| format!("'{}'", s.as_ref()))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn not_implemented(py: Python<'_>) -> Py<PyAny> {
    PyNotImplemented::get(py).to_owned().into_any().unbind()
}

/// Return the object cached in `cell`, making it first if needed.
fn cached<'py, T>(
    py: Python<'py>,
    cell: &OnceLock<Py<T>>,
    make: impl FnOnce() -> PyResult<Bound<'py, T>>,
) -> PyResult<Bound<'py, T>> {
    if let Some(p) = cell.get() {
        return Ok(p.bind(py).clone());
    }
    let b = make()?;
    let _ = cell.set(b.clone().unbind());
    Ok(cell.get().expect("set above").bind(py).clone())
}

/// A read-only array of `shape` that takes ownership of `data` (no copy).
fn array_nd(
    py: Python<'_>,
    data: Vec<f64>,
    shape: Vec<usize>,
) -> PyResult<Bound<'_, PyArrayDyn<f64>>> {
    freeze(data.into_pyarray(py).reshape(shape)?)
}

// ------------------------------------------------------------------------------------------
// Save quantities
// ------------------------------------------------------------------------------------------

fn quantity_obj(py: Python<'_>, q: Quantity) -> PyResult<Bound<'_, PyAny>> {
    Ok(Bound::new(py, PyExpr(Arc::new(Node::Saved(q))))?.into_any())
}

/// The save quantity an expression stands for (`Compartments(...)`, `FlowMass(...)`, ...).
pub(crate) fn quantity_of(obj: &Bound<'_, PyAny>) -> PyResult<Quantity> {
    if let Ok(e) = obj.extract::<PyRef<'_, PyExpr>>()
        && let Node::Saved(q) = &*e.0
    {
        return Ok(q.clone());
    }
    Err(PyTypeError::new_err(format!(
        "Unknown quantity {}.",
        type_name(obj)
    )))
}

/// `Compartments(where=None, group_by=None)`: save compartment values, optionally filtered and
/// summed by a property at save time.
#[pyfunction]
#[pyo3(name = "Compartments", signature = (r#where=None, group_by=None))]
fn compartments_fn<'py>(
    py: Python<'py>,
    r#where: Option<&Bound<'py, PyAny>>,
    group_by: Option<PyRef<'py, PyProperty>>,
) -> PyResult<Bound<'py, PyAny>> {
    let where_ = match r#where {
        Some(w) if !w.is_none() => Some(comp_sel(w)?),
        _ => None,
    };
    quantity_obj(
        py,
        Quantity::Compartments {
            where_,
            group_by: group_by.map(|p| p.0.clone()),
        },
    )
}

/// `FlowMass(flow, where=None, group_by=None)`: save per-edge flow mass. `flow` is a name or a
/// tuple of names (summed); `where` an edge selector (`Source`, `Dest`); `group_by`
/// `(property, "source" | "dest")`.
#[pyfunction]
#[pyo3(name = "FlowMass", signature = (flow, r#where=None, group_by=None))]
fn flow_mass_fn<'py>(
    py: Python<'py>,
    flow: &Bound<'py, PyAny>,
    r#where: Option<&Bound<'py, PyAny>>,
    group_by: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let names: Vec<String> = match flow.extract::<String>() {
        Ok(s) => vec![s],
        Err(_) => flow.extract::<Vec<String>>().unwrap_or_default(),
    };
    if names.is_empty() || names.iter().any(|n| n.is_empty()) {
        return Err(PyValueError::new_err(format!(
            "FlowMass.flow must name at least one flow, got {}.",
            flow.repr()?
        )));
    }
    let mut seen = names.clone();
    seen.sort();
    seen.dedup();
    if seen.len() != names.len() {
        let tup = PyTuple::new(py, &names)?;
        return Err(PyValueError::new_err(format!(
            "FlowMass.flow repeats a name: {}.",
            tup.repr()?
        )));
    }
    let where_: Option<EdgeSelector> = match r#where {
        None => None,
        Some(w) if w.is_none() => None,
        Some(w) if w.is_instance_of::<PySelector>() => match extract_sel(w)? {
            PySel::Edge(e) => Some(e),
            PySel::Comp(_) => {
                return Err(PyTypeError::new_err(
                    "FlowMass where= takes an edge selector (Source / Dest), not a compartment selector.",
                ));
            }
        },
        Some(_) => {
            return Err(PyNotImplementedError::new_err(
                "FlowMass where= with a boolean mask is not supported by summer4rust; use a \
                 Source / Dest selector.",
            ));
        }
    };
    let group_by: Option<(Property, Side)> = match group_by {
        None => None,
        Some(g) if g.is_none() => None,
        Some(g) => {
            let (p, s): (PyProperty, String) = g.extract().map_err(|_| {
                PyTypeError::new_err("FlowMass group_by must be (property, 'source' | 'dest').")
            })?;
            Some((p.0, side_of(&s)?))
        }
    };
    quantity_obj(
        py,
        Quantity::FlowMass {
            flows: names.iter().map(|n| Arc::<str>::from(n.as_str())).collect(),
            where_,
            group_by,
        },
    )
}

/// `GroupedOutput(name)`: save a `Capture`d grouped rate by name.
#[pyfunction]
#[pyo3(name = "GroupedOutput")]
fn grouped_output_fn<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    quantity_obj(py, Quantity::GroupedOutput(Arc::from(name)))
}

/// `SavedExpr(expr, over=None)`: save a rate expression at every save time; `over` names the
/// property of a grouped value (inferred when omitted).
#[pyfunction]
#[pyo3(name = "SavedExpr", signature = (expr, over=None))]
fn saved_expr_fn<'py>(
    py: Python<'py>,
    expr: &Bound<'py, PyAny>,
    over: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let Ok(e) = expr.extract::<PyRef<'_, PyExpr>>() else {
        return Err(PyTypeError::new_err(format!(
            "SavedExpr needs a rate expression, got {}.",
            type_name(expr)
        )));
    };
    let over = match over {
        None => None,
        Some(o) if o.is_none() => None,
        Some(o) => Some(
            o.extract::<PyProperty>()
                .map_err(|_| {
                    PyTypeError::new_err(format!("over must be a Property, got {}.", type_name(o)))
                })?
                .0,
        ),
    };
    quantity_obj(
        py,
        Quantity::SavedExpr {
            expr: e.0.clone(),
            over,
        },
    )
}

// ------------------------------------------------------------------------------------------
// SaveRequest and SavePlan
// ------------------------------------------------------------------------------------------

fn times_arg(ts: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Arc<[f64]>>> {
    match ts {
        None => Ok(None),
        Some(t) if t.is_none() => Ok(None),
        Some(t) => Ok(Some(f64_vec(t)?.into())),
    }
}

fn times_obj<'py>(
    py: Python<'py>,
    ts: &Option<Arc<[f64]>>,
) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
    ts.as_ref()
        .map(|t| crate::convert::array1(py, t.to_vec()))
        .transpose()
}

/// One named save in a `SavePlan`: a quantity and optionally its own save times.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "SaveRequest",
    module = "summer4rust"
)]
pub struct PySaveRequest {
    what: Quantity,
    ts: Option<Arc<[f64]>>,
}

#[pymethods]
impl PySaveRequest {
    #[new]
    #[pyo3(signature = (what, ts=None))]
    fn new(what: &Bound<'_, PyAny>, ts: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        Ok(PySaveRequest {
            what: quantity_of(what)?,
            ts: times_arg(ts)?,
        })
    }

    /// The quantity.
    #[getter]
    fn what<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        quantity_obj(py, self.what.clone())
    }

    /// The request's own save times, or `None` for the plan's default grid.
    #[getter]
    fn ts<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        times_obj(py, &self.ts)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .extract::<PyRef<'_, PySaveRequest>>()
            .is_ok_and(|o| o.what == self.what && o.ts == self.ts)
    }

    fn __repr__(&self) -> String {
        format!("SaveRequest(what={:?}, ts={:?})", self.what, self.ts)
    }
}

fn request_of(v: &Bound<'_, PyAny>) -> PyResult<(Quantity, Option<Arc<[f64]>>)> {
    if let Ok(r) = v.extract::<PyRef<'_, PySaveRequest>>() {
        return Ok((r.what.clone(), r.ts.clone()));
    }
    Ok((quantity_of(v)?, None))
}

/// What to keep from a solve. An empty plan is `EVERYTHING`: the compartments, every flow and
/// every capture.
#[pyclass(frozen, skip_from_py_object, name = "SavePlan", module = "summer4rust")]
#[derive(Clone)]
pub struct PySavePlan(pub SavePlan);

#[pymethods]
impl PySavePlan {
    #[new]
    #[pyo3(signature = (requests=None, ts=None, dense=false, solver_stats=true))]
    fn new(
        requests: Option<&Bound<'_, PyAny>>,
        ts: Option<&Bound<'_, PyAny>>,
        dense: bool,
        solver_stats: bool,
    ) -> PyResult<Self> {
        if dense {
            return Err(PyNotImplementedError::new_err(
                "SavePlan(dense=True) is not supported by summer4rust (N23).",
            ));
        }
        if !solver_stats {
            return Err(PyNotImplementedError::new_err(
                "SavePlan(solver_stats=False) is not supported by summer4rust (N23); solver \
                 statistics are always reported.",
            ));
        }
        let mut plan = SavePlan::default();
        if let Some(r) = requests
            && !r.is_none()
        {
            for item in r.call_method0("items")?.try_iter()? {
                let (k, v): (String, Bound<'_, PyAny>) = item?.extract()?;
                let (what, ts) = request_of(&v)?;
                plan.requests
                    .insert(k.as_str().into(), summer4_model::SaveRequest { what, ts });
            }
        }
        plan.ts = times_arg(ts)?;
        Ok(PySavePlan(plan))
    }

    /// The requests as `{key: SaveRequest}` (empty for `EVERYTHING`); may list hidden
    /// `__cumulative` requests (B6).
    #[getter]
    fn requests<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, r) in &self.0.requests {
            d.set_item(
                &**k,
                Bound::new(
                    py,
                    PySaveRequest {
                        what: r.what.clone(),
                        ts: r.ts.clone(),
                    },
                )?,
            )?;
        }
        Ok(d)
    }

    /// The plan-level save times, or `None`.
    #[getter]
    fn ts<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
        times_obj(py, &self.0.ts)
    }

    /// Always `False` (dense output is not supported, N23).
    #[getter]
    fn dense(&self) -> bool {
        false
    }

    /// Always `True` (solver statistics are always reported, N23).
    #[getter]
    fn solver_stats(&self) -> bool {
        true
    }

    /// The names of the flows this plan materialises, as a frozenset.
    fn flow_reads<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let names: Vec<String> = self.0.flow_reads().iter().map(|n| n.to_string()).collect();
        py.import("builtins")?.getattr("frozenset")?.call1((names,))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        let Ok(o) = other.extract::<PyRef<'_, PySavePlan>>() else {
            return false;
        };
        let (a, b) = (&self.0, &o.0);
        a.ts == b.ts
            && a.requests.len() == b.requests.len()
            && a.requests.iter().all(|(k, r)| {
                b.requests
                    .get(k)
                    .is_some_and(|s| s.what == r.what && s.ts == r.ts)
            })
    }

    fn __hash__(&self) -> u64 {
        let mut h = DefaultHasher::new();
        let mut keys: Vec<&Arc<str>> = self.0.requests.keys().collect();
        keys.sort();
        for k in keys {
            k.hash(&mut h);
            let r = &self.0.requests[k];
            r.what.hash(&mut h);
            r.ts.as_ref()
                .map(|t| t.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
                .hash(&mut h);
        }
        h.finish()
    }

    fn __repr__(&self) -> String {
        if self.0.requests.is_empty() {
            return "SavePlan(requests={})".into();
        }
        format!(
            "SavePlan(requests={:?}, ts={:?})",
            self.0.requests, self.0.ts
        )
    }
}

// ------------------------------------------------------------------------------------------
// TimeAxis, PropertyData
// ------------------------------------------------------------------------------------------

/// The save times of an output (no epoch: calendar axes are not supported, N25).
#[pyclass(frozen, skip_from_py_object, name = "TimeAxis", module = "summer4rust")]
pub struct PyTimeAxis {
    axis: TimeAxis,
    cache: OnceLock<Py<PyArray1<f64>>>,
}

impl PyTimeAxis {
    fn make(py: Python<'_>, values: Arc<[f64]>) -> PyResult<Py<PyTimeAxis>> {
        Py::new(
            py,
            PyTimeAxis {
                axis: TimeAxis::new(values),
                cache: OnceLock::new(),
            },
        )
    }
}

#[pymethods]
impl PyTimeAxis {
    /// The times, a read-only float64 array.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        cached(py, &self.cache, || {
            crate::convert::array1(py, self.axis.values.to_vec())
        })
    }

    /// Always `None`: epochs are not supported (N25).
    #[getter]
    fn epoch(&self) -> Option<i32> {
        None
    }

    fn __len__(&self) -> usize {
        self.axis.len()
    }

    fn __repr__(&self) -> String {
        format!("TimeAxis(n={})", self.axis.len())
    }
}

/// Values over a `PropertyMap`: `data` (a numpy array whose last axis follows the map) and the
/// map. `numpy.asarray(pd)` gives `data`.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "PropertyData",
    module = "summer4rust"
)]
pub struct PyPropertyData {
    data: Py<PyAny>,
    pmap: Option<PyPropertyMap>,
    labels: Vec<String>,
}

impl PyPropertyData {
    fn build(
        py: Python<'_>,
        data: Bound<'_, PyAny>,
        pmap: Option<PyPropertyMap>,
        labels: Vec<String>,
    ) -> PyResult<Py<PyPropertyData>> {
        Py::new(
            py,
            PyPropertyData {
                data: data.unbind(),
                pmap,
                labels,
            },
        )
    }
}

/// A compartment-state vector as `PropertyData`.
pub fn state_data(py: Python<'_>, y: Vec<f64>, pmap: &PropertyMap) -> PyResult<Py<PyPropertyData>> {
    let n = y.len();
    let arr = array_nd(py, y, vec![n])?;
    PyPropertyData::build(
        py,
        arr.into_any(),
        Some(PyPropertyMap(Arc::new(pmap.clone()))),
        pmap.labels(),
    )
}

#[pymethods]
impl PyPropertyData {
    #[new]
    fn new(
        py: Python<'_>,
        pmap: PyRef<'_, PyPropertyMap>,
        data: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let np = py.import("numpy")?;
        let arr = np.call_method1("asarray", (data, np.getattr("float64")?))?;
        let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
        let size = pmap.0.size();
        if shape.last().copied() != Some(size) {
            return Err(PyValueError::new_err(format!(
                "PropertyData data has shape {}, but the map has {size} entries on its last axis.",
                shape_repr(&shape)
            )));
        }
        Ok(PyPropertyData {
            data: arr.unbind(),
            labels: pmap.0.labels(),
            pmap: Some(pmap.clone()),
        })
    }

    /// The values (a numpy array, last axis follows the map).
    #[getter]
    fn data(&self, py: Python<'_>) -> Py<PyAny> {
        self.data.clone_ref(py)
    }

    /// The `PropertyMap` the last axis follows (`None` for flow edges: use `labels()`).
    #[getter]
    fn pmap(&self) -> Option<PyPropertyMap> {
        self.pmap.clone()
    }

    /// Shape of `data`.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.data.bind(py).getattr("shape")
    }

    /// Number of dimensions of `data`.
    #[getter]
    fn ndim(&self, py: Python<'_>) -> PyResult<usize> {
        self.data.bind(py).getattr("ndim")?.extract()
    }

    /// One label per entry of the last axis.
    fn labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.labels)
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let _ = copy;
        let a = self.data.bind(py);
        match dtype {
            Some(d) if !d.is_none() => a.call_method1("astype", (d,)),
            _ => Ok(a.clone()),
        }
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.data.bind(py).len()
    }

    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.data.bind(py).get_item(key)
    }

    /// Other attributes (`sum`, `mean`, ...) come from `data`.
    fn __getattr__<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        if name.starts_with('_') {
            return Err(PyAttributeError::new_err(name.to_string()));
        }
        self.data.bind(py).getattr(name)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "PropertyData(shape={})",
            self.data.bind(py).getattr("shape")?.repr()?
        ))
    }
}

// ------------------------------------------------------------------------------------------
// Output
// ------------------------------------------------------------------------------------------

/// A quantity from a solve: times, an optional strata axis and the values, with summer4's
/// eager query surface (`select`, `sum_by`, `at`, `integrate`, ...).
#[pyclass(frozen, skip_from_py_object, name = "Output", module = "summer4rust")]
pub struct PyOutput {
    /// The output.
    pub inner: Output,
    array: OnceLock<Py<PyArrayDyn<f64>>>,
    times: OnceLock<Py<PyTimeAxis>>,
}

fn wrap(py: Python<'_>, o: Output) -> PyResult<Py<PyOutput>> {
    Py::new(
        py,
        PyOutput {
            inner: o,
            array: OnceLock::new(),
            times: OnceLock::new(),
        },
    )
}

enum PropHold {
    Name(String),
    Prop(Property),
}

impl PropHold {
    fn as_ref(&self) -> PropRef<'_> {
        match self {
            PropHold::Name(n) => PropRef::Name(n),
            PropHold::Prop(p) => PropRef::Prop(p),
        }
    }
}

fn prop_holds(props: &Bound<'_, PyTuple>) -> PyResult<Vec<PropHold>> {
    props
        .iter()
        .map(|p| {
            if let Ok(s) = p.extract::<String>() {
                Ok(PropHold::Name(s))
            } else if let Ok(pp) = p.extract::<PyProperty>() {
                Ok(PropHold::Prop(pp.0))
            } else {
                Err(PyTypeError::new_err(format!(
                    "Expected a Property or a property name, got {}.",
                    type_name(&p)
                )))
            }
        })
        .collect()
}

fn is_arraylike(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    if obj.is_instance_of::<PyBool>()
        || obj.is_instance_of::<PyInt>()
        || obj.is_instance_of::<PyFloat>()
        || obj.is_instance_of::<PyList>()
        || obj.is_instance_of::<PyTuple>()
    {
        return Ok(true);
    }
    let np = obj.py().import("numpy")?;
    Ok(obj.is_instance(&np.getattr("ndarray")?)? || obj.is_instance(&np.getattr("generic")?)?)
}

impl PyOutput {
    fn labels_vec(&self) -> Vec<String> {
        self.inner.labels()
    }

    fn array_obj<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        cached(py, &self.array, || {
            array_nd(py, self.inner.values.to_vec(), self.inner.shape())
        })
    }

    /// Run `f` on the output, with the GIL released when the output is large.
    fn run<F>(&self, py: Python<'_>, f: F) -> PyResult<Py<PyOutput>>
    where
        F: FnOnce(&Output) -> summer4_outputs::Result<Output> + Send,
    {
        let r = if self.inner.values.len() > 10_000 {
            py.detach(|| f(&self.inner))
        } else {
            f(&self.inner)
        };
        wrap(py, r.map_err(pe)?)
    }

    fn binop(
        &self,
        other: &Bound<'_, PyAny>,
        op: BinaryOp,
        reflected: bool,
    ) -> PyResult<Py<PyAny>> {
        let py = other.py();
        if let Ok(o) = other.extract::<PyRef<'_, PyOutput>>() {
            let out = if reflected {
                o.inner.binary(op, &self.inner)
            } else {
                self.inner.binary(op, &o.inner)
            };
            return Ok(wrap(py, out.map_err(pe)?)?.into_any());
        }
        if is_arraylike(other)? {
            let c = f64_vec(other)?;
            let out = self.inner.binary_array(op, &c, reflected).map_err(pe)?;
            return Ok(wrap(py, out)?.into_any());
        }
        Ok(not_implemented(py))
    }
}

#[pymethods]
impl PyOutput {
    /// `Output(times, values, dims)`: an output from a `TimeAxis` (or an array of times),
    /// values (an array, or `PropertyData` to keep labels) and dim names such as
    /// `("time", "group")`. Solves make their own outputs; this builds one by hand.
    #[new]
    #[pyo3(signature = (times, values, dims))]
    fn new(
        py: Python<'_>,
        times: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
        dims: Vec<String>,
    ) -> PyResult<Self> {
        let ts: Arc<[f64]> = match times.extract::<PyRef<'_, PyTimeAxis>>() {
            Ok(t) => t.axis.values.clone(),
            Err(_) => f64_vec(times)?.into(),
        };
        let (data, pmap) = match values.extract::<PyRef<'_, PyPropertyData>>() {
            Ok(pd) => (pd.data.bind(py).clone(), pd.pmap.clone()),
            Err(_) => (values.clone(), None),
        };
        let np = py.import("numpy")?;
        let arr = np.call_method1("asarray", (&data, np.getattr("float64")?))?;
        let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
        let timed = dims.first().map(String::as_str) == Some("time");
        if dims.len() > usize::from(timed) + 1 {
            return Err(PyValueError::new_err(format!(
                "Output dims {} must be ('time',), ('time', <axis>), (<axis>,) or ().",
                dims_repr(&dims)
            )));
        }
        let strata = dims.get(usize::from(timed)).map(|n| {
            let width = shape.last().copied().unwrap_or(1);
            Strata {
                name: match n.as_str() {
                    "compartment" => AxisName::Compartment,
                    "edge" => AxisName::Edge,
                    "group" => AxisName::Group,
                    other => AxisName::Prop(Arc::from(other)),
                },
                width,
                labels: pmap.map(|m| Labels::Map(m.0.clone())),
            }
        });
        let meta = OutMeta {
            times: TimeAxis::new(ts),
            timed,
            strata,
        };
        if shape != meta.shape() {
            return Err(PyValueError::new_err(format!(
                "Output values have shape {}, but dims {} with {} times need shape {}.",
                shape_repr(&shape),
                dims_repr(&dims),
                meta.times.len(),
                shape_repr(&meta.shape())
            )));
        }
        let inner = Output::new(meta, f64_vec(&arr)?).map_err(pe)?;
        Ok(PyOutput {
            inner,
            array: OnceLock::new(),
            times: OnceLock::new(),
        })
    }

    /// The save times.
    #[getter]
    fn times<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTimeAxis>> {
        cached(py, &self.times, || {
            Ok(PyTimeAxis::make(py, self.inner.meta.times.values.clone())?.into_bound(py))
        })
    }

    /// `PropertyData` when the output has labels, else a read-only numpy array.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let arr = self.array_obj(py)?;
        let Some(labels) = self
            .inner
            .meta
            .strata
            .as_ref()
            .and_then(|s| s.labels.as_ref())
        else {
            return Ok(arr.into_any());
        };
        let pmap = match labels {
            Labels::Map(m) => Some(PyPropertyMap(m.clone())),
            Labels::Edges { .. } => None,
        };
        Ok(
            PyPropertyData::build(py, arr.into_any(), pmap, self.labels_vec())?
                .into_bound(py)
                .into_any(),
        )
    }

    /// Dimension names, such as `('time', 'compartment')`.
    #[getter]
    fn dims<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.dims())
    }

    /// Shape of the values.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.shape())
    }

    /// One label per strata column (`state=S`, or `state=S -> state=I` for edges); empty when
    /// the output has no labels.
    fn labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.labels_vec())
    }

    /// The values as a read-only array, axes in `dims` order.
    fn array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
        self.array_obj(py)
    }

    /// The value of a 0-d output.
    fn scalar(&self) -> PyResult<f64> {
        self.inner.scalar().map_err(pe)
    }

    /// This output's times, dims and labels with new `values` of the same shape.
    fn with_values(&self, py: Python<'_>, values: &Bound<'_, PyAny>) -> PyResult<Py<PyOutput>> {
        if values.extract::<PyRef<'_, PyOutput>>().is_ok() {
            return Err(PyTypeError::new_err(
                "with_values() takes an array, not an Output. Combine Outputs directly, or pass \
                 other.array().",
            ));
        }
        let data = match values.extract::<PyRef<'_, PyPropertyData>>() {
            Ok(pd) => pd.data.bind(py).clone(),
            Err(_) => values.clone(),
        };
        let np = py.import("numpy")?;
        let arr = np.call_method1("asarray", (&data, np.getattr("float64")?))?;
        let got: Vec<usize> = arr.getattr("shape")?.extract()?;
        let want = self.inner.shape();
        if got != want {
            return Err(PyValueError::new_err(format!(
                "with_values() got shape {}; this output (dims {}) has shape {}.",
                shape_repr(&got),
                dims_repr(&self.inner.dims()),
                shape_repr(&want)
            )));
        }
        let flat = f64_vec(&arr)?;
        wrap(py, Output::new(self.inner.meta.clone(), flat).map_err(pe)?)
    }

    /// Keep the strata where `sel` is Kleene-true: a compartment selector, an edge selector
    /// (`Source` / `Dest`, on a flow output) or a boolean mask.
    fn select(&self, py: Python<'_>, sel: &Bound<'_, PyAny>) -> PyResult<Py<PyOutput>> {
        if sel.is_instance_of::<PySelector>() {
            match extract_sel(sel)? {
                PySel::Comp(s) => self.run(py, move |o| o.select(&s)),
                PySel::Edge(s) => self.run(py, move |o| o.select_edges(&s)),
            }
        } else {
            let mask = bool_mask(sel)?;
            self.run(py, move |o| o.select_mask(&mask))
        }
    }

    /// Sum across the strata keeping time and the traits of `props`; `side` is `"source"` or
    /// `"dest"` and required for a flow output with properties.
    #[pyo3(signature = (*props, side=None))]
    fn sum_by(
        &self,
        py: Python<'_>,
        props: &Bound<'_, PyTuple>,
        side: Option<&str>,
    ) -> PyResult<Py<PyOutput>> {
        let holds = prop_holds(props)?;
        let side = side.map(side_of).transpose()?;
        if holds.is_empty() && side.is_some() {
            return Err(PyValueError::new_err(
                "side= is only valid with properties to keep.",
            ));
        }
        self.run(py, move |o| {
            let refs: Vec<PropRef<'_>> = holds.iter().map(PropHold::as_ref).collect();
            o.sum_by(&refs, side)
        })
    }

    /// The nearest save time, as a time-free output.
    fn at(&self, py: Python<'_>, when: f64) -> PyResult<Py<PyOutput>> {
        self.run(py, move |o| o.at(when))
    }

    /// Linear interpolation onto `ts` (an exact gather on the grid).
    fn at_times(&self, py: Python<'_>, ts: &Bound<'_, PyAny>) -> PyResult<Py<PyOutput>> {
        let ts = f64_vec(ts)?;
        self.run(py, move |o| o.at_times(&ts))
    }

    /// Running sum along time, zero outside `[start, end]`.
    #[pyo3(signature = (*, start=None, end=None))]
    fn cumsum(
        &self,
        py: Python<'_>,
        start: Option<f64>,
        end: Option<f64>,
    ) -> PyResult<Py<PyOutput>> {
        self.run(py, move |o| o.cumsum(start, end))
    }

    /// Running trapezoid integral on the same save times.
    #[pyo3(signature = (*, start=None, end=None, method="trapezoid"))]
    fn cumulative_integral(
        &self,
        py: Python<'_>,
        start: Option<f64>,
        end: Option<f64>,
        method: &str,
    ) -> PyResult<Py<PyOutput>> {
        if method != "trapezoid" {
            return Err(PyValueError::new_err(format!(
                "cumulative_integral supports method='trapezoid' only, got '{method}'."
            )));
        }
        self.run(py, move |o| o.cumulative_integral(start, end))
    }

    /// summer2's flow convention: `out[0] = x[0]`, `out[i] = (x[i] + x[i-1]) / 2`.
    fn midpoint(&self, py: Python<'_>) -> PyResult<Py<PyOutput>> {
        self.run(py, |o| o.midpoint())
    }

    /// One integral per save interval.
    #[pyo3(signature = (method="trapezoid"))]
    fn integrate_intervals(&self, py: Python<'_>, method: &str) -> PyResult<Py<PyOutput>> {
        let rule = quad_rule(method)?;
        self.run(py, move |o| o.integrate_intervals(rule))
    }

    /// The integral over the whole window (a time-free output).
    #[pyo3(signature = (method="trapezoid"))]
    fn integrate(&self, py: Python<'_>, method: &str) -> PyResult<Py<PyOutput>> {
        let rule = quad_rule(method)?;
        self.run(py, move |o| o.integrate(rule))
    }

    /// Rolling `"sum"` or `"mean"` along time.
    #[pyo3(signature = (window, *, how=None, center=false, min_periods=None))]
    fn rolling(
        &self,
        py: Python<'_>,
        window: usize,
        how: Option<&Bound<'_, PyAny>>,
        center: bool,
        min_periods: Option<usize>,
    ) -> PyResult<Py<PyOutput>> {
        let how = match how {
            Some(h) => rolling_how(h)?,
            None => summer4_expr::post::RollingHow::Mean,
        };
        self.run(py, move |o| o.rolling(window, how, center, min_periods))
    }

    /// A polars `DataFrame` (needs the `frames` extra); column names match summer4's.
    fn to_frame<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.py()
            .import("summer4rust.frames")?
            .call_method1("to_frame", (slf,))
    }

    /// A pandas `DataFrame` indexed by `time` (needs the `frames` extra).
    fn to_pandas<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.py()
            .import("summer4rust.frames")?
            .call_method1("to_pandas", (slf,))
    }

    // --- arithmetic -------------------------------------------------------------------

    fn __neg__(&self, py: Python<'_>) -> PyResult<Py<PyOutput>> {
        wrap(py, self.inner.unary(UnaryOp::Neg))
    }
    fn __abs__(&self, py: Python<'_>) -> PyResult<Py<PyOutput>> {
        wrap(py, self.inner.unary(UnaryOp::Abs))
    }
    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binop(other, BinaryOp::Add, false)
    }
    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binop(other, BinaryOp::Add, true)
    }
    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binop(other, BinaryOp::Sub, false)
    }
    fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binop(other, BinaryOp::Sub, true)
    }
    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binop(other, BinaryOp::Mul, false)
    }
    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binop(other, BinaryOp::Mul, true)
    }
    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binop(other, BinaryOp::Div, false)
    }
    fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binop(other, BinaryOp::Div, true)
    }
    fn __pow__(
        &self,
        other: &Bound<'_, PyAny>,
        _modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.binop(other, BinaryOp::Pow, false)
    }
    fn __rpow__(
        &self,
        other: &Bound<'_, PyAny>,
        _modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.binop(other, BinaryOp::Pow, true)
    }

    /// NumPy ufunc dispatch for the closed op set (`np.exp(output)`, `np.maximum(output, 0)`).
    #[pyo3(signature = (ufunc, method, *inputs, **kwargs))]
    fn __array_ufunc__(
        &self,
        py: Python<'_>,
        ufunc: &Bound<'_, PyAny>,
        method: &str,
        inputs: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        if method != "__call__" || kwargs.is_some_and(|k| !k.is_empty()) {
            return Ok(not_implemented(py));
        }
        let name: String = ufunc.getattr("__name__")?.extract()?;
        let op = Op::from_name(&name).map_err(|e| PyTypeError::new_err(e.to_string()))?;
        match (op, inputs.len()) {
            (Op::Unary(u), 1) => Ok(wrap(py, self.inner.unary(u))?.into_any()),
            (Op::Binary(b), 2) => {
                let (a, c) = (inputs.get_item(0)?, inputs.get_item(1)?);
                if let Ok(first) = a.extract::<PyRef<'_, PyOutput>>() {
                    first.binop(&c, b, false)
                } else if let Ok(second) = c.extract::<PyRef<'_, PyOutput>>() {
                    second.binop(&a, b, true)
                } else {
                    Ok(not_implemented(py))
                }
            }
            _ => Ok(not_implemented(py)),
        }
    }

    #[classattr]
    fn __array_priority__() -> f64 {
        1000.0
    }

    fn __repr__(&self) -> String {
        format!(
            "Output(dims={}, shape={})",
            dims_repr(&self.inner.dims()),
            shape_repr(&self.inner.shape())
        )
    }
}

// ------------------------------------------------------------------------------------------
// SolverInfo and Result
// ------------------------------------------------------------------------------------------

/// Solver metadata of one run.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "SolverInfo",
    module = "summer4rust"
)]
#[derive(Clone)]
pub struct PySolverInfo {
    /// `"tsit5"` or `"euler"`.
    #[pyo3(get)]
    solver: Option<String>,
    /// Steps taken (accepted plus rejected).
    #[pyo3(get)]
    num_steps: Option<usize>,
    /// Accepted steps (`None` for Euler).
    #[pyo3(get)]
    num_accepted_steps: Option<usize>,
    /// Rejected steps (`None` for Euler).
    #[pyo3(get)]
    num_rejected_steps: Option<usize>,
    /// `0` on success, `1` when `max_steps` ran out (diffrax's codes).
    #[pyo3(get)]
    result_code: Option<i32>,
    /// The step budget of the solve.
    #[pyo3(get)]
    max_steps: Option<usize>,
    /// Always `False`: dense output is not supported (N23).
    #[pyo3(get)]
    dense: Option<bool>,
}

#[pymethods]
impl PySolverInfo {
    /// Whether the solve reached the end of its window.
    #[getter]
    fn ok(&self) -> bool {
        self.result_code.is_none_or(|c| c == 0)
    }

    /// Always `False`: events are not supported.
    #[getter]
    fn event(&self) -> bool {
        false
    }

    /// Always `None`: events are not supported.
    #[getter]
    fn event_occurred(&self) -> Option<bool> {
        None
    }

    /// Human-readable status.
    #[getter]
    fn message(&self) -> String {
        match self.result_code {
            None => String::new(),
            Some(0) => "successful".into(),
            Some(1) => {
                "The maximum number of solver steps was reached. Try increasing `max_steps`.".into()
            }
            Some(c) => format!("result_code={c}"),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "SolverInfo(solver={:?}, num_steps={:?}, num_accepted_steps={:?}, num_rejected_steps={:?}, result_code={:?}, max_steps={:?}, dense={:?})",
            self.solver,
            self.num_steps,
            self.num_accepted_steps,
            self.num_rejected_steps,
            self.result_code,
            self.max_steps,
            self.dense
        )
    }
}

/// What a run keeps for `OutputSet.evaluate` to reuse.
pub struct RunData {
    raw: summer4_model::RawResult,
    saved: SavedModel,
    base: Arc<CompiledModel>,
    y0: Option<Vec<f64>>,
}

/// Named `Output`s from one solve, with `SolverInfo`, the final state and time.
#[pyclass(frozen, skip_from_py_object, name = "Result", module = "summer4rust")]
pub struct PyRunResult {
    outputs: Py<PyDict>,
    times: Py<PyTimeAxis>,
    solver: Option<Py<PySolverInfo>>,
    final_state: Option<Py<PyPropertyData>>,
    final_time: Option<f64>,
    data: Option<Arc<RunData>>,
}

#[pymethods]
impl PyRunResult {
    /// The named outputs.
    #[getter]
    fn outputs<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        self.outputs.bind(py).clone()
    }

    /// The default save times.
    #[getter]
    fn times(&self, py: Python<'_>) -> Py<PyTimeAxis> {
        self.times.clone_ref(py)
    }

    /// The solver statistics (`None` for an evaluated `OutputSet` result without a solve).
    #[getter]
    fn solver(&self, py: Python<'_>) -> Option<Py<PySolverInfo>> {
        self.solver.as_ref().map(|s| s.clone_ref(py))
    }

    /// The state where integration ended, as `PropertyData`.
    #[getter]
    fn final_state(&self, py: Python<'_>) -> Option<Py<PyPropertyData>> {
        self.final_state.as_ref().map(|s| s.clone_ref(py))
    }

    /// The time where integration ended.
    #[getter]
    fn final_time(&self) -> Option<f64> {
        self.final_time
    }

    /// Named plain arrays (always empty in this release).
    #[getter]
    fn arrays<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        PyDict::new(py)
    }

    fn __getitem__<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        let d = self.outputs.bind(py);
        match d.get_item(key)? {
            Some(v) => Ok(v),
            None => {
                let known: Vec<String> = d
                    .keys()
                    .iter()
                    .map(|k| k.extract::<String>())
                    .collect::<PyResult<_>>()?;
                Err(PyKeyError::new_err(format!(
                    "Unknown result key '{key}'. Known: {}",
                    str_list_repr(&known)
                )))
            }
        }
    }

    fn __contains__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        match key.extract::<String>() {
            Ok(k) => self.outputs.bind(py).contains(k),
            Err(_) => Ok(false),
        }
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.keys(py)?.try_iter().map(|i| i.into_any())
    }

    fn __len__(&self, py: Python<'_>) -> usize {
        self.outputs.bind(py).len()
    }

    /// The output names, in save order.
    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        Ok(self.outputs.bind(py).keys())
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let keys: Vec<String> = self
            .outputs
            .bind(py)
            .keys()
            .iter()
            .filter_map(|k| k.extract().ok())
            .collect();
        format!("Result(keys={})", str_list_repr(&keys))
    }
}

fn outputs_dict<'py>(py: Python<'py>, outs: Vec<(String, Output)>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, o) in outs {
        d.set_item(k, wrap(py, o)?)?;
    }
    Ok(d)
}

// ------------------------------------------------------------------------------------------
// OutputSet
// ------------------------------------------------------------------------------------------

/// The `{field}` names of a `str.format` template (`{{` and `}}` are escapes).
fn template_fields(t: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = t.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '{' if chars.get(i + 1) == Some(&'{') => i += 2,
            '}' if chars.get(i + 1) == Some(&'}') => i += 2,
            '{' => {
                let mut j = i + 1;
                let mut name = String::new();
                while j < chars.len() && !matches!(chars[j], '}' | '!' | ':') {
                    name.push(chars[j]);
                    j += 1;
                }
                out.push(name);
                while j < chars.len() && chars[j] != '}' {
                    j += 1;
                }
                i = j + 1;
            }
            _ => i += 1,
        }
    }
    out
}

type ErrCell = Arc<Mutex<Option<PyErr>>>;

fn naming_of(obj: &Bound<'_, PyAny>, cell: &ErrCell) -> PyResult<Naming> {
    if let Ok(s) = obj.extract::<String>() {
        let fields = template_fields(&s);
        return Ok(if fields.iter().all(|f| f == "prop" || f == "trait") {
            Naming::Suffix(s)
        } else {
            Naming::Whole(s)
        });
    }
    if obj.is_callable() {
        let f: Py<PyAny> = obj.clone().unbind();
        let cell = cell.clone();
        return Ok(Naming::Fn(Arc::new(move |name: &str, traits: &[Trait]| {
            Python::attach(|py| {
                let call = || -> PyResult<String> {
                    let ts = traits
                        .iter()
                        .map(|t| trait_to_py(py, t.clone()))
                        .collect::<PyResult<Vec<_>>>()?;
                    f.bind(py)
                        .call1((name, PyTuple::new(py, ts)?))?
                        .extract::<String>()
                };
                match call() {
                    Ok(s) => s,
                    Err(e) => {
                        *cell.lock().expect("naming error cell") = Some(e);
                        String::new()
                    }
                }
            })
        })));
    }
    Err(PyTypeError::new_err(format!(
        "naming must be a template string or a callable, got {}.",
        type_name(obj)
    )))
}

fn flow_values_of(v: &str, what: &str) -> PyResult<FlowValues> {
    match v {
        "rate" => Ok(FlowValues::Rate),
        "midpoint" => Ok(FlowValues::Midpoint),
        other => Err(PyValueError::new_err(format!(
            "{what} must be 'rate' or 'midpoint', got '{other}'."
        ))),
    }
}

fn groupings(by: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Vec<Property>>> {
    let bad = |item: &Bound<'_, PyAny>| {
        PyTypeError::new_err(format!(
            "by= takes a Property, or a sequence of Properties and tuples of Properties; got {}.",
            item.repr().map(|r| r.to_string()).unwrap_or_default()
        ))
    };
    let Some(by) = by else { return Ok(vec![]) };
    if by.is_none() {
        return Ok(vec![]);
    }
    if let Ok(p) = by.extract::<PyProperty>() {
        return Ok(vec![vec![p.0]]);
    }
    let mut out = Vec::new();
    for item in by.try_iter()? {
        let item = item?;
        let grouping: Vec<Property> = if let Ok(p) = item.extract::<PyProperty>() {
            vec![p.0]
        } else {
            let mut ps = Vec::new();
            for x in item.try_iter().map_err(|_| bad(&item))? {
                let x = x.map_err(|_| bad(&item))?;
                let p = x.extract::<PyProperty>().map_err(|_| bad(&item))?;
                ps.push(p.0);
            }
            ps
        };
        if grouping.is_empty() {
            return Err(bad(&item));
        }
        out.push(grouping);
    }
    Ok(out)
}

fn post_expr(value: &Bound<'_, PyAny>) -> PyResult<Expr<Post>> {
    Expr::<Post>::from_node(node_of(value)?).map_err(pe)
}

fn expr_out(e: Expr<Post>) -> PyExpr {
    PyExpr(e.into_node())
}

/// Declarative named outputs over a run: assign saved quantities and expressions, `plan` the
/// saves, `evaluate` after the solve.
#[pyclass(name = "OutputSet", module = "summer4rust")]
pub struct PyOutputSet {
    pub(crate) inner: OutputSet,
    naming_obj: Py<PyAny>,
    err: ErrCell,
}

impl PyOutputSet {
    fn check_naming(&self) -> PyResult<()> {
        match self.err.lock().expect("naming error cell").take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn naming_arg(&self, naming: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Naming>> {
        match naming {
            Some(n) if !n.is_none() => Ok(Some(naming_of(n, &self.err)?)),
            _ => Ok(None),
        }
    }
}

#[pymethods]
impl PyOutputSet {
    #[new]
    #[pyo3(signature = (*, flow_values="rate", naming=None))]
    fn new(py: Python<'_>, flow_values: &str, naming: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let err: ErrCell = Arc::new(Mutex::new(None));
        let mut inner = OutputSet::new();
        inner.flow_values = flow_values_of(flow_values, "flow_values")?;
        let naming_obj: Py<PyAny> = match naming {
            Some(n) if !n.is_none() => {
                inner.naming = naming_of(n, &err)?;
                n.clone().unbind()
            }
            _ => "X{prop}_{trait}".into_pyobject(py)?.into_any().unbind(),
        };
        Ok(PyOutputSet {
            inner,
            naming_obj,
            err,
        })
    }

    /// `"rate"` or `"midpoint"`: the default values of flow requests.
    #[getter]
    fn flow_values(&self) -> &'static str {
        match self.inner.flow_values {
            FlowValues::Rate => "rate",
            FlowValues::Midpoint => "midpoint",
        }
    }

    #[setter]
    fn set_flow_values(&mut self, v: &str) -> PyResult<()> {
        self.inner.flow_values = flow_values_of(v, "flow_values")?;
        Ok(())
    }

    /// The default naming of fan-out strata (a template or a callable).
    #[getter]
    fn naming(&self, py: Python<'_>) -> Py<PyAny> {
        self.naming_obj.clone_ref(py)
    }

    #[setter]
    fn set_naming(&mut self, naming: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.naming = naming_of(naming, &self.err)?;
        self.naming_obj = naming.clone().unbind();
        Ok(())
    }

    fn __setitem__(&mut self, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.set(name, post_expr(value)?, true).map_err(pe)?;
        Ok(())
    }

    /// Assign `value` to `name`; `keep=False` hides it from the default `evaluate`.
    #[pyo3(signature = (name, value, *, keep=true))]
    fn set(&mut self, name: &str, value: &Bound<'_, PyAny>, keep: bool) -> PyResult<PyExpr> {
        Ok(expr_out(
            self.inner.set(name, post_expr(value)?, keep).map_err(pe)?,
        ))
    }

    fn __getitem__(&self, name: &str) -> PyResult<PyExpr> {
        Ok(expr_out(self.inner.get(name).map_err(pe)?.clone()))
    }

    fn __contains__(&self, name: &Bound<'_, PyAny>) -> bool {
        name.extract::<String>()
            .is_ok_and(|n| self.inner.keys().iter().any(|k| **k == *n))
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        PyList::new(py, self.inner.keys().iter().map(|k| k.to_string()))?
            .try_iter()
            .map(|i| i.into_any())
    }

    fn __len__(&self) -> usize {
        self.inner.keys().len()
    }

    /// Every name, in assignment order.
    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.keys().iter().map(|k| k.to_string()))
    }

    /// The visible names (`keep=True`), in assignment order.
    fn kept<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.kept().iter().map(|k| k.to_string()))
    }

    /// A reference to another output of the set, by name.
    #[pyo3(name = "ref")]
    fn ref_(&self, name: &str) -> PyExpr {
        expr_out(self.inner.output_ref(name))
    }

    /// A set with only `names` (in that order), keeping their `keep` flags.
    fn subset(&self, names: &Bound<'_, PyAny>) -> PyResult<PyOutputSet> {
        let wanted: Vec<String> = names.extract()?;
        let refs: Vec<&str> = wanted.iter().map(String::as_str).collect();
        Ok(PyOutputSet {
            inner: self.inner.subset(&refs).map_err(pe)?,
            naming_obj: Python::attach(|py| self.naming_obj.clone_ref(py)),
            err: self.err.clone(),
        })
    }

    /// Total size of the compartments matching `where`, per save time.
    #[pyo3(signature = (name, r#where=None, *, by=None, naming=None, keep=true))]
    fn compartments(
        &mut self,
        name: &str,
        r#where: Option<&Bound<'_, PyAny>>,
        by: Option<&Bound<'_, PyAny>>,
        naming: Option<&Bound<'_, PyAny>>,
        keep: bool,
    ) -> PyResult<PyExpr> {
        let where_ = match r#where {
            Some(w) if !w.is_none() => Some(comp_sel(w)?),
            _ => None,
        };
        let by = groupings(by)?;
        let naming = self.naming_arg(naming)?;
        let r = self
            .inner
            .compartments(name, where_, &by, naming.as_ref(), keep);
        self.check_naming()?;
        Ok(expr_out(r.map_err(pe)?))
    }

    /// Total of `flow` over the edges whose source matches `source` and dest `dest`.
    #[pyo3(signature = (name, flow, *, source=None, dest=None, values=None, by=None, side="source", naming=None, keep=true))]
    #[allow(clippy::too_many_arguments)]
    fn flow(
        &mut self,
        name: &str,
        flow: &Bound<'_, PyAny>,
        source: Option<&Bound<'_, PyAny>>,
        dest: Option<&Bound<'_, PyAny>>,
        values: Option<&str>,
        by: Option<&Bound<'_, PyAny>>,
        side: &str,
        naming: Option<&Bound<'_, PyAny>>,
        keep: bool,
    ) -> PyResult<PyExpr> {
        let flow_name: String = match flow.extract::<String>() {
            Ok(s) => s,
            Err(_) => match flow.extract::<Vec<String>>() {
                Ok(v) if v.len() == 1 => v[0].clone(),
                _ => {
                    return Err(PyNotImplementedError::new_err(
                        "OutputSet.flow() takes one flow name in summer4rust; assign \
                         FlowMass((a, b)).sum_by() for several.",
                    ));
                }
            },
        };
        let sel = |o: Option<&Bound<'_, PyAny>>| match o {
            Some(w) if !w.is_none() => comp_sel(w).map(Some),
            _ => Ok(None),
        };
        let (source, dest) = (sel(source)?, sel(dest)?);
        let values = values.map(|v| flow_values_of(v, "values")).transpose()?;
        let by = groupings(by)?;
        let side = side_of(side)?;
        let naming = self.naming_arg(naming)?;
        let r = self.inner.flow(
            name,
            &flow_name,
            source,
            dest,
            values,
            &by,
            side,
            naming.as_ref(),
            keep,
        );
        self.check_naming()?;
        Ok(expr_out(r.map_err(pe)?))
    }

    /// Left-to-right sum of the named outputs.
    #[pyo3(signature = (name, sources, *, keep=true))]
    fn aggregate(
        &mut self,
        name: &str,
        sources: &Bound<'_, PyAny>,
        keep: bool,
    ) -> PyResult<PyExpr> {
        if sources.is_instance_of::<pyo3::types::PyString>() {
            return Err(PyTypeError::new_err(
                "aggregate() takes a sequence of output names, not one string.",
            ));
        }
        let names: Vec<String> = sources.extract()?;
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        Ok(expr_out(
            self.inner.aggregate(name, &refs, keep).map_err(pe)?,
        ))
    }

    /// Running integral of the rate `source` from `start`.
    #[pyo3(signature = (name, source, *, start=None, keep=true))]
    fn cumulative_integral(
        &mut self,
        name: &str,
        source: &str,
        start: Option<f64>,
        keep: bool,
    ) -> PyResult<PyExpr> {
        Ok(expr_out(
            self.inner
                .cumulative_integral(name, source, start, keep)
                .map_err(pe)?,
        ))
    }

    /// Running sum of the amounts `source` from `start`.
    #[pyo3(signature = (name, source, *, start=None, keep=true))]
    fn cumsum(
        &mut self,
        name: &str,
        source: &str,
        start: Option<f64>,
        keep: bool,
    ) -> PyResult<PyExpr> {
        Ok(expr_out(
            self.inner.cumsum(name, source, start, keep).map_err(pe)?,
        ))
    }

    /// Not supported: models and outputs hold no Python callables (decision 0003, N21).
    #[pyo3(signature = (*_args, **_kwargs))]
    fn function(
        &self,
        _args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        Err(PyNotImplementedError::new_err(
            "OutputSet.function() is not supported by summer4rust (decision 0003 / N21): outputs \
             are post-solve expressions, not Python callables.",
        ))
    }

    /// One output per stratum of `expr` for each grouping in `by`; returns the names added.
    #[pyo3(signature = (name, expr, by, *, side=None, naming=None, keep=true))]
    #[allow(clippy::too_many_arguments)]
    fn fan_out<'py>(
        &mut self,
        py: Python<'py>,
        name: &str,
        expr: &Bound<'py, PyAny>,
        by: &Bound<'py, PyAny>,
        side: Option<&str>,
        naming: Option<&Bound<'py, PyAny>>,
        keep: bool,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let e = post_expr(expr)?;
        let by = groupings(Some(by))?;
        let side = side.map(side_of).transpose()?;
        let naming = self.naming_arg(naming)?;
        let r = self
            .inner
            .fan_out(name, &e, &by, side, false, naming.as_ref(), keep);
        self.check_naming()?;
        PyTuple::new(py, r.map_err(pe)?.iter().map(|n| n.to_string()))
    }

    /// `base` (default: the empty plan) plus one request per distinct saved quantity. Plans use
    /// the exact default, so for flow quadratures (`integrate_intervals` etc.) the plan includes
    /// hidden accumulator requests named `<name>__cumulative` (spec 2.3 B6); results returned by
    /// `run` never contain them. To evaluate with trapezoid, call
    /// `run(..., outputs=set, observation="trapezoid")`.
    #[pyo3(signature = (base=None))]
    fn plan(&self, base: Option<&Bound<'_, PyAny>>) -> PyResult<PySavePlan> {
        let base = match base {
            None => SavePlan::default(),
            Some(b) if b.is_none() => SavePlan::default(),
            Some(b) => match b.extract::<PyRef<'_, PySavePlan>>() {
                Ok(p) => p.0.clone(),
                Err(_) => {
                    return Err(PyTypeError::new_err(format!(
                        "save must be a SavePlan, got {}.",
                        type_name(b)
                    )));
                }
            },
        };
        Ok(PySavePlan(self.inner.plan(&base).map_err(pe)?))
    }

    /// Compute the kept outputs (or `names`) from `result` and `params`; a `Result` keyed by
    /// output name. A result run with a save plan not built by `OutputSet.plan` lacks the hidden
    /// accumulator saves that exact flow quadratures need, and evaluation then fails asking for
    /// the plan.
    #[pyo3(signature = (result, params=None, *, names=None))]
    fn evaluate(
        &self,
        py: Python<'_>,
        result: &Bound<'_, PyAny>,
        params: Option<&Bound<'_, PyAny>>,
        names: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyRunResult> {
        let Ok(res) = result.extract::<PyRef<'_, PyRunResult>>() else {
            return Err(PyTypeError::new_err(format!(
                "evaluate() needs a Result from CompiledModel.run, got {}.",
                type_name(result)
            )));
        };
        let Some(data) = res.data.clone() else {
            return Err(PyValueError::new_err(
                "This Result has no raw saves to evaluate (it came from OutputSet.evaluate or \
                 run(outputs=...)).",
            ));
        };
        let values: ParamValues = match params {
            Some(p) => param_values(p)?,
            None => ParamValues::default(),
        };
        let names: Option<Vec<Arc<str>>> = match names {
            Some(n) if !n.is_none() => {
                let v: Vec<String> = n.extract()?;
                Some(v.iter().map(|s| Arc::<str>::from(s.as_str())).collect())
            }
            _ => None,
        };
        let set = self.inner.clone();
        let outs: Vec<(String, Output)> =
            py.detach(move || -> PyResult<Vec<(String, Output)>> {
                let wanted = names.clone().unwrap_or_else(|| set.kept());
                let roots = set.closed_roots(&wanted).map_err(pe)?;
                let evaluated = if roots.is_empty() {
                    set.evaluate_closed(&data.raw, data.saved.model(), names.as_deref(), &[], &[])
                        .map_err(pe)?
                } else {
                    let sm = data
                        .base
                        .plan_saves(
                            data.saved.plan(),
                            &PlanOptions {
                                closed: roots.clone(),
                                ..PlanOptions::default()
                            },
                        )
                        .map_err(pe)?;
                    let p = sm
                        .params()
                        .flatten(&values, ExtraParams::Ignore)
                        .map_err(pe)?;
                    let prep = sm.prepare(&p, data.y0.as_deref()).map_err(pe)?;
                    set.evaluate_closed(
                        &data.raw,
                        sm.model(),
                        names.as_deref(),
                        &roots,
                        prep.closed(),
                    )
                    .map_err(pe)?
                };
                Ok(evaluated
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), v))
                    .collect())
            })?;
        Ok(PyRunResult {
            outputs: outputs_dict(py, outs)?.unbind(),
            times: res.times.clone_ref(py),
            solver: res.solver.as_ref().map(|s| s.clone_ref(py)),
            final_state: res.final_state.as_ref().map(|s| s.clone_ref(py)),
            final_time: res.final_time,
            data: None,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "OutputSet(names={})",
            str_list_repr(
                &self
                    .inner
                    .keys()
                    .iter()
                    .map(|k| k.to_string())
                    .collect::<Vec<_>>()
            )
        )
    }
}

// ------------------------------------------------------------------------------------------
// run
// ------------------------------------------------------------------------------------------

/// What `run` ships back from the released-GIL section.
struct Ran {
    saved: SavedModel,
    raw: summer4_model::RawResult,
    outs: Vec<(String, Output)>,
    evaluated: Option<Vec<(String, Output)>>,
    max_steps: usize,
    method: Method,
}

pub(crate) fn solver_of(
    solver: Option<&Bound<'_, PyAny>>,
    rtol: Option<f64>,
    atol: Option<f64>,
) -> PyResult<SolverChoice> {
    match solver {
        None => Ok(SolverChoice::Default { rtol, atol }),
        Some(s) if s.is_none() => Ok(SolverChoice::Default { rtol, atol }),
        Some(s) => match s.extract::<String>() {
            Ok(name) => Ok(SolverChoice::Named {
                name: name.as_str().into(),
                rtol,
                atol,
            }),
            Err(_) => Err(PyTypeError::new_err(format!(
                "solver must be None or a name ('euler', 'tsit5'), got {}; backend objects are \
                 not supported by summer4rust.",
                type_name(s)
            ))),
        },
    }
}

/// Convert the `jumps=` argument: `None` or `"auto"` is `Jumps::Auto`, `"off"` is `Jumps::Off`.
pub(crate) fn jumps_of(j: Option<&Bound<'_, PyAny>>) -> PyResult<Jumps> {
    let Some(j) = j else { return Ok(Jumps::Auto) };
    match j.extract::<String>() {
        Ok(s) => match s.as_str() {
            "auto" => Ok(Jumps::Auto),
            "off" => Ok(Jumps::Off),
            other => Err(PyValueError::new_err(format!(
                "jumps must be 'auto' or 'off', got '{other}'."
            ))),
        },
        Err(_) => Err(PyTypeError::new_err(format!(
            "jumps must be 'auto' or 'off', got {}.",
            type_name(j)
        ))),
    }
}

/// Convert the `observation=` argument: `None` or `"exact"` is `Observation::Exact`, `"trapezoid"`
/// is `Observation::Trapezoid` (spec cumulative-outputs.md, section 2.2).
pub(crate) fn observation_of(o: Option<&Bound<'_, PyAny>>) -> PyResult<Observation> {
    let Some(o) = o else {
        return Ok(Observation::Exact);
    };
    if o.is_none() {
        return Ok(Observation::Exact);
    }
    match o.extract::<String>() {
        Ok(s) => match s.as_str() {
            "exact" => Ok(Observation::Exact),
            "trapezoid" => Ok(Observation::Trapezoid),
            other => Err(PyValueError::new_err(format!(
                "observation must be 'exact' or 'trapezoid', got '{other}'."
            ))),
        },
        Err(_) => Err(PyValueError::new_err(format!(
            "observation must be 'exact' or 'trapezoid', got {}.",
            type_name(o)
        ))),
    }
}

/// `CompiledModel.run`: plan the saves, solve with the GIL released and wrap the result.
/// `observation=` sets the mode of the `outputs=` set for this call and has no effect when
/// `outputs` is not given.
#[allow(clippy::too_many_arguments)]
pub fn run_py(
    py: Python<'_>,
    cm: &Arc<CompiledModel>,
    params: &Bound<'_, PyAny>,
    y0: Option<&Bound<'_, PyAny>>,
    t0: f64,
    t1: Option<f64>,
    dt: f64,
    steps: Option<usize>,
    save: Option<&Bound<'_, PyAny>>,
    solver: Option<&Bound<'_, PyAny>>,
    epoch: Option<&Bound<'_, PyAny>>,
    rtol: Option<f64>,
    atol: Option<f64>,
    max_steps: Option<usize>,
    throw: Option<bool>,
    outputs: Option<&Bound<'_, PyAny>>,
    jumps: Option<&Bound<'_, PyAny>>,
    observation: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyRunResult> {
    if epoch.is_some_and(|e| !e.is_none()) {
        return Err(PyNotImplementedError::new_err(
            "run(epoch=...) is not supported by summer4rust (N25).",
        ));
    }
    let observation = observation_of(observation)?;
    let set: Option<OutputSet> = match outputs {
        Some(o) if !o.is_none() => Some(
            o.extract::<PyRef<'_, PyOutputSet>>()
                .map_err(|_| {
                    PyTypeError::new_err(format!(
                        "outputs must be an OutputSet, got {}.",
                        type_name(o)
                    ))
                })?
                .inner
                .clone()
                .with_observation(observation),
        ),
        _ => None,
    };
    let base: SavePlan = match save {
        None => SavePlan::default(),
        Some(s) if s.is_none() => SavePlan::default(),
        Some(s) => match s.extract::<PyRef<'_, PySavePlan>>() {
            Ok(p) => p.0.clone(),
            Err(_) => {
                return Err(PyTypeError::new_err(format!(
                    "save must be a SavePlan, got {}.",
                    type_name(s)
                )));
            }
        },
    };
    let plan = match &set {
        Some(o) => o.plan(&base).map_err(pe)?,
        None => base,
    };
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
    let values = param_values(params)?;
    let y0: Option<Vec<f64>> = match y0 {
        Some(y) if !y.is_none() => Some(f64_vec(y)?),
        _ => None,
    };
    let throw = throw.unwrap_or(false);

    let (cm2, y0b) = (cm.clone(), y0.clone());
    let ran = py.detach(move || -> PyResult<Ran> {
        let closed = match &set {
            Some(o) => o.closed_roots(&o.keys()).map_err(pe)?,
            None => Vec::new(),
        };
        let sm = cm2
            .plan_saves(
                &plan,
                &PlanOptions {
                    closed: closed.clone(),
                    ..PlanOptions::default()
                },
            )
            .map_err(pe)?;
        let p = sm
            .params()
            .flatten(&values, ExtraParams::Ignore)
            .map_err(pe)?;
        let (raw, evaluated, max_steps, method) = {
            let prep = sm.prepare(&p, y0b.as_deref()).map_err(pe)?;
            let sched = SaveSchedule::new(sm.plan(), &spec).map_err(pe)?;
            let raw = sm.run(&prep, &spec).map_err(pe)?;
            let evaluated = match &set {
                Some(o) if matches!(raw.status, Status::Success | Status::MaxStepsReached) => {
                    let ev = o
                        .evaluate_closed(&raw, sm.model(), None, &closed, prep.closed())
                        .map_err(pe)?;
                    Some(ev.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
                }
                _ => None,
            };
            (raw, evaluated, sched.solve.max_steps, sched.solve.method)
        };
        let mut outs = Vec::with_capacity(raw.saves.len());
        for (k, s) in &raw.saves {
            // Hidden accumulator saves (spec cumulative-outputs.md, section 3.7) are not outputs.
            if sm
                .plan()
                .requests
                .get(k)
                .is_some_and(|r| matches!(r.what, Quantity::FlowCumulative { .. }))
            {
                continue;
            }
            outs.push((k.to_string(), Output::from_raw(s, sm.model()).map_err(pe)?));
        }
        Ok(Ran {
            saved: sm,
            raw,
            outs,
            evaluated,
            max_steps,
            method,
        })
    })?;

    match ran.raw.status {
        Status::InvalidSpec(why) => return Err(PyValueError::new_err(why.to_string())),
        Status::MaxStepsReached if throw => {
            return Err(PyRuntimeError::new_err(
                "The maximum number of solver steps was reached. Try increasing `max_steps`.",
            ));
        }
        _ => {}
    }
    let ok = matches!(ran.raw.status, Status::Success);
    let (name, accepted, rejected) = match ran.method {
        Method::Euler => ("euler", None, None),
        Method::Tsit5 => (
            "tsit5",
            Some(ran.raw.stats.accepted),
            Some(ran.raw.stats.rejected),
        ),
    };
    let solver_info = PySolverInfo {
        solver: Some(name.into()),
        num_steps: Some(ran.raw.stats.accepted + ran.raw.stats.rejected),
        num_accepted_steps: accepted,
        num_rejected_steps: rejected,
        result_code: Some(if ok { 0 } else { 1 }),
        // summer4's Euler backend has no step budget.
        max_steps: matches!(ran.method, Method::Tsit5).then_some(ran.max_steps),
        dense: Some(false),
    };
    let final_state = state_data(py, ran.raw.y_final.clone(), ran.saved.model().pmap())?;
    let times = PyTimeAxis::make(py, ran.raw.default_ts.clone())?;
    let t_final = ran.raw.t_final;
    let (outs, data) = match ran.evaluated {
        Some(ev) => (ev, None),
        None => {
            let outs = ran.outs;
            (
                outs,
                Some(Arc::new(RunData {
                    raw: ran.raw,
                    saved: ran.saved,
                    base: cm.clone(),
                    y0,
                })),
            )
        }
    };
    Ok(PyRunResult {
        outputs: outputs_dict(py, outs)?.unbind(),
        times,
        solver: Some(Py::new(py, solver_info)?),
        final_state: Some(final_state),
        final_time: Some(t_final),
        data,
    })
}

/// Add this file's classes and functions to the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySaveRequest>()?;
    m.add_class::<PySavePlan>()?;
    m.add_class::<PyTimeAxis>()?;
    m.add_class::<PyPropertyData>()?;
    m.add_class::<PyOutput>()?;
    m.add_class::<PySolverInfo>()?;
    m.add_class::<PyRunResult>()?;
    m.add_class::<PyOutputSet>()?;
    m.add_function(wrap_pyfunction!(compartments_fn, m)?)?;
    m.add_function(wrap_pyfunction!(flow_mass_fn, m)?)?;
    m.add_function(wrap_pyfunction!(grouped_output_fn, m)?)?;
    m.add_function(wrap_pyfunction!(saved_expr_fn, m)?)?;
    m.add("EVERYTHING", PySavePlan(SavePlan::default()))?;
    Ok(())
}
