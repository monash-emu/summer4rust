//! Rate expressions (spec section 2.2): `Expr` (one class over a `NodeRef`), the leaves, the
//! closed op set with NumPy ufunc dispatch, smooth and hard conditions, `Hermite`, and the
//! time-varying constructors. Every method forwards to `summer4-expr`; the only logic here is
//! argument conversion. Stage typing is `Expr<Post>` throughout (the stage of a Python-built tree
//! is computed on demand, B6); width arguments are checked to be run-stage.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyAttributeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyNotImplemented, PyTuple};
use summer4_expr::cond::hard;
use summer4_expr::post::{IntegrateRule, RollingHow};
use summer4_expr::{
    BinaryOp, Expr, FlowReduce, Hermite, InterpKind, NdArray, Node, NodeRef, Op, ParamPath, Post,
    RampOrder, Run, SoftCond, StageKind, UnaryOp, rules, stage,
};
use summer4_taxonomy::{Selector, Side};

use crate::convert::f64_vec;
use crate::errors::AsPyErr;
use crate::taxonomy::{PyProperty, PySel, PySelector, extract_comp, extract_sel};

const COMPARE_MSG: &str =
    "use x.gt(at, width) for a smooth condition or summer4rust.hard.gt(x, at) for a hard one";

// ------------------------------------------------------------------------------------------
// Conversions
// ------------------------------------------------------------------------------------------

/// A Python array-like as an `NdArray` (`numpy.asarray(x, float64)`), keeping its shape.
pub fn ndarray_of(obj: &Bound<'_, PyAny>) -> PyResult<NdArray> {
    let np = obj.py().import("numpy")?;
    let arr = np.call_method1("asarray", (obj,))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    let data = f64_vec(&arr)?;
    NdArray::new(&shape, data).map_err(AsPyErr::into_pyerr)
}

fn is_numpy(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    let np = obj.py().import("numpy")?;
    Ok(obj.is_instance(&np.getattr("ndarray")?)? || obj.is_instance(&np.getattr("generic")?)?)
}

/// The node of a Python value, or `None` when it is not a number, array or expression.
pub fn try_node(obj: &Bound<'_, PyAny>) -> PyResult<Option<NodeRef>> {
    if let Ok(e) = obj.extract::<PyRef<'_, PyExpr>>() {
        return Ok(Some(e.0.clone()));
    }
    if obj.is_instance_of::<PyBool>()
        || obj.is_instance_of::<PyInt>()
        || obj.is_instance_of::<PyFloat>()
    {
        let x: f64 = obj.extract()?;
        return Ok(Some(Arc::new(Node::Const(x))));
    }
    let arraylike =
        obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() || is_numpy(obj)?;
    if !arraylike {
        return Ok(None);
    }
    let arr = ndarray_of(obj)?;
    if arr.shape.is_empty() {
        return Ok(Some(Arc::new(Node::Const(arr.data[0]))));
    }
    Ok(Some(Arc::new(Node::ArrayConst(Arc::new(arr)))))
}

/// The node of a Python value; anything else is a `TypeError` (summer4's `as_rate`).
pub fn node_of(obj: &Bound<'_, PyAny>) -> PyResult<NodeRef> {
    try_node(obj)?.ok_or_else(|| {
        let name = obj
            .get_type()
            .name()
            .map(|n| n.to_string())
            .unwrap_or_else(|_| "object".into());
        PyTypeError::new_err(format!(
            "Cannot convert {name} to a rate expression; use a number, an array or an expression."
        ))
    })
}

/// The nodes of a sequence of Python values.
pub fn nodes_of(obj: &Bound<'_, PyAny>) -> PyResult<Vec<NodeRef>> {
    obj.try_iter()?
        .map(|item| node_of(&item?))
        .collect::<PyResult<Vec<_>>>()
}

fn post(n: &NodeRef) -> Expr<Post> {
    Expr::<Post>::from_node(n.clone()).expect("every node is at most post stage")
}

fn posts(ns: &[NodeRef]) -> Vec<Expr<Post>> {
    ns.iter().map(post).collect()
}

fn run_expr(n: &NodeRef) -> PyResult<Expr<Run>> {
    Expr::<Run>::from_node(n.clone()).map_err(AsPyErr::into_pyerr)
}

fn expr_obj(py: Python<'_>, node: NodeRef) -> PyResult<Bound<'_, PyAny>> {
    Ok(Bound::new(py, PyExpr(node))?.into_any())
}

fn not_implemented(py: Python<'_>) -> Py<PyAny> {
    PyNotImplemented::get(py).to_owned().into_any().unbind()
}

fn ramp_order(order: i64) -> PyResult<RampOrder> {
    match order {
        1 => Ok(RampOrder::One),
        2 => Ok(RampOrder::Two),
        n => Err(PyValueError::new_err(format!(
            "order must be 1 or 2, got {n}."
        ))),
    }
}

/// The lower-case name of a stage (`"run"`, `"step"`, `"post"`).
pub fn stage_name(s: StageKind) -> &'static str {
    match s {
        StageKind::Run => "run",
        StageKind::Step => "step",
        StageKind::Post => "post",
    }
}

/// `"source"` or `"dest"` as an edge side.
pub fn side_of(s: &str) -> PyResult<Side> {
    match s {
        "source" => Ok(Side::Source),
        "dest" => Ok(Side::Dest),
        other => Err(PyValueError::new_err(format!(
            "side must be 'source' or 'dest', got '{other}'."
        ))),
    }
}

/// `"trapezoid"` or `"simpson"`.
pub fn quad_rule(s: &str) -> PyResult<IntegrateRule> {
    match s {
        "trapezoid" => Ok(IntegrateRule::Trapezoid),
        "simpson" => Ok(IntegrateRule::Simpson),
        other => Err(PyValueError::new_err(format!(
            "Unknown integrate method '{other}'."
        ))),
    }
}

/// `"sum"` or `"mean"` (a string or a string enum).
pub fn rolling_how(how: &Bound<'_, PyAny>) -> PyResult<RollingHow> {
    let s: String = match how.getattr("value") {
        Ok(v) => v.extract()?,
        Err(_) => how.extract()?,
    };
    match s.as_str() {
        "sum" => Ok(RollingHow::Sum),
        "mean" => Ok(RollingHow::Mean),
        other => Err(PyValueError::new_err(format!(
            "Unknown rolling reduction '{other}'."
        ))),
    }
}

/// A boolean array-like as a `Vec<bool>`.
pub fn bool_mask(obj: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    let np = obj.py().import("numpy")?;
    let arr = np.call_method1("asarray", (obj,))?;
    let kind: String = arr.getattr("dtype")?.getattr("kind")?.extract()?;
    if kind != "b" {
        return Err(PyTypeError::new_err(
            "select() takes a Selector or a boolean array.",
        ));
    }
    let flat = arr.call_method0("ravel")?;
    let view: numpy::PyReadonlyArray1<'_, bool> = flat.extract()?;
    Ok(view.as_array().iter().copied().collect())
}

/// Property names from `*props` (each a `Property` or a name).
pub fn prop_names(props: &Bound<'_, PyTuple>) -> PyResult<Vec<String>> {
    props
        .iter()
        .map(|p| match p.extract::<String>() {
            Ok(s) => Ok(s),
            Err(_) => Ok(p.extract::<PyProperty>()?.0.name().to_string()),
        })
        .collect()
}

fn bin_node(op: BinaryOp, lhs: NodeRef, rhs: NodeRef) -> NodeRef {
    Arc::new(Node::Binary { op, lhs, rhs })
}

fn un_node(op: UnaryOp, arg: NodeRef) -> NodeRef {
    Arc::new(Node::Unary { op, arg })
}

// ------------------------------------------------------------------------------------------
// Expr
// ------------------------------------------------------------------------------------------

/// A rate expression (summer4's `RateOps` tree): one class over a shared node. Its stage
/// (`"run"`, `"step"` or `"post"`) is computed on demand.
#[pyclass(
    frozen,
    subclass,
    skip_from_py_object,
    name = "Expr",
    module = "summer4rust"
)]
#[derive(Clone)]
pub struct PyExpr(pub NodeRef);

impl PyExpr {
    fn binary(
        &self,
        other: &Bound<'_, PyAny>,
        op: BinaryOp,
        reflected: bool,
    ) -> PyResult<Py<PyAny>> {
        let py = other.py();
        match try_node(other)? {
            None => Ok(not_implemented(py)),
            Some(o) => {
                let (l, r) = if reflected {
                    (o, self.0.clone())
                } else {
                    (self.0.clone(), o)
                };
                Ok(expr_obj(py, bin_node(op, l, r))?.unbind())
            }
        }
    }
}

#[pymethods]
impl PyExpr {
    /// `self + other`.
    fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(other, BinaryOp::Add, false)
    }
    fn __radd__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(other, BinaryOp::Add, true)
    }
    fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(other, BinaryOp::Sub, false)
    }
    fn __rsub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(other, BinaryOp::Sub, true)
    }
    fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(other, BinaryOp::Mul, false)
    }
    fn __rmul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(other, BinaryOp::Mul, true)
    }
    fn __truediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(other, BinaryOp::Div, false)
    }
    fn __rtruediv__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(other, BinaryOp::Div, true)
    }
    fn __pow__(
        &self,
        other: &Bound<'_, PyAny>,
        _modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.binary(other, BinaryOp::Pow, false)
    }
    fn __rpow__(
        &self,
        other: &Bound<'_, PyAny>,
        _modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.binary(other, BinaryOp::Pow, true)
    }
    fn __neg__(&self) -> PyExpr {
        PyExpr(un_node(UnaryOp::Neg, self.0.clone()))
    }
    fn __pos__(&self) -> PyExpr {
        self.clone()
    }
    fn __abs__(&self) -> PyExpr {
        PyExpr(un_node(UnaryOp::Abs, self.0.clone()))
    }

    /// `==` and `!=` compare trees structurally; the ordering comparisons raise `TypeError`
    /// (decision 0004, N29).
    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<Py<PyAny>> {
        let py = other.py();
        match op {
            CompareOp::Eq | CompareOp::Ne => match other.extract::<PyRef<'_, PyExpr>>() {
                Ok(o) => {
                    let eq = self.0 == o.0;
                    let r = if matches!(op, CompareOp::Eq) { eq } else { !eq };
                    Ok(PyBool::new(py, r).to_owned().into_any().unbind())
                }
                Err(_) => Ok(not_implemented(py)),
            },
            _ => Err(PyTypeError::new_err(COMPARE_MSG)),
        }
    }

    fn __hash__(&self) -> u64 {
        let mut h = DefaultHasher::new();
        self.0.hash(&mut h);
        h.finish()
    }

    /// NumPy ufunc dispatch for the closed op set (`__call__` only).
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
        let mut nodes = Vec::with_capacity(inputs.len());
        for item in inputs.iter() {
            match try_node(&item)? {
                Some(n) => nodes.push(n),
                None => return Ok(not_implemented(py)),
            }
        }
        let node = match (op, nodes.len()) {
            (Op::Unary(u), 1) => un_node(u, nodes.remove(0)),
            (Op::Binary(b), 2) => {
                let r = nodes.remove(1);
                let l = nodes.remove(0);
                bin_node(b, l, r)
            }
            _ => return Ok(not_implemented(py)),
        };
        Ok(expr_obj(py, node)?.unbind())
    }

    // --- post-stage operations (summer4's `OutputExpr` chaining; spec section 2.4) ------------

    /// Keep the strata where `sel` is Kleene-true: a compartment selector, an edge selector
    /// (`Source`/`Dest`) or a boolean mask. Evaluated after the solve.
    fn select(&self, sel: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let e = post(&self.0);
        let out = if sel.is_instance_of::<PySelector>() {
            match extract_sel(sel)? {
                PySel::Comp(s) => e.select(s),
                PySel::Edge(s) => e.select_edges(s),
            }
        } else {
            e.select_mask(&bool_mask(sel)?)
        };
        Ok(PyExpr(out.into_node()))
    }

    /// Sum over the strata keeping time and the traits of `props` (`sum_by()` adds up every
    /// compartment or edge). `side` is `"source"` or `"dest"` and belongs to edge outputs.
    #[pyo3(signature = (*props, side=None))]
    fn sum_by(&self, props: &Bound<'_, PyTuple>, side: Option<&str>) -> PyResult<PyExpr> {
        let names = prop_names(props)?;
        let e = post(&self.0);
        if names.is_empty() {
            if side.is_some() {
                return Err(PyValueError::new_err(
                    "side= is only valid with properties to keep.",
                ));
            }
            return Ok(PyExpr(e.total().into_node()));
        }
        let out = match side {
            None => e.sum_by(names.as_slice()),
            Some(s) => e.sum_by_side(names.as_slice(), side_of(s)?),
        };
        Ok(PyExpr(out.into_node()))
    }

    /// Rolling `"sum"` or `"mean"` along time.
    #[pyo3(signature = (window, *, how=None, center=false, min_periods=None))]
    fn rolling(
        &self,
        window: usize,
        how: Option<&Bound<'_, PyAny>>,
        center: bool,
        min_periods: Option<usize>,
    ) -> PyResult<PyExpr> {
        let how = match how {
            Some(h) => rolling_how(h)?,
            None => RollingHow::Mean,
        };
        Ok(PyExpr(
            post(&self.0)
                .rolling(window, how, center, min_periods)
                .into_node(),
        ))
    }

    /// Running sum along time from `start` to `end` (save times).
    #[pyo3(signature = (*, start=None, end=None))]
    fn cumsum(&self, start: Option<f64>, end: Option<f64>) -> PyExpr {
        PyExpr(post(&self.0).cumsum(start, end).into_node())
    }

    /// Running trapezoid integral along time from `start` to `end` (save times).
    #[pyo3(signature = (*, start=None, end=None, method="trapezoid"))]
    fn cumulative_integral(
        &self,
        start: Option<f64>,
        end: Option<f64>,
        method: &str,
    ) -> PyResult<PyExpr> {
        if method != "trapezoid" {
            return Err(PyValueError::new_err(format!(
                "cumulative_integral supports method='trapezoid' only, got '{method}'."
            )));
        }
        Ok(PyExpr(
            post(&self.0).cumulative_integral(start, end).into_node(),
        ))
    }

    /// summer2's midpoint convention for flows.
    fn midpoint(&self) -> PyExpr {
        PyExpr(post(&self.0).midpoint().into_node())
    }

    /// One integral per save interval.
    #[pyo3(signature = (method="trapezoid"))]
    fn integrate_intervals(&self, method: &str) -> PyResult<PyExpr> {
        Ok(PyExpr(
            post(&self.0)
                .integrate_intervals(quad_rule(method)?)
                .into_node(),
        ))
    }

    /// The integral over the whole window (a time-free output).
    #[pyo3(signature = (method="trapezoid"))]
    fn integrate(&self, method: &str) -> PyResult<PyExpr> {
        Ok(PyExpr(
            post(&self.0).integrate(quad_rule(method)?).into_node(),
        ))
    }

    /// The value at the save time nearest `when` (a time-free output).
    fn at(&self, when: f64) -> PyExpr {
        PyExpr(post(&self.0).at(when).into_node())
    }

    /// Linear interpolation onto `ts`.
    fn at_times(&self, ts: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        Ok(PyExpr(post(&self.0).at_times(&f64_vec(ts)?).into_node()))
    }

    #[classattr]
    fn __array_priority__() -> f64 {
        1000.0
    }

    /// Smooth `self > at`: a `SoftCond` weight from a ramp of width `width` (a run-stage value).
    #[pyo3(signature = (at, width, order=2))]
    fn gt(
        &self,
        at: &Bound<'_, PyAny>,
        width: &Bound<'_, PyAny>,
        order: i64,
    ) -> PyResult<PySoftCond> {
        let (at, width) = (node_of(at)?, run_expr(&node_of(width)?)?);
        let order = ramp_order(order)?;
        Ok(PySoftCond(post(&self.0).gt_order(post(&at), width, order)))
    }

    /// Smooth `self < at`.
    #[pyo3(signature = (at, width, order=2))]
    fn lt(
        &self,
        at: &Bound<'_, PyAny>,
        width: &Bound<'_, PyAny>,
        order: i64,
    ) -> PyResult<PySoftCond> {
        let (at, width) = (node_of(at)?, run_expr(&node_of(width)?)?);
        let order = ramp_order(order)?;
        Ok(PySoftCond(post(&self.0).lt_order(post(&at), width, order)))
    }

    /// The stage: `"run"`, `"step"` or `"post"`.
    #[getter]
    fn stage(&self) -> &'static str {
        stage_name(stage(&self.0))
    }

    /// `Param("D").migration` is the parameter `("D", "migration")`.
    fn __getattr__(&self, name: &str) -> PyResult<PyExpr> {
        if !name.starts_with('_')
            && let Node::Param(p) = &*self.0
        {
            let mut parts: Vec<std::sync::Arc<str>> = p.parts().to_vec();
            parts.push(Arc::from(name));
            let path = ParamPath::new(parts).map_err(AsPyErr::into_pyerr)?;
            return Ok(PyExpr(Arc::new(Node::Param(path))));
        }
        Err(PyAttributeError::new_err(name.to_string()))
    }

    fn __repr__(&self) -> String {
        self.0.py_repr()
    }
}

// ------------------------------------------------------------------------------------------
// Leaves
// ------------------------------------------------------------------------------------------

/// `Param(name)`: the parameter called `name` (not a path: nested parameters come from nested
/// dictionaries, section 5.2).
#[pyfunction]
#[pyo3(name = "Param")]
fn param_fn(name: &str) -> PyExpr {
    PyExpr(Arc::new(Node::Param(ParamPath::from_name(name))))
}

/// `FieldRef(*path)`: a parameter by path, `FieldRef("D", "migration")`.
#[pyfunction]
#[pyo3(name = "FieldRef", signature = (*path))]
fn field_ref_fn(path: &Bound<'_, PyTuple>) -> PyResult<PyExpr> {
    let parts = path
        .iter()
        .map(|p| p.extract::<String>())
        .collect::<PyResult<Vec<_>>>()?;
    let p = ParamPath::new(parts).map_err(AsPyErr::into_pyerr)?;
    Ok(PyExpr(Arc::new(Node::Param(p))))
}

/// `Time()`: the model time.
#[pyfunction]
#[pyo3(name = "Time")]
fn time_fn() -> PyExpr {
    PyExpr(Arc::new(Node::Time))
}

/// `Reduce(group_by=None, where=None)`: the count of compartments matching `where`, one value
/// per trait of `group_by` when given.
#[pyfunction]
#[pyo3(name = "Reduce", signature = (group_by=None, r#where=None))]
fn reduce_fn(
    group_by: Option<&Bound<'_, PyAny>>,
    r#where: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyExpr> {
    let where_: Option<Selector> = r#where.map(extract_comp).transpose()?;
    let group_by: Option<Arc<str>> = match group_by {
        None => None,
        Some(g) => match g.extract::<String>() {
            Ok(name) => Some(Arc::from(name.as_str())),
            Err(_) => Some(g.extract::<PyProperty>()?.0.name_arc().clone()),
        },
    };
    Ok(PyExpr(Arc::new(Node::Reduce { group_by, where_ })))
}

/// A reference to another flow's contribution; `FlowModel.add_flow` returns one.
#[pyclass(
    frozen,
    extends = PyExpr,
    skip_from_py_object,
    name = "FlowRef",
    module = "summer4rust"
)]
pub struct PyFlowRef;

fn flow_ref_node(name: &str, reduce: FlowReduce) -> NodeRef {
    Arc::new(Node::FlowRef {
        flow: Arc::from(name),
        reduce,
    })
}

/// A `FlowRef` object for flow `name`.
pub fn flow_ref_obj<'py>(
    py: Python<'py>,
    name: &str,
    reduce: FlowReduce,
) -> PyResult<Bound<'py, PyAny>> {
    let init =
        PyClassInitializer::from(PyExpr(flow_ref_node(name, reduce))).add_subclass(PyFlowRef);
    Ok(Bound::new(py, init)?.into_any())
}

#[pymethods]
impl PyFlowRef {
    #[new]
    #[pyo3(signature = (name))]
    fn new(name: &str) -> PyClassInitializer<Self> {
        PyClassInitializer::from(PyExpr(flow_ref_node(name, FlowReduce::Identity)))
            .add_subclass(PyFlowRef)
    }

    /// The flow's name.
    #[getter]
    fn name(slf: PyRef<'_, Self>) -> String {
        match &*slf.as_super().0 {
            Node::FlowRef { flow, .. } => flow.to_string(),
            _ => String::new(),
        }
    }

    /// Sum over the flow's edges keeping at most one property: `sum_by()` is one scalar,
    /// `sum_by(age)` one value per trait of `age`.
    #[pyo3(signature = (*props))]
    fn sum_by<'py>(
        slf: PyRef<'py, Self>,
        py: Python<'py>,
        props: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let name = match &*slf.as_super().0 {
            Node::FlowRef { flow, .. } => flow.to_string(),
            _ => String::new(),
        };
        match props.len() {
            0 => flow_ref_obj(py, &name, FlowReduce::Sum),
            1 => {
                let p = props.get_item(0)?;
                let prop_name: Arc<str> = match p.extract::<String>() {
                    Ok(s) => Arc::from(s.as_str()),
                    Err(_) => p.extract::<PyProperty>()?.0.name_arc().clone(),
                };
                flow_ref_obj(py, &name, FlowReduce::SumBy(prop_name))
            }
            _ => Err(PyValueError::new_err(
                "FlowRef.sum_by() keeps at most one property in a rate expression.",
            )),
        }
    }
}

/// `Capture(name, expr)`: evaluate `expr` and stash it under `name`.
#[pyfunction]
#[pyo3(name = "Capture")]
fn capture_fn(name: &str, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let e = summer4_expr::capture(name, post(&node_of(expr)?));
    Ok(PyExpr(e.into_node()))
}

fn interp_kind(kind: &str) -> PyResult<InterpKind> {
    match kind {
        "linear" => Ok(InterpKind::Linear),
        "sigmoidal" => Ok(InterpKind::Sigmoidal),
        "step" => Ok(InterpKind::Step),
        other => Err(PyValueError::new_err(format!(
            "TableInterp kind must be one of 'linear', 'sigmoidal', 'step', got {other:?}."
        ))),
    }
}

/// `TableInterp(kind, times, values, over, arg=Time(), sharpness=1.0)`: interpolate every
/// column of a `(T, K)` table at `arg`; the result is grouped over `over`.
#[pyfunction]
#[pyo3(name = "TableInterp", signature = (kind, times, values, over, arg=None, sharpness=1.0))]
fn table_interp_fn(
    kind: &Bound<'_, PyAny>,
    times: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
    over: PyRef<'_, PyProperty>,
    arg: Option<&Bound<'_, PyAny>>,
    sharpness: f64,
) -> PyResult<PyExpr> {
    let kind = interp_kind(&kind.extract::<String>()?)?;
    let times = f64_vec(times)?;
    let values = ndarray_of(values)?;
    let arg = match arg {
        Some(a) => node_of(a)?,
        None => Arc::new(Node::Time),
    };
    let e = summer4_expr::table_interp(kind, times, values, &over.0, post(&arg), sharpness)
        .map_err(AsPyErr::into_pyerr)?;
    Ok(PyExpr(e.into_node()))
}

/// `Lookup(table, index, clamp=True)`: one row of `table` along its first axis.
#[pyfunction]
#[pyo3(name = "Lookup", signature = (table, index, *, clamp=true))]
fn lookup_fn(table: &Bound<'_, PyAny>, index: &Bound<'_, PyAny>, clamp: bool) -> PyResult<PyExpr> {
    let (t, i) = (node_of(table)?, node_of(index)?);
    let e = summer4_expr::lookup(post(&t), post(&i), clamp).map_err(AsPyErr::into_pyerr)?;
    Ok(PyExpr(e.into_node()))
}

/// `Item(expr, key)`: element `key` of an array-valued expression along its first axis.
#[pyfunction]
#[pyo3(name = "Item")]
fn item_fn(expr: &Bound<'_, PyAny>, key: usize) -> PyResult<PyExpr> {
    let e = post(&node_of(expr)?);
    Ok(PyExpr(e.item(key).into_node()))
}

// ------------------------------------------------------------------------------------------
// Module functions
// ------------------------------------------------------------------------------------------

macro_rules! unary_fn {
    ($rust:ident, $py:literal, $op:expr) => {
        #[doc = concat!("`", $py, "(x)` of a rate expression.")]
        #[pyfunction]
        #[pyo3(name = $py)]
        fn $rust(x: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
            Ok(PyExpr(un_node($op, node_of(x)?)))
        }
    };
}
unary_fn!(exp_fn, "exp", UnaryOp::Exp);
unary_fn!(log_fn, "log", UnaryOp::Log);
unary_fn!(sqrt_fn, "sqrt", UnaryOp::Sqrt);
unary_fn!(tanh_fn, "tanh", UnaryOp::Tanh);
unary_fn!(floor_fn, "floor", UnaryOp::Floor);

/// Pointwise maximum.
#[pyfunction]
#[pyo3(name = "maximum")]
fn maximum_fn(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    Ok(PyExpr(bin_node(
        BinaryOp::Maximum,
        node_of(a)?,
        node_of(b)?,
    )))
}

/// Pointwise minimum.
#[pyfunction]
#[pyo3(name = "minimum")]
fn minimum_fn(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    Ok(PyExpr(bin_node(
        BinaryOp::Minimum,
        node_of(a)?,
        node_of(b)?,
    )))
}

/// `clip(x, lo=None, hi=None)` = `minimum(maximum(x, lo), hi)`.
#[pyfunction]
#[pyo3(name = "clip", signature = (x, lo=None, hi=None))]
fn clip_fn(
    x: &Bound<'_, PyAny>,
    lo: Option<&Bound<'_, PyAny>>,
    hi: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyExpr> {
    let x = post(&node_of(x)?);
    let lo: Option<Expr<Post>> = lo.map(|l| node_of(l).map(|n| post(&n))).transpose()?;
    let hi: Option<Expr<Post>> = hi.map(|h| node_of(h).map(|n| post(&n))).transpose()?;
    let e = summer4_expr::ops::clip(x, lo, hi).map_err(AsPyErr::into_pyerr)?;
    Ok(PyExpr(e.into_node()))
}

// ------------------------------------------------------------------------------------------
// Conditions
// ------------------------------------------------------------------------------------------

/// A smooth condition: a weight in `[0, 1]` built from ramps (`x.gt(at, width)`). Combine with
/// `&`, `|`, `~`; `weight()` is the explicit escape to arithmetic.
#[pyclass(frozen, skip_from_py_object, name = "SoftCond", module = "summer4rust")]
#[derive(Clone)]
pub struct PySoftCond(pub SoftCond<Post>);

#[pymethods]
impl PySoftCond {
    /// The weight as an expression.
    fn weight(&self) -> PyExpr {
        PyExpr(self.0.weight().into_node())
    }
    fn __and__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        match other.extract::<PyRef<'_, PySoftCond>>() {
            Ok(o) => Ok(Bound::new(py, PySoftCond(self.0.clone() & o.0.clone()))?
                .into_any()
                .unbind()),
            Err(_) => mixed_or_not_impl(other),
        }
    }
    fn __or__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        match other.extract::<PyRef<'_, PySoftCond>>() {
            Ok(o) => Ok(Bound::new(py, PySoftCond(self.0.clone() | o.0.clone()))?
                .into_any()
                .unbind()),
            Err(_) => mixed_or_not_impl(other),
        }
    }
    fn __invert__(&self) -> PySoftCond {
        PySoftCond(!self.0.clone())
    }
    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

fn mixed_or_not_impl(other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    if other.is_instance_of::<PyCond>() {
        return Err(PyTypeError::new_err(
            "a smooth condition and a hard condition cannot be combined; use hard_cond.as_weight() to turn the hard one into a 0/1 weight.",
        ));
    }
    Ok(not_implemented(other.py()))
}

/// A hard (0/1) condition from `summer4rust.hard.gt(a, b)` and friends. Not an expression: it
/// has no arithmetic. Combine with `&`, `|`, `~`; `as_weight()` is its exact 0/1 weight.
#[pyclass(frozen, skip_from_py_object, name = "Cond", module = "summer4rust")]
#[derive(Clone)]
pub struct PyCond(pub hard::Cond<Post>);

#[pymethods]
impl PyCond {
    /// The exact 0/1 weight `where_(self, 1.0, 0.0)`.
    fn as_weight(&self) -> PyExpr {
        PyExpr(self.0.as_weight().into_node())
    }
    fn __and__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        match other.extract::<PyRef<'_, PyCond>>() {
            Ok(o) => Ok(Bound::new(py, PyCond(self.0.clone() & o.0.clone()))?
                .into_any()
                .unbind()),
            Err(_) => mixed_or_not_impl_hard(other),
        }
    }
    fn __or__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = other.py();
        match other.extract::<PyRef<'_, PyCond>>() {
            Ok(o) => Ok(Bound::new(py, PyCond(self.0.clone() | o.0.clone()))?
                .into_any()
                .unbind()),
            Err(_) => mixed_or_not_impl_hard(other),
        }
    }
    fn __invert__(&self) -> PyCond {
        PyCond(!self.0.clone())
    }
    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

fn mixed_or_not_impl_hard(other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    if other.is_instance_of::<PySoftCond>() {
        return Err(PyTypeError::new_err(
            "a hard condition and a smooth condition cannot be combined; use hard_cond.as_weight() to turn the hard one into a 0/1 weight.",
        ));
    }
    Ok(not_implemented(other.py()))
}

macro_rules! hard_fn {
    ($rust:ident, $py:literal, $f:ident) => {
        #[doc = concat!("`summer4rust.hard.", $py, "(a, b)`: the hard comparison.")]
        #[pyfunction]
        #[pyo3(name = $py)]
        fn $rust(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyCond> {
            Ok(PyCond(hard::$f(post(&node_of(a)?), post(&node_of(b)?))))
        }
    };
}
hard_fn!(hard_gt, "hard_gt", gt);
hard_fn!(hard_ge, "hard_ge", ge);
hard_fn!(hard_lt, "hard_lt", lt);
hard_fn!(hard_le, "hard_le", le);

/// `where_(cond, a, b)`: a smooth condition blends (`w*a + (1-w)*b`), a hard one selects.
#[pyfunction]
#[pyo3(name = "where_")]
fn where_fn(
    cond: &Bound<'_, PyAny>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let (a, b) = (post(&node_of(a)?), post(&node_of(b)?));
    if let Ok(c) = cond.extract::<PyRef<'_, PySoftCond>>() {
        return Ok(PyExpr(summer4_expr::where_(c.0.clone(), a, b).into_node()));
    }
    if let Ok(c) = cond.extract::<PyRef<'_, PyCond>>() {
        return Ok(PyExpr(summer4_expr::where_(c.0.clone(), a, b).into_node()));
    }
    let name = cond
        .get_type()
        .name()
        .map(|n| n.to_string())
        .unwrap_or_else(|_| "object".into());
    Err(PyTypeError::new_err(format!(
        "where_ needs a condition from x.gt(at, width) or summer4rust.hard.gt(x, at), got {name}."
    )))
}

/// `ramp(arg, at, width, order=2)`: a smooth step from 0 to 1 across `[at - width/2, at + width/2]`.
#[pyfunction]
#[pyo3(name = "ramp", signature = (arg, at, width, order=2))]
fn ramp_fn(
    arg: &Bound<'_, PyAny>,
    at: &Bound<'_, PyAny>,
    width: &Bound<'_, PyAny>,
    order: i64,
) -> PyResult<PyExpr> {
    let order = ramp_order(order)?;
    let width = run_expr(&node_of(width)?)?;
    let e = summer4_expr::ramp(post(&node_of(arg)?), post(&node_of(at)?), width, order);
    Ok(PyExpr(e.into_node()))
}

/// `staircase(arg, times, levels, width, order=2)`: a smooth staircase.
#[pyfunction]
#[pyo3(name = "staircase", signature = (arg, times, levels, width, order=2))]
fn staircase_fn(
    arg: &Bound<'_, PyAny>,
    times: &Bound<'_, PyAny>,
    levels: &Bound<'_, PyAny>,
    width: &Bound<'_, PyAny>,
    order: i64,
) -> PyResult<PyExpr> {
    let order = ramp_order(order)?;
    let width = run_expr(&node_of(width)?)?;
    let e = summer4_expr::staircase(
        post(&node_of(arg)?),
        posts(&nodes_of(times)?),
        posts(&nodes_of(levels)?),
        width,
        order,
    )
    .map_err(AsPyErr::into_pyerr)?;
    Ok(PyExpr(e.into_node()))
}

/// `window(arg, start, end, width, order=2)`: a smooth window.
#[pyfunction]
#[pyo3(name = "window", signature = (arg, start, end, width, order=2))]
fn window_fn(
    arg: &Bound<'_, PyAny>,
    start: &Bound<'_, PyAny>,
    end: &Bound<'_, PyAny>,
    width: &Bound<'_, PyAny>,
    order: i64,
) -> PyResult<PyExpr> {
    let order = ramp_order(order)?;
    let width = run_expr(&node_of(width)?)?;
    let e = summer4_expr::window(
        post(&node_of(arg)?),
        post(&node_of(start)?),
        post(&node_of(end)?),
        width,
        order,
    );
    Ok(PyExpr(e.into_node()))
}

// ------------------------------------------------------------------------------------------
// Hermite
// ------------------------------------------------------------------------------------------

/// A Hermite interpolator spec: continuity `order` and a knot-derivative rule. Call it as
/// `h(arg, breakpoints, values)`.
#[pyclass(frozen, skip_from_py_object, name = "Hermite", module = "summer4rust")]
#[derive(Clone)]
pub struct PyHermite {
    inner: Hermite,
    derivs: String,
}

fn knots(
    breakpoints: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
) -> PyResult<(Vec<Expr<Post>>, NodeRef, bool)> {
    let bps = posts(&nodes_of(breakpoints)?);
    let seq = values.is_instance_of::<PyList>() || values.is_instance_of::<PyTuple>();
    let node = if seq {
        Arc::new(Node::Stack(nodes_of(values)?.into_boxed_slice()))
    } else {
        node_of(values)?
    };
    Ok((bps, node, seq))
}

#[pymethods]
impl PyHermite {
    #[new]
    #[pyo3(signature = (order, derivs="flat", eps_rel=1e-12))]
    fn new(order: i64, derivs: &str, eps_rel: f64) -> PyResult<Self> {
        let rule = match derivs {
            "flat" => rules::flat(),
            "centred" => rules::centred(),
            "spline" => rules::spline(),
            "monotone" => rules::monotone(eps_rel),
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown derivative rule {other:?}; use 'flat', 'centred', 'spline' or 'monotone'."
                )));
            }
        };
        let order = u8::try_from(order).unwrap_or(u8::MAX);
        Ok(PyHermite {
            inner: Hermite::new(order, rule).map_err(AsPyErr::into_pyerr)?,
            derivs: derivs.to_string(),
        })
    }

    /// Continuity order.
    #[getter]
    fn order(&self) -> u8 {
        self.inner.order
    }

    /// The derivative rule's name.
    #[getter]
    fn derivs(&self) -> String {
        self.derivs.clone()
    }

    /// Interpolate `values` at `breakpoints`, evaluated at `arg`. `values` is a list of
    /// scalars, or one array expression.
    fn __call__(
        &self,
        arg: &Bound<'_, PyAny>,
        breakpoints: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
    ) -> PyResult<PyExpr> {
        let arg = post(&node_of(arg)?);
        let (bps, node, seq) = knots(breakpoints, values)?;
        let e = if seq {
            let items: Vec<Expr<Post>> = match &*node {
                Node::Stack(xs) => xs.iter().map(post).collect(),
                _ => Vec::new(),
            };
            self.inner.call(arg, bps, items)
        } else {
            self.inner.call_array(arg, bps, post(&node))
        }
        .map_err(AsPyErr::into_pyerr)?;
        Ok(PyExpr(e.into_node()))
    }

    /// As calling it, with explicit knot derivatives of shape `[order, n]` or `[order, n, K]`.
    fn with_derivs(
        &self,
        arg: &Bound<'_, PyAny>,
        breakpoints: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
        derivs: &Bound<'_, PyAny>,
    ) -> PyResult<PyExpr> {
        let arg = post(&node_of(arg)?);
        let (bps, node, _) = knots(breakpoints, values)?;
        let d = post(&node_of(derivs)?);
        let e = self
            .inner
            .call_with_derivs(arg, bps, post(&node), d)
            .map_err(AsPyErr::into_pyerr)?;
        Ok(PyExpr(e.into_node()))
    }

    /// Interpolate every column of a `(T, K)` table at `arg` (default `Time()`); the result is
    /// grouped over `over`.
    #[pyo3(signature = (times, values, over, arg=None))]
    fn table(
        &self,
        times: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
        over: PyRef<'_, PyProperty>,
        arg: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyExpr> {
        let times = f64_vec(times)?;
        let values = ndarray_of(values)?;
        let arg = match arg {
            Some(a) => node_of(a)?,
            None => Arc::new(Node::Time),
        };
        let e = self
            .inner
            .table(&times, values, &over.0, post(&arg))
            .map_err(AsPyErr::into_pyerr)?;
        Ok(PyExpr(e.into_node()))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

// ------------------------------------------------------------------------------------------
// Time-varying constructors (wrapped by `summer4rust.timevarying`)
// ------------------------------------------------------------------------------------------

/// `timevarying.linear(arg, breakpoints, values)`.
#[pyfunction]
fn tv_linear(
    arg: &Bound<'_, PyAny>,
    breakpoints: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let e = summer4_expr::linear(
        post(&node_of(arg)?),
        posts(&nodes_of(breakpoints)?),
        posts(&nodes_of(values)?),
    )
    .map_err(AsPyErr::into_pyerr)?;
    Ok(PyExpr(e.into_node()))
}

/// `timevarying.sigmoidal(arg, breakpoints, values, sharpness=1.0)`.
#[pyfunction]
#[pyo3(signature = (arg, breakpoints, values, sharpness=1.0))]
fn tv_sigmoidal(
    arg: &Bound<'_, PyAny>,
    breakpoints: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
    sharpness: f64,
) -> PyResult<PyExpr> {
    let e = summer4_expr::sigmoidal(
        post(&node_of(arg)?),
        posts(&nodes_of(breakpoints)?),
        posts(&nodes_of(values)?),
        sharpness,
    )
    .map_err(AsPyErr::into_pyerr)?;
    Ok(PyExpr(e.into_node()))
}

/// `timevarying.step(arg, breakpoints, values)`.
#[pyfunction]
fn tv_step(
    arg: &Bound<'_, PyAny>,
    breakpoints: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let e = summer4_expr::step(
        post(&node_of(arg)?),
        posts(&nodes_of(breakpoints)?),
        posts(&nodes_of(values)?),
    )
    .map_err(AsPyErr::into_pyerr)?;
    Ok(PyExpr(e.into_node()))
}

/// `timevarying.gaussian_pulse(arg, centre, width, height)`.
#[pyfunction]
fn tv_gaussian_pulse(
    arg: &Bound<'_, PyAny>,
    centre: &Bound<'_, PyAny>,
    width: &Bound<'_, PyAny>,
    height: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let e = summer4_expr::gaussian_pulse(
        post(&node_of(arg)?),
        post(&node_of(centre)?),
        post(&node_of(width)?),
        post(&node_of(height)?),
    );
    Ok(PyExpr(e.into_node()))
}

/// Add this file's classes and functions to the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyExpr>()?;
    m.add_class::<PyFlowRef>()?;
    m.add_class::<PySoftCond>()?;
    m.add_class::<PyCond>()?;
    m.add_class::<PyHermite>()?;
    m.add_function(wrap_pyfunction!(param_fn, m)?)?;
    m.add_function(wrap_pyfunction!(field_ref_fn, m)?)?;
    m.add_function(wrap_pyfunction!(time_fn, m)?)?;
    m.add_function(wrap_pyfunction!(reduce_fn, m)?)?;
    m.add_function(wrap_pyfunction!(capture_fn, m)?)?;
    m.add_function(wrap_pyfunction!(table_interp_fn, m)?)?;
    m.add_function(wrap_pyfunction!(lookup_fn, m)?)?;
    m.add_function(wrap_pyfunction!(item_fn, m)?)?;
    m.add_function(wrap_pyfunction!(exp_fn, m)?)?;
    m.add_function(wrap_pyfunction!(log_fn, m)?)?;
    m.add_function(wrap_pyfunction!(sqrt_fn, m)?)?;
    m.add_function(wrap_pyfunction!(tanh_fn, m)?)?;
    m.add_function(wrap_pyfunction!(floor_fn, m)?)?;
    m.add_function(wrap_pyfunction!(maximum_fn, m)?)?;
    m.add_function(wrap_pyfunction!(minimum_fn, m)?)?;
    m.add_function(wrap_pyfunction!(clip_fn, m)?)?;
    m.add_function(wrap_pyfunction!(hard_gt, m)?)?;
    m.add_function(wrap_pyfunction!(hard_ge, m)?)?;
    m.add_function(wrap_pyfunction!(hard_lt, m)?)?;
    m.add_function(wrap_pyfunction!(hard_le, m)?)?;
    m.add_function(wrap_pyfunction!(where_fn, m)?)?;
    m.add_function(wrap_pyfunction!(ramp_fn, m)?)?;
    m.add_function(wrap_pyfunction!(staircase_fn, m)?)?;
    m.add_function(wrap_pyfunction!(window_fn, m)?)?;
    m.add_function(wrap_pyfunction!(tv_linear, m)?)?;
    m.add_function(wrap_pyfunction!(tv_sigmoidal, m)?)?;
    m.add_function(wrap_pyfunction!(tv_step, m)?)?;
    m.add_function(wrap_pyfunction!(tv_gaussian_pulse, m)?)?;
    Ok(())
}
