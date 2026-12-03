//! Flow declarations, adjustments, splits, pairings, the initial population, the force of
//! infection and the mixing matrix (spec section 2.3). Each class wraps the Rust declaration
//! type; every constructor forwards to it, so validation and messages are the Rust crates'.

use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyTuple};
use summer4_expr::{
    Expr, FoiKind, ForceOfInfection, InfectiousnessNormalize, MixingMatrix, MixingNormalize, Node,
    NodeRef, Run, Step,
};
use summer4_model::{
    Adjustment, ChainRate, EntryFlow, ExitFlow, Flow, InitSplit, InitWeight, InitWeights,
    InitialPopulation, Pairing, SplitSpec, SplitValue, TraitChain, TraitMatrix, TransitionFlow,
};
use summer4_taxonomy::{FlowWhere, Selector};

use crate::errors::AsPyErr;
use crate::expr::{PyExpr, ndarray_of, node_of, stage_name, try_node};
use crate::taxonomy::{PyProperty, PySel, PySelector, extract_comp, extract_sel, sel_to_py};

fn type_name(obj: &Bound<'_, PyAny>) -> String {
    obj.get_type()
        .name()
        .map(|n| n.to_string())
        .unwrap_or_else(|_| "object".into())
}

/// A compartment selector argument (`TypeError` for anything that is not a selector).
pub fn comp_sel(obj: &Bound<'_, PyAny>) -> PyResult<Selector> {
    if !obj.is_instance_of::<PySelector>() {
        return Err(PyTypeError::new_err(format!(
            "Expected a Selector, got {}.",
            type_name(obj)
        )));
    }
    extract_comp(obj)
}

fn step_expr(obj: &Bound<'_, PyAny>) -> PyResult<Expr<Step>> {
    Expr::<Step>::from_node(node_of(obj)?).map_err(AsPyErr::into_pyerr)
}

fn run_expr(obj: &Bound<'_, PyAny>) -> PyResult<Expr<Run>> {
    Expr::<Run>::from_node(node_of(obj)?).map_err(AsPyErr::into_pyerr)
}

fn is_number(obj: &Bound<'_, PyAny>) -> bool {
    obj.is_instance_of::<PyBool>()
        || obj.is_instance_of::<PyInt>()
        || obj.is_instance_of::<PyFloat>()
}

// ------------------------------------------------------------------------------------------
// Adjustments
// ------------------------------------------------------------------------------------------

/// Base class of `Multiply` and `Overwrite`.
#[pyclass(
    frozen,
    subclass,
    skip_from_py_object,
    name = "Adjustment",
    module = "summer4rust"
)]
#[derive(Clone)]
pub struct PyAdjustment(pub Adjustment);

/// Multiply the previous aligned rate by `value`.
#[pyclass(
    frozen,
    extends = PyAdjustment,
    skip_from_py_object,
    name = "Multiply",
    module = "summer4rust"
)]
pub struct PyMultiply;

/// Replace the previous aligned rate with `value`.
#[pyclass(
    frozen,
    extends = PyAdjustment,
    skip_from_py_object,
    name = "Overwrite",
    module = "summer4rust"
)]
pub struct PyOverwrite;

fn adjusted(
    base: Adjustment,
    where_: Option<&Bound<'_, PyAny>>,
    precedence: Option<i32>,
) -> PyResult<Adjustment> {
    let mut a = base;
    if let Some(w) = where_ {
        let fw = match extract_sel(w)? {
            PySel::Comp(s) => FlowWhere::Compartment(s),
            PySel::Edge(e) => FlowWhere::Edge(e),
        };
        a = a.with_where(fw);
    }
    if let Some(p) = precedence {
        a = a.with_precedence(p);
    }
    Ok(a)
}

#[pymethods]
impl PyMultiply {
    #[new]
    #[pyo3(signature = (value, r#where=None, precedence=None))]
    fn new(
        value: &Bound<'_, PyAny>,
        r#where: Option<&Bound<'_, PyAny>>,
        precedence: Option<i32>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let a = adjusted(Adjustment::multiply(step_expr(value)?), r#where, precedence)?;
        Ok(PyClassInitializer::from(PyAdjustment(a)).add_subclass(PyMultiply))
    }
}

#[pymethods]
impl PyOverwrite {
    #[new]
    #[pyo3(signature = (value, r#where=None, precedence=None))]
    fn new(
        value: &Bound<'_, PyAny>,
        r#where: Option<&Bound<'_, PyAny>>,
        precedence: Option<i32>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let a = adjusted(
            Adjustment::overwrite(step_expr(value)?),
            r#where,
            precedence,
        )?;
        Ok(PyClassInitializer::from(PyAdjustment(a)).add_subclass(PyOverwrite))
    }
}

#[pymethods]
impl PyAdjustment {
    /// The multiplier or replacement.
    #[getter]
    fn value(&self) -> Option<PyExpr> {
        match &self.0 {
            Adjustment::Multiply { value, .. } | Adjustment::Overwrite { value, .. } => {
                Some(PyExpr(value.node().clone()))
            }
            Adjustment::Transform { .. } => None,
        }
    }

    /// The selector restricting the edges, or `None`.
    #[getter]
    #[pyo3(name = "where")]
    fn where_<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        match self.0.where_of() {
            None => Ok(None),
            Some(FlowWhere::Compartment(s)) => sel_to_py(py, PySel::Comp(s.clone())).map(Some),
            Some(FlowWhere::Edge(e)) => sel_to_py(py, PySel::Edge(e.clone())).map(Some),
        }
    }

    /// The explicit precedence, or `None`.
    #[getter]
    fn precedence(&self) -> Option<i32> {
        self.0.precedence()
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

fn adjustment_obj<'py>(py: Python<'py>, a: &Adjustment) -> PyResult<Bound<'py, PyAny>> {
    let base = PyClassInitializer::from(PyAdjustment(a.clone()));
    Ok(match a {
        Adjustment::Multiply { .. } => Bound::new(py, base.add_subclass(PyMultiply))?.into_any(),
        Adjustment::Overwrite { .. } => Bound::new(py, base.add_subclass(PyOverwrite))?.into_any(),
        Adjustment::Transform { .. } => Bound::new(py, base)?.into_any(),
    })
}

/// Adjustments from `None`, one adjustment or a sequence of them.
pub fn adjustments_of(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Adjustment>> {
    let Some(obj) = obj else {
        return Ok(Vec::new());
    };
    if obj.is_none() {
        return Ok(Vec::new());
    }
    if let Ok(a) = obj.extract::<PyRef<'_, PyAdjustment>>() {
        return Ok(vec![a.0.clone()]);
    }
    obj.try_iter()?
        .map(|item| adjustment_of(&item?))
        .collect::<PyResult<Vec<_>>>()
}

/// One adjustment object.
pub fn adjustment_of(obj: &Bound<'_, PyAny>) -> PyResult<Adjustment> {
    match obj.extract::<PyRef<'_, PyAdjustment>>() {
        Ok(a) => Ok(a.0.clone()),
        Err(_) => Err(PyTypeError::new_err(format!(
            "Expected an Adjustment (Multiply or Overwrite), got {}.",
            type_name(obj)
        ))),
    }
}

/// `Transform(fn, *args)` is not available: no Python runs inside a model (decision 0003).
#[pyfunction]
#[pyo3(name = "Transform", signature = (*_args, **_kwargs))]
fn transform_fn(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    Err(PyTypeError::new_err(
        "Transform is not supported by summer4rust (decision 0003 / N15): no Python function runs inside a model.",
    ))
}

// ------------------------------------------------------------------------------------------
// Pairings
// ------------------------------------------------------------------------------------------

fn chain_rate(obj: &Bound<'_, PyAny>) -> PyResult<ChainRate> {
    if obj.extract::<PyRef<'_, PyExpr>>().is_ok() {
        return Ok(ChainRate::Expr(step_expr(obj)?));
    }
    if is_number(obj) {
        return Ok(ChainRate::Number(obj.extract::<f64>()?));
    }
    if let Ok(x) = obj.extract::<f64>() {
        return Ok(ChainRate::Number(x));
    }
    Err(PyTypeError::new_err(format!(
        "TraitChain rate must be a number or a rate expression, got {}.",
        type_name(obj)
    )))
}

/// Explicit `(source trait, dest trait)` pairs on one property.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "TraitChain",
    module = "summer4rust"
)]
#[derive(Clone)]
pub struct PyTraitChain(pub TraitChain);

#[pymethods]
impl PyTraitChain {
    #[new]
    #[pyo3(signature = (property, pairs, rates=None))]
    fn new(
        property: PyRef<'_, PyProperty>,
        pairs: Vec<(String, String)>,
        rates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let rates = match rates {
            None => None,
            Some(r) if r.is_none() => None,
            Some(r) => Some(
                r.try_iter()?
                    .map(|x| chain_rate(&x?))
                    .collect::<PyResult<Vec<_>>>()?,
            ),
        };
        let c = TraitChain::new(property.0.clone(), pairs, rates).map_err(AsPyErr::into_pyerr)?;
        Ok(PyTraitChain(c))
    }

    /// An ageing chain from numeric lower-bound trait names.
    #[staticmethod]
    #[pyo3(signature = (age, *, unit=1.0))]
    fn from_breakpoints(age: PyRef<'_, PyProperty>, unit: f64) -> PyResult<Self> {
        Ok(PyTraitChain(
            TraitChain::from_breakpoints(&age.0, unit).map_err(AsPyErr::into_pyerr)?,
        ))
    }

    /// The property whose traits move.
    #[getter]
    fn property(&self) -> PyProperty {
        PyProperty(self.0.property.clone())
    }

    /// The `(source, dest)` pairs.
    #[getter]
    fn pairs(&self) -> Vec<(String, String)> {
        self.0
            .pairs
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// A dense or sparse transition matrix over one property (`dest x source`).
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "TraitMatrix",
    module = "summer4rust"
)]
#[derive(Clone)]
pub struct PyTraitMatrix(pub TraitMatrix);

#[pymethods]
impl PyTraitMatrix {
    #[new]
    #[pyo3(signature = (property, matrix))]
    fn new(property: PyRef<'_, PyProperty>, matrix: &Bound<'_, PyAny>) -> PyResult<Self> {
        let m = TraitMatrix::new(property.0.clone(), ndarray_of(matrix)?)
            .map_err(AsPyErr::into_pyerr)?;
        Ok(PyTraitMatrix(m))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

fn pairing_of(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Pairing>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(c) = obj.extract::<PyRef<'_, PyTraitChain>>() {
        return Ok(Some(Pairing::Chain(c.0.clone())));
    }
    if let Ok(m) = obj.extract::<PyRef<'_, PyTraitMatrix>>() {
        return Ok(Some(Pairing::Matrix(m.0.clone())));
    }
    Err(PyTypeError::new_err(format!(
        "pairing must be a TraitChain or a TraitMatrix, got {}.",
        type_name(obj)
    )))
}

// ------------------------------------------------------------------------------------------
// Splits
// ------------------------------------------------------------------------------------------

fn split_value(obj: &Bound<'_, PyAny>) -> PyResult<SplitValue> {
    if obj.extract::<PyRef<'_, PyExpr>>().is_ok() {
        return Ok(SplitValue::Expr(step_expr(obj)?));
    }
    obj.extract::<f64>().map(SplitValue::Number).map_err(|_| {
        PyTypeError::new_err(format!(
            "split proportions must be numbers or rate expressions, got {}.",
            type_name(obj)
        ))
    })
}

fn split_of(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<SplitSpec>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    let mut spec = SplitSpec::new();
    for item in obj.call_method0("items")?.try_iter()? {
        let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item?.extract()?;
        let name = match k.extract::<String>() {
            Ok(s) => s,
            Err(_) => k
                .extract::<PyProperty>()
                .map_err(|_| {
                    PyTypeError::new_err(format!(
                        "split keys must be properties or property names, got {}.",
                        type_name(&k)
                    ))
                })?
                .0
                .name()
                .to_string(),
        };
        let mut props: Vec<(String, SplitValue)> = Vec::new();
        for pair in v.call_method0("items")?.try_iter()? {
            let (t, x): (String, Bound<'_, PyAny>) = pair?.extract()?;
            props.push((t, split_value(&x)?));
        }
        spec.insert_named(&name, props)
            .map_err(AsPyErr::into_pyerr)?;
    }
    if spec.is_empty() {
        return Ok(None);
    }
    Ok(Some(spec))
}

// ------------------------------------------------------------------------------------------
// Flows
// ------------------------------------------------------------------------------------------

/// Population moving from source compartments to destination compartments.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "TransitionFlow",
    module = "summer4rust"
)]
#[derive(Clone)]
pub struct PyTransitionFlow(pub TransitionFlow);

#[pymethods]
impl PyTransitionFlow {
    #[new]
    #[pyo3(signature = (name, source, dest, rate, *, pairing=None, split=None, absolute=false, adjust=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        name: &str,
        source: &Bound<'_, PyAny>,
        dest: &Bound<'_, PyAny>,
        rate: &Bound<'_, PyAny>,
        pairing: Option<&Bound<'_, PyAny>>,
        split: Option<&Bound<'_, PyAny>>,
        absolute: bool,
        adjust: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut f = TransitionFlow::new(name, comp_sel(source)?, comp_sel(dest)?, step_expr(rate)?);
        f.pairing = pairing_of(pairing)?;
        f.split = split_of(split)?;
        f.absolute = absolute;
        f.adjust = adjustments_of(adjust)?;
        Ok(PyTransitionFlow(f))
    }

    /// The flow name.
    #[getter]
    fn name(&self) -> String {
        self.0.name.to_string()
    }
    /// The source selector.
    #[getter]
    fn source<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        sel_to_py(py, PySel::Comp(self.0.source.clone()))
    }
    /// The destination selector.
    #[getter]
    fn dest<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        sel_to_py(py, PySel::Comp(self.0.dest.clone()))
    }
    /// The rate expression.
    #[getter]
    fn rate(&self) -> PyExpr {
        PyExpr(self.0.rate.node().clone())
    }
    /// True when the rate is people per unit time.
    #[getter]
    fn absolute(&self) -> bool {
        self.0.absolute
    }
    /// The adjustments, in declaration order.
    #[getter]
    fn adjust<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        adjustments_tuple(py, &self.0.adjust)
    }
    fn __repr__(&self) -> String {
        format!("TransitionFlow(name={:?})", &*self.0.name)
    }
}

fn adjustments_tuple<'py>(py: Python<'py>, adj: &[Adjustment]) -> PyResult<Bound<'py, PyTuple>> {
    let items = adj
        .iter()
        .map(|a| adjustment_obj(py, a))
        .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, items)
}

/// Population leaving source compartments to outside the system.
#[pyclass(frozen, skip_from_py_object, name = "ExitFlow", module = "summer4rust")]
#[derive(Clone)]
pub struct PyExitFlow(pub ExitFlow);

#[pymethods]
impl PyExitFlow {
    #[new]
    #[pyo3(signature = (name, source, rate, *, absolute=false, adjust=None))]
    fn new(
        name: &str,
        source: &Bound<'_, PyAny>,
        rate: &Bound<'_, PyAny>,
        absolute: bool,
        adjust: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut f = ExitFlow::new(name, comp_sel(source)?, step_expr(rate)?);
        f.absolute = absolute;
        f.adjust = adjustments_of(adjust)?;
        Ok(PyExitFlow(f))
    }

    /// The flow name.
    #[getter]
    fn name(&self) -> String {
        self.0.name.to_string()
    }
    /// The source selector.
    #[getter]
    fn source<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        sel_to_py(py, PySel::Comp(self.0.source.clone()))
    }
    /// The rate expression.
    #[getter]
    fn rate(&self) -> PyExpr {
        PyExpr(self.0.rate.node().clone())
    }
    /// True when the rate is people per unit time.
    #[getter]
    fn absolute(&self) -> bool {
        self.0.absolute
    }
    /// The adjustments, in declaration order.
    #[getter]
    fn adjust<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        adjustments_tuple(py, &self.0.adjust)
    }
    fn __repr__(&self) -> String {
        format!("ExitFlow(name={:?})", &*self.0.name)
    }
}

/// Population entering destination compartments from outside the system.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "EntryFlow",
    module = "summer4rust"
)]
#[derive(Clone)]
pub struct PyEntryFlow(pub EntryFlow);

#[pymethods]
impl PyEntryFlow {
    #[new]
    #[pyo3(signature = (name, dest, rate, *, split=None, adjust=None))]
    fn new(
        name: &str,
        dest: &Bound<'_, PyAny>,
        rate: &Bound<'_, PyAny>,
        split: Option<&Bound<'_, PyAny>>,
        adjust: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut f = EntryFlow::new(name, comp_sel(dest)?, step_expr(rate)?);
        f.split = split_of(split)?;
        f.adjust = adjustments_of(adjust)?;
        Ok(PyEntryFlow(f))
    }

    /// The flow name.
    #[getter]
    fn name(&self) -> String {
        self.0.name.to_string()
    }
    /// The destination selector.
    #[getter]
    fn dest<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        sel_to_py(py, PySel::Comp(self.0.dest.clone()))
    }
    /// The rate expression.
    #[getter]
    fn rate(&self) -> PyExpr {
        PyExpr(self.0.rate.node().clone())
    }
    /// The adjustments, in declaration order.
    #[getter]
    fn adjust<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        adjustments_tuple(py, &self.0.adjust)
    }
    fn __repr__(&self) -> String {
        format!("EntryFlow(name={:?})", &*self.0.name)
    }
}

/// Any flow declaration object as a Rust `Flow`.
pub fn flow_of(obj: &Bound<'_, PyAny>) -> PyResult<Flow> {
    if let Ok(f) = obj.extract::<PyRef<'_, PyTransitionFlow>>() {
        return Ok(Flow::Transition(f.0.clone()));
    }
    if let Ok(f) = obj.extract::<PyRef<'_, PyExitFlow>>() {
        return Ok(Flow::Exit(f.0.clone()));
    }
    if let Ok(f) = obj.extract::<PyRef<'_, PyEntryFlow>>() {
        return Ok(Flow::Entry(f.0.clone()));
    }
    Err(PyTypeError::new_err(format!(
        "Expected a TransitionFlow, ExitFlow or EntryFlow, got {}.",
        type_name(obj)
    )))
}

/// A flow declaration as its Python object.
pub fn flow_obj<'py>(py: Python<'py>, f: &Flow) -> PyResult<Bound<'py, PyAny>> {
    Ok(match f {
        Flow::Transition(t) => Bound::new(py, PyTransitionFlow(t.clone()))?.into_any(),
        Flow::Exit(t) => Bound::new(py, PyExitFlow(t.clone()))?.into_any(),
        Flow::Entry(t) => Bound::new(py, PyEntryFlow(t.clone()))?.into_any(),
    })
}

// ------------------------------------------------------------------------------------------
// Initial population
// ------------------------------------------------------------------------------------------

/// The `REMAINDER` marker: what is left after the other traits of a split.
#[pyclass(frozen, name = "_Remainder", module = "summer4rust")]
pub struct PyRemainder;

#[pymethods]
impl PyRemainder {
    fn __repr__(&self) -> &'static str {
        "REMAINDER"
    }
}

fn init_weight(obj: &Bound<'_, PyAny>) -> PyResult<InitWeight> {
    if obj.is_instance_of::<PyRemainder>() {
        return Ok(InitWeight::Remainder);
    }
    if obj.extract::<PyRef<'_, PyExpr>>().is_ok() {
        return Ok(InitWeight::Expr(run_expr(obj)?));
    }
    obj.extract::<f64>().map(InitWeight::Number).map_err(|_| {
        PyTypeError::new_err(format!(
            "split weights must be numbers, rate expressions or REMAINDER, got {}.",
            type_name(obj)
        ))
    })
}

/// A population split along one property, optionally filtered or keyed by others.
#[pyclass(frozen, skip_from_py_object, name = "Split", module = "summer4rust")]
#[derive(Clone)]
pub struct PySplit(pub InitSplit);

#[pymethods]
impl PySplit {
    #[new]
    #[pyo3(signature = (prop, weights, *, by=None, r#where=None, normalize=false))]
    fn new(
        prop: PyRef<'_, PyProperty>,
        weights: &Bound<'_, PyAny>,
        by: Option<&Bound<'_, PyAny>>,
        r#where: Option<&Bound<'_, PyAny>>,
        normalize: bool,
    ) -> PyResult<Self> {
        // An expression answers `hasattr(.., "items")` (nested parameter paths), so test it first.
        let w = if !weights.is_instance_of::<PyExpr>() && weights.hasattr("items")? {
            let mut items: Vec<(String, InitWeight)> = Vec::new();
            for it in weights.call_method0("items")?.try_iter()? {
                let (k, v): (String, Bound<'_, PyAny>) = it?.extract()?;
                items.push((k, init_weight(&v)?));
            }
            InitWeights::map(items)
        } else {
            InitWeights::Expr(run_expr(weights)?)
        };
        let mut s = InitSplit::new(&prop.0, w);
        if let Some(by) = by
            && !by.is_none()
        {
            let props = if let Ok(p) = by.extract::<PyProperty>() {
                vec![p.0]
            } else {
                by.try_iter()?
                    .map(|p| Ok(p?.extract::<PyProperty>()?.0))
                    .collect::<PyResult<Vec<_>>>()?
            };
            s = s.by(props);
        }
        if let Some(w) = r#where
            && !w.is_none()
        {
            s = s.where_(comp_sel(w)?);
        }
        if normalize {
            s = s.normalize();
        }
        Ok(PySplit(s))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// Declarative base totals plus ordered splits.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "InitialPopulation",
    module = "summer4rust"
)]
#[derive(Clone)]
pub struct PyInitialPopulation(pub InitialPopulation);

fn base_value(obj: &Bound<'_, PyAny>) -> PyResult<Expr<Run>> {
    if is_number(obj) {
        return Ok(Expr::<Run>::from(obj.extract::<f64>()?));
    }
    let node: NodeRef = node_of(obj)?;
    Expr::<Run>::from_node(node.clone()).map_err(|_| {
        PyValueError::new_err(format!(
            "Base value rate expression must be run-stage, got {}-stage {}.",
            stage_name(summer4_expr::stage(&node)),
            node.py_repr()
        ))
    })
}

/// Build an initial population from `base` (a mapping or a sequence of pairs) and `splits`.
pub fn population_of(
    base: &Bound<'_, PyAny>,
    splits: Option<&Bound<'_, PyAny>>,
) -> PyResult<InitialPopulation> {
    let pairs: Vec<Bound<'_, PyAny>> = if base.hasattr("items")? {
        base.call_method0("items")?
            .try_iter()?
            .collect::<PyResult<_>>()?
    } else {
        base.try_iter()?.collect::<PyResult<_>>()?
    };
    let mut entries: Vec<(Selector, Expr<Run>)> = Vec::new();
    for p in pairs {
        let (s, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = p.extract()?;
        entries.push((comp_sel(&s)?, base_value(&v)?));
    }
    let mut pop = InitialPopulation::new(entries);
    if let Some(splits) = splits
        && !splits.is_none()
    {
        for s in splits.try_iter()? {
            let s = s?;
            let sp = s.extract::<PyRef<'_, PySplit>>().map_err(|_| {
                PyTypeError::new_err(format!("Expected a Split, got {}.", type_name(&s)))
            })?;
            pop = pop.with_split(sp.0.clone());
        }
    }
    Ok(pop)
}

#[pymethods]
impl PyInitialPopulation {
    #[new]
    #[pyo3(signature = (base, splits=None))]
    fn new(base: &Bound<'_, PyAny>, splits: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        Ok(PyInitialPopulation(population_of(base, splits)?))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

// ------------------------------------------------------------------------------------------
// Force of infection and mixing
// ------------------------------------------------------------------------------------------

/// A contact matrix between the traits of one property.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "MixingMatrix",
    module = "summer4rust"
)]
#[derive(Clone)]
pub struct PyMixingMatrix(pub MixingMatrix);

#[pymethods]
impl PyMixingMatrix {
    #[new]
    #[pyo3(signature = (prop, matrix, *, normalize=None, check_reciprocal=false))]
    fn new(
        prop: PyRef<'_, PyProperty>,
        matrix: &Bound<'_, PyAny>,
        normalize: Option<&Bound<'_, PyAny>>,
        check_reciprocal: bool,
    ) -> PyResult<Self> {
        let norm_name = match normalize {
            Some(n) if !n.is_none() => n.extract::<String>()?,
            _ => "rows".to_string(),
        };
        let norm = match norm_name.as_str() {
            "rows" => MixingNormalize::Rows,
            "none" => MixingNormalize::None,
            other => {
                return Err(PyValueError::new_err(format!(
                    "MixingMatrix normalize must be 'rows' or 'none', got {other:?}."
                )));
            }
        };
        let m = if matrix.extract::<PyRef<'_, PyExpr>>().is_ok() {
            MixingMatrix::from_expr(prop.0.clone(), node_of(matrix)?, norm, check_reciprocal)
        } else if matrix.is_instance_of::<PyList>()
            || matrix.is_instance_of::<PyTuple>()
            || matrix.hasattr("shape")?
        {
            MixingMatrix::from_array(prop.0.clone(), ndarray_of(matrix)?, norm, check_reciprocal)
                .map_err(AsPyErr::into_pyerr)?
        } else {
            return Err(PyTypeError::new_err(format!(
                "MixingMatrix matrix must be an array, FieldRef, or RateOps; got {}.",
                type_name(matrix)
            )));
        };
        Ok(PyMixingMatrix(m))
    }

    /// The property mixed over.
    #[getter]
    fn prop(&self) -> PyProperty {
        PyProperty(self.0.prop.clone())
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

fn infectiousness_of(
    obj: Option<&Bound<'_, PyAny>>,
    group_by: Option<&summer4_taxonomy::Property>,
) -> PyResult<Vec<(Selector, NodeRef)>> {
    let Some(obj) = obj else {
        return Ok(Vec::new());
    };
    if obj.is_none() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    if obj.hasattr("items")? {
        let Some(g) = group_by else {
            return Err(PyTypeError::new_err(
                "infectiousness cannot be a trait mapping when group_by is None (one whole-population group); pass a sequence of (selector, weight) pairs.",
            ));
        };
        for it in obj.call_method0("items")?.try_iter()? {
            let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = it?.extract()?;
            let sel = match k.extract::<String>() {
                Ok(name) => g.sel(&name).map_err(AsPyErr::into_pyerr)?,
                Err(_) => comp_sel(&k)?,
            };
            out.push((sel, node_of(&v)?));
        }
    } else {
        for it in obj.try_iter()? {
            let (s, w): (Bound<'_, PyAny>, Bound<'_, PyAny>) = it?.extract()?;
            out.push((comp_sel(&s)?, node_of(&w)?));
        }
    }
    Ok(out)
}

/// `ForceOfInfection(name, *, infectious, ...)`: a force of infection, usable directly as a flow
/// rate (a `Step`-stage expression).
#[pyfunction]
#[pyo3(
    name = "ForceOfInfection",
    signature = (name, *, infectious, group_by=None, mixing=None, kind=None, contact_rate=None,
                 denominator=None, infectiousness=None, normalize_infectiousness=None,
                 exponent=None)
)]
#[allow(clippy::too_many_arguments)]
fn foi_fn(
    name: &str,
    infectious: &Bound<'_, PyAny>,
    group_by: Option<PyRef<'_, PyProperty>>,
    mixing: Option<PyRef<'_, PyMixingMatrix>>,
    kind: Option<&Bound<'_, PyAny>>,
    contact_rate: Option<&Bound<'_, PyAny>>,
    denominator: Option<&Bound<'_, PyAny>>,
    infectiousness: Option<&Bound<'_, PyAny>>,
    normalize_infectiousness: Option<&Bound<'_, PyAny>>,
    exponent: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyExpr> {
    let kind = match kind {
        None => FoiKind::Frequency,
        Some(k) if k.is_none() => FoiKind::Frequency,
        Some(k) => match k.extract::<String>() {
            Ok(s) => match s.as_str() {
                "frequency" => FoiKind::Frequency,
                "density" => FoiKind::Density,
                "generalised" => FoiKind::Generalised,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "ForceOfInfection kind must be 'frequency', 'density' or 'generalised', got {other:?}."
                    )));
                }
            },
            Err(_) => {
                return Err(PyTypeError::new_err(
                    "a callable ForceOfInfection kind is not supported by summer4rust (decision 0003 / N15): no Python function runs inside a model.",
                ));
            }
        },
    };
    let contact: NodeRef = match contact_rate {
        Some(c) if !c.is_none() => node_of(c)?,
        _ => Arc::new(Node::Const(1.0)),
    };
    let mut f = ForceOfInfection::new(name, comp_sel(infectious)?, kind, contact);
    f.group_by = group_by.as_ref().map(|g| g.0.clone());
    f.mixing = mixing.map(|m| m.0.clone());
    if let Some(d) = denominator
        && !d.is_none()
    {
        f.denominator = Some(comp_sel(d)?);
    }
    f.infectiousness = infectiousness_of(infectiousness, f.group_by.as_ref())?;
    if let Some(n) = normalize_infectiousness
        && !n.is_none()
    {
        f.normalize = Some(match n.extract::<String>()?.as_str() {
            "population" => InfectiousnessNormalize::Population,
            "mean" => InfectiousnessNormalize::Mean,
            other => {
                return Err(PyValueError::new_err(format!(
                    "normalize_infectiousness must be 'population' or 'mean', got {other:?}."
                )));
            }
        });
    }
    if let Some(e) = exponent
        && !e.is_none()
    {
        f.exponent = Some(node_of(e)?);
    }
    let e = summer4_expr::foi(f).map_err(AsPyErr::into_pyerr)?;
    Ok(PyExpr(e.into_node()))
}

/// Whether `obj` is a Python number or an expression (used by tests of argument conversion).
#[pyfunction]
fn _is_rate_like(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(try_node(obj)?.is_some())
}

/// Add this file's classes and functions to the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAdjustment>()?;
    m.add_class::<PyMultiply>()?;
    m.add_class::<PyOverwrite>()?;
    m.add_class::<PyTraitChain>()?;
    m.add_class::<PyTraitMatrix>()?;
    m.add_class::<PyTransitionFlow>()?;
    m.add_class::<PyExitFlow>()?;
    m.add_class::<PyEntryFlow>()?;
    m.add_class::<PyRemainder>()?;
    m.add_class::<PySplit>()?;
    m.add_class::<PyInitialPopulation>()?;
    m.add_class::<PyMixingMatrix>()?;
    m.add("REMAINDER", PyRemainder)?;
    m.add_function(wrap_pyfunction!(transform_fn, m)?)?;
    m.add_function(wrap_pyfunction!(foi_fn, m)?)?;
    m.add_function(wrap_pyfunction!(_is_rate_like, m)?)?;
    Ok(())
}
