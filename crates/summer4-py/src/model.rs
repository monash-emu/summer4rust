//! `FlowModel` (the mutable builder) and `CompiledModel` (spec section 2.3), plus the parameter
//! conversion of section 3.2.

use std::collections::BTreeMap;
use std::sync::Arc;

use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use summer4_expr::{ExtraParams, FlowReduce, ParamPath, ParamValues};
use summer4_model::{
    CompileOptions, CompiledModel, Diagnostic, FlowKind, FlowModel, InitialPopulation,
};
use summer4_taxonomy::EdgeMap;

use crate::convert::{array1, array2};
use crate::errors::AsPyErr;
use crate::expr::{flow_ref_obj, ndarray_of};
use crate::flows::{
    PyInitialPopulation, adjustment_of, comp_sel, flow_obj, flow_of, population_of,
};
use crate::outputs::{PyPropertyData, PyRunResult, run_py, state_data};
use crate::taxonomy::{PyProperty, PyPropertyMap};

// ------------------------------------------------------------------------------------------
// Parameters (section 3.2)
// ------------------------------------------------------------------------------------------

fn walk_params(
    obj: &Bound<'_, PyAny>,
    prefix: &mut Vec<String>,
    out: &mut ParamValues,
) -> PyResult<()> {
    let obj = if obj.hasattr("_asdict")? {
        obj.call_method0("_asdict")?
    } else {
        obj.clone()
    };
    if obj.hasattr("items")? {
        for item in obj.call_method0("items")?.try_iter()? {
            let (k, v): (String, Bound<'_, PyAny>) = item?.extract()?;
            prefix.push(k);
            walk_params(&v, prefix, out)?;
            prefix.pop();
        }
        return Ok(());
    }
    if prefix.is_empty() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "params must be a mapping (or a NamedTuple) of parameter values.",
        ));
    }
    let path = ParamPath::new(prefix.clone()).map_err(AsPyErr::into_pyerr)?;
    out.insert(path, ndarray_of(&obj)?);
    Ok(())
}

/// A (possibly nested) mapping of parameter values as `ParamValues`.
pub fn param_values(obj: &Bound<'_, PyAny>) -> PyResult<ParamValues> {
    let mut out = ParamValues::default();
    if obj.is_none() {
        return Ok(out);
    }
    walk_params(obj, &mut Vec::new(), &mut out)?;
    Ok(out)
}

// ------------------------------------------------------------------------------------------
// EdgeMap
// ------------------------------------------------------------------------------------------

/// The edges of one flow over the compartment map.
#[pyclass(frozen, skip_from_py_object, name = "EdgeMap", module = "summer4rust")]
#[derive(Clone)]
pub struct PyEdgeMap(pub EdgeMap);

fn idx_array<'py>(
    py: Python<'py>,
    idx: Option<&[u32]>,
) -> PyResult<Option<Bound<'py, PyArray1<i32>>>> {
    idx.map(|v| array1(py, v.iter().map(|&i| i as i32).collect()))
        .transpose()
}

#[pymethods]
impl PyEdgeMap {
    /// Source row per edge (int32), or `None` for an entry flow.
    #[getter]
    fn src_idx<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<i32>>>> {
        idx_array(py, self.0.src_idx())
    }

    /// Destination row per edge (int32), or `None` for an exit flow.
    #[getter]
    fn dest_idx<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<i32>>>> {
        idx_array(py, self.0.dest_idx())
    }

    /// Number of edges.
    #[getter]
    fn n_edges(&self) -> usize {
        self.0.n_edges()
    }

    fn __len__(&self) -> usize {
        self.0.n_edges()
    }

    /// One label per edge: `state=S -> state=I`.
    fn labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.labels())
    }

    fn __repr__(&self) -> String {
        format!("EdgeMap(n_edges={})", self.0.n_edges())
    }
}

// ------------------------------------------------------------------------------------------
// FlowModel
// ------------------------------------------------------------------------------------------

const UNSUPPORTED: &str = "is not supported by summer4rust (decision 0003 / N15)";

/// Named flows over one property map: the mutable builder.
#[pyclass(name = "FlowModel", module = "summer4rust")]
pub struct PyFlowModel {
    inner: FlowModel,
}

#[pymethods]
impl PyFlowModel {
    #[new]
    fn new(pmap: PyRef<'_, PyPropertyMap>) -> Self {
        PyFlowModel {
            inner: FlowModel::new((*pmap.0).clone()),
        }
    }

    /// The compartment map.
    #[getter]
    fn pmap(&self) -> PyPropertyMap {
        PyPropertyMap(Arc::new(self.inner.pmap().clone()))
    }

    /// The declared flows, in declaration order.
    #[getter]
    fn flows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items = self
            .inner
            .flows()
            .iter()
            .map(|f| flow_obj(py, f))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, items)
    }

    /// Register a named flow and return a `FlowRef` to it. Names must be unique.
    fn add_flow<'py>(
        &mut self,
        py: Python<'py>,
        flow: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let h = self
            .inner
            .add_flow(flow_of(flow)?)
            .map_err(AsPyErr::into_pyerr)?;
        flow_ref_obj(py, h.name(), FlowReduce::Identity)
    }

    /// Stratify this model's map in place; flows re-resolve at `compile()`.
    #[pyo3(signature = (prop, r#where=None))]
    fn stratify(
        &mut self,
        prop: PyRef<'_, PyProperty>,
        r#where: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let w = match r#where {
            Some(w) if !w.is_none() => Some(comp_sel(w)?),
            _ => None,
        };
        self.inner
            .stratify(prop.0.clone(), w)
            .map_err(AsPyErr::into_pyerr)
    }

    /// Append adjustments to a declared flow; precedence decides evaluation order.
    #[pyo3(signature = (name, *adjustments))]
    fn adjust_flow<'py>(
        &mut self,
        py: Python<'py>,
        name: &str,
        adjustments: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let adj = adjustments
            .iter()
            .map(|a| adjustment_of(&a))
            .collect::<PyResult<Vec<_>>>()?;
        let h = self
            .inner
            .adjust_flow(name, adj)
            .map_err(AsPyErr::into_pyerr)?;
        flow_ref_obj(py, h.name(), FlowReduce::Identity)
    }

    /// Attach a declarative initial population (replaces any previous one).
    #[pyo3(signature = (base, splits=None))]
    fn set_initial_population(
        &mut self,
        base: &Bound<'_, PyAny>,
        splits: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyInitialPopulation> {
        let pop: InitialPopulation = if let Ok(p) = base.extract::<PyRef<'_, PyInitialPopulation>>()
        {
            if splits.is_some_and(|s| !s.is_none() && s.len().map(|n| n > 0).unwrap_or(true)) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Pass splits= only when base is a mapping, not InitialPopulation.",
                ));
            }
            p.0.clone()
        } else {
            population_of(base, splits)?
        };
        self.inner.set_initial_population(pop.clone());
        Ok(PyInitialPopulation(pop))
    }

    /// An independent builder with the same map, flows and initial population.
    fn copy(&self) -> PyFlowModel {
        PyFlowModel {
            inner: self.inner.clone(),
        }
    }

    /// Resolve the flows against the map and lower them to a `CompiledModel`.
    ///
    /// `params` is an example parameter dictionary declaring array shapes (N6). The summer4
    /// arguments `prepare_fn`, `hoist`, `fuse_compartment_updates`, `fuse_reductions` and `init`
    /// raise `TypeError` (decision 0003 / N15).
    #[pyo3(signature = (*, strict_pairing=true, params=None, prepare_fn=None, hoist=None,
                        fuse_compartment_updates=None, fuse_reductions=None, init=None))]
    #[allow(clippy::too_many_arguments)]
    fn compile(
        &self,
        py: Python<'_>,
        strict_pairing: bool,
        params: Option<&Bound<'_, PyAny>>,
        prepare_fn: Option<&Bound<'_, PyAny>>,
        hoist: Option<&Bound<'_, PyAny>>,
        fuse_compartment_updates: Option<&Bound<'_, PyAny>>,
        fuse_reductions: Option<&Bound<'_, PyAny>>,
        init: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyCompiledModel> {
        for (name, v) in [
            ("prepare_fn", prepare_fn),
            ("hoist", hoist),
            ("fuse_compartment_updates", fuse_compartment_updates),
            ("fuse_reductions", fuse_reductions),
            ("init", init),
        ] {
            if v.is_some_and(|v| !v.is_none()) {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "compile({name}=...) {UNSUPPORTED}"
                )));
            }
        }
        let mut shapes: BTreeMap<ParamPath, Vec<usize>> = BTreeMap::new();
        if let Some(p) = params {
            for (path, arr) in param_values(p)? {
                if !arr.shape.is_empty() {
                    shapes.insert(path, arr.shape.to_vec());
                }
            }
        }
        let opts = CompileOptions {
            strict_pairing,
            param_shapes: shapes,
            ..Default::default()
        };
        let model = self.inner.clone();
        let o = opts.clone();
        let cm = py
            .detach(move || model.compile(&o))
            .map_err(AsPyErr::into_pyerr)?;
        Ok(PyCompiledModel {
            inner: Arc::new(cm),
            model: self.inner.clone(),
            opts,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "FlowModel(n_flows={}, n_compartments={})",
            self.inner.flows().len(),
            self.inner.pmap().size()
        )
    }
}

// ------------------------------------------------------------------------------------------
// CompiledModel
// ------------------------------------------------------------------------------------------

/// A model lowered to tapes. Immutable; shared by `Arc`.
#[pyclass(
    frozen,
    skip_from_py_object,
    name = "CompiledModel",
    module = "summer4rust"
)]
pub struct PyCompiledModel {
    /// The compiled model.
    pub inner: Arc<CompiledModel>,
    model: FlowModel,
    opts: CompileOptions,
}

#[pymethods]
impl PyCompiledModel {
    /// The compartment map.
    #[getter]
    fn pmap(&self) -> PyPropertyMap {
        PyPropertyMap(Arc::new(self.inner.pmap().clone()))
    }

    /// Number of compartments.
    #[getter]
    fn n_states(&self) -> usize {
        self.inner.n_states()
    }

    /// Flow names in topological order.
    #[getter]
    fn order<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.inner.order().iter().map(|n| n.to_string()))
    }

    /// The edges of the flow called `name`.
    fn edges(&self, name: &str) -> PyResult<PyEdgeMap> {
        Ok(PyEdgeMap(
            self.inner.edges(name).map_err(AsPyErr::into_pyerr)?.clone(),
        ))
    }

    /// The parameter paths the model reads, in layout order, as tuples of names.
    fn param_names<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items = self
            .inner
            .params()
            .entries()
            .map(|(p, _)| PyTuple::new(py, p.parts().iter().map(|s| s.to_string())))
            .collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, items)
    }

    /// The compile-time findings (hard sites), each a dict.
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for d in self.inner.diagnostics() {
            let item = PyDict::new(py);
            match d {
                Diagnostic::HardThreshold {
                    location,
                    source,
                    node,
                    params,
                    severity,
                } => {
                    item.set_item("kind", "hard_threshold")?;
                    item.set_item("location", location.to_string())?;
                    item.set_item("source", format!("{source:?}"))?;
                    item.set_item("node", node)?;
                    item.set_item(
                        "params",
                        params.iter().map(|p| p.to_string()).collect::<Vec<_>>(),
                    )?;
                    item.set_item("severity", format!("{severity:?}").to_lowercase())?;
                }
                Diagnostic::Discontinuity {
                    location,
                    source,
                    node,
                    on,
                    ..
                } => {
                    item.set_item("kind", "discontinuity")?;
                    item.set_item("location", location.to_string())?;
                    item.set_item("source", format!("{source:?}"))?;
                    item.set_item("node", node)?;
                    item.set_item("on", format!("{on:?}").to_lowercase())?;
                }
            }
            out.append(item)?;
        }
        Ok(out)
    }

    /// Raise `ValueError` when this model has hard conditions on parameters and did not opt in
    /// with `allow_hard_conditions()` (the gate every gradient entry point applies).
    fn check_calibratable(&self) -> PyResult<()> {
        self.inner.check_calibratable().map_err(AsPyErr::into_pyerr)
    }

    /// A copy of this model that may be calibrated through hard conditions.
    fn allow_hard_conditions(&self, py: Python<'_>) -> PyResult<PyCompiledModel> {
        let model = self.model.clone();
        let o = self.opts.clone();
        let cm = py
            .detach(move || model.compile(&o))
            .map_err(AsPyErr::into_pyerr)?
            .allow_hard_conditions();
        Ok(PyCompiledModel {
            inner: Arc::new(cm),
            model: self.model.clone(),
            opts: self.opts.clone(),
        })
    }

    /// The initial population evaluated at `params`, as `PropertyData` over the compartment map.
    fn initial_state<'py>(
        &self,
        py: Python<'py>,
        params: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyPropertyData>> {
        let values = param_values(params)?;
        let flat = self
            .inner
            .params()
            .flatten(&values, ExtraParams::Ignore)
            .map_err(AsPyErr::into_pyerr)?;
        let y0 = {
            let prep = self.inner.prepare(&flat).map_err(AsPyErr::into_pyerr)?;
            prep.y0().to_vec()
        };
        state_data(py, y0, self.inner.pmap())
    }

    /// Integrate and return a `Result` (or, with `outputs=` an `OutputSet`, its evaluated
    /// outputs). Exactly one of `t1` / `steps`. `solver` is `None` (Tsit5 with a PID controller,
    /// rtol 1e-6 / atol 1e-9 unless overridden), `"euler"` or `"tsit5"`. A failed solve is not an
    /// exception (`result.solver.ok` is `False`) unless `throw=True`. `jumps` is `'auto'` (the default:
    /// breakpoints of linear, step and sigmoidal interpolation in time, time tables and hard time
    /// switches are passed to the adaptive controller as jump times, decision D14) or `'off'` (the
    /// step sequence summer4 takes). It is a summer4rust extension; summer4's `run` has no such
    /// argument. `observation` is `'exact'` (the default: quadratures of flow masses are exact
    /// integrals of hidden accumulator states) or `'trapezoid'` (summer4's trapezoid or Simpson rule
    /// on the saved rates); summer4 has no such argument and its behaviour is `'trapezoid'`.
    /// `observation=` sets the mode of the `outputs=` set for this call and has no effect when
    /// `outputs` is not given.
    #[pyo3(signature = (params, y0=None, *, t0, t1=None, dt, steps=None, save=None, solver=None,
                        epoch=None, rtol=None, atol=None, max_steps=None, throw=None,
                        outputs=None, jumps=None, observation=None))]
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        py: Python<'_>,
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
        run_py(
            py,
            &self.inner,
            params,
            y0,
            t0,
            t1,
            dt,
            steps,
            save,
            solver,
            epoch,
            rtol,
            atol,
            max_steps,
            throw,
            outputs,
            jumps,
            observation,
        )
    }

    /// The compiled structure of one flow as a dict of numpy arrays (L0 checks): `kind`,
    /// `absolute`, `n_edges`, `src_idx`, `dest_idx`, `weight`, `scale`, `adjust_masks` (a list
    /// of uint8 arrays, `None` for an adjustment on every edge), `pair_src_codes`,
    /// `pair_dest_codes`, `dynsplit_codes` (2-d), `dynsplit_group`, `dynsplit_singleton`; absent
    /// parts are `None`.
    fn flow_arrays<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyDict>> {
        self.inner.edges(name).map_err(AsPyErr::into_pyerr)?;
        let f = self
            .inner
            .flows()
            .iter()
            .find(|f| &*f.name == name)
            .expect("edges() found the flow");
        let d = PyDict::new(py);
        d.set_item(
            "kind",
            match f.kind {
                FlowKind::Transition => "transition",
                FlowKind::Exit => "exit",
                FlowKind::Entry => "entry",
            },
        )?;
        d.set_item("absolute", f.absolute)?;
        d.set_item("n_edges", f.n_edges())?;
        d.set_item("src_idx", idx_array(py, f.src_idx.as_deref())?)?;
        d.set_item("dest_idx", idx_array(py, f.dest_idx.as_deref())?)?;
        d.set_item("weight", array1(py, f.weight.to_vec())?)?;
        d.set_item("scale", array1(py, f.scale.to_vec())?)?;
        let masks = PyList::empty(py);
        for m in &f.adjust_masks {
            match m {
                None => masks.append(py.None())?,
                Some(b) => masks.append(array1(py, b.iter().map(|&x| x as u8).collect())?)?,
            }
        }
        d.set_item("adjust_masks", masks)?;
        match &f.pair {
            None => {
                d.set_item("pair_src_codes", py.None())?;
                d.set_item("pair_dest_codes", py.None())?;
            }
            Some(p) => {
                d.set_item(
                    "pair_src_codes",
                    array1(py, p.src.iter().map(|&x| x as i32).collect())?,
                )?;
                d.set_item(
                    "pair_dest_codes",
                    array1(py, p.dest.iter().map(|&x| x as i32).collect())?,
                )?;
            }
        }
        match &f.dynamic_split {
            None => {
                d.set_item("dynsplit_codes", py.None())?;
                d.set_item("dynsplit_group", py.None())?;
                d.set_item("dynsplit_singleton", py.None())?;
            }
            Some(s) => {
                let rows = s.codes.len();
                let flat: Vec<i32> = s.codes.iter().flat_map(|r| r.iter().copied()).collect();
                let arr: Bound<'py, PyArray2<i32>> = array2(py, flat, rows, f.n_edges())?;
                d.set_item("dynsplit_codes", arr)?;
                d.set_item(
                    "dynsplit_group",
                    array1(py, s.group.iter().map(|&x| x as i32).collect())?,
                )?;
                d.set_item(
                    "dynsplit_singleton",
                    array1(py, s.singleton.iter().map(|&x| x as u8).collect())?,
                )?;
            }
        }
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "CompiledModel(n_states={}, flows={:?})",
            self.inner.n_states(),
            self.inner.order()
        )
    }
}

/// Add this file's classes to the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEdgeMap>()?;
    m.add_class::<PyFlowModel>()?;
    m.add_class::<PyCompiledModel>()?;
    Ok(())
}
