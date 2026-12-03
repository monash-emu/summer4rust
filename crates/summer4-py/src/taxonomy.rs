//! Taxonomy classes: `Property`, `Trait`, the selector classes and their algebra,
//! `Stratification` and `PropertyMap` (spec section 2.1). Each method forwards to
//! `summer4-taxonomy`; the only logic here is argument conversion and the compartment/edge
//! selector split of break B7, which the Rust types leave to this converter.

use std::sync::Arc;

use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use summer4_taxonomy::{
    EdgeSelector, PropRef, Property, PropertyMap, Selector, Stratification, TaxonomyError, Trait,
    str_repr,
};

use crate::convert::{array1, array2, i64_vec};
use crate::errors::AsPyErr;

// ------------------------------------------------------------------------------------------
// Selector classes
// ------------------------------------------------------------------------------------------

/// A selector of either kind (B7): over compartments, or over flow edges.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum PySel {
    /// A compartment selector.
    Comp(Selector),
    /// An edge selector (`Source`, `Dest` and their algebra).
    Edge(EdgeSelector),
}

impl PySel {
    fn py_repr(&self) -> String {
        match self {
            PySel::Comp(s) => s.py_repr(),
            PySel::Edge(s) => s.py_repr(),
        }
    }
}

/// Base class of every selector (summer4's `SelectorOps`). Not constructible by itself.
#[pyclass(
    frozen,
    subclass,
    eq,
    hash,
    skip_from_py_object,
    name = "Selector",
    module = "summer4rust"
)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PySelector(pub PySel);

#[derive(Clone, Copy)]
enum Kind {
    Trait,
    IsIn,
    Present,
    Absent,
    Everything,
    Nothing,
    And,
    Or,
    Not,
    Source,
    Dest,
}

fn kind_of(sel: &PySel) -> Kind {
    match sel {
        PySel::Comp(s) => match s {
            Selector::Trait(_) => Kind::Trait,
            Selector::IsIn { .. } => Kind::IsIn,
            Selector::Present(_) => Kind::Present,
            Selector::Absent(_) => Kind::Absent,
            Selector::Everything => Kind::Everything,
            Selector::Nothing => Kind::Nothing,
            Selector::And(..) => Kind::And,
            Selector::Or(..) => Kind::Or,
            Selector::Not(_) => Kind::Not,
        },
        PySel::Edge(s) => match s {
            EdgeSelector::Source(_) => Kind::Source,
            EdgeSelector::Dest(_) => Kind::Dest,
            EdgeSelector::Everything => Kind::Everything,
            EdgeSelector::Nothing => Kind::Nothing,
            EdgeSelector::And(..) => Kind::And,
            EdgeSelector::Or(..) => Kind::Or,
            EdgeSelector::Not(_) => Kind::Not,
        },
    }
}

/// The Python class name of a compartment selector (for B7 messages).
fn comp_type_name(sel: &Selector) -> &'static str {
    match kind_of(&PySel::Comp(sel.clone())) {
        Kind::Trait => "Trait",
        Kind::IsIn => "IsIn",
        Kind::Present => "Present",
        Kind::Absent => "Absent",
        Kind::Everything => "Everything",
        Kind::Nothing => "Nothing",
        Kind::And => "And",
        Kind::Or => "Or",
        Kind::Not => "Not",
        Kind::Source | Kind::Dest => unreachable!("compartment selectors have no edge kinds"),
    }
}

macro_rules! make {
    ($py:expr, $sel:expr, $cls:expr) => {
        Bound::new(
            $py,
            PyClassInitializer::from(PySelector($sel)).add_subclass($cls),
        )?
        .into_any()
    };
}

/// The Python object (an instance of the matching subclass) for a selector.
pub fn sel_to_py(py: Python<'_>, sel: PySel) -> PyResult<Bound<'_, PyAny>> {
    Ok(match kind_of(&sel) {
        Kind::Trait => make!(py, sel, PyTrait),
        Kind::IsIn => make!(py, sel, PyIsIn),
        Kind::Present => make!(py, sel, PyPresent),
        Kind::Absent => make!(py, sel, PyAbsent),
        Kind::Everything => make!(py, sel, PyEverything),
        Kind::Nothing => make!(py, sel, PyNothing),
        Kind::And => make!(py, sel, PyAnd),
        Kind::Or => make!(py, sel, PyOr),
        Kind::Not => make!(py, sel, PyNot),
        Kind::Source => make!(py, sel, PySource),
        Kind::Dest => make!(py, sel, PyDest),
    })
}

/// Any selector object as a `PySel`.
pub fn extract_sel(obj: &Bound<'_, PyAny>) -> PyResult<PySel> {
    let s: PyRef<'_, PySelector> = obj.extract()?;
    Ok(s.0.clone())
}

/// A compartment selector; an edge selector raises `TypeError` (B7).
pub fn extract_comp(obj: &Bound<'_, PyAny>) -> PyResult<Selector> {
    match extract_sel(obj)? {
        PySel::Comp(s) => Ok(s),
        PySel::Edge(_) => Err(TaxonomyError::EdgeSelectorOnCompartments.into_pyerr()),
    }
}

/// `a & b` or `a | b`; mixing the two kinds raises `TypeError` (N28).
fn combine(a: PySel, b: PySel, and: bool) -> PyResult<PySel> {
    match (a, b) {
        (PySel::Comp(x), PySel::Comp(y)) => Ok(PySel::Comp(if and { x & y } else { x | y })),
        (PySel::Edge(x), PySel::Edge(y)) => Ok(PySel::Edge(if and { x & y } else { x | y })),
        (PySel::Comp(c), PySel::Edge(_)) | (PySel::Edge(_), PySel::Comp(c)) => {
            Err(TaxonomyError::CompartmentSelectorOnEdges {
                type_name: comp_type_name(&c).to_string(),
            }
            .into_pyerr())
        }
    }
}

fn negate(a: PySel) -> PySel {
    match a {
        PySel::Comp(x) => PySel::Comp(!x),
        PySel::Edge(x) => PySel::Edge(!x),
    }
}

/// Children of a node (`left`/`right`, or the single `inner`), as selectors of the same kind.
fn children(sel: &PySel) -> Vec<PySel> {
    match sel {
        PySel::Comp(Selector::And(l, r)) | PySel::Comp(Selector::Or(l, r)) => {
            vec![PySel::Comp((**l).clone()), PySel::Comp((**r).clone())]
        }
        PySel::Comp(Selector::Not(i)) => vec![PySel::Comp((**i).clone())],
        PySel::Edge(EdgeSelector::And(l, r)) | PySel::Edge(EdgeSelector::Or(l, r)) => {
            vec![PySel::Edge((**l).clone()), PySel::Edge((**r).clone())]
        }
        PySel::Edge(EdgeSelector::Not(i)) => vec![PySel::Edge((**i).clone())],
        PySel::Edge(EdgeSelector::Source(s)) | PySel::Edge(EdgeSelector::Dest(s)) => {
            vec![PySel::Comp(s.clone())]
        }
        _ => unreachable!("node has no children"),
    }
}

#[pymethods]
impl PySelector {
    fn __and__<'py>(
        &self,
        py: Python<'py>,
        other: &Bound<'py, PySelector>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let rhs = other.get().0.clone();
        sel_to_py(py, combine(self.0.clone(), rhs, true)?)
    }

    fn __or__<'py>(
        &self,
        py: Python<'py>,
        other: &Bound<'py, PySelector>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let rhs = other.get().0.clone();
        sel_to_py(py, combine(self.0.clone(), rhs, false)?)
    }

    fn __invert__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        sel_to_py(py, negate(self.0.clone()))
    }

    fn __bool__(&self) -> PyResult<bool> {
        Err(pyo3::exceptions::PyTypeError::new_err(
            "Selectors cannot be used as booleans; combine them with & | ~ \
             and resolve them through PropertyMap.select or PropertyMap.mask.",
        ))
    }

    fn __repr__(&self) -> String {
        self.0.py_repr()
    }
}

/// A single trait of a property; also a selector leaf.
#[pyclass(frozen, extends = PySelector, name = "Trait", module = "summer4rust")]
pub struct PyTrait;

fn the_trait(base: &PySelector) -> &Trait {
    match &base.0 {
        PySel::Comp(Selector::Trait(t)) => t,
        _ => unreachable!("Trait instance holds a Trait selector"),
    }
}

#[pymethods]
impl PyTrait {
    #[new]
    #[pyo3(signature = (property, name, code))]
    fn new(property: &str, name: &str, code: u16) -> PyClassInitializer<Self> {
        let t = Trait {
            property: Arc::from(property),
            name: Arc::from(name),
            code,
        };
        PyClassInitializer::from(PySelector(PySel::Comp(Selector::Trait(t)))).add_subclass(PyTrait)
    }

    /// Name of the owning property.
    #[getter]
    fn property(slf: PyRef<'_, Self>) -> String {
        the_trait(slf.as_super()).property.to_string()
    }

    /// Trait name.
    #[getter]
    fn name(slf: PyRef<'_, Self>) -> String {
        the_trait(slf.as_super()).name.to_string()
    }

    /// Code of the trait within its property.
    #[getter]
    fn code(slf: PyRef<'_, Self>) -> u16 {
        the_trait(slf.as_super()).code
    }
}

/// True when a property's trait is one of `names`.
#[pyclass(frozen, extends = PySelector, name = "IsIn", module = "summer4rust")]
pub struct PyIsIn;

#[pymethods]
impl PyIsIn {
    #[new]
    #[pyo3(signature = (property, names))]
    fn new(property: &str, names: &Bound<'_, PyAny>) -> PyResult<PyClassInitializer<Self>> {
        let names = str_items(names)?;
        let sel = Selector::is_in(property, &names).map_err(AsPyErr::into_pyerr)?;
        Ok(PyClassInitializer::from(PySelector(PySel::Comp(sel))).add_subclass(PyIsIn))
    }

    #[getter]
    fn property(slf: PyRef<'_, Self>) -> String {
        match &slf.as_super().0 {
            PySel::Comp(Selector::IsIn { property, .. }) => property.to_string(),
            _ => unreachable!(),
        }
    }

    #[getter]
    fn names<'py>(slf: PyRef<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        match &slf.as_super().0 {
            PySel::Comp(Selector::IsIn { names, .. }) => {
                PyTuple::new(py, names.iter().map(|n| n.to_string()))
            }
            _ => unreachable!(),
        }
    }
}

macro_rules! presence_class {
    ($cls:ident, $pyname:literal, $variant:ident, $doc:literal) => {
        #[doc = $doc]
        #[pyclass(frozen, extends = PySelector, name = $pyname, module = "summer4rust")]
        pub struct $cls;

        #[pymethods]
        impl $cls {
            #[new]
            #[pyo3(signature = (property))]
            fn new(property: &str) -> PyClassInitializer<Self> {
                let sel = Selector::$variant(Arc::from(property));
                PyClassInitializer::from(PySelector(PySel::Comp(sel))).add_subclass($cls)
            }

            #[getter]
            fn property(slf: PyRef<'_, Self>) -> String {
                match &slf.as_super().0 {
                    PySel::Comp(Selector::$variant(p)) => p.to_string(),
                    _ => unreachable!(),
                }
            }
        }
    };
}

presence_class!(
    PyPresent,
    "Present",
    Present,
    "True where a property is defined (two-valued)."
);
presence_class!(
    PyAbsent,
    "Absent",
    Absent,
    "True where a property is not defined (two-valued)."
);

/// True for every compartment.
#[pyclass(frozen, extends = PySelector, name = "Everything", module = "summer4rust")]
pub struct PyEverything;

#[pymethods]
impl PyEverything {
    #[new]
    fn new() -> PyClassInitializer<Self> {
        PyClassInitializer::from(PySelector(PySel::Comp(Selector::Everything)))
            .add_subclass(PyEverything)
    }
}

/// False for every compartment.
#[pyclass(frozen, extends = PySelector, name = "Nothing", module = "summer4rust")]
pub struct PyNothing;

#[pymethods]
impl PyNothing {
    #[new]
    fn new() -> PyClassInitializer<Self> {
        PyClassInitializer::from(PySelector(PySel::Comp(Selector::Nothing))).add_subclass(PyNothing)
    }
}

macro_rules! binary_class {
    ($cls:ident, $pyname:literal, $and:literal, $doc:literal) => {
        #[doc = $doc]
        #[pyclass(frozen, extends = PySelector, name = $pyname, module = "summer4rust")]
        pub struct $cls;

        #[pymethods]
        impl $cls {
            #[new]
            #[pyo3(signature = (left, right))]
            fn new(
                left: &Bound<'_, PyAny>,
                right: &Bound<'_, PyAny>,
            ) -> PyResult<PyClassInitializer<Self>> {
                let sel = combine(extract_sel(left)?, extract_sel(right)?, $and)?;
                Ok(PyClassInitializer::from(PySelector(sel)).add_subclass($cls))
            }

            #[getter]
            fn left<'py>(slf: PyRef<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
                let py = slf.py();
                sel_to_py(py, children(&slf.as_super().0).remove(0))
            }

            #[getter]
            fn right<'py>(slf: PyRef<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
                let py = slf.py();
                sel_to_py(py, children(&slf.as_super().0).remove(1))
            }
        }
    };
}

binary_class!(PyAnd, "And", true, "Kleene conjunction of two selectors.");
binary_class!(PyOr, "Or", false, "Kleene disjunction of two selectors.");

/// Kleene negation of a selector.
#[pyclass(frozen, extends = PySelector, name = "Not", module = "summer4rust")]
pub struct PyNot;

#[pymethods]
impl PyNot {
    #[new]
    #[pyo3(signature = (inner))]
    fn new(inner: &Bound<'_, PyAny>) -> PyResult<PyClassInitializer<Self>> {
        Ok(PyClassInitializer::from(PySelector(negate(extract_sel(inner)?))).add_subclass(PyNot))
    }

    #[getter]
    fn inner<'py>(slf: PyRef<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        sel_to_py(py, children(&slf.as_super().0).remove(0))
    }
}

macro_rules! edge_class {
    ($cls:ident, $pyname:literal, $variant:ident, $doc:literal) => {
        #[doc = $doc]
        #[pyclass(frozen, extends = PySelector, name = $pyname, module = "summer4rust")]
        pub struct $cls;

        #[pymethods]
        impl $cls {
            #[new]
            #[pyo3(signature = (inner))]
            fn new(inner: &Bound<'_, PyAny>) -> PyResult<PyClassInitializer<Self>> {
                match extract_sel(inner)? {
                    PySel::Comp(s) => Ok(PyClassInitializer::from(PySelector(PySel::Edge(
                        EdgeSelector::$variant(s),
                    )))
                    .add_subclass($cls)),
                    PySel::Edge(_) => Err(TaxonomyError::NestedEdgeSelector.into_pyerr()),
                }
            }

            #[getter]
            fn inner<'py>(slf: PyRef<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
                let py = slf.py();
                sel_to_py(py, children(&slf.as_super().0).remove(0))
            }
        }
    };
}

edge_class!(
    PySource,
    "Source",
    Source,
    "Select flow edges by a predicate on the source compartment."
);
edge_class!(
    PyDest,
    "Dest",
    Dest,
    "Select flow edges by a predicate on the destination compartment."
);

// ------------------------------------------------------------------------------------------
// Property
// ------------------------------------------------------------------------------------------

/// The strings of an iterable (a bare `str` is not accepted by callers that check first).
fn str_items(obj: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    obj.try_iter()?
        .map(|item| item?.extract::<String>())
        .collect()
}

/// The `Trait` selector object for a trait.
pub fn trait_to_py(py: Python<'_>, t: Trait) -> PyResult<Bound<'_, PyAny>> {
    sel_to_py(py, PySel::Comp(Selector::Trait(t)))
}

/// A named group of mutually exclusive traits.
#[pyclass(
    frozen,
    eq,
    hash,
    from_py_object,
    name = "Property",
    module = "summer4rust"
)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PyProperty(pub Property);

#[pymethods]
impl PyProperty {
    #[new]
    #[pyo3(signature = (name, traits))]
    fn new(name: &str, traits: &Bound<'_, PyAny>) -> PyResult<Self> {
        if traits.is_instance_of::<PyString>() {
            let t = str_repr(&traits.extract::<String>()?);
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Property {}: traits must be a sequence of trait names, not a string \
                 (got {t}; write ({t},) for a single trait).",
                str_repr(name)
            )));
        }
        let traits = str_items(traits)?;
        Ok(PyProperty(
            Property::new(name.to_string(), traits).map_err(AsPyErr::into_pyerr)?,
        ))
    }

    /// Property name.
    #[getter]
    fn name(&self) -> String {
        self.0.name().to_string()
    }

    /// Trait names, in code order.
    #[getter]
    fn traits<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.traits().iter().map(|t| t.to_string()))
    }

    /// The `Trait` called `name`.
    #[pyo3(name = "trait")]
    fn trait_<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        let t = self.0.trait_named(name).map_err(AsPyErr::into_pyerr)?;
        trait_to_py(py, t)
    }

    /// `p["S"]` is a `Trait`; `p["S", "I"]` (or any other sequence) is an `IsIn`.
    fn __getitem__<'py>(
        &self,
        py: Python<'py>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Ok(name) = key.extract::<String>() {
            return self.trait_(py, &name);
        }
        self.isin(py, key)
    }

    /// A selector that is true when this property is one of `names`.
    fn isin<'py>(&self, py: Python<'py>, names: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let names = str_items(names)?;
        let sel = self.0.isin(&names).map_err(AsPyErr::into_pyerr)?;
        sel_to_py(py, PySel::Comp(sel))
    }

    /// A selector that is true where this property is defined.
    fn present<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        sel_to_py(py, PySel::Comp(self.0.present()))
    }

    /// A selector that is true where this property is not defined.
    fn absent<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        sel_to_py(py, PySel::Comp(self.0.absent()))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// A property given as an object or by name.
enum PropArg {
    Name(String),
    Prop(Property),
}

impl PropArg {
    fn as_ref(&self) -> PropRef<'_> {
        match self {
            PropArg::Name(n) => PropRef::Name(n),
            PropArg::Prop(p) => PropRef::Prop(p),
        }
    }
}

fn prop_arg(obj: &Bound<'_, PyAny>) -> PyResult<PropArg> {
    if let Ok(name) = obj.extract::<String>() {
        return Ok(PropArg::Name(name));
    }
    let p: PyRef<'_, PyProperty> = obj.extract()?;
    Ok(PropArg::Prop(p.0.clone()))
}

// ------------------------------------------------------------------------------------------
// Stratification and PropertyMap
// ------------------------------------------------------------------------------------------

/// The application of a `Property` to a `PropertyMap`.
#[pyclass(
    frozen,
    eq,
    hash,
    skip_from_py_object,
    name = "Stratification",
    module = "summer4rust"
)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PyStratification(pub Stratification);

#[pymethods]
impl PyStratification {
    #[new]
    #[pyo3(signature = (property, r#where=None))]
    fn new(property: PyRef<'_, PyProperty>, r#where: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let where_ = r#where.map(extract_comp).transpose()?;
        Ok(PyStratification(Stratification {
            property: property.0.clone(),
            where_,
        }))
    }

    #[getter]
    fn property(&self) -> PyProperty {
        PyProperty(self.0.property.clone())
    }

    #[getter]
    #[pyo3(name = "where")]
    fn where_<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.0
            .where_
            .clone()
            .map(|s| sel_to_py(py, PySel::Comp(s)))
            .transpose()
    }

    /// A new map with this stratification applied.
    fn apply(&self, pmap: PyRef<'_, PyPropertyMap>) -> PyResult<PyPropertyMap> {
        let out = self.0.apply(&pmap.0).map_err(AsPyErr::into_pyerr)?;
        Ok(PyPropertyMap(Arc::new(out)))
    }

    fn __repr__(&self) -> String {
        let w = match &self.0.where_ {
            Some(s) => s.py_repr(),
            None => "None".to_string(),
        };
        format!("Stratification(property={:?}, where={w})", self.0.property)
    }
}

fn u32_to_i32(v: Vec<u32>) -> Vec<i32> {
    v.into_iter().map(|i| i as i32).collect()
}

/// Frozen compartment table: one row per compartment, one column per property.
#[pyclass(
    frozen,
    eq,
    hash,
    skip_from_py_object,
    name = "PropertyMap",
    module = "summer4rust"
)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PyPropertyMap(pub Arc<PropertyMap>);

#[pymethods]
impl PyPropertyMap {
    /// A map whose compartments are the traits of `prop`.
    #[staticmethod]
    fn from_property(prop: PyRef<'_, PyProperty>) -> Self {
        PyPropertyMap(Arc::new(PropertyMap::from_property(&prop.0)))
    }

    /// A fully crossed map (first property slowest).
    #[staticmethod]
    fn from_properties(props: Vec<PyProperty>) -> PyResult<Self> {
        let props: Vec<Property> = props.iter().map(|p| p.0.clone()).collect();
        let pm = PropertyMap::from_properties(&props).map_err(AsPyErr::into_pyerr)?;
        Ok(PyPropertyMap(Arc::new(pm)))
    }

    /// A new map with `prop` added, for the compartments matching `where` (all if `None`).
    #[pyo3(signature = (prop, r#where=None))]
    fn stratify(
        &self,
        py: Python<'_>,
        prop: PyRef<'_, PyProperty>,
        r#where: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyPropertyMap> {
        let where_ = r#where.map(extract_comp).transpose()?;
        let prop = prop.0.clone();
        let pm = self.0.clone();
        let out = py
            .detach(move || pm.stratify(&prop, where_.as_ref()))
            .map_err(AsPyErr::into_pyerr)?;
        Ok(PyPropertyMap(Arc::new(out)))
    }

    /// Number of compartments.
    #[getter]
    fn size(&self) -> usize {
        self.0.size()
    }

    /// Number of properties.
    #[getter]
    fn n_properties(&self) -> usize {
        self.0.n_properties()
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// The properties, in column order.
    #[getter]
    fn properties<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items = self
            .0
            .properties()
            .iter()
            .map(|p| Bound::new(py, PyProperty(p.clone())))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, items)
    }

    /// The stratification history.
    #[getter]
    fn history<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items = self
            .0
            .history()
            .iter()
            .map(|s| Bound::new(py, PyStratification(s.clone())))
            .collect::<PyResult<Vec<_>>>()?;
        PyTuple::new(py, items)
    }

    /// Trait codes, shape `(size, n_properties)`, int16, `-1` where a property is absent.
    #[getter]
    fn codes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i16>>> {
        array2(
            py,
            self.0.codes().to_vec(),
            self.0.size(),
            self.0.n_properties(),
        )
    }

    /// Row of the parent map each row came from (`stratify`, `take`), int32, or `None`.
    #[getter]
    fn parent_row<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray1<i32>>>> {
        self.0
            .parent_row()
            .map(|r| array1(py, u32_to_i32(r.to_vec())))
            .transpose()
    }

    /// A human-readable label for every compartment.
    fn labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.0.labels())
    }

    /// The label of one compartment.
    fn label(&self, row: i64) -> PyResult<String> {
        let n = self.0.size();
        if row < 0 || row as usize >= n {
            return Err(TaxonomyError::IndexOutOfRange {
                index: row,
                size: n,
            }
            .into_pyerr());
        }
        Ok(self.0.label(row as usize))
    }

    /// The registered property called `name`.
    fn get_property(&self, name: &str) -> PyResult<PyProperty> {
        let p = self.0.get_property(name).map_err(AsPyErr::into_pyerr)?;
        Ok(PyProperty(p.clone()))
    }

    /// Column of a property (given as an object or by name).
    fn column_index(&self, prop: &Bound<'_, PyAny>) -> PyResult<usize> {
        let arg = prop_arg(prop)?;
        self.0
            .column_index(arg.as_ref())
            .map_err(AsPyErr::into_pyerr)
    }

    /// The codes of one property (int16, `-1` where absent).
    fn column<'py>(
        &self,
        py: Python<'py>,
        prop: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<i16>>> {
        let arg = prop_arg(prop)?;
        let col = self.0.column(arg.as_ref()).map_err(AsPyErr::into_pyerr)?;
        array1(py, col)
    }

    /// Boolean mask of the compartments the selector is true on.
    fn mask<'py>(
        &self,
        py: Python<'py>,
        sel: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let sel = extract_comp(sel)?;
        let pm = self.0.clone();
        let m = py
            .detach(move || pm.mask(&sel))
            .map_err(AsPyErr::into_pyerr)?;
        array1(py, m)
    }

    /// Rows the selector is true on (Kleene `True` only), int32 ascending.
    fn select<'py>(
        &self,
        py: Python<'py>,
        sel: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let sel = extract_comp(sel)?;
        let pm = self.0.clone();
        let idx = py
            .detach(move || pm.select(&sel))
            .map_err(AsPyErr::into_pyerr)?;
        array1(py, u32_to_i32(idx))
    }

    /// The three-valued selector value per row: 1 true, 0 unknown, -1 false (int8).
    fn kleene<'py>(
        &self,
        py: Python<'py>,
        sel: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<i8>>> {
        let sel = extract_comp(sel)?;
        let k = self.0.kleene(&sel).map_err(AsPyErr::into_pyerr)?;
        array1(py, k.iter().map(|v| v.as_i8()).collect())
    }

    /// The single row the selector selects.
    fn select_one(&self, sel: &Bound<'_, PyAny>) -> PyResult<u32> {
        let sel = extract_comp(sel)?;
        self.0.select_one(&sel).map_err(AsPyErr::into_pyerr)
    }

    /// `{Trait: rows}`, one entry per trait of `prop` in code order (empty ones included).
    fn partition<'py>(
        &self,
        py: Python<'py>,
        prop: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let arg = prop_arg(prop)?;
        let parts = self
            .0
            .partition(arg.as_ref())
            .map_err(AsPyErr::into_pyerr)?;
        let out = PyDict::new(py);
        for (t, rows) in parts {
            out.set_item(trait_to_py(py, t)?, array1(py, u32_to_i32(rows))?)?;
        }
        Ok(out)
    }

    /// `{(Trait, ...): rows}` for each realised combination of `props`' traits, in code order.
    #[pyo3(signature = (*props))]
    fn group_by<'py>(
        &self,
        py: Python<'py>,
        props: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let args = props
            .iter()
            .map(|p| prop_arg(&p))
            .collect::<PyResult<Vec<_>>>()?;
        let refs: Vec<PropRef<'_>> = args.iter().map(PropArg::as_ref).collect();
        let groups = self.0.group_by(&refs).map_err(AsPyErr::into_pyerr)?;
        let out = PyDict::new(py);
        for (traits, rows) in groups.0 {
            let key = traits
                .into_iter()
                .map(|t| trait_to_py(py, t))
                .collect::<PyResult<Vec<_>>>()?;
            out.set_item(PyTuple::new(py, key)?, array1(py, u32_to_i32(rows))?)?;
        }
        Ok(out)
    }

    /// `(ids, n_groups)`: for each row, its index in the product map of `props` (first property
    /// slowest), `-1` where any is absent.
    #[pyo3(signature = (*props))]
    fn group_ids<'py>(
        &self,
        py: Python<'py>,
        props: &Bound<'py, PyTuple>,
    ) -> PyResult<(Bound<'py, PyArray1<i32>>, usize)> {
        let args = props
            .iter()
            .map(|p| prop_arg(&p))
            .collect::<PyResult<Vec<_>>>()?;
        let refs: Vec<PropRef<'_>> = args.iter().map(PropArg::as_ref).collect();
        let g = self.0.group_ids(&refs).map_err(AsPyErr::into_pyerr)?;
        Ok((array1(py, g.ids)?, g.n_groups))
    }

    /// Each compartment as `{property: trait}`, omitting absent properties.
    fn to_dicts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for row in self.0.to_dicts() {
            let d = PyDict::new(py);
            for (k, v) in row {
                d.set_item(k.to_string(), v.to_string())?;
            }
            out.append(d)?;
        }
        Ok(out)
    }

    /// The sub-map of the given rows (`parent_row` records where they came from).
    fn take(&self, py: Python<'_>, idx: &Bound<'_, PyAny>) -> PyResult<PyPropertyMap> {
        let n = self.0.size();
        let rows = i64_vec(idx)?
            .into_iter()
            .map(|i| {
                if i < 0 || i as usize >= n {
                    Err(TaxonomyError::IndexOutOfRange { index: i, size: n }.into_pyerr())
                } else {
                    Ok(i as u32)
                }
            })
            .collect::<PyResult<Vec<u32>>>()?;
        let pm = self.0.clone();
        let out = py
            .detach(move || pm.take(&rows))
            .map_err(AsPyErr::into_pyerr)?;
        Ok(PyPropertyMap(Arc::new(out)))
    }

    /// A copy with an empty query cache.
    fn copy(&self) -> PyPropertyMap {
        PyPropertyMap(Arc::new((*self.0).clone()))
    }

    fn __repr__(&self) -> String {
        self.0.to_string()
    }
}

/// Add this file's classes to the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySelector>()?;
    m.add_class::<PyTrait>()?;
    m.add_class::<PyIsIn>()?;
    m.add_class::<PyPresent>()?;
    m.add_class::<PyAbsent>()?;
    m.add_class::<PyEverything>()?;
    m.add_class::<PyNothing>()?;
    m.add_class::<PyAnd>()?;
    m.add_class::<PyOr>()?;
    m.add_class::<PyNot>()?;
    m.add_class::<PySource>()?;
    m.add_class::<PyDest>()?;
    m.add_class::<PyProperty>()?;
    m.add_class::<PyStratification>()?;
    m.add_class::<PyPropertyMap>()?;
    Ok(())
}
