//! Parameters (break B1): paths, the flat layout, and flatten/unflatten.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use indexmap::IndexMap;
use smallvec::SmallVec;
use summer4_taxonomy::tuple_repr;

use crate::error::ExprError;
use crate::node::NdArray;

/// A path into the parameter tree: `("mixing",)`, `("D", "migration", "baseline")`.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct ParamPath(Box<[Arc<str>]>);

impl ParamPath {
    /// A path from its components; at least one is required.
    pub fn new<S: Into<Arc<str>>>(parts: impl IntoIterator<Item = S>) -> Result<Self, ExprError> {
        let v: Vec<Arc<str>> = parts.into_iter().map(Into::into).collect();
        if v.is_empty() {
            return Err(ExprError::EmptyParamPath);
        }
        Ok(ParamPath(v.into_boxed_slice()))
    }

    /// A one-component path (`Param(name)`).
    pub fn from_name(name: &str) -> Self {
        ParamPath(vec![Arc::from(name)].into_boxed_slice())
    }

    /// The components.
    pub fn parts(&self) -> &[Arc<str>] {
        &self.0
    }

    /// Python tuple repr: `('beta',)`.
    pub fn py_repr(&self) -> String {
        tuple_repr(&self.0)
    }
}

impl fmt::Display for ParamPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let parts: Vec<&str> = self.0.iter().map(|p| &**p).collect();
        write!(f, "{}", parts.join("."))
    }
}

/// Where one parameter sits in the flat vector.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ParamEntry {
    /// Offset into the flat vector.
    pub offset: usize,
    /// Declared shape (`[]` is a scalar).
    pub shape: SmallVec<[usize; 3]>,
    /// Number of elements.
    pub len: usize,
}

/// Parameter values by path, in any order.
pub type ParamValues = IndexMap<ParamPath, NdArray>;

/// What `flatten` does with paths the layout does not know.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExtraParams {
    /// Ignore them (the numpyro bridge passes likelihood scales too).
    Ignore,
    /// Fail with [`ExprError::ExtraParam`].
    Error,
}

/// The flat parameter layout: entries sorted by path, offsets contiguous in that order.
#[derive(Clone, PartialEq, Debug)]
pub struct ParamLayout {
    entries: IndexMap<ParamPath, ParamEntry>,
    len: usize,
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Shapes `[]` and `[1]` are the same scalar; otherwise shapes must be equal.
fn same_shape(a: &[usize], b: &[usize]) -> bool {
    a == b || (a.len() <= 1 && b.len() <= 1 && numel(a) == 1 && numel(b) == 1)
}

impl ParamLayout {
    /// Build from the model's parameter paths. Shapes default to scalar; array parameters must
    /// be declared in `shapes` (break N6). A declared path not in `paths` is dropped.
    pub fn new(
        paths: impl IntoIterator<Item = ParamPath>,
        shapes: &BTreeMap<ParamPath, Vec<usize>>,
    ) -> Result<Self, ExprError> {
        let sorted: BTreeSet<ParamPath> = paths.into_iter().collect();
        let mut entries = IndexMap::new();
        let mut offset = 0;
        for p in sorted {
            let shape: SmallVec<[usize; 3]> = shapes
                .get(&p)
                .map(|s| s.iter().copied().collect())
                .unwrap_or_default();
            let len = numel(&shape);
            entries.insert(p, ParamEntry { offset, shape, len });
            offset += len;
        }
        Ok(ParamLayout {
            entries,
            len: offset,
        })
    }

    /// Total number of flat parameters `P`.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the model has no parameters.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Entry of `p`, or [`ExprError::MissingParam`].
    pub fn get(&self, p: &ParamPath) -> Result<&ParamEntry, ExprError> {
        self.entries
            .get(p)
            .ok_or_else(|| ExprError::MissingParam { path: p.clone() })
    }

    /// All entries in layout order.
    pub fn entries(&self) -> impl Iterator<Item = (&ParamPath, &ParamEntry)> {
        self.entries.iter()
    }

    /// Flatten values into the layout order.
    ///
    /// A missing path is `MissingParam` (Python `KeyError`, `Parameters have no field
    /// ('beta',).`), a wrong shape is `ParamShape`; extra entries follow `extra`.
    pub fn flatten(&self, values: &ParamValues, extra: ExtraParams) -> Result<Vec<f64>, ExprError> {
        let mut out = vec![0.0; self.len];
        for (path, e) in &self.entries {
            let v = values
                .get(path)
                .ok_or_else(|| ExprError::MissingParam { path: path.clone() })?;
            if !same_shape(&v.shape, &e.shape) {
                return Err(ExprError::ParamShape {
                    path: path.clone(),
                    expected: e.shape.to_vec(),
                    got: v.shape.to_vec(),
                });
            }
            out[e.offset..e.offset + e.len].copy_from_slice(&v.data);
        }
        if extra == ExtraParams::Error
            && let Some(p) = values.keys().find(|p| !self.entries.contains_key(*p))
        {
            return Err(ExprError::ExtraParam { path: p.clone() });
        }
        Ok(out)
    }

    /// Rebuild values from a flat vector (`flat.len()` must be [`ParamLayout::len`]).
    ///
    /// # Panics
    /// If `flat.len() != self.len()`.
    pub fn unflatten(&self, flat: &[f64]) -> ParamValues {
        assert_eq!(
            flat.len(),
            self.len,
            "flat parameter vector has the wrong length"
        );
        self.entries
            .iter()
            .map(|(p, e)| {
                let arr = NdArray {
                    shape: e.shape.clone(),
                    data: flat[e.offset..e.offset + e.len].into(),
                };
                (p.clone(), arr)
            })
            .collect()
    }
}
