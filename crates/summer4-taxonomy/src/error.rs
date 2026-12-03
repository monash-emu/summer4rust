//! Errors carrying summer4's exception class and exact message (break B11).

use crate::pyrepr::{list_repr, str_repr, tuple_repr};

/// The Python exception class summer4 raises for an error.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PyExc {
    /// `ValueError`
    ValueError,
    /// `KeyError`
    KeyError,
    /// `TypeError`
    TypeError,
    /// `IndexError`
    IndexError,
}

/// Every error of this crate. `to_string()` equals summer4's message (with Python reprs).
#[derive(thiserror::Error, Clone, PartialEq, Debug)]
#[allow(missing_docs)]
pub enum TaxonomyError {
    #[error("Property name must be a non-empty string.")]
    EmptyPropertyName,
    #[error("Property name {} must be a Python identifier (cannot contain '@' or other non-identifier characters).", str_repr(.name))]
    NotIdentifier { name: String },
    #[error("Property {} must have at least one trait.", str_repr(.name))]
    NoTraits { name: String },
    #[error("Property {} has an empty trait name.", str_repr(.name))]
    EmptyTraitName { name: String },
    #[error("Property {} has duplicate traits.", str_repr(.name))]
    DuplicateTraits { name: String },
    #[error("Property {} has {} traits; at most 32767 are supported.", str_repr(.name), .n)]
    TooManyTraits { name: String, n: usize },
    #[error("Unknown trait {} for property {}. Known: {}", str_repr(.trait_name), str_repr(.property), list_repr(.known))]
    UnknownTrait {
        property: String,
        trait_name: String,
        known: Vec<String>,
    },
    #[error("Property {}.isin() requires at least one trait.", str_repr(.property))]
    PropertyIsInEmpty { property: String },
    #[error("IsIn requires at least one trait name.")]
    IsInEmpty,
    #[error("IsIn has duplicate trait names: {}.", tuple_repr(.names))]
    IsInDuplicate { names: Vec<String> },
    #[error("Property names must be unique, got {}.", list_repr(.names))]
    DuplicatePropertyNames { names: Vec<String> },
    #[error("codes has {cols} columns but {props} properties.")]
    CodesColumns { cols: usize, props: usize },
    #[error("parent_row length {len} does not match {n} compartments.")]
    ParentRowLength { len: usize, n: usize },
    #[error("code {code} in row {row} is out of range for property {}.", str_repr(.property))]
    InvalidCode {
        row: usize,
        property: String,
        code: i16,
    },
    #[error("from_properties requires at least one property.")]
    FromPropertiesEmpty,
    #[error("Unknown property {}. Known: {}", str_repr(.name), list_repr(.known))]
    UnknownProperty { name: String, known: Vec<String> },
    #[error("Property {} is registered with traits {}, not {}.", str_repr(.name), tuple_repr(.registered), tuple_repr(.given))]
    PropertyTraitsMismatch {
        name: String,
        registered: Vec<String>,
        given: Vec<String>,
    },
    #[error("Property {} is already on this map.", str_repr(.name))]
    AlreadyOnMap { name: String },
    #[error("Expected exactly one compartment for {sel}, found {found}.")]
    SelectOneCount { sel: String, found: usize },
    #[error("Unknown trait(s) {} for property {}. Known: {}", list_repr(.unknown), str_repr(.property), list_repr(.known))]
    UnknownTraits {
        unknown: Vec<String>,
        property: String,
        known: Vec<String>,
    },
    #[error("Trait {trait_repr} does not match registered property {}.", str_repr(.property))]
    TraitMismatch {
        trait_repr: String,
        property: String,
    },
    #[error("group_by requires at least one property.")]
    GroupByEmpty,
    #[error("sum_by() repeats a property: {}.", list_repr(.names))]
    SumByRepeats { names: Vec<String> },
    #[error("Source()/Dest() select flow edges, not compartments")]
    EdgeSelectorOnCompartments,
    #[error(
        "{type_name} is a compartment selector; on a flow it must be wrapped in Source(...) or Dest(...)."
    )]
    CompartmentSelectorOnEdges { type_name: String },
    #[error("Source()/Dest() cannot be nested inside Source()/Dest().")]
    NestedEdgeSelector,
    #[error("side must be 'source' or 'dest', got {}.", str_repr(.side))]
    InvalidSide { side: String },
    #[error("EdgeMap requires at least one of src_idx or dest_idx.")]
    EdgeMapNoIndices,
    #[error("src_idx length {src} does not match dest_idx length {dest}.")]
    EdgeMapLengthMismatch { src: usize, dest: usize },
    #[error("Boolean mask shape {shape} does not match n_edges {n_edges}.")]
    MaskShape { shape: String, n_edges: usize },
    #[error("index {index} is out of bounds for axis 0 with size {size}")]
    IndexOutOfRange { index: i64, size: usize },
}

impl TaxonomyError {
    /// The Python exception class summer4 raises for this error.
    pub fn py_exc(&self) -> PyExc {
        use TaxonomyError::*;
        match self {
            UnknownTrait { .. } | UnknownProperty { .. } | UnknownTraits { .. } => PyExc::KeyError,
            EdgeSelectorOnCompartments | CompartmentSelectorOnEdges { .. } | NestedEdgeSelector => {
                PyExc::TypeError
            }
            IndexOutOfRange { .. } => PyExc::IndexError,
            _ => PyExc::ValueError,
        }
    }
}
