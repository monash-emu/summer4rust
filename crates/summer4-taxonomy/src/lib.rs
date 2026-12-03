//! Compartment taxonomy for summer4rust: properties, traits, selectors, property maps and
//! edge maps. Semantics follow summer4 v0.3.0a6; see `docs/specs/taxonomy.md`.
#![forbid(unsafe_code)]

pub mod edges;
pub mod error;
pub mod kleene;
pub mod pmap;
pub mod property;
pub mod pyrepr;
pub mod selector;

pub use edges::{EdgeMap, EdgeRoles, Side};
pub use error::{PyExc, TaxonomyError};
pub use kleene::Kleene;
pub use pmap::{GroupIds, Groups, NA, PropRef, PropertyMap, Stratification, product_map};
pub use property::{Property, Trait};
pub use pyrepr::{list_repr, str_repr, tuple_repr};
pub use selector::{EdgeSelector, FlowWhere, Selector};
