//! Dev-only parity helpers shared by the summer4rust test suites: the npz reader for
//! `parity/refs/models/<case>` and the ladder model builders. Not published.

pub mod equivalence;
pub mod models;
pub mod npz;
pub mod outputs;
pub mod p9;
pub mod plans;

use summer4_taxonomy::{Property, Selector};

/// A property with the given traits.
pub fn prop(name: &str, traits: &[&str]) -> Property {
    Property::new(name, traits.iter().copied()).unwrap()
}

/// The selector for trait `t` of `p`.
pub fn sel(p: &Property, t: &str) -> Selector {
    p.sel(t).unwrap()
}
