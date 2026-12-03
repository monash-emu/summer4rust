#![allow(dead_code)]
//! Shared helpers for the integration tests.

use summer4_taxonomy::{Property, PropertyMap, Selector};

pub fn prop(name: &str, traits: &[&str]) -> Property {
    Property::new(name, traits.iter().copied()).unwrap()
}

pub fn sir() -> (Property, PropertyMap) {
    let state = prop("state", &["S", "I", "R"]);
    let pm = PropertyMap::from_property(&state);
    (state, pm)
}

pub fn sel(p: &Property, t: &str) -> Selector {
    p.sel(t).unwrap()
}

/// SIR x age("0-4", "5-9", "10+"), fully crossed.
pub fn sir_age() -> (Property, Property, PropertyMap) {
    let state = prop("state", &["S", "I", "R"]);
    let age = prop("age", &["0-4", "5-9", "10+"]);
    let pm = PropertyMap::from_properties(&[state.clone(), age.clone()]).unwrap();
    (state, age, pm)
}
