#![allow(dead_code)]
//! Shared helpers for the integration tests.

pub mod grad;

pub use summer4_parity::{prop, sel};

use std::collections::BTreeSet;
use std::sync::Arc;

use summer4_expr::{Expr, Step};
use summer4_model::{
    CompileOptions, CompiledModel, EntryFlow, FlowEdges, FlowModel, SplitSpec, SplitValue,
};
use summer4_taxonomy::{Property, PropertyMap};

/// `state` x `age`, stratified in place (`PropertyMap.from_property(state).stratify(age)`).
pub fn sir_age() -> (Property, Property, PropertyMap) {
    let state = prop("state", &["S", "I", "R"]);
    let age = prop("age", &["0-4", "5-9", "10+"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap();
    (state, age, pm)
}

/// `sir_age` plus severity on the `I` rows.
pub fn sir_age_sev() -> (Property, Property, Property, PropertyMap) {
    let (state, age, pm) = sir_age();
    let sev = prop("severity", &["mild", "severe"]);
    let pm = pm.stratify(&sev, Some(&sel(&state, "I"))).unwrap();
    (state, age, sev, pm)
}

/// `state` x `severity` on `I` only.
pub fn sir_severity() -> (Property, Property, PropertyMap) {
    let state = prop("state", &["S", "I", "R"]);
    let sev = prop("severity", &["mild", "severe"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&sev, Some(&sel(&state, "I")))
        .unwrap();
    (state, sev, pm)
}

pub fn arc(pm: PropertyMap) -> Arc<PropertyMap> {
    Arc::new(pm)
}

pub fn none() -> BTreeSet<Arc<str>> {
    BTreeSet::new()
}

/// A numeric split on one property.
pub fn split_num(p: &Property, items: &[(&str, f64)]) -> SplitSpec {
    SplitSpec::new()
        .with(
            p,
            items
                .iter()
                .map(|(t, v)| (*t, SplitValue::Number(*v)))
                .collect::<Vec<_>>(),
        )
        .unwrap()
}

/// Edge `(src, dest)` pairs of a flow.
pub fn pairs(f: &FlowEdges) -> Vec<(u32, u32)> {
    f.src_idx
        .as_ref()
        .unwrap()
        .iter()
        .copied()
        .zip(f.dest_idx.as_ref().unwrap().iter().copied())
        .collect()
}

/// One compartment `Y` with a single entry flow of the given rate, compiled with the defaults.
pub fn model_of(rate: Expr<Step>) -> CompiledModel {
    let state = prop("state", &["Y"]);
    let mut m = FlowModel::new(PropertyMap::from_property(&state));
    m.add_flow(EntryFlow::new("in", sel(&state, "Y"), rate))
        .unwrap();
    m.compile(&CompileOptions::default()).unwrap()
}
