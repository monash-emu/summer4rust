//! `summer4rust._native`: the PyO3 module behind the `summer4rust` Python package.
//!
//! The Rust side stays thin: every class wraps a type of the workspace crates and every method
//! calls one of their methods (decision 0002). Each file below has one `register` function that
//! adds its classes to the module.

pub mod calibration;
pub mod convert;
pub mod errors;
pub mod expr;
pub mod flows;
pub mod infer;
pub mod model;
pub mod outputs;
pub mod taxonomy;

use pyo3::prelude::*;

/// The native module. Declared `gil_used = false`: every class is `Sync`.
#[pymodule(gil_used = false)]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    taxonomy::register(m)?;
    expr::register(m)?;
    flows::register(m)?;
    model::register(m)?;
    outputs::register(m)?;
    calibration::register(m)?;
    infer::register(m)?;
    Ok(())
}
