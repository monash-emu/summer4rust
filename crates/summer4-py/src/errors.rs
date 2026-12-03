//! Error mapping (spec section 4): the Rust error types carry summer4's Python exception class
//! (`py_exc()`) and exact message (`to_string()`); this module turns them into a `PyErr`.

use pyo3::PyErr;
use pyo3::exceptions::{PyIndexError, PyKeyError, PyRuntimeError, PyTypeError, PyValueError};
use summer4_expr::ExprError;
use summer4_model::ModelError;
use summer4_outputs::OutputError;
use summer4_taxonomy::{PyExc, TaxonomyError};

/// Conversion of a Rust error into the Python exception summer4 raises for it.
///
/// Every `#[pyfunction]` and `#[pymethods]` body maps with `.map_err(AsPyErr::into_pyerr)`
/// (the orphan rule rules out `From<..> for PyErr`).
pub trait AsPyErr {
    /// The exception: class from the error's `py_exc()`, message equal to its `to_string()`.
    fn into_pyerr(self) -> PyErr;
}

/// Build the exception of class `exc` with message `msg`.
pub fn exception(exc: PyExc, msg: String) -> PyErr {
    match exc {
        PyExc::ValueError => PyValueError::new_err(msg),
        PyExc::KeyError => PyKeyError::new_err(msg),
        PyExc::TypeError => PyTypeError::new_err(msg),
        PyExc::IndexError => PyIndexError::new_err(msg),
    }
}

impl AsPyErr for TaxonomyError {
    fn into_pyerr(self) -> PyErr {
        exception(self.py_exc(), self.to_string())
    }
}

impl AsPyErr for ExprError {
    fn into_pyerr(self) -> PyErr {
        exception(self.py_exc(), self.to_string())
    }
}

/// `HardConditionsRefused` is a `ModelError` whose `py_exc()` is `ValueError`.
impl AsPyErr for ModelError {
    fn into_pyerr(self) -> PyErr {
        exception(self.py_exc(), self.to_string())
    }
}

impl AsPyErr for OutputError {
    fn into_pyerr(self) -> PyErr {
        exception(self.py_exc(), self.to_string())
    }
}

/// A solve whose spec was rejected before integrating (`Status::InvalidSpec`): `ValueError`.
pub fn invalid_spec(why: &str) -> PyErr {
    PyValueError::new_err(why.to_string())
}

/// A solve that failed with `throw=True` (`Status::MaxStepsReached`): `RuntimeError` carrying the
/// Rust status text (N31). Without `throw` a failed solve is not an exception.
pub fn solve_failed(status: &str) -> PyErr {
    PyRuntimeError::new_err(status.to_string())
}
