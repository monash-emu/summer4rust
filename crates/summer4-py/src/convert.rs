//! Conversions between Python and Rust values (spec section 3).
//!
//! Inputs are copied into Rust-owned `Vec`s while the GIL is held; outputs are moved into numpy
//! without a copy and marked read-only.

use numpy::ndarray::Dimension;
use numpy::{Element, IntoPyArray, PyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

/// Mark an array read-only (`setflags(write=False)`) so it cannot change under its metadata.
pub fn freeze<'py, T: Element, D: Dimension>(
    arr: Bound<'py, PyArray<T, D>>,
) -> PyResult<Bound<'py, PyArray<T, D>>> {
    arr.as_any().call_method1("setflags", (false,))?;
    Ok(arr)
}

/// A read-only 1-d array that takes ownership of `data` (no copy).
pub fn array1<T: Element>(py: Python<'_>, data: Vec<T>) -> PyResult<Bound<'_, PyArray1<T>>> {
    freeze(data.into_pyarray(py))
}

/// A read-only `rows x cols` array (row-major) that takes ownership of `data` (no copy).
pub fn array2<T: Element>(
    py: Python<'_>,
    data: Vec<T>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'_, PyArray2<T>>> {
    freeze(data.into_pyarray(py).reshape([rows, cols])?)
}

/// The dtype kind letter of `numpy.asarray(obj)`, and the array.
fn as_array_kind<'py>(obj: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, PyAny>, String)> {
    let np = obj.py().import("numpy")?;
    let arr = np.call_method1("asarray", (obj,))?;
    let kind: String = arr.getattr("dtype")?.getattr("kind")?.extract()?;
    Ok((arr, kind))
}

/// An array-like of numbers as a flat `Vec<f64>`: `numpy.asarray(x, dtype=float64)`, row-major.
/// Complex, object and string arrays raise `TypeError`.
pub fn f64_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let (arr, kind) = as_array_kind(obj)?;
    if !matches!(kind.as_str(), "b" | "i" | "u" | "f") {
        return Err(PyTypeError::new_err(format!(
            "expected an array of real numbers, got dtype {}",
            arr.getattr("dtype")?
        )));
    }
    let np = obj.py().import("numpy")?;
    let flat = np
        .call_method1("asarray", (arr, np.getattr("float64")?))?
        .call_method0("ravel")?;
    let view: PyReadonlyArray1<'_, f64> = flat.extract()?;
    Ok(view.as_array().iter().copied().collect())
}

/// An array-like of integers as a flat `Vec<i64>` (`numpy.asarray(x, dtype=int64)`).
/// Non-integer arrays raise `TypeError`.
pub fn i64_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let (arr, kind) = as_array_kind(obj)?;
    if !matches!(kind.as_str(), "b" | "i" | "u") {
        return Err(PyTypeError::new_err(format!(
            "expected an array of integers, got dtype {}",
            arr.getattr("dtype")?
        )));
    }
    let np = obj.py().import("numpy")?;
    let flat = np
        .call_method1("asarray", (arr, np.getattr("int64")?))?
        .call_method0("ravel")?;
    let view: PyReadonlyArray1<'_, i64> = flat.extract()?;
    Ok(view.as_array().iter().copied().collect())
}
