//! Errors of the outputs crate, carrying summer4's exception class and exact message.

use summer4_taxonomy::{PyExc, TaxonomyError};

/// Every error of this crate. `to_string()` equals summer4's message.
#[derive(thiserror::Error, Clone, PartialEq, Debug)]
pub enum OutputError {
    /// A summer4 `ValueError`.
    #[error("{0}")]
    Value(String),
    /// A summer4 `TypeError`.
    #[error("{0}")]
    Type(String),
    /// A summer4 `KeyError` (an unknown output, save or target key).
    #[error("{0}")]
    Key(String),
    /// An error from the model crate (planning, binding parameters, preparing), as its message.
    #[error("{0}")]
    Model(String),
    /// An output cannot be combined with an array (spec N9). Python class: `ValueError`.
    #[error("cannot broadcast an output of shape {out} with an array of shape {arr}.")]
    Broadcast {
        /// Shape of the output, as a Python tuple.
        out: String,
        /// Shape of the array, as a Python tuple.
        arr: String,
    },
    /// A selector or property-map error from the taxonomy crate.
    #[error(transparent)]
    Taxonomy(#[from] TaxonomyError),
}

impl OutputError {
    /// The Python exception class summer4 raises for this error.
    pub fn py_exc(&self) -> PyExc {
        match self {
            OutputError::Value(_) | OutputError::Broadcast { .. } | OutputError::Model(_) => {
                PyExc::ValueError
            }
            OutputError::Key(_) => PyExc::KeyError,
            OutputError::Type(_) => PyExc::TypeError,
            OutputError::Taxonomy(e) => e.py_exc(),
        }
    }

    pub(crate) fn value(msg: impl Into<String>) -> Self {
        OutputError::Value(msg.into())
    }

    pub(crate) fn key(msg: impl Into<String>) -> Self {
        OutputError::Key(msg.into())
    }

    pub(crate) fn type_err(msg: impl Into<String>) -> Self {
        OutputError::Type(msg.into())
    }
}

/// Result alias of this crate.
pub type Result<T> = std::result::Result<T, OutputError>;
