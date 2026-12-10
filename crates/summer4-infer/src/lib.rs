//! Native NUTS sampling of summer4rust posteriors (spec `docs/specs/native-nuts.md`).
//!
//! Cards N0–N2: priors, [`Posterior`] and [`sample`]. Card N3 adds
//! [`Posterior::from_static`] for the Python binding's leaked `Problem`.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod error;
pub mod posterior;
pub mod prior;
pub mod sample;

pub use error::{InferError, LogDensityError};
pub use posterior::{Posterior, Site};
pub use prior::{Constrained, Prior};
pub use sample::{DrawStats, Init, Mass, NutsOptions, Samples, sample};

/// Re-export of the pinned nuts-rs API used by the sampler driver and tests.
pub use nuts_rs;
