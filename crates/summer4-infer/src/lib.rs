//! Native NUTS sampling of summer4rust posteriors (spec `docs/specs/native-nuts.md`).
//!
//! Card N0 is the crate skeleton and a compile-time `Problem: Send + Sync` check (in
//! `tests/toy.rs`). Card N1 adds priors and bijections.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

// Still unused by this crate's library code until later cards wire the posterior.
use summer4_outputs as _;

pub mod error;
pub mod prior;

pub use error::InferError;
pub use prior::{Constrained, Prior};

/// Re-export of the pinned nuts-rs API used by the N0 toy test and later by the sampler driver.
pub use nuts_rs;
