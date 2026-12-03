//! Outputs of a summer4rust run (spec `docs/specs/saves-outputs-likelihood.md`, card O1).
//!
//! * [`axes`]: time axis, strata axis kinds and labels.
//! * [`output`]: the eager [`Output`] type and its summer4 query surface.
//! * [`typed`]: the optional typestate facade (decision D12).
//! * [`kernels`]: post-op forward and VJP kernels on flat slices.
//! * [`index`]: host-side index builders (interpolation weights, windows, save-time lookup).
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod axes;
pub mod error;
pub mod index;
pub mod kernels;
pub mod likelihood;
pub mod output;
pub mod repr;
pub mod special;
pub mod typed;

pub use axes::{AxisName, Labels, Strata, TimeAxis};
pub use error::{OutputError, Result};
pub use output::{OutMeta, Output};
