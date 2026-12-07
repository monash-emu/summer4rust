//! Outputs of a summer4rust run (spec `docs/specs/saves-outputs-likelihood.md`, card O1).
//!
//! * [`axes`]: time axis, strata axis kinds and labels.
//! * [`output`]: the eager [`Output`] type and its summer4 query surface.
//! * [`typed`]: the optional typestate facade (decision D12).
//! * [`kernels`]: post-op forward and VJP kernels on flat slices.
//! * [`outputset`], [`targets`], [`problem`]: `OutputSet` (named `Expr<Post>` outputs), targets and
//!   the forward `Problem` (card O3).
//! * [`plan`], [`post_tape`]: host-side planning of post ops and the compiled post tape (forward
//!   and VJP over output buffers, card O4a).
//! * [`index`]: host-side index builders (interpolation weights, windows, save-time lookup).
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod axes;
pub mod error;
pub(crate) mod exact;
pub mod index;
pub mod kernels;
pub mod likelihood;
pub mod observation;
pub mod output;
pub mod outputset;
pub mod plan;
pub mod post_tape;
pub mod problem;
pub mod raw;
pub mod repr;
pub mod special;
pub mod targets;
pub mod typed;

pub use axes::{AxisName, Labels, Strata, TimeAxis};
pub use error::{OutputError, Result};
pub use exact::ExactReport;
pub use observation::Observation;
pub use output::{OutMeta, Output};
pub use outputset::{FlowValues, Naming, OutputSet};
pub use post_tape::{PostBars, PostTape, PostWs};
pub use problem::{Evaluated, Export, GridStats, LogLik, Problem, ProblemBuilder, Taped};
pub use targets::{ReduceHow, Target, TargetSet};
