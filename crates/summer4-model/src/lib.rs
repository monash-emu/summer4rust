//! Flow declarations, builder, actualization and the tape interpreters of summer4rust (cards M1
//! and T1; lowering arrives with card M2). Semantics follow summer4 v0.3.0a6; see
//! `docs/specs/expr-model-tape.md`.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod actualize;
pub mod adjust;
pub mod error;
pub mod flow;
pub mod init;
pub mod join;
pub mod model;
pub mod split;
pub mod tape;
pub mod topo;

pub use actualize::{CHAIN_RATE_PRECEDENCE, actualize, entry_group_property};
pub use adjust::{Adjustment, canonical_adjustments};
pub use error::ModelError;
pub use flow::{EntryFlow, ExitFlow, Flow, FlowEdges, FlowKind, PairCodes, TransitionFlow};
pub use init::{
    HostInit, InitError, InitProgram, InitSplit, InitWeight, InitWeights, InitialPopulation,
    Lowered, TableSource, lower_basic,
};
pub use join::{
    ChainRate, EdgeArrays, Pairing, TraitChain, TraitMatrix, check_strict_pairing, identity_join,
    join_with_pairing,
};
pub use model::{ActualizedModel, CompileOptions, FlowHandle, FlowModel};
pub use split::{DynamicSplit, Proportions, SplitSpec, SplitValue};
pub use topo::{CaptureInfo, collect_captures, flow_rate_refs, topo_sort};
