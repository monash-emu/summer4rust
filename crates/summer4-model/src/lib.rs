//! Flow declarations, builder, actualization, the tape interpreters, lowering and the compiled
//! model of summer4rust (cards M1, T1, M2, M3 and M4). Semantics follow summer4 v0.3.0a6; see
//! `docs/specs/expr-model-tape.md`.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod actualize;
pub mod adjust;
pub mod compiled;
pub mod diagnostics;
pub mod error;
pub mod flow;
pub mod grad;
pub mod init;
pub mod join;
pub mod lower;
pub mod model;
pub mod prepared;
pub mod run;
pub mod save;
pub mod split;
pub mod tape;
pub mod topo;

pub use actualize::{CHAIN_RATE_PRECEDENCE, actualize, entry_group_property};
pub use adjust::{Adjustment, canonical_adjustments};
pub use compiled::CompiledModel;
pub use diagnostics::{
    Diagnostic, DiscontinuityOn, HardSource, JUMP_MERGE_REL, JumpGroup, JumpOrigin, JumpPlan,
    JumpSource, MAX_JUMPS_PER_GROUP, RootLoc, Severity,
};
pub use error::ModelError;
pub use flow::{EntryFlow, ExitFlow, Flow, FlowEdges, FlowKind, PairCodes, TransitionFlow};
pub use grad::{Grad, RunTape};
pub use init::{
    HostInit, InitError, InitProgram, InitSplit, InitWeight, InitWeights, InitialPopulation,
    Lowered, TableSource, lower_basic,
};
pub use join::{
    ChainRate, EdgeArrays, Pairing, TraitChain, TraitMatrix, check_strict_pairing, identity_join,
    join_with_pairing,
};
pub use lower::{AccLayout, MixingCheck, RunLayout, StepLayout};
pub use model::{ActualizedModel, CompileOptions, FlowHandle, FlowModel, TapeOptions};
pub use prepared::{Prepared, StepWs};
pub use run::{End, Jumps, RawResult, RawSave, RunSpec, SaveGroup, SaveSchedule, SolverChoice};
pub use save::{
    PlanOptions, SaveAxis, SaveLayout, SavePlan, SaveRequest, SaveSlot, SaveTape, SavedModel,
    expand,
};
pub use split::{DynamicSplit, Proportions, SplitSpec, SplitValue};
pub use summer4_solve::StepGrid;
pub use topo::{CaptureInfo, collect_captures, flow_rate_refs, topo_sort};
