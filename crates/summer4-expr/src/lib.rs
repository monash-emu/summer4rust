//! Typed rate expressions for summer4rust: the untyped tree (`Node`), stage-typed façade
//! (`Expr<Run | Step | Post>`), closed op sets and kernels, value kinds, parameter layout and
//! the force-of-infection data types. Semantics follow summer4 v0.3.0a6; see
//! `docs/specs/expr-model-tape.md`.
//!
//! `registry` and `cond` currently hold only the types `Node` needs; card E2 completes them.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod cond;
pub mod error;
pub mod expr;
pub mod foi;
pub mod kernels;
pub mod kind;
pub mod node;
pub mod ops;
pub mod param;
pub mod post;
pub mod registry;
pub mod scalar;
pub mod stage;

pub use error::ExprError;
pub use expr::{
    Expr, Operand, array, capture, constant, field, flow_ref, foi, gaussian_pulse, linear, lookup,
    param, piecewise, reduce, reduce_by, sigmoidal, state, step, table_interp, time,
};
pub use foi::{
    FoiKind, ForceOfInfection, InfectiousnessNormalize, MixingMatrix, MixingNormalize,
    MixingSource,
};
pub use kind::{FieldSpec, FlowInfo, Kind, KindCtx, KindMemo, bcast, infer};
pub use node::{F64Bits, FlowReduce, InterpKind, NdArray, Node, NodeRef};
pub use ops::{BinaryOp, Op, UnaryOp};
pub use param::{ExtraParams, ParamEntry, ParamLayout, ParamPath, ParamValues};
pub use scalar::Scalar;
pub use stage::{AtMost, Join, Post, Run, Stage, StageKind, Step, stage};
