//! Typed rate expressions for summer4rust: the untyped tree (`Node`), stage-typed façade
//! (`Expr<Run | Step | Post>`), closed op sets and kernels, value kinds, parameter layout and
//! the force-of-infection data types. Semantics follow summer4 v0.3.0a6; see
//! `docs/specs/expr-model-tape.md`.
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod cond;
pub mod error;
pub mod expr;
pub mod foi;
pub mod hermite;
pub mod kernels;
pub mod kind;
pub mod node;
pub mod ops;
pub mod param;
pub mod post;
pub mod registry;
pub mod scalar;
pub mod stage;

pub use cond::{
    Condition, Join3, RampOrder, SoftCond, gt, hard, lt, ramp, staircase, where_, window,
};
pub use error::ExprError;
pub use expr::{
    Expr, Operand, array, capture, compartments, constant, field, flow_mass, flow_ref, foi,
    gaussian_pulse, linear, lookup, output_ref, param, piecewise, reduce, reduce_by, saved,
    sigmoidal, state, step, table_interp, time,
};
pub use foi::{
    FoiKind, ForceOfInfection, InfectiousnessNormalize, MixingMatrix, MixingNormalize, MixingSource,
};
pub use hermite::{DynRule, Hermite, Rule, RuleKey, RuleRef, Ruled, rules};
pub use kind::{FieldSpec, FlowInfo, Kind, KindCtx, KindMemo, bcast, infer};
pub use node::{F64Bits, FlowReduce, InterpKind, NdArray, Node, NodeRef};
pub use ops::{BinaryOp, Op, UnaryOp};
pub use param::{ExtraParams, ParamEntry, ParamLayout, ParamPath, ParamValues};
pub use registry::{
    ArrayFn, Arrayed, DynFn, Elementwise, ElementwiseFn, FnRef, Registry, StaticFn, arrayed, call,
    call_nodes, call1, call2, call3, elementwise, registry,
};
pub use scalar::Scalar;
pub use stage::{AtMost, Join, Post, Run, Stage, StageKind, Step, stage};
