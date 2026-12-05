//! The tape: a flat instruction list over one workspace, with a generic forward interpreter
//! (`f64` or dual numbers) and a hand-written reverse sweep (spec §4.6, §5).
//!
//! A workspace is a flat `[S]`; every instruction names operand and output [`Slot`]s (offset and
//! length). Index arrays, masks, tables and initial-population plans live in [`Pools`] and are
//! named by id. No slot is reused, so the reverse sweep can read every forward value
//! (recompute-then-reverse).

mod analysis;
mod chain;
#[cfg(test)]
mod chain_tests;
#[cfg(test)]
mod fast_fwd_tests;
#[cfg(test)]
mod fast_rev_tests;
mod forward;
mod hermite;
#[cfg(test)]
mod hermite_tests;
mod init_kernel;
mod instr;
mod interp;
mod matvec;
mod plan;
#[cfg(feature = "tape-profile")]
pub mod profile;
mod reference;
mod reverse;
mod slice;
mod slices;
#[cfg(test)]
mod testkit;
#[cfg(test)]
mod tests;

pub use analysis::TapeInfo;
pub(crate) use chain::fuse_mul_chains;
pub use init_kernel::{InitPlan, InitSplitPlan};
pub use instr::{ChainFactor, CmpOp, Instr, MAX_CALL_ARGS, MAX_CHAIN_FACTORS};
pub use plan::{
    CodeId, IdxId, InitId, InputKind, Layout, MaskId, Pools, Run, Slot, TableId, Tape, TapeBuilder,
};
pub(crate) use plan::{FAST_KERNELS_MIN_LEN, FAST_KERNELS_MIN_STATES};
