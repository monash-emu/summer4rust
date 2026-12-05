//! The tape instruction set (spec §5). Forward and reverse rules live in `forward.rs` and
//! `reverse.rs`; this file only declares the data.

use summer4_expr::hermite::RuleRef;
use summer4_expr::registry::FnRef;
use summer4_expr::{BinaryOp, InterpKind, UnaryOp};

use super::plan::{CodeId, IdxId, InitId, MaskId, Slot, TableId};

/// Most arguments (and most outputs) a [`Instr::Call`] may have.
pub const MAX_CALL_ARGS: usize = 16;

/// Most factors one [`Instr::MulChain`] holds.
pub const MAX_CHAIN_FACTORS: usize = 8;

/// One factor of a [`Instr::MulChain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChainFactor {
    /// The factor: one value per lane, or one value for every lane (length 1).
    pub f: Slot,
    /// Lanes the factor applies to; `None` means every lane.
    pub mask: Option<MaskId>,
}

impl ChainFactor {
    /// An exact multiply-chain factor (`f` per lane or broadcast; `mask` selects lanes).
    pub fn new(f: Slot, mask: Option<MaskId>) -> Self {
        Self { f, mask }
    }
}

/// Comparison of a [`Instr::CmpMask`] (hard conditions, decision 0004). A comparison with NaN is
/// false, except `Ne`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp {
    /// `a > b`
    Gt,
    /// `a >= b`
    Ge,
    /// `a < b`
    Lt,
    /// `a <= b`
    Le,
    /// `a == b`
    Eq,
    /// `a != b`
    Ne,
}

/// One tape instruction. Operand slots precede output slots in the workspace; every output is
/// written once, except the `dy` slot (`Zero`, then `ScatterAdd`s or `FlowAccum`s).
///
/// Non-exhaustive: later performance phases add instructions without breaking downstream matches
/// (decision D-perf-1).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Instr {
    // --- elementwise (§5.1) ---
    /// `out[i] = f(x[i])`.
    Unary {
        /// The op.
        op: UnaryOp,
        /// Operand.
        x: Slot,
        /// Output (same length as `x`).
        out: Slot,
    },
    /// `out[i] = f(a[i or 0], b[i or 0])` (a length-1 operand broadcasts).
    Binary {
        /// The op.
        op: BinaryOp,
        /// Left operand.
        a: Slot,
        /// Right operand.
        b: Slot,
        /// Output (length of the longer operand).
        out: Slot,
    },
    /// `out[i] = 1 or 0` from comparing the primal values. No gradient.
    CmpMask {
        /// The comparison.
        op: CmpOp,
        /// Left operand.
        a: Slot,
        /// Right operand.
        b: Slot,
        /// Output mask values.
        out: Slot,
    },
    /// `out = min(a, b)` of mask values. No gradient.
    MaskAnd {
        /// Left operand.
        a: Slot,
        /// Right operand.
        b: Slot,
        /// Output.
        out: Slot,
    },
    /// `out = max(a, b)` of mask values. No gradient.
    MaskOr {
        /// Left operand.
        a: Slot,
        /// Right operand.
        b: Slot,
        /// Output.
        out: Slot,
    },
    /// `out = 1 - x` of mask values. No gradient.
    MaskNot {
        /// Operand.
        x: Slot,
        /// Output.
        out: Slot,
    },
    /// `out[i] = c[i] != 0 ? a[i] : b[i]` (length-1 operands broadcast).
    Where {
        /// Condition (mask values).
        c: Slot,
        /// Value where true.
        a: Slot,
        /// Value where false.
        b: Slot,
        /// Output.
        out: Slot,
    },
    /// A registry function call (elementwise or array). `outs` must be in ascending workspace
    /// order and all of `args` must precede `outs`; `aux` (after `outs`, length = total length
    /// of `args`) is scratch for the reverse sweep. At most [`MAX_CALL_ARGS`] args and outs.
    Call {
        /// The function.
        f: FnRef,
        /// Argument slots.
        args: Box<[Slot]>,
        /// Output slots (one per record field).
        outs: Box<[Slot]>,
        /// Reverse-mode scratch.
        aux: Slot,
    },
    /// `out = src` (copy of a parameter range or any slot); reverse adds the adjoint back.
    Copy {
        /// Source.
        src: Slot,
        /// Output.
        out: Slot,
    },
    /// `out = concat(xs)`.
    Stack {
        /// Parts.
        xs: Box<[Slot]>,
        /// Output.
        out: Slot,
    },

    // --- index operations (§5.2) ---
    /// `out[k] = x[idx[k]]`.
    Gather {
        /// Source.
        x: Slot,
        /// Indices.
        idx: IdxId,
        /// Output.
        out: Slot,
    },
    /// `out = sum_k x[idx[k]]`.
    GatherSum {
        /// Source.
        x: Slot,
        /// Indices.
        idx: IdxId,
        /// Scalar output.
        out: Slot,
    },
    /// `out = sum_i x[i]`.
    Sum {
        /// Source.
        x: Slot,
        /// Scalar output.
        out: Slot,
    },
    /// `out = sum_i x[i] / len`.
    Mean {
        /// Source.
        x: Slot,
        /// Scalar output.
        out: Slot,
    },
    /// `out[g] = sum_{k: ids[k] = g} x[k]`, ids `-1` skipped; `out` has `n` elements.
    SegmentSum {
        /// Source.
        x: Slot,
        /// Segment ids.
        ids: CodeId,
        /// Output (length `n`).
        out: Slot,
    },
    /// `dy[idx[k]] += vals[k]` (or `-=` with `neg`); a length-1 `vals` broadcasts.
    ScatterAdd {
        /// Target (read and written).
        dy: Slot,
        /// Values.
        vals: Slot,
        /// Indices.
        idx: IdxId,
        /// Subtract instead of add.
        neg: bool,
    },
    /// `out = 0`. The adjoint stops here.
    Zero {
        /// Output.
        out: Slot,
    },
    /// `out[e] = m[dc[e] * k + sc[e]]`.
    PairGather {
        /// Matrix (k x k, row-major).
        m: Slot,
        /// Matrix side.
        k: u32,
        /// Destination codes.
        dc: IdxId,
        /// Source codes.
        sc: IdxId,
        /// Output.
        out: Slot,
    },
    /// `out[e] = mask[e] ? new : prev` (length-1 operands broadcast).
    MaskSelect {
        /// The mask.
        mask: MaskId,
        /// Value where true.
        new: Slot,
        /// Value where false.
        prev: Slot,
        /// Output (length of the mask).
        out: Slot,
    },
    /// `out[c] = mask[c] ? x[c] * s : x[c]`, `s` a scalar.
    MaskedScale {
        /// The mask.
        mask: MaskId,
        /// Vector.
        x: Slot,
        /// Scalar factor.
        s: Slot,
        /// Output.
        out: Slot,
    },
    /// A chain of multiplications over `E = out.len` lanes (perf-phase-c.md section 5): with
    /// `p_0 = x` and `K = factors.len()`, for `k` in `0..K`:
    /// `p_{k+1}[e] = mask_k[e] ? p_k[e] * f_k[e or 0] : p_k[e]` (every lane when `mask_k` is
    /// `None`). `p_1 .. p_{K-1}` are written to `mids[0 .. K-1]`, `p_K` to `out`. Exactly equal,
    /// forward and reverse, to the `Binary(Mul)` and `MaskSelect` instructions it replaces;
    /// the replaced `Mul` outputs of masked factors are not written.
    MulChain {
        /// `p_0` (length `E`).
        x: Slot,
        /// The factors, in order (2 or more instructions' worth; at most
        /// [`MAX_CHAIN_FACTORS`]).
        factors: Box<[ChainFactor]>,
        /// `p_1 .. p_{K-1}` (each length `E`, ascending offsets).
        mids: Box<[Slot]>,
        /// `p_K` (length `E`).
        out: Slot,
    },

    // --- interpolation, lookup (§5.3-§5.6) ---
    /// Interpolation over knots in the workspace: `xp` (n), `fp` (n x k, or (n+1) x k for
    /// `Step`), scalar `x`; `out` has `k` elements.
    Interp {
        /// Shape of the interpolant.
        kind: InterpKind,
        /// Sigmoidal sharpness (ignored otherwise).
        sharpness: f64,
        /// Knot positions.
        xp: Slot,
        /// Knot values, row-major.
        fp: Slot,
        /// Columns.
        k: u32,
        /// Scalar argument.
        x: Slot,
        /// Output (k).
        out: Slot,
    },
    /// Interpolation over constant knots: `times` (n) and `table` (rows x k) in the pools.
    TableInterp {
        /// Shape of the interpolant.
        kind: InterpKind,
        /// Sigmoidal sharpness (ignored otherwise).
        sharpness: f64,
        /// Knot times.
        times: TableId,
        /// Knot values, row-major.
        table: TableId,
        /// Columns.
        k: u32,
        /// Scalar argument.
        x: Slot,
        /// Output (k).
        out: Slot,
    },
    /// Row lookup: `out = table[i * row_len ..]`, `i = trunc(index)` (see the spec §5.6).
    Lookup {
        /// Table (rows x row_len).
        table: Slot,
        /// Rows.
        rows: u32,
        /// Row length.
        row_len: u32,
        /// Clamp the row to range (otherwise out of range gives NaN).
        clamp: bool,
        /// Scalar index.
        index: Slot,
        /// Output (row_len).
        out: Slot,
    },

    // --- smooth Hermite interpolation (card H1, conditions-and-hermite §3.4, §3.5) ---
    /// Knot derivatives of a Hermite interpolant (run tape). `xs` (n) are the breakpoints, `ys`
    /// (n x K, row-major) the values; `out` is `order x n x K`, laid out `out[(o*n + i)*K + k]`,
    /// with zero end derivatives. `K = ys.len / xs.len`.
    KnotDerivs {
        /// The derivative rule.
        rule: RuleRef,
        /// Highest derivative computed (1 or 2).
        order: u8,
        /// Breakpoints.
        xs: Slot,
        /// Knot values.
        ys: Slot,
        /// Output.
        out: Slot,
    },
    /// Piecewise Hermite interpolation at scalar `x`: `xs` (n), `ys` (n x K), `d` (`order x n x
    /// K`, ignored at order 0), `out` (K). Clamps to the end values outside the knots.
    HermiteInterp {
        /// Continuity order: 0, 1 or 2.
        order: u8,
        /// Scalar argument.
        x: Slot,
        /// Breakpoints.
        xs: Slot,
        /// Knot values.
        ys: Slot,
        /// Knot derivatives.
        d: Slot,
        /// Output (K).
        out: Slot,
    },

    // --- matrices (§5.7) ---
    /// `out[i] = sum_j m[i,j] x[j]`.
    MatVec {
        /// Matrix (k x k).
        m: Slot,
        /// Vector (k).
        x: Slot,
        /// Side.
        k: u32,
        /// Output (k).
        out: Slot,
    },
    /// `out[i] = Σ_j m[i,j] · x[j]` (j ascending, starting from 0, exactly as `MatVec`), computed
    /// as column sweeps over `mt`, the transpose of `m` (`mt[j*k + i] == m[i*k + j]`). The reverse
    /// reads `m` and gives `mt` no adjoint. Exactly equal to `MatVec { m }` when `mt` holds the
    /// transpose.
    MatVecT {
        /// Matrix (k x k, row-major); the reverse reads it.
        m: Slot,
        /// Its transpose (k x k, row-major).
        mt: Slot,
        /// Vector (k).
        x: Slot,
        /// Side.
        k: u32,
        /// Output (k).
        out: Slot,
    },
    /// `out[j*k + i] = m[i*k + j]` (k x k, row-major in and out). The reverse adds the adjoint
    /// back, `adj[m[i*k+j]] += adj[out[j*k+i]]`.
    Transpose {
        /// Matrix (k x k).
        m: Slot,
        /// Side.
        k: u32,
        /// Output (k x k).
        out: Slot,
    },
    /// `out[i,j] = m[i,j] / sum_j m[i,j]`.
    RowNormalize {
        /// Matrix (k x k).
        m: Slot,
        /// Side.
        k: u32,
        /// Output (k x k).
        out: Slot,
    },

    // --- flows (§5.10, §5.11) ---
    /// Dynamic destination split weights (spec §5.10). `aux` (length `n_groups`, after `out`)
    /// holds the group totals.
    DynSplit {
        /// Static weights (E).
        static_w: Slot,
        /// One `(table slot, codes)` per dynamic split property.
        terms: Box<[(Slot, CodeId)]>,
        /// Group of each edge (E).
        group: IdxId,
        /// Number of groups.
        n_groups: u32,
        /// `true` for edges alone in their group.
        singleton: MaskId,
        /// Output weights (E).
        out: Slot,
        /// Group totals (n_groups); also reverse scratch.
        aux: Slot,
    },
    /// `out[e] = (src ? rate[e] * y[src[e]] : rate[e]) * weight[e]`.
    FlowMass {
        /// Rate (E or 1).
        rate: Slot,
        /// Gather index into `y`; `None` for absolute flows.
        src: Option<IdxId>,
        /// State vector.
        y: Slot,
        /// Weight (E or 1).
        weight: Slot,
        /// Output (E).
        out: Slot,
    },

    /// One flow's mass and its `dy` updates. With `c[e] = gather ? rate[e] * y[gather[e]] :
    /// rate[e]`: `mass[e] = weight ? c[e] * weight[e] : c[e]`; then, for every `e` in order,
    /// `dy[minus[e]] -= mass[e]` (if `minus`); then, for every `e` in order,
    /// `dy[plus[e]] += mass[e]` (if `plus`). `rate` and `weight` have length E or 1 (broadcast).
    /// `weight: None` means all ones. Exactly equal to `FlowMass` followed by the matching
    /// `ScatterAdd`s (with an all-ones weight when `None`), forward and reverse.
    FlowAccum {
        /// Rate (E or 1).
        rate: Slot,
        /// Gather index into `y`; `None` for absolute flows.
        gather: Option<IdxId>,
        /// State vector.
        y: Slot,
        /// Weight (E or 1); `None` means all ones.
        weight: Option<Slot>,
        /// Source rows (`dy -= mass`).
        minus: Option<IdxId>,
        /// Destination rows (`dy += mass`).
        plus: Option<IdxId>,
        /// Derivative accumulator (read and written).
        dy: Slot,
        /// Output masses (E).
        mass: Slot,
    },

    // --- initial population (§5.13) ---
    /// Initial population: see `init_kernel`. `aux` (length `InitPlan::aux_len`, after `out`)
    /// holds intermediates and is the reverse scratch.
    InitY0 {
        /// The host plan.
        plan: InitId,
        /// One scalar base value per base entry.
        bases: Box<[Slot]>,
        /// One raw weight table per split (`by_k * K` values).
        tables: Box<[Slot]>,
        /// Output (N).
        out: Slot,
        /// Scratch.
        aux: Slot,
    },
}

impl Instr {
    /// Calls `f` with every slot the instruction reads (not counting `rw`).
    pub(crate) fn for_each_operand(&self, f: &mut dyn FnMut(Slot)) {
        match self {
            Instr::Unary { x, .. }
            | Instr::MaskNot { x, .. }
            | Instr::GatherSum { x, .. }
            | Instr::Gather { x, .. }
            | Instr::Sum { x, .. }
            | Instr::Mean { x, .. }
            | Instr::SegmentSum { x, .. }
            | Instr::TableInterp { x, .. } => f(*x),
            Instr::Binary { a, b, .. }
            | Instr::CmpMask { a, b, .. }
            | Instr::MaskAnd { a, b, .. }
            | Instr::MaskOr { a, b, .. } => {
                f(*a);
                f(*b);
            }
            Instr::Where { c, a, b, .. } => {
                f(*c);
                f(*a);
                f(*b);
            }
            Instr::Call { args, .. } => args.iter().for_each(|s| f(*s)),
            Instr::Copy { src, .. } => f(*src),
            Instr::Stack { xs, .. } => xs.iter().for_each(|s| f(*s)),
            Instr::ScatterAdd { vals, .. } => f(*vals),
            Instr::Zero { .. } => {}
            Instr::PairGather { m, .. } | Instr::RowNormalize { m, .. } => f(*m),
            Instr::Transpose { m, .. } => f(*m),
            Instr::MaskSelect { new, prev, .. } => {
                f(*new);
                f(*prev);
            }
            Instr::MaskedScale { x, s, .. } => {
                f(*x);
                f(*s);
            }
            Instr::MulChain { x, factors, .. } => {
                f(*x);
                for fac in factors.iter() {
                    f(fac.f);
                }
            }
            Instr::Interp { xp, fp, x, .. } => {
                f(*xp);
                f(*fp);
                f(*x);
            }
            Instr::Lookup { table, index, .. } => {
                f(*table);
                f(*index);
            }
            Instr::KnotDerivs { xs, ys, .. } => {
                f(*xs);
                f(*ys);
            }
            Instr::HermiteInterp { x, xs, ys, d, .. } => {
                f(*x);
                f(*xs);
                f(*ys);
                f(*d);
            }
            Instr::MatVec { m, x, .. } => {
                f(*m);
                f(*x);
            }
            Instr::MatVecT { m, mt, x, .. } => {
                f(*m);
                f(*mt);
                f(*x);
            }
            Instr::DynSplit {
                static_w, terms, ..
            } => {
                f(*static_w);
                terms.iter().for_each(|(t, _)| f(*t));
            }
            Instr::FlowMass {
                rate,
                src,
                y,
                weight,
                ..
            } => {
                f(*rate);
                if src.is_some() {
                    f(*y);
                }
                f(*weight);
            }
            Instr::FlowAccum {
                rate,
                gather,
                y,
                weight,
                ..
            } => {
                f(*rate);
                if gather.is_some() {
                    f(*y);
                }
                if let Some(w) = weight {
                    f(*w);
                }
            }
            Instr::InitY0 { bases, tables, .. } => {
                bases.iter().for_each(|s| f(*s));
                tables.iter().for_each(|s| f(*s));
            }
        }
    }

    /// Calls `f` with every slot the instruction writes once (outputs and `aux`, not `rw`).
    pub(crate) fn for_each_output(&self, f: &mut dyn FnMut(Slot)) {
        match self {
            Instr::Unary { out, .. }
            | Instr::Binary { out, .. }
            | Instr::CmpMask { out, .. }
            | Instr::MaskAnd { out, .. }
            | Instr::MaskOr { out, .. }
            | Instr::MaskNot { out, .. }
            | Instr::Where { out, .. }
            | Instr::Copy { out, .. }
            | Instr::Stack { out, .. }
            | Instr::Gather { out, .. }
            | Instr::GatherSum { out, .. }
            | Instr::Sum { out, .. }
            | Instr::Mean { out, .. }
            | Instr::SegmentSum { out, .. }
            | Instr::Zero { out }
            | Instr::PairGather { out, .. }
            | Instr::MaskSelect { out, .. }
            | Instr::MaskedScale { out, .. }
            | Instr::Interp { out, .. }
            | Instr::TableInterp { out, .. }
            | Instr::Lookup { out, .. }
            | Instr::KnotDerivs { out, .. }
            | Instr::HermiteInterp { out, .. }
            | Instr::MatVec { out, .. }
            | Instr::MatVecT { out, .. }
            | Instr::Transpose { out, .. }
            | Instr::RowNormalize { out, .. }
            | Instr::FlowMass { out, .. } => f(*out),
            Instr::MulChain { mids, out, .. } => {
                for s in mids.iter() {
                    f(*s);
                }
                f(*out);
            }
            Instr::FlowAccum { mass, .. } => f(*mass),
            Instr::ScatterAdd { .. } => {}
            Instr::Call { outs, aux, .. } => {
                outs.iter().for_each(|s| f(*s));
                f(*aux);
            }
            Instr::DynSplit { out, aux, .. } | Instr::InitY0 { out, aux, .. } => {
                f(*out);
                f(*aux);
            }
        }
    }

    /// The read-write slot (`dy` of `ScatterAdd` and `FlowAccum`).
    pub(crate) fn rw(&self) -> Option<Slot> {
        match self {
            Instr::ScatterAdd { dy, .. } | Instr::FlowAccum { dy, .. } => Some(*dy),
            _ => None,
        }
    }
}
