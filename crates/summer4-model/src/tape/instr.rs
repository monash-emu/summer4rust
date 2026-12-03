//! The tape instruction set (spec §5). Forward and reverse rules live in `forward.rs` and
//! `reverse.rs`; this file only declares the data.

use summer4_expr::hermite::RuleRef;
use summer4_expr::registry::FnRef;
use summer4_expr::{BinaryOp, InterpKind, UnaryOp};

use super::plan::{CodeId, IdxId, InitId, MaskId, Slot, TableId};

/// Most arguments (and most outputs) a [`Instr::Call`] may have.
pub const MAX_CALL_ARGS: usize = 16;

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
/// written once, except the `dy` slot (`Zero`, then `ScatterAdd`s).
#[derive(Clone, Debug)]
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
