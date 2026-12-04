//! Forward interpreter entry points, generic over [`Scalar`] (spec §5.0-§5.13): `Tape::forward`
//! dispatches between the fast kernels and the reference interpreter (`reference.rs`). Never
//! allocates.

use summer4_expr::Scalar;

use super::instr::{CmpOp, Instr};
use super::plan::Tape;

/// `a / b` with an exact primal (`f64` division): num-dual's `/` multiplies by a reciprocal,
/// which can differ from `f64` division in the last bit.
pub(crate) fn sdiv<S: Scalar>(a: S, b: S) -> S {
    let (x, y) = (a.re(), b.re());
    S::chain2(a, b, x / y, 1.0 / y, -x / (y * y))
}

pub(crate) fn cmp(op: CmpOp, a: f64, b: f64) -> bool {
    match op {
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
    }
}

/// Row index of a `Lookup` (spec §5.6): `trunc` to `i32` (NaN gives 0), then clamp, or wrap
/// negative indices once; `None` means out of range (a NaN row).
pub(crate) fn lookup_row(index: f64, rows: usize, clamp: bool) -> Option<usize> {
    let i = index.trunc() as i32 as i64;
    let rows = rows as i64;
    if clamp {
        return Some(i.clamp(0, rows - 1) as usize);
    }
    let j = if i < 0 { i + rows } else { i };
    (0..rows).contains(&j).then_some(j as usize)
}

impl Tape {
    /// Run the tape forward (the fast interpreter, or the reference one when `fast_kernels` is
    /// off). Inputs must already be written into `ws` (see [`Tape::new_ws`]). Both give exactly
    /// the same values.
    pub fn forward<S: Scalar>(&self, ws: &mut [S]) {
        if !self.fast_kernels {
            return self.forward_reference(ws);
        }
        for (i, ins) in self.instrs.iter().enumerate() {
            #[cfg(feature = "tape-profile")]
            super::profile::timed(ins, false, || self.forward_one_fast(i, ins, ws));
            #[cfg(not(feature = "tape-profile"))]
            self.forward_one_fast(i, ins, ws);
        }
    }

    /// One instruction through the fast interpreter. Instructions whose slots break the layout
    /// invariant (`!info.fast_ok[i]`), and instructions without a fast arm, run the reference arm.
    /// No fast arm exists yet (card A2 adds them), so every instruction runs the reference arm.
    fn forward_one_fast<S: Scalar>(&self, i: usize, ins: &Instr, ws: &mut [S]) {
        let _ = i;
        self.forward_one_ref(ins, ws);
    }
}
