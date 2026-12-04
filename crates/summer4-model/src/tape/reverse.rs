//! Reverse sweep entry point (spec §5): `Tape::reverse` dispatches between the fast kernels and
//! the reference interpreter (`reference.rs`), which holds the per-instruction vector-Jacobian
//! products in `f64`. Never allocates.
//!
//! `ws` is a forward workspace (from `forward::<f64>`); `adj` has the workspace's length and is
//! seeded at the outputs by the caller. Adjoints accumulate (`+=`) into every operand slot,
//! inputs and constants included. Output adjoints are read, never cleared (except the private
//! scratch of `Call`, `DynSplit` and `InitY0`).

use super::instr::Instr;
use super::plan::Tape;

impl Tape {
    /// Run the reverse sweep (the fast interpreter, or the reference one when `fast_kernels` is
    /// off). `ws` holds the forward values; `adj` is seeded at the outputs. Both give exactly the
    /// same adjoints at active slots.
    pub fn reverse(&self, ws: &[f64], adj: &mut [f64]) {
        if !self.fast_kernels {
            return self.reverse_reference(ws, adj);
        }
        for (i, ins) in self.instrs.iter().enumerate().rev() {
            #[cfg(feature = "tape-profile")]
            super::profile::timed(ins, true, || self.reverse_one_fast(i, ins, ws, adj));
            #[cfg(not(feature = "tape-profile"))]
            self.reverse_one_fast(i, ins, ws, adj);
        }
    }

    /// One instruction's reverse through the fast interpreter. No fast arm exists yet (card A3
    /// adds them, and the activity skip), so every instruction runs the reference arm.
    fn reverse_one_fast(&self, i: usize, ins: &Instr, ws: &[f64], adj: &mut [f64]) {
        let _ = i;
        self.reverse_one_ref(ins, ws, adj);
    }
}
