//! Step-size controllers: diffrax's `PIDController.adapt_step_size` and `ConstantStepSize`, plus the
//! end-of-interval clipping from `_integrate.py`. Time bookkeeping follows diffrax: the controller
//! works on `(t0, t1)` pairs and derives `h = t1 - t0`.

use crate::spec::PidController;

/// Tsit5's `error_order` (diffrax: `solver.order(terms)` for ODEs).
const ERROR_ORDER: f64 = 5.0;

/// Controller history carried between attempts (diffrax `_PidState`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PidState {
    prev_inv: f64,
    prev_prev_inv: f64,
    at_dtmin: bool,
}

impl PidState {
    pub(crate) fn new() -> Self {
        Self {
            prev_inv: 1.0,
            prev_prev_inv: 1.0,
            at_dtmin: false,
        }
    }
}

/// Result of one controller decision.
pub(crate) struct Adapted {
    pub keep: bool,
    pub next_t0: f64,
    pub next_t1: f64,
    /// The RMS error norm `adapt` used (see [`PidController::err_norm`]).
    pub err: f64,
}

/// `jnp.clip(x, min, max)` = `minimum(maximum(x, min), max)`, NaN-propagating.
fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    x.max(lo).min(hi)
}

impl PidController {
    /// First proposed step end, `min(t0 + clamp(dt0), t1)` (diffrax `init` plus `diffeqsolve`).
    pub(crate) fn initial_t1(&self, t0: f64, dt0: f64, t1: f64) -> f64 {
        let mut dt0 = dt0;
        if let Some(dtmax) = self.dtmax {
            dt0 = dt0.min(dtmax);
        }
        if let Some(dtmin) = self.dtmin {
            dt0 = dt0.max(dtmin);
        }
        (t0 + dt0).min(t1)
    }

    /// The RMS error norm `adapt` uses (NaN guard on `y1_candidate` included). `y_error` must
    /// already have NaNs replaced by `inf`.
    pub(crate) fn err_norm(&self, y0: &[f64], y1_candidate: &[f64], y_error: &[f64]) -> f64 {
        // NaN guard: scale with y0 if the candidate has any NaN.
        let nan = y1_candidate.iter().any(|v| v.is_nan());
        let mut acc = 0.0;
        for m in 0..y0.len() {
            let y1m = if nan { y0[m] } else { y1_candidate[m] };
            let scale = y0[m].abs().max(y1m.abs());
            let q = y_error[m] / (self.atol + scale * self.rtol);
            acc += q * q;
        }
        // RMS norm; a state of dimension 0 has error 0.
        if y0.is_empty() {
            0.0
        } else {
            (acc / y0.len() as f64).sqrt()
        }
    }

    /// diffrax `PIDController.adapt_step_size` with `error_order = solver.order() = 5` (Tsit5, the
    /// only method here with an error estimate; `AbstractSolver.error_order` returns `order()` for ODEs).
    ///
    /// `y_error` must already have NaNs replaced by `inf` (as `_integrate.py` does).
    pub(crate) fn adapt(
        &self,
        state: &mut PidState,
        t0: f64,
        t1: f64,
        y0: &[f64],
        y1_candidate: &[f64],
        y_error: &[f64],
    ) -> Adapted {
        let prev_dt = t1 - t0;
        let err = self.err_norm(y0, y1_candidate, y_error);
        let mut keep = err < 1.0; // strict
        if self.dtmin.is_some() {
            keep |= state.at_dtmin;
        }
        let inv = 1.0 / err; // inf when err == 0

        let error_order = ERROR_ORDER;
        let coeff1 = (self.icoeff + self.pcoeff + self.dcoeff) / error_order;
        let coeff2 = -(self.pcoeff + 2.0 * self.dcoeff) / error_order;
        let coeff3 = self.dcoeff / error_order;
        let factor1 = if coeff1 == 0.0 { 1.0 } else { inv.powf(coeff1) };
        let factor2 = if coeff2 == 0.0 {
            1.0
        } else {
            state.prev_inv.powf(coeff2)
        };
        let factor3 = if coeff3 == 0.0 {
            1.0
        } else {
            state.prev_prev_inv.powf(coeff3)
        };
        let factormin = if keep { 1.0 } else { self.factormin };
        // A rejected step must shrink.
        let factormax = if keep { self.factormax } else { self.safety };
        let factor = clip(
            self.safety * factor1 * factor2 * factor3,
            factormin,
            factormax,
        );
        let mut dt = prev_dt * factor;

        let inv_stored = if inv == 0.0 || inv.is_infinite() {
            1.0
        } else {
            inv
        };

        if let Some(dtmax) = self.dtmax {
            dt = dt.min(dtmax);
        }
        if let Some(dtmin) = self.dtmin {
            // force_dtmin = True: no failure result, the step is clamped.
            if state.at_dtmin && factor == 1.0 {
                dt = dtmin;
            }
            state.at_dtmin = dt <= dtmin;
            dt = dt.max(dtmin);
        }

        let next_t0 = if keep { t1 } else { t0 };
        let next_t1 = next_t0 + dt;

        if keep {
            state.prev_prev_inv = state.prev_inv;
            state.prev_inv = inv_stored;
        }
        Adapted {
            keep,
            next_t0,
            next_t1,
            err,
        }
    }
}

/// diffrax `ConstantStepSize` state: `(steps_completed, num_steps, t0, t1)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ConstantState {
    steps_completed: u64,
    num_steps: u64,
    t0: f64,
    t1: f64,
}

/// `nextafter(x, +inf)` with diffrax's flush of zero to the smallest normal.
pub(crate) fn next_up(x: f64) -> f64 {
    if x == 0.0 {
        f64::MIN_POSITIVE
    } else {
        x.next_up()
    }
}

/// `nextafter(x, -inf)` with diffrax's flush of zero to minus the smallest normal.
pub(crate) fn next_down(x: f64) -> f64 {
    if x == 0.0 {
        -f64::MIN_POSITIVE
    } else {
        x.next_down()
    }
}

impl ConstantState {
    /// Returns the state and the first proposed step end `t0 + dt0` (not yet clipped to `t1`).
    pub(crate) fn new(t0: f64, t1: f64, dt0: f64) -> (Self, f64) {
        let n = ((t1 - t0) / next_up(dt0)).ceil();
        let num_steps = if n > 0.0 { n as u64 } else { 0 };
        (
            Self {
                steps_completed: 1,
                num_steps,
                t0,
                t1,
            },
            t0 + dt0,
        )
    }

    /// Always accepts; returns the next step end (before end clipping).
    pub(crate) fn adapt(&mut self) -> f64 {
        self.steps_completed += 1;
        if self.steps_completed == self.num_steps {
            self.t1
        } else {
            self.t0 + (self.t1 - self.t0) * (self.steps_completed as f64 / self.num_steps as f64)
        }
    }
}

/// `t1` lowered by 100 floats: steps that end above it are rounded to `t1`.
pub(crate) fn clip_floor(t1: f64) -> f64 {
    let mut x = t1;
    for _ in 0..100 {
        x = next_down(x);
    }
    x
}

/// diffrax `_clip_to_end`: a step proposed past `t1 - 100 ulp` ends at `t1` if it was kept; a
/// rejected one is only halved towards `t1`, so a rejected step is never clipped to a tiny interval.
pub(crate) fn clip_to_end(tprev: f64, tnext: f64, t1: f64, floor: f64, keep: bool) -> f64 {
    if tnext > floor {
        if keep { t1 } else { tprev + 0.5 * (t1 - tprev) }
    } else {
        tnext
    }
}

/// diffrax `ClipStepSizeController`'s jump handling over a sorted `jump_ts` (`clip.py`).
pub(crate) struct JumpClip<'a> {
    ts: &'a [f64],
}

impl<'a> JumpClip<'a> {
    /// Wrap a sorted (non-decreasing) list of jump times.
    pub(crate) fn new(ts: &'a [f64]) -> Self {
        Self { ts }
    }

    /// `ts` contains `x` (`==`, as `jnp.any(x == ts)`).
    fn contains(&self, x: f64) -> bool {
        let i = self.ts.partition_point(|&j| j < x);
        i < self.ts.len() && self.ts[i] == x
    }

    /// `prev_float` of the first jump strictly after `t`, or `+inf` if none.
    fn clip_before_next(&self, t: f64) -> f64 {
        let i = self.ts.partition_point(|&j| j <= t);
        match self.ts.get(i) {
            Some(&j) => next_down(j),
            None => f64::INFINITY,
        }
    }

    /// `init`: the first proposed step end, clipped before the first jump after `t0`.
    pub(crate) fn init(&self, t0: f64, proposed: f64) -> f64 {
        proposed.min(self.clip_before_next(t0))
    }

    /// `adapt_step_size`, jump branch: returns `(next_t0, next_t1, made_jump)`.
    pub(crate) fn adapt(&self, next_t0: f64, next_t1: f64) -> (f64, f64, bool) {
        let na = next_up(next_t0);
        let mj1 = self.contains(na);
        let mj2 = self.contains(next_t0);
        let mut t0n = next_t0;
        if mj1 {
            t0n = next_up(na);
        }
        // diffrax applies the `mj2` bump after the `mj1` one.
        if mj2 {
            t0n = na;
        }
        let t1n = next_t1.max(next_up(t0n));
        let t1n = t1n.min(self.clip_before_next(t0n));
        (t0n, t1n, mj1 || mj2)
    }
}
