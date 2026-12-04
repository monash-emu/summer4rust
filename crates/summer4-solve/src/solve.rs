//! The forward solve: diffrax's `_integrate.loop` specialised to ODEs with `SaveAt(ts=...)`.

use crate::controller::{ConstantState, JumpClip, PidState, clip_floor, clip_to_end};
use crate::reference::{dense_row_reference, tsit5_step_reference};
use crate::spec::{Method, Solution, SolveSpec, SolverKernels, Stats, Status, StepControl};
use crate::system::OdeSystem;
use crate::tsit5::{A, B_ERR, C, STAGES, dense_weights};

/// Where a requested save landed, recorded for the adjoint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SaveRec {
    /// Never reached (`max_steps`).
    Unreached,
    /// Saved from the initial state (`t0 == t1`).
    Initial,
    /// Interpolated inside accepted step `step` at `theta = (t - t0) / (t1 - t0)`.
    InStep { step: usize, theta: f64 },
}

/// The record of a forward solve that the discrete adjoint replays: the accepted step times, the
/// state at the start of every accepted step, and which step each save was interpolated in.
///
/// Rejected steps are not recorded: diffrax stops gradients through the step-size controller and
/// discards rejected attempts, so only the accepted sequence matters for the gradient.
#[derive(Clone, Debug, Default)]
pub struct Tape {
    pub(crate) dim: usize,
    /// `[t0, start of step 1, start of step 2, ...]`: the start of the next step after every
    /// accepted step (equal to the previous end except after a jump, where it is `next_float(J)`).
    pub(crate) ts: Vec<f64>,
    /// The end of each accepted step; step `s` integrates `[ts[s], t_ends[s]]`.
    pub(crate) t_ends: Vec<f64>,
    /// `y` at the start of each accepted step, row-major `accepted x dim`.
    pub(crate) y_starts: Vec<f64>,
    pub(crate) saves: Vec<SaveRec>,
}

impl Tape {
    /// Number of accepted steps recorded.
    pub fn accepted_steps(&self) -> usize {
        self.ts.len().saturating_sub(1)
    }

    /// Step boundaries: `t0`, then the start of the next step after every accepted step
    /// (diffrax's `SaveAt(steps=True)`). It equals the step end except after a jump, where it is
    /// `next_float(J)`; the last entry is `t1`.
    pub fn step_times(&self) -> &[f64] {
        &self.ts
    }

    /// The end of each accepted step (`accepted_steps()` entries). Step `s` integrates
    /// `[step_times()[s], step_ends()[s]]`.
    pub fn step_ends(&self) -> &[f64] {
        &self.t_ends
    }
}

/// Preallocated scratch for the step loop (`pub(crate)` so the reference step can fill it).
pub(crate) struct Bufs {
    pub(crate) n: usize,
    /// Stage increments `k_i = h f_i`, `STAGES x n`.
    pub(crate) k: Vec<f64>,
    /// Intermediate stage state.
    pub(crate) ytmp: Vec<f64>,
    /// Candidate `y1`.
    pub(crate) ycand: Vec<f64>,
    /// Error estimate.
    pub(crate) yerr: Vec<f64>,
    /// `f(t0, y0)` for the next step (FSAL), and the freshly computed `f` of the last stage.
    pub(crate) f0: Vec<f64>,
    pub(crate) fnew: Vec<f64>,
}

impl Bufs {
    fn new(n: usize, method: Method) -> Self {
        let stages = if method == Method::Tsit5 { STAGES } else { 0 };
        Self {
            n,
            k: vec![0.0; stages * n],
            ytmp: vec![0.0; n],
            ycand: vec![0.0; n],
            yerr: vec![0.0; n],
            f0: vec![0.0; n],
            fnew: vec![0.0; n],
        }
    }
}

#[allow(clippy::too_many_arguments)]
/// One Tsit5 attempt from `(t0, y)` to `t1`; fills `k`, `ycand`, `fnew` and (if `want_err`) `yerr`.
///
/// With `vector == false` this is the reference m-outer loops; with `vector == true` the same
/// operations run as j-outer, m-inner axpy loops (exact; spec perf-phase-b.md section 6).
fn tsit5_step<S: OdeSystem>(
    sys: &S,
    ws: &mut S::Workspace,
    b: &mut Bufs,
    t0: f64,
    t1: f64,
    y: &[f64],
    eval_first: bool,
    want_err: bool,
    evals: &mut usize,
    vector: bool,
) {
    if !vector {
        tsit5_step_reference(sys, ws, b, t0, t1, y, eval_first, want_err, evals);
        return;
    }
    let n = b.n;
    let h = t1 - t0;
    if eval_first {
        sys.rhs(ws, t0, y, &mut b.f0);
        *evals += 1;
    }
    for m in 0..n {
        b.k[m] = b.f0[m] * h;
    }
    for i in 1..STAGES {
        // diffrax: `jnp.where(c_i == 1, t1, t0 + c_i * dt)`.
        let ti = if C[i] == 1.0 { t1 } else { t0 + C[i] * h };
        let target = if i == STAGES - 1 {
            &mut b.ycand
        } else {
            &mut b.ytmp
        };
        // out = y + sum_{j<i} A[i][j] k_j, per component in the reference order.
        let a0 = A[i][0];
        for (o, &kv) in target.iter_mut().zip(&b.k[..n]) {
            *o = a0 * kv;
        }
        for j in 1..i {
            let a = A[i][j];
            for (o, &kv) in target.iter_mut().zip(&b.k[j * n..(j + 1) * n]) {
                *o += a * kv;
            }
        }
        for (o, &yv) in target.iter_mut().zip(y) {
            // Operand order is `y + acc` (spec §6.2); do not rewrite as `+=`.
            #[allow(clippy::assign_op_pattern)]
            {
                *o = yv + *o;
            }
        }
        sys.rhs(ws, ti, target, &mut b.fnew);
        *evals += 1;
        for m in 0..n {
            b.k[i * n + m] = b.fnew[m] * h;
        }
    }
    if want_err {
        for (e, &kv) in b.yerr.iter_mut().zip(&b.k[..n]) {
            *e = B_ERR[0] * kv;
        }
        for i in 1..STAGES {
            let w = B_ERR[i];
            for (e, &kv) in b.yerr.iter_mut().zip(&b.k[i * n..(i + 1) * n]) {
                *e += w * kv;
            }
        }
        for e in b.yerr.iter_mut() {
            if e.is_nan() {
                *e = f64::INFINITY;
            }
        }
    }
}

/// One explicit Euler attempt.
fn euler_step<S: OdeSystem>(
    sys: &S,
    ws: &mut S::Workspace,
    b: &mut Bufs,
    t0: f64,
    t1: f64,
    y: &[f64],
    evals: &mut usize,
) {
    let h = t1 - t0;
    sys.rhs(ws, t0, y, &mut b.fnew);
    *evals += 1;
    for m in 0..b.n {
        b.ycand[m] = y[m] + b.fnew[m] * h;
    }
}

fn invalid(spec: &SolveSpec, dim: usize, why: &'static str) -> Solution {
    Solution {
        ts: vec![f64::INFINITY; spec.save_ts.len()],
        ys: vec![f64::INFINITY; spec.save_ts.len() * dim],
        dim,
        stats: Stats::default(),
        status: Status::InvalidSpec(why),
        t_final: spec.t0,
        y_final: vec![f64::INFINITY; dim],
    }
}

fn validate(spec: &SolveSpec, n: usize, y0: &[f64]) -> Result<(), &'static str> {
    if y0.len() != n {
        return Err("y0.len() != sys.dim()");
    }
    if !(spec.t0.is_finite() && spec.t1.is_finite()) || spec.t1 < spec.t0 {
        return Err("need finite t0 <= t1 (forward integration only)");
    }
    if !(spec.dt0.is_finite() && spec.dt0 > 0.0) {
        return Err("dt0 must be finite and positive");
    }
    if spec.method == Method::Euler && matches!(spec.control, StepControl::Pid(_)) {
        return Err("Euler has no error estimate: use StepControl::Constant");
    }
    let mut prev_jump = f64::NEG_INFINITY;
    for &j in &spec.jump_ts {
        if !j.is_finite() || j < prev_jump {
            return Err("jump_ts must be finite and non-decreasing");
        }
        prev_jump = j;
    }
    if !spec.jump_ts.is_empty() && !matches!(spec.control, StepControl::Pid(_)) {
        return Err("jump_ts needs an adaptive (PID) controller");
    }
    let mut prev = spec.t0;
    for &t in &spec.save_ts {
        if !(t >= prev && t <= spec.t1) {
            return Err("save_ts must be non-decreasing and lie within [t0, t1]");
        }
        prev = t;
    }
    Ok(())
}

pub(crate) fn solve_impl<S: OdeSystem>(
    sys: &S,
    ws: &mut S::Workspace,
    y0: &[f64],
    spec: &SolveSpec,
    mut tape: Option<&mut Tape>,
    kernels: SolverKernels,
) -> Solution {
    let n = sys.dim();
    if let Err(why) = validate(spec, n, y0) {
        return invalid(spec, n, why);
    }
    let n_save = spec.save_ts.len();
    let mut out_ts = vec![f64::INFINITY; n_save];
    let mut out_ys = vec![f64::INFINITY; n_save * n];
    let mut stats = Stats::default();
    let mut y = y0.to_vec();
    let mut b = Bufs::new(n, spec.method);

    if let Some(tp) = tape.as_deref_mut() {
        tp.dim = n;
        tp.ts.clear();
        tp.ts.push(spec.t0);
        tp.t_ends.clear();
        tp.y_starts.clear();
        tp.saves.clear();
        tp.saves.resize(n_save, SaveRec::Unreached);
    }

    // diffrax: if t0 == t1 the loop is skipped and every save holds y0.
    if spec.t0 == spec.t1 {
        for i in 0..n_save {
            out_ts[i] = spec.save_ts[i];
            out_ys[i * n..(i + 1) * n].copy_from_slice(y0);
        }
        if let Some(tp) = tape.as_deref_mut() {
            tp.saves.fill(SaveRec::Initial);
        }
        return Solution {
            ts: out_ts,
            ys: out_ys,
            dim: n,
            stats,
            status: Status::Success,
            t_final: spec.t0,
            y_final: y,
        };
    }

    let t_end = spec.t1;
    let floor = clip_floor(t_end);
    let mut pid_state = PidState::new();
    let (mut const_state, mut tnext) = match &spec.control {
        StepControl::Pid(pid) => (None, pid.initial_t1(spec.t0, spec.dt0, t_end)),
        StepControl::Constant => {
            let (st, first) = ConstantState::new(spec.t0, t_end, spec.dt0);
            (Some(st), first)
        }
    };
    let clip = JumpClip::new(&spec.jump_ts);
    let has_jumps = !spec.jump_ts.is_empty();
    if has_jumps {
        tnext = clip.init(spec.t0, tnext);
    }
    tnext = tnext.min(t_end);
    let mut tprev = spec.t0;
    let mut first = true;
    let mut made_jump = false;
    let mut save_idx = 0usize;
    let mut steps = 0usize;
    let adaptive = matches!(spec.control, StepControl::Pid(_));

    while tprev < t_end && steps < spec.max_steps {
        match spec.method {
            Method::Tsit5 => tsit5_step(
                sys,
                ws,
                &mut b,
                tprev,
                tnext,
                &y,
                first || made_jump,
                adaptive,
                &mut stats.rhs_evals,
                kernels.vector_loops,
            ),
            Method::Euler => euler_step(sys, ws, &mut b, tprev, tnext, &y, &mut stats.rhs_evals),
        }

        let (keep, next_t0, next_t1) = match (&spec.control, const_state.as_mut()) {
            (StepControl::Pid(pid), _) => {
                let a = pid.adapt(&mut pid_state, tprev, tnext, &y, &b.ycand, &b.yerr);
                (a.keep, a.next_t0, a.next_t1)
            }
            (StepControl::Constant, Some(cs)) => (true, tnext, cs.adapt()),
            (StepControl::Constant, None) => unreachable!("constant state is set for Constant"),
        };
        let (next_t0, next_t1, mj) = if has_jumps {
            clip.adapt(next_t0, next_t1)
        } else {
            (next_t0, next_t1, false)
        };
        let new_tprev = next_t0.min(t_end);
        let new_tnext = clip_to_end(new_tprev, next_t1, t_end, floor, keep);
        steps += 1;

        if keep {
            stats.accepted += 1;
            // Saves: every pending time up to this step's end, interpolated on [tprev, tnext].
            while save_idx < n_save && spec.save_ts[save_idx] <= tnext {
                let t = spec.save_ts[save_idx];
                let theta = if tprev == tnext {
                    0.0
                } else {
                    (t - tprev) / (tnext - tprev)
                };
                let row = &mut out_ys[save_idx * n..(save_idx + 1) * n];
                match spec.method {
                    Method::Tsit5 => {
                        if kernels.vector_loops {
                            let w = dense_weights(theta);
                            for (r, &kv) in row.iter_mut().zip(&b.k[..n]) {
                                *r = w[0] * kv;
                            }
                            for i in 1..STAGES {
                                let wi = w[i];
                                for (r, &kv) in row.iter_mut().zip(&b.k[i * n..(i + 1) * n]) {
                                    *r += wi * kv;
                                }
                            }
                            for (r, &yv) in row.iter_mut().zip(&y) {
                                // Operand order is `y + acc` (spec §6.2); do not rewrite as `+=`.
                                #[allow(clippy::assign_op_pattern)]
                                {
                                    *r = yv + *r;
                                }
                            }
                        } else {
                            dense_row_reference(row, &y, &b.k, theta, n);
                        }
                    }
                    Method::Euler => {
                        for m in 0..n {
                            row[m] = y[m] + theta * (b.ycand[m] - y[m]);
                        }
                    }
                }
                out_ts[save_idx] = t;
                if let Some(tp) = tape.as_deref_mut() {
                    tp.saves[save_idx] = SaveRec::InStep {
                        step: stats.accepted - 1,
                        theta,
                    };
                }
                save_idx += 1;
            }
            if let Some(tp) = tape.as_deref_mut() {
                tp.y_starts.extend_from_slice(&y);
                tp.t_ends.push(tnext);
                tp.ts.push(new_tprev);
            }
            y.copy_from_slice(&b.ycand);
            if spec.method == Method::Tsit5 {
                // FSAL: the last stage's f is the next step's first stage.
                std::mem::swap(&mut b.f0, &mut b.fnew);
            }
            first = false;
            made_jump = mj;
            // A jump at or just past t1 ends the solve: nothing restarts after it, so it is not counted.
            if mj && new_tprev < t_end {
                stats.jumps += 1;
            }
        } else {
            stats.rejected += 1;
        }
        tprev = new_tprev;
        tnext = new_tnext;
    }

    let status = if tprev < t_end {
        Status::MaxStepsReached
    } else {
        Status::Success
    };
    Solution {
        ts: out_ts,
        ys: out_ys,
        dim: n,
        stats,
        status,
        t_final: tprev,
        y_final: y,
    }
}

/// Solve `dy/dt = f(t, y)` from `y0`, reproducing diffrax's step sequence, saves and failure
/// behaviour (`throw=False`).
///
/// `ws` is the system's own workspace (see [`OdeSystem::workspace`]). All scratch for the step loop
/// is allocated before the first step; the loop itself does not allocate.
pub fn solve<S: OdeSystem>(
    sys: &S,
    ws: &mut S::Workspace,
    y0: &[f64],
    spec: &SolveSpec,
) -> Solution {
    solve_with_kernels(sys, ws, y0, spec, SolverKernels::default())
}

/// [`solve`] with explicit kernels (`solve` = `solve_with_kernels(.., SolverKernels::default())`).
///
/// Exact: every kernel combination gives the same bits (`vector_loops` interchanges loop nesting
/// only; each component's operation order is unchanged).
pub fn solve_with_kernels<S: OdeSystem>(
    sys: &S,
    ws: &mut S::Workspace,
    y0: &[f64],
    spec: &SolveSpec,
    kernels: SolverKernels,
) -> Solution {
    solve_impl(sys, ws, y0, spec, None, kernels)
}

/// Like [`solve`], also recording the [`Tape`] that [`crate::adjoint`] replays.
///
/// The tape grows by amortised doubling (one reservation for up to 4096 steps up front), so this
/// variant can allocate a few times during a long solve; [`solve`] never does.
pub fn solve_with_tape<S: OdeSystem>(
    sys: &S,
    ws: &mut S::Workspace,
    y0: &[f64],
    spec: &SolveSpec,
) -> (Solution, Tape) {
    solve_with_tape_kernels(sys, ws, y0, spec, SolverKernels::default())
}

/// [`solve_with_tape`] with explicit kernels.
///
/// Exact: every kernel combination gives the same bits.
pub fn solve_with_tape_kernels<S: OdeSystem>(
    sys: &S,
    ws: &mut S::Workspace,
    y0: &[f64],
    spec: &SolveSpec,
    kernels: SolverKernels,
) -> (Solution, Tape) {
    let est = spec.max_steps.min(4096);
    let mut tape = Tape {
        dim: sys.dim(),
        ts: Vec::with_capacity(est + 1),
        t_ends: Vec::with_capacity(est),
        y_starts: Vec::with_capacity(est * sys.dim()),
        saves: Vec::new(),
    };
    let sol = solve_impl(sys, ws, y0, spec, Some(&mut tape), kernels);
    (sol, tape)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{ForcedLinear, forced_jumps};

    /// A save exactly at a jump comes from the step starting at `next_float(J)`, at a tiny
    /// negative `theta` (diffrax `save_ts_impl`; spec `jump-times.md` 2.1 item 5).
    #[test]
    fn save_at_jump_uses_post_jump_step() {
        let mut spec = SolveSpec::new(0.0, 20.0, 0.1, vec![4.0]);
        spec.jump_ts = forced_jumps();
        let (_, tape) = solve_with_tape(&ForcedLinear { k: 0.5 }, &mut (), &[0.0], &spec);
        match tape.saves[0] {
            SaveRec::InStep { step, theta } => {
                assert_eq!(tape.ts[step], 4.0f64.next_up());
                // theta = -ulp(4) / h with h about 0.4, so about -2e-15 (the spec's -1e-15 bound
                // assumed a longer step).
                assert!(theta > -1e-14 && theta < 0.0, "theta {theta}");
            }
            other => panic!("unexpected save record {other:?}"),
        }
    }
}
