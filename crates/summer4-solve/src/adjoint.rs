//! Discrete adjoint over a recorded step sequence.
//!
//! diffrax puts `stop_gradient` on the step-size factor and discards rejected attempts, so
//! `jax.grad` through `diffeqsolve` is the exact gradient of the map "run the method on the
//! realised accepted steps". We reproduce it by replaying the accepted steps in reverse.
//!
//! The default adjoint (Tsit5, [`crate::SolverKernels::reuse_stages`]) evaluates each stage once
//! into its own workspace and reverses it in place with [`crate::OdeVjp::rhs_vjp_after_rhs`],
//! reusing the next step's first-stage evaluation for a step's last stage when both are the same
//! point (FSAL; not after a jump). The reference adjoint recomputes every stage and calls
//! [`crate::OdeVjp::rhs_vjp`]. The error estimate carries no gradient.

use crate::reference;
use crate::solve::{SaveRec, Tape};
use crate::spec::{Method, SolveSpec, SolverKernels};
use crate::system::OdeVjp;
use crate::tsit5::{A, C, STAGES, dense_weights};

/// Discrete adjoint: given cotangents `ys_bar` of the saved states (`n_save x dim`, row-major),
/// return `(y0_bar, p_bar)`. Saves that were never reached contribute nothing.
///
/// `tape` must come from [`crate::solve_with_tape`] with the same `sys` (same parameters) and
/// `spec`.
///
/// # Panics
/// If `ys_bar` or `tape` do not match `spec` and `sys.dim()`.
pub fn adjoint<S: OdeVjp>(
    sys: &S,
    ws: &mut S::Workspace,
    tape: &Tape,
    spec: &SolveSpec,
    ys_bar: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    adjoint_with_final(sys, ws, tape, spec, ys_bar, None)
}

/// [`adjoint`] with an extra cotangent `y_final_bar` on the solver's final state
/// ([`crate::Solution::y_final`]), for losses that also use the end state.
///
/// # Panics
/// As [`adjoint`], and if `y_final_bar` is not `sys.dim()` long.
pub fn adjoint_with_final<S: OdeVjp>(
    sys: &S,
    ws: &mut S::Workspace,
    tape: &Tape,
    spec: &SolveSpec,
    ys_bar: &[f64],
    y_final_bar: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    adjoint_with_kernels(
        sys,
        ws,
        tape,
        spec,
        ys_bar,
        y_final_bar,
        SolverKernels::default(),
    )
}

/// [`adjoint_with_final`] with explicit kernels. With `kernels.reuse_stages` and Tsit5 the
/// adjoint makes its own `STAGES` workspaces with [`crate::OdeSystem::workspace`] and leaves `ws`
/// untouched; otherwise it uses `ws` exactly as before.
///
/// Exact: same operations in the same order as the reference adjoint.
pub fn adjoint_with_kernels<S: OdeVjp>(
    sys: &S,
    ws: &mut S::Workspace,
    tape: &Tape,
    spec: &SolveSpec,
    ys_bar: &[f64],
    y_final_bar: Option<&[f64]>,
    kernels: SolverKernels,
) -> (Vec<f64>, Vec<f64>) {
    if !kernels.reuse_stages || spec.method == Method::Euler {
        return reference::adjoint_reference(sys, ws, tape, spec, ys_bar, y_final_bar);
    }
    adjoint_reuse(sys, tape, spec, ys_bar, y_final_bar, kernels)
}

/// Tsit5 adjoint that evaluates each stage once and reverses with [`OdeVjp::rhs_vjp_after_rhs`].
fn adjoint_reuse<S: OdeVjp>(
    sys: &S,
    tape: &Tape,
    spec: &SolveSpec,
    ys_bar: &[f64],
    y_final_bar: Option<&[f64]>,
    kernels: SolverKernels,
) -> (Vec<f64>, Vec<f64>) {
    let n = sys.dim();
    assert_eq!(tape.dim, n, "tape was recorded for a different dimension");
    assert_eq!(
        tape.saves.len(),
        spec.save_ts.len(),
        "tape/spec save mismatch"
    );
    assert_eq!(
        ys_bar.len(),
        spec.save_ts.len() * n,
        "ys_bar must be n_save x dim"
    );
    let mut p_bar = vec![0.0; sys.n_params()];
    // g: cotangent of the state at the end of the step being processed.
    let mut g = vec![0.0; n];
    if let Some(fb) = y_final_bar {
        assert_eq!(fb.len(), n);
        g.copy_from_slice(fb);
    }

    // Saves that never saw a step (t0 == t1): they are y0.
    let mut y0_extra = vec![0.0; n];
    for (i, rec) in tape.saves.iter().enumerate() {
        if *rec == SaveRec::Initial {
            for m in 0..n {
                y0_extra[m] += ys_bar[i * n + m];
            }
        }
    }

    let steps = tape.accepted_steps();
    let last = STAGES - 1; // 6: the stage evaluated at (t1, y1)
    // One workspace per stage; made only when there is a step to replay.
    let mut sws: Vec<S::Workspace> = if steps == 0 {
        Vec::new()
    } else {
        (0..STAGES).map(|_| sys.workspace()).collect()
    };
    let mut k = vec![0.0; STAGES * n];
    let mut ystage = vec![0.0; STAGES * n]; // row 0 unused (it is y_n)
    let mut kbar = vec![0.0; STAGES * n];
    let mut gn = vec![0.0; n];
    let mut ybar_i = vec![0.0; n];
    let mut v = vec![0.0; n];
    let mut f = vec![0.0; n]; // rhs output of stages 1..=6
    let mut f0 = vec![0.0; n]; // this step's stage-0 f
    let mut f_next0 = vec![0.0; n]; // the step after's stage-0 f (valid when s + 1 < steps)
    let mut si = tape.saves.len();
    for s in (0..steps).rev() {
        let t0 = tape.ts[s];
        let t1 = tape.t_ends[s];
        let h = t1 - t0;
        let y = &tape.y_starts[s * n..(s + 1) * n];
        gn.fill(0.0);
        let have_next = s + 1 < steps;
        if have_next {
            // sws[0] holds step s+1's stage-0 forward, at (ts[s+1], y_starts[s+1]): park it in the
            // last-stage position, where it may be reused below.
            sws.swap(0, last);
        }
        // Stage 0.
        sys.rhs(&mut sws[0], t0, y, &mut f0);
        for m in 0..n {
            k[m] = f0[m] * h;
        }
        // Stages 1..=6.
        for i in 1..STAGES {
            let ti = if C[i] == 1.0 { t1 } else { t0 + C[i] * h };
            stage_state(
                &mut ystage[i * n..(i + 1) * n],
                y,
                &k,
                i,
                n,
                kernels.vector_loops,
            );
            let yi = &ystage[i * n..(i + 1) * n];
            let reuse = i == last
                && have_next
                && tape.ts[s + 1].to_bits() == ti.to_bits()
                && bits_eq(yi, &tape.y_starts[(s + 1) * n..(s + 2) * n]);
            let fi: &[f64] = if reuse {
                &f_next0
            } else {
                sys.rhs(&mut sws[i], ti, yi, &mut f);
                &f
            };
            for m in 0..n {
                k[i * n + m] = fi[m] * h;
            }
        }
        kbar.fill(0.0);
        // Saves interpolated in this step.
        while si > 0 {
            match tape.saves[si - 1] {
                SaveRec::InStep { step, theta } if step == s => {
                    let w = dense_weights(theta);
                    let row = &ys_bar[(si - 1) * n..si * n];
                    if kernels.vector_loops {
                        for (g, &r) in gn.iter_mut().zip(row) {
                            *g += r;
                        }
                        for (i, &wi) in w.iter().enumerate() {
                            for (kb, &r) in kbar[i * n..(i + 1) * n].iter_mut().zip(row) {
                                *kb += wi * r;
                            }
                        }
                    } else {
                        for m in 0..n {
                            gn[m] += row[m];
                            for (i, wi) in w.iter().enumerate() {
                                kbar[i * n + m] += wi * row[m];
                            }
                        }
                    }
                    si -= 1;
                }
                SaveRec::InStep { .. } => break,
                _ => si -= 1,
            }
        }
        // Stages in reverse, exactly today's order and arithmetic, with rhs_vjp replaced.
        for i in (1..STAGES).rev() {
            if i == last {
                ybar_i.copy_from_slice(&g);
            } else {
                ybar_i.fill(0.0);
            }
            let ti = if C[i] == 1.0 { t1 } else { t0 + C[i] * h };
            for m in 0..n {
                v[m] = h * kbar[i * n + m];
            }
            sys.rhs_vjp_after_rhs(
                &mut sws[i],
                ti,
                &ystage[i * n..(i + 1) * n],
                &v,
                &mut ybar_i,
                &mut p_bar,
            );
            for m in 0..n {
                gn[m] += ybar_i[m];
            }
            for j in 0..i {
                let a = A[i][j];
                for m in 0..n {
                    kbar[j * n + m] += a * ybar_i[m];
                }
            }
        }
        for m in 0..n {
            v[m] = h * kbar[m];
        }
        sys.rhs_vjp_after_rhs(&mut sws[0], t0, y, &v, &mut gn, &mut p_bar);
        // This step's stage 0 is the candidate for the previous step's last stage.
        std::mem::swap(&mut f_next0, &mut f0);
        g.copy_from_slice(&gn);
    }
    for m in 0..n {
        g[m] += y0_extra[m];
    }
    (g, p_bar)
}

/// `out = y + sum_{j<i} A[i][j] k_j`, per component in the order `A[i][0] k_0`, then `j = 1..i-1`.
///
/// With `vector == false` this is the reference m-outer loop; with `vector == true` the same
/// operations run as j-outer, m-inner axpy loops. Exact.
fn stage_state(out: &mut [f64], y: &[f64], k: &[f64], i: usize, n: usize, vector: bool) {
    if !vector {
        for m in 0..n {
            let mut acc = A[i][0] * k[m];
            for j in 1..i {
                acc += A[i][j] * k[j * n + m];
            }
            out[m] = y[m] + acc;
        }
        return;
    }
    let a0 = A[i][0];
    for (o, &kv) in out.iter_mut().zip(&k[..n]) {
        *o = a0 * kv;
    }
    for j in 1..i {
        let a = A[i][j];
        for (o, &kv) in out.iter_mut().zip(&k[j * n..(j + 1) * n]) {
            *o += a * kv;
        }
    }
    for (o, &yv) in out.iter_mut().zip(y) {
        // Operand order is `y + acc` (spec §6.2); do not rewrite as `+=`.
        #[allow(clippy::assign_op_pattern)]
        {
            *o = yv + *o;
        }
    }
}

/// Bitwise equality of two equal-length slices.
fn bits_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
