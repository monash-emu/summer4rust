//! Reference (pre-performance-track) solver kernels. Moved verbatim from the original adjoint,
//! step and dense-output loops. Selected by [`crate::SolverKernels::reference`], and whenever
//! `SolverKernels::vector_loops` is off.

use crate::solve::{Bufs, SaveRec, Tape};
use crate::spec::{Method, SolveSpec};
use crate::system::{OdeSystem, OdeVjp};
use crate::tsit5::{A, B_ERR, C, STAGES, dense_weights};

/// One Tsit5 attempt from `(t0, y)` to `t1` (pre-B4 m-outer loops). Exact.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tsit5_step_reference<S: OdeSystem>(
    sys: &S,
    ws: &mut S::Workspace,
    b: &mut Bufs,
    t0: f64,
    t1: f64,
    y: &[f64],
    eval_first: bool,
    want_err: bool,
    evals: &mut usize,
) {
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
        for m in 0..n {
            let mut acc = A[i][0] * b.k[m];
            for j in 1..i {
                acc += A[i][j] * b.k[j * n + m];
            }
            target[m] = y[m] + acc;
        }
        sys.rhs(ws, ti, target, &mut b.fnew);
        *evals += 1;
        for m in 0..n {
            b.k[i * n + m] = b.fnew[m] * h;
        }
    }
    if want_err {
        for m in 0..n {
            let mut acc = B_ERR[0] * b.k[m];
            for (i, w) in B_ERR.iter().enumerate().skip(1) {
                acc += w * b.k[i * n + m];
            }
            // `_integrate.py`: NaN error estimates become inf.
            b.yerr[m] = if acc.is_nan() { f64::INFINITY } else { acc };
        }
    }
}

/// Tsit5 dense output for one save row (pre-B4 m-outer loop). Exact.
pub(crate) fn dense_row_reference(row: &mut [f64], y: &[f64], k: &[f64], theta: f64, n: usize) {
    let w = dense_weights(theta);
    for m in 0..n {
        let mut acc = w[0] * k[m];
        for (i, wi) in w.iter().enumerate().skip(1) {
            acc += wi * k[i * n + m];
        }
        row[m] = y[m] + acc;
    }
}

/// Today's discrete adjoint (every stage recomputed, [`OdeVjp::rhs_vjp`] per stage).
pub(crate) fn adjoint_reference<S: OdeVjp>(
    sys: &S,
    ws: &mut S::Workspace,
    tape: &Tape,
    spec: &SolveSpec,
    ys_bar: &[f64],
    y_final_bar: Option<&[f64]>,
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
    let stages = if spec.method == Method::Tsit5 {
        STAGES
    } else {
        0
    };
    let mut k = vec![0.0; stages * n];
    let mut ystage = vec![0.0; stages * n]; // stage states Y_1..Y_6 (row 0 unused: it is y_n)
    let mut kbar = vec![0.0; stages * n];
    let mut gn = vec![0.0; n]; // cotangent of y_n
    let mut ybar_i = vec![0.0; n]; // cotangent of the stage state being processed
    let mut v = vec![0.0; n];
    let mut f = vec![0.0; n];

    // Walk saves backwards alongside the steps.
    let mut si = tape.saves.len();
    for s in (0..steps).rev() {
        let t0 = tape.ts[s];
        let t1 = tape.t_ends[s];
        let h = t1 - t0;
        let y = &tape.y_starts[s * n..(s + 1) * n];
        gn.fill(0.0);

        match spec.method {
            Method::Tsit5 => {
                // Recompute the stages.
                sys.rhs(ws, t0, y, &mut f);
                for m in 0..n {
                    k[m] = f[m] * h;
                }
                for i in 1..STAGES {
                    let ti = if C[i] == 1.0 { t1 } else { t0 + C[i] * h };
                    for m in 0..n {
                        let mut acc = A[i][0] * k[m];
                        for j in 1..i {
                            acc += A[i][j] * k[j * n + m];
                        }
                        ystage[i * n + m] = y[m] + acc;
                    }
                    sys.rhs(ws, ti, &ystage[i * n..(i + 1) * n], &mut f);
                    for m in 0..n {
                        k[i * n + m] = f[m] * h;
                    }
                }
                kbar.fill(0.0);
                // Saves interpolated in this step: y(theta) = y_n + sum_i b_i(theta) k_i.
                while si > 0 {
                    match tape.saves[si - 1] {
                        SaveRec::InStep { step, theta } if step == s => {
                            let w = dense_weights(theta);
                            let row = &ys_bar[(si - 1) * n..si * n];
                            for m in 0..n {
                                gn[m] += row[m];
                                for (i, wi) in w.iter().enumerate() {
                                    kbar[i * n + m] += wi * row[m];
                                }
                            }
                            si -= 1;
                        }
                        SaveRec::InStep { .. } => break,
                        _ => si -= 1, // unreached or initial: nothing in a step
                    }
                }
                // Stages in reverse. Y_6 is y_{n+1}, so it starts with the incoming cotangent g.
                for i in (1..STAGES).rev() {
                    if i == STAGES - 1 {
                        ybar_i.copy_from_slice(&g);
                    } else {
                        ybar_i.fill(0.0);
                    }
                    let ti = if C[i] == 1.0 { t1 } else { t0 + C[i] * h };
                    for m in 0..n {
                        v[m] = h * kbar[i * n + m];
                    }
                    sys.rhs_vjp(
                        ws,
                        ti,
                        &ystage[i * n..(i + 1) * n],
                        &v,
                        &mut ybar_i,
                        &mut p_bar,
                    );
                    // Y_i = y_n + sum_{j<i} a_ij k_j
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
                // Stage 0: k_0 = h f(t0, y_n).
                for m in 0..n {
                    v[m] = h * kbar[m];
                }
                sys.rhs_vjp(ws, t0, y, &v, &mut gn, &mut p_bar);
            }
            Method::Euler => {
                // Saves: y(theta) = y_n + theta (y_{n+1} - y_n).
                while si > 0 {
                    match tape.saves[si - 1] {
                        SaveRec::InStep { step, theta } if step == s => {
                            let row = &ys_bar[(si - 1) * n..si * n];
                            for m in 0..n {
                                gn[m] += row[m] - theta * row[m];
                                g[m] += theta * row[m];
                            }
                            si -= 1;
                        }
                        SaveRec::InStep { .. } => break,
                        _ => si -= 1,
                    }
                }
                // y_{n+1} = y_n + h f(t0, y_n)
                for m in 0..n {
                    gn[m] += g[m];
                    v[m] = h * g[m];
                }
                sys.rhs_vjp(ws, t0, y, &v, &mut gn, &mut p_bar);
            }
        }
        g.copy_from_slice(&gn);
    }
    for m in 0..n {
        g[m] += y0_extra[m];
    }
    (g, p_bar)
}
