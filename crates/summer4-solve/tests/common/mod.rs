//! Helpers shared by the integration tests.

#![allow(dead_code)]

use summer4_solve::testing::TestSystem;
use summer4_solve::*;

/// `n` points from `a` to `b` inclusive.
pub fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
        .collect()
}

/// Deterministic cotangent weights for the saved states.
pub fn weights(n_save: usize, dim: usize) -> Vec<f64> {
    (0..n_save * dim)
        .map(|f| {
            let (i, j) = (f / dim, f % dim);
            1.0 + 0.01 * i as f64 + 0.1 * j as f64
        })
        .collect()
}

/// `sum(w * ys)` of a successful solve.
pub fn loss<S: TestSystem>(sys: &S, y0: &[f64], spec: &SolveSpec, w: &[f64]) -> f64 {
    let sol = solve(sys, &mut (), y0, spec);
    assert_eq!(sol.status, Status::Success);
    sol.ys.iter().zip(w).map(|(a, b)| a * b).sum()
}

/// Compare `adjoint` to central differences of `sum(w * ys)`.
///
/// `eps_rel` is the relative perturbation. The check per component is
/// `|adj - fd| <= tol * (|fd| + 1e-3 * gmax)` with `gmax` the largest gradient component, so
/// near-zero components are compared on the scale of the vector.
pub fn check_adjoint<S: TestSystem>(sys: &S, y0: &[f64], spec: &SolveSpec, eps_rel: f64, tol: f64) {
    let n = y0.len();
    let w = weights(spec.save_ts.len(), n);
    let (sol, tape) = solve_with_tape(sys, &mut (), y0, spec);
    assert_eq!(sol.status, Status::Success);
    let (y0_bar, p_bar) = adjoint(sys, &mut (), &tape, spec, &w);
    let p = sys.params();
    let mut fd_y0 = vec![0.0; n];
    for m in 0..n {
        let e = eps_rel * y0[m].abs().max(1.0);
        let (mut a, mut b) = (y0.to_vec(), y0.to_vec());
        a[m] += e;
        b[m] -= e;
        fd_y0[m] = (loss(sys, &a, spec, &w) - loss(sys, &b, spec, &w)) / (2.0 * e);
    }
    let mut fd_p = vec![0.0; p.len()];
    for m in 0..p.len() {
        let e = eps_rel * p[m].abs().max(1e-3);
        let (mut a, mut b) = (p.clone(), p.clone());
        a[m] += e;
        b[m] -= e;
        fd_p[m] = (loss(&sys.with_params(&a), y0, spec, &w)
            - loss(&sys.with_params(&b), y0, spec, &w))
            / (2.0 * e);
    }
    let gmax = fd_y0
        .iter()
        .chain(&fd_p)
        .fold(0.0f64, |m, v| m.max(v.abs()));
    for (name, adj, fd) in [("y0", &y0_bar, &fd_y0), ("p", &p_bar, &fd_p)] {
        assert_eq!(adj.len(), fd.len());
        for m in 0..fd.len() {
            let err = (adj[m] - fd[m]).abs();
            assert!(
                err <= tol * (fd[m].abs() + 1e-3 * gmax),
                "{name}[{m}]: adjoint {} vs fd {} (err {err:e})",
                adj[m],
                fd[m]
            );
        }
    }
}
