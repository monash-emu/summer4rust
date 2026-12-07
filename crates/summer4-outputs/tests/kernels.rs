//! Kernel tests (spec §10, card O1): a hand case per kernel, the adjoint identity
//! `<A x, y> = <x, Aᵀ y>` on random `T × D`, the VJP against the transpose built by probing unit
//! vectors, and a central finite difference.

use summer4_expr::{BinaryOp, UnaryOp};
use summer4_outputs::index;
use summer4_outputs::kernels::*;

/// Deterministic pseudo-random numbers in `[-1, 1)`.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.next()).collect()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn nan0(v: &mut [f64]) {
    for x in v {
        if x.is_nan() {
            *x = 0.0;
        }
    }
}

fn close(a: f64, b: f64, rtol: f64, what: &str) {
    let scale = a.abs().max(b.abs()).max(1.0);
    assert!(
        (a - b).abs() <= rtol * scale,
        "{what}: {a} vs {b} (rtol {rtol})"
    );
}

/// Check a linear kernel `A` (forward `fwd`, VJP `vjp` accumulating into its argument).
/// Output entries that are NaN (rolling windows below `min_periods`) count as zero.
fn check_linear(
    name: &str,
    n_in: usize,
    n_out: usize,
    fwd: &dyn Fn(&[f64], &mut [f64]),
    vjp: &dyn Fn(&[f64], &mut [f64]),
) {
    let mut rng = Rng(0x9e3779b97f4a7c15 ^ (n_in as u64 * 31 + n_out as u64));
    let x = rng.vec(n_in);
    let y = rng.vec(n_out);
    let mut ax = vec![0.0; n_out];
    fwd(&x, &mut ax);
    nan0(&mut ax);
    let mut aty = vec![0.0; n_in];
    vjp(&y, &mut aty);
    // adjoint identity
    close(
        dot(&ax, &y),
        dot(&x, &aty),
        1e-12,
        &format!("{name}: adjoint"),
    );
    // accumulation: a non-zero start is kept and added to
    let start = rng.vec(n_in);
    let mut acc = start.clone();
    vjp(&y, &mut acc);
    for i in 0..n_in {
        close(
            acc[i] - start[i],
            aty[i],
            1e-12,
            &format!("{name}: += at {i}"),
        );
    }
    // the transpose built by probing unit vectors
    for i in 0..n_in {
        let mut e = vec![0.0; n_in];
        e[i] = 1.0;
        let mut col = vec![0.0; n_out];
        fwd(&e, &mut col);
        nan0(&mut col);
        close(dot(&col, &y), aty[i], 1e-12, &format!("{name}: probe {i}"));
    }
    // central finite difference of L(x) = <y, A x>
    for i in 0..n_in {
        let h = 1e-6;
        let (mut xp, mut xm) = (x.clone(), x.clone());
        xp[i] += h;
        xm[i] -= h;
        let (mut op, mut om) = (vec![0.0; n_out], vec![0.0; n_out]);
        fwd(&xp, &mut op);
        fwd(&xm, &mut om);
        nan0(&mut op);
        nan0(&mut om);
        let fd = (dot(&op, &y) - dot(&om, &y)) / (2.0 * h);
        assert!(
            (fd - aty[i]).abs() <= 1e-6 * aty[i].abs().max(1.0),
            "{name}: fd {fd} vs vjp {} at {i}",
            aty[i]
        );
    }
}

const TS: [usize; 4] = [1, 2, 7, 61];
const DS: [usize; 2] = [1, 3];

fn grid(rng: &mut Rng, t: usize) -> Vec<f64> {
    // strictly increasing, non-uniform
    let mut v = Vec::with_capacity(t);
    let mut x = 0.0;
    for _ in 0..t {
        v.push(x);
        x += 0.25 + 0.5 * (rng.next() + 1.0);
    }
    v
}

#[test]
fn gather_and_seg_sum_and_totals() {
    for &t in &TS {
        for &d in &DS {
            let idx: Vec<u32> = vec![(d - 1) as u32, 0, 0];
            check_linear(
                "gather_cols",
                t * d,
                t * 3,
                &|x, o| gather_cols_fwd(x, t, d, &idx, o),
                &|v, xb| gather_cols_vjp(v, t, d, &idx, xb),
            );
            let ids: Vec<i32> = (0..d)
                .map(|c| if c % 4 == 3 { -1 } else { (c % 2) as i32 })
                .collect();
            check_linear(
                "seg_sum",
                t * d,
                t * 2,
                &|x, o| seg_sum_fwd(x, t, d, &ids, 2, o),
                &|v, xb| seg_sum_vjp(v, t, d, &ids, 2, xb),
            );
            check_linear(
                "total",
                t * d,
                t,
                &|x, o| total_fwd(x, t, d, o),
                &|v, xb| total_vjp(v, t, d, xb),
            );
            check_linear(
                "mean_cols",
                t * d,
                t,
                &|x, o| mean_cols_fwd(x, t, d, o),
                &|v, xb| mean_cols_vjp(v, t, d, xb),
            );
            let i = t / 2;
            check_linear("row", t * d, d, &|x, o| row_fwd(x, d, i, o), &|v, xb| {
                row_vjp(v, d, i, xb)
            });
        }
    }
}

#[test]
fn seg_sum_hand_case_skips_absent_rows() {
    // 1 time, columns [1, 2, 3, 4], ids [0, 1, -1, 0] -> group 0 = 5, group 1 = 2; the absent
    // column (even if NaN) never reaches a group (N19).
    let x = [1.0, 2.0, f64::NAN, 4.0];
    let mut out = [0.0; 2];
    seg_sum_fwd(&x, 1, 4, &[0, 1, -1, 0], 2, &mut out);
    assert_eq!(out, [5.0, 2.0]);
}

#[test]
fn lerp_matches_hand_and_is_adjoint() {
    for &t in &TS {
        for &d in &DS {
            let mut rng = Rng(7 + t as u64);
            let k = 5;
            let i0: Vec<u32> = (0..k).map(|j| (j * 7 % t) as u32).collect();
            let i1: Vec<u32> = (0..k).map(|j| ((j * 3 + 1) % t) as u32).collect();
            let w0 = rng.vec(k);
            let w1 = rng.vec(k);
            check_linear(
                "lerp",
                t * d,
                k * d,
                &|x, o| lerp_fwd(x, d, &i0, &i1, &w0, &w1, o),
                &|v, xb| lerp_vjp(v, d, &i0, &i1, &w0, &w1, xb),
            );
        }
    }
    // hand: x = [0, 10, 20] at t = [0, 2, 4]; at 1.0 -> 5, at 3.0 -> 15
    let (idx, w) = index::weights_for(&[0.0, 2.0, 4.0], &[1.0, 3.0]).unwrap();
    let (i0, i1): (Vec<u32>, Vec<u32>) = idx.iter().map(|p| (p[0], p[1])).unzip();
    let (w0, w1): (Vec<f64>, Vec<f64>) = w.iter().map(|p| (p[0], p[1])).unzip();
    let mut out = [0.0; 2];
    lerp_fwd(&[0.0, 10.0, 20.0], 1, &i0, &i1, &w0, &w1, &mut out);
    assert_eq!(out, [5.0, 15.0]);
}

fn windows(t: usize) -> Vec<(usize, usize)> {
    let mut w = vec![(0, t - 1)];
    if t > 1 {
        w.push((t / 2, t - 1));
        w.push((0, t / 2));
        w.push((1, t - 1));
        w.push((t / 3, t - 1 - t / 4));
    }
    w
}

#[test]
fn cumsum_and_cum_trapz_windows() {
    for &t in &TS {
        for &d in &DS {
            let mut rng = Rng(11 + t as u64);
            let times = grid(&mut rng, t);
            let dt = index::diff(&times);
            for (i0, i1) in windows(t) {
                if i1 < i0 {
                    continue;
                }
                check_linear(
                    &format!("cumsum[{i0},{i1}] t={t} d={d}"),
                    t * d,
                    t * d,
                    &|x, o| cumsum_fwd(x, t, d, i0, i1, o),
                    &|v, xb| cumsum_vjp(v, d, i0, i1, xb),
                );
                check_linear(
                    &format!("cum_trapz[{i0},{i1}] t={t} d={d}"),
                    t * d,
                    t * d,
                    &|x, o| cum_trapz_fwd(x, t, d, &dt, i0, i1, o),
                    &|v, xb| cum_trapz_vjp(v, t, d, &dt, i0, i1, xb),
                );
            }
        }
    }
}

#[test]
fn cumsum_hand_cases() {
    let x = [1.0, 2.0, 3.0, 4.0];
    let mut o = [0.0; 4];
    cumsum_fwd(&x, 4, 1, 1, 2, &mut o);
    assert_eq!(o, [0.0, 2.0, 5.0, 0.0]);
    cumsum_fwd(&x, 4, 1, 2, 3, &mut o);
    assert_eq!(o, [0.0, 0.0, 3.0, 7.0]);
    cumsum_fwd(&x, 4, 1, 0, 3, &mut o);
    assert_eq!(o, [1.0, 3.0, 6.0, 10.0]);
}

#[test]
fn cum_trapz_hand_case_non_uniform_grid() {
    // port of test_cumulative_integral.py::_hand_trapezoid
    let t = [0.0, 0.5, 2.0, 2.5, 6.0, 10.0];
    let f = [1.0, 3.0, 2.0, 5.0, 4.0, 0.5];
    let dt = index::diff(&t);
    let hand = |i0: usize, i1: usize| {
        let mut out = vec![0.0; 6];
        for i in i0 + 1..=i1 {
            out[i] = out[i - 1] + 0.5 * (f[i - 1] + f[i]) * (t[i] - t[i - 1]);
        }
        out
    };
    for (i0, i1) in [(0, 5), (1, 4), (2, 5)] {
        let mut o = [0.0; 6];
        cum_trapz_fwd(&f, 6, 1, &dt, i0, i1, &mut o);
        let want = hand(i0, i1);
        for k in 0..6 {
            close(o[k], want[k], 1e-12, &format!("window ({i0},{i1}) at {k}"));
        }
    }
    // a single save time integrates to zero
    let mut o = [9.0];
    cum_trapz_fwd(&[3.0], 1, 1, &[], 0, 0, &mut o);
    assert_eq!(o, [0.0]);
}

#[test]
fn midpoint_panels_and_totals() {
    for &t in &TS {
        for &d in &DS {
            let mut rng = Rng(23 + t as u64);
            let times = grid(&mut rng, t);
            let dt = index::diff(&times);
            check_linear(
                "midpoint",
                t * d,
                t * d,
                &|x, o| midpoint_fwd(x, t, d, o),
                &|v, xb| midpoint_vjp(v, t, d, xb),
            );
            if t >= 2 {
                check_linear(
                    "trapz_panels",
                    t * d,
                    (t - 1) * d,
                    &|x, o| trapz_panels_fwd(x, t, d, &dt, o),
                    &|v, xb| trapz_panels_vjp(v, t, d, &dt, xb),
                );
                check_linear(
                    "trapz_total",
                    t * d,
                    d,
                    &|x, o| trapz_total_fwd(x, t, d, &dt, o),
                    &|v, xb| trapz_total_vjp(v, t, d, &dt, xb),
                );
            }
            if t >= 3 && t % 2 == 1 {
                check_linear(
                    "simpson_panels",
                    t * d,
                    (t - 1) / 2 * d,
                    &|x, o| simpson_panels_fwd(x, t, d, 0.3, o),
                    &|v, xb| simpson_panels_vjp(v, t, d, 0.3, xb),
                );
                check_linear(
                    "simpson_total",
                    t * d,
                    d,
                    &|x, o| simpson_total_fwd(x, t, d, 0.3, o),
                    &|v, xb| simpson_total_vjp(v, t, d, 0.3, xb),
                );
            }
        }
    }
    // hand: midpoint of [1, 3, 7, 8] is [1, 2, 5, 7.5] (summer2 convention)
    let mut o = [0.0; 4];
    midpoint_fwd(&[1.0, 3.0, 7.0, 8.0], 4, 1, &mut o);
    assert_eq!(o, [1.0, 2.0, 5.0, 7.5]);
    // hand: t^2 on 5 points, Simpson is exact for quadratics
    let ts = [0.0, 0.25, 0.5, 0.75, 1.0];
    let y: Vec<f64> = ts.iter().map(|t| t * t).collect();
    let mut s = [0.0];
    simpson_total_fwd(&y, 5, 1, 0.25, &mut s);
    close(s[0], 1.0 / 3.0, 1e-14, "simpson t^2");
    let mut p = [0.0; 2];
    simpson_panels_fwd(&y, 5, 1, 0.25, &mut p);
    close(p[0] + p[1], 1.0 / 3.0, 1e-14, "simpson panels");
    let mut tr = [0.0];
    trapz_total_fwd(&y, 5, 1, &[0.25; 4], &mut tr);
    close(tr[0], 0.34375, 1e-14, "trapezoid t^2");
}

#[test]
fn rolling_adjoint_and_hand() {
    for &t in &TS {
        for &d in &DS {
            for (window, center, mp) in [
                (3usize, false, None),
                (4, true, Some(3usize)),
                (5, false, Some(1)),
                (2, true, Some(2)),
            ] {
                let wb = index::window_bounds(t, window, center, mp).unwrap();
                for mean in [true, false] {
                    let scratch = vec![0.0; rolling_scratch_len(t)];
                    check_linear(
                        &format!("rolling w={window} c={center} mean={mean} t={t}"),
                        t * d,
                        t * d,
                        &|x, o| {
                            let mut s = scratch.clone();
                            rolling_fwd(
                                x, t, d, &wb.lo, &wb.hi, &wb.counts, &wb.valid, mean, &mut s, o,
                            )
                        },
                        &|v, xb| {
                            let mut s = scratch.clone();
                            rolling_vjp(
                                v, t, d, &wb.lo, &wb.hi, &wb.counts, &wb.valid, mean, &mut s, xb,
                            )
                        },
                    );
                }
            }
        }
    }
    // port of test_rolling_matches_clipped_window: centered mean of 0..12, window 4, mp 3
    let raw: Vec<f64> = (0..12).map(|i| i as f64).collect();
    let wb = index::window_bounds(12, 4, true, Some(3)).unwrap();
    let mut scratch = vec![0.0; rolling_scratch_len(12)];
    let mut out = vec![0.0; 12];
    rolling_fwd(
        &raw,
        12,
        1,
        &wb.lo,
        &wb.hi,
        &wb.counts,
        &wb.valid,
        true,
        &mut scratch,
        &mut out,
    );
    #[allow(clippy::needless_range_loop)]
    for i in 0..12usize {
        let left = i as i64 - 2;
        let (lo, hi) = (left.max(0), (left + 4).min(12));
        if hi - lo < 3 {
            assert!(out[i].is_nan(), "row {i} should be NaN");
        } else {
            let mean = raw[lo as usize..hi as usize].iter().sum::<f64>() / (hi - lo) as f64;
            close(out[i], mean, 1e-12, &format!("rolling mean row {i}"));
        }
    }
    // invalid rows carry a zero cotangent
    let v = vec![1.0; 12];
    let mut xb = vec![0.0; 12];
    rolling_vjp(
        &v,
        12,
        1,
        &wb.lo,
        &wb.hi,
        &wb.counts,
        &wb.valid,
        true,
        &mut scratch,
        &mut xb,
    );
    assert!(xb.iter().all(|g| g.is_finite()));
}

fn fd_unary(op: UnaryOp, x: &[f64]) {
    let n = x.len();
    let mut rng = Rng(5);
    let v = rng.vec(n);
    let mut g = vec![0.0; n];
    unary_vjp(op, x, &v, &mut g);
    let loss = |xs: &[f64]| {
        let mut o = vec![0.0; n];
        unary_fwd(op, xs, &mut o);
        dot(&o, &v)
    };
    for i in 0..n {
        let h = 1e-6;
        let (mut xp, mut xm) = (x.to_vec(), x.to_vec());
        xp[i] += h;
        xm[i] -= h;
        let fd = (loss(&xp) - loss(&xm)) / (2.0 * h);
        assert!(
            (fd - g[i]).abs() <= 1e-6 * g[i].abs().max(1.0),
            "{op:?}: fd {fd} vs {} at x={}",
            g[i],
            x[i]
        );
    }
}

#[test]
fn unary_vjps_match_finite_differences() {
    let x = [0.3, 0.9, 1.7, 2.4, 0.05];
    for op in [
        UnaryOp::Neg,
        UnaryOp::Exp,
        UnaryOp::Log,
        UnaryOp::Abs,
        UnaryOp::Tanh,
        UnaryOp::Sqrt,
        UnaryOp::Sin,
        UnaryOp::Cos,
    ] {
        fd_unary(op, &x);
    }
    fd_unary(UnaryOp::Abs, &[-0.7, -2.0, 0.4]);
    // floor: zero derivative away from the jumps
    fd_unary(UnaryOp::Floor, &[0.3, 1.6, -0.4]);
}

#[test]
fn binary_vjps_match_finite_differences_with_broadcasts() {
    let (rows, cols) = (4usize, 3usize);
    let cases = [
        (Bcast::Same, rows * cols, rows * cols),
        (Bcast::AScalar, 1, rows * cols),
        (Bcast::BScalar, rows * cols, 1),
        (Bcast::ARow, cols, rows * cols),
        (Bcast::BRow, rows * cols, cols),
        (Bcast::ACol, rows, rows * cols),
        (Bcast::BCol, rows * cols, rows),
    ];
    let mut rng = Rng(99);
    for op in [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Pow,
        BinaryOp::Maximum,
        BinaryOp::Minimum,
    ] {
        for &(bc, na, nb) in &cases {
            // positive, well separated operands (pow, div, max/min ties)
            let a: Vec<f64> = (0..na).map(|_| 0.5 + 1.5 * (rng.next() + 1.0)).collect();
            let b: Vec<f64> = (0..nb).map(|_| 0.45 + 1.5 * (rng.next() + 1.0)).collect();
            let v = rng.vec(rows * cols);
            let (mut ga, mut gb) = (vec![0.0; na], vec![0.0; nb]);
            binary_vjp(op, bc, rows, cols, &a, &b, &v, &mut ga, &mut gb);
            let loss = |a: &[f64], b: &[f64]| {
                let mut o = vec![0.0; rows * cols];
                binary_fwd(op, bc, rows, cols, a, b, &mut o);
                dot(&o, &v)
            };
            for i in 0..na {
                let h = 1e-6;
                let (mut p, mut m) = (a.clone(), a.clone());
                p[i] += h;
                m[i] -= h;
                let fd = (loss(&p, &b) - loss(&m, &b)) / (2.0 * h);
                assert!(
                    (fd - ga[i]).abs() <= 1e-5 * ga[i].abs().max(1.0),
                    "{op:?} {bc:?} d/da[{i}]: fd {fd} vs {}",
                    ga[i]
                );
            }
            for i in 0..nb {
                let h = 1e-6;
                let (mut p, mut m) = (b.clone(), b.clone());
                p[i] += h;
                m[i] -= h;
                let fd = (loss(&a, &p) - loss(&a, &m)) / (2.0 * h);
                assert!(
                    (fd - gb[i]).abs() <= 1e-5 * gb[i].abs().max(1.0),
                    "{op:?} {bc:?} d/db[{i}]: fd {fd} vs {}",
                    gb[i]
                );
            }
        }
    }
}

#[test]
fn row_diff_forward_and_vjp() {
    let (t, d) = (5usize, 2usize);
    let x: Vec<f64> = (0..t * d).map(|i| 1.5 + (i * i) as f64 * 0.37).collect();
    let hi = [1u32, 3, ROW_ZERO, 4];
    let lo = [0u32, 1, 0, ROW_NAN];
    let mut out = vec![9.0; 4 * d];
    row_diff_fwd(&x, d, &hi, &lo, &mut out);
    for c in 0..d {
        assert_eq!(out[c], x[d + c] - x[c]);
        assert_eq!(out[d + c], x[3 * d + c] - x[d + c]);
        assert_eq!(out[2 * d + c], 0.0);
        assert!(out[3 * d + c].is_nan());
    }
    let v = vec![1.0; 4 * d];
    let mut x_bar = vec![0.0; t * d];
    row_diff_vjp(&v, d, &hi, &lo, &mut x_bar);
    for c in 0..d {
        let col: Vec<f64> = (0..t).map(|r| x_bar[r * d + c]).collect();
        assert_eq!(col, vec![-1.0, 0.0, 0.0, 1.0, 0.0]);
    }
    // the VJP is the transpose of the forward map (the map is linear in x)
    check_linear(
        "row_diff",
        t * d,
        4 * d,
        &|x, o| row_diff_fwd(x, d, &hi, &lo, o),
        &|v, xb| row_diff_vjp(v, d, &hi, &lo, xb),
    );
}

#[test]
fn linear_binary_ops_pass_the_adjoint_identity() {
    // x -> x + c (c fixed) is affine; check the linear part with the operand b = constant
    let (rows, cols) = (3usize, 2usize);
    let b = [2.0, -3.0];
    check_linear(
        "mul by row",
        rows * cols,
        rows * cols,
        &|x, o| binary_fwd(BinaryOp::Mul, Bcast::BRow, rows, cols, x, &b, o),
        &|v, xb| {
            let mut gb = [0.0; 2];
            binary_vjp(
                BinaryOp::Mul,
                Bcast::BRow,
                rows,
                cols,
                &vec![0.0; rows * cols],
                &b,
                v,
                xb,
                &mut gb,
            );
        },
    );
}
