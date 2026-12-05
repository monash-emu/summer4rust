//! Card C3 (spec perf-phase-c.md section 6): `MatVecT` forward and the `MatVec`/`MatVecT`
//! reverse `x` pass with the accumulator in a fixed-size array. Same operations, same order as
//! the slice loops in `forward.rs` and `reverse.rs`.

use summer4_expr::Scalar;

/// `o[i] = sum_j mt[j*k + i] * x[j]`, `j` ascending from `S::cst(0.0)`, for `k` in `2..=16`.
/// Returns `false` (and does nothing) for any other `k`. Exact.
pub(super) fn matvec_t_fwd<S: Scalar>(mt: &[S], x: &[S], o: &mut [S], k: usize) -> bool {
    match k {
        2 => {
            fwd_k::<S, 2>(mt, x, o);
            true
        }
        3 => {
            fwd_k::<S, 3>(mt, x, o);
            true
        }
        4 => {
            fwd_k::<S, 4>(mt, x, o);
            true
        }
        5 => {
            fwd_k::<S, 5>(mt, x, o);
            true
        }
        6 => {
            fwd_k::<S, 6>(mt, x, o);
            true
        }
        7 => {
            fwd_k::<S, 7>(mt, x, o);
            true
        }
        8 => {
            fwd_k::<S, 8>(mt, x, o);
            true
        }
        9 => {
            fwd_k::<S, 9>(mt, x, o);
            true
        }
        10 => {
            fwd_k::<S, 10>(mt, x, o);
            true
        }
        11 => {
            fwd_k::<S, 11>(mt, x, o);
            true
        }
        12 => {
            fwd_k::<S, 12>(mt, x, o);
            true
        }
        13 => {
            fwd_k::<S, 13>(mt, x, o);
            true
        }
        14 => {
            fwd_k::<S, 14>(mt, x, o);
            true
        }
        15 => {
            fwd_k::<S, 15>(mt, x, o);
            true
        }
        16 => {
            fwd_k::<S, 16>(mt, x, o);
            true
        }
        _ => false,
    }
}

/// `t[j] += sum_i m[i*k + j] * v[i]` with `t[j]`'s additions in ascending `i`, for `k` in
/// `2..=16`. Returns `false` (and does nothing) for any other `k`. Exact.
pub(super) fn matvec_rev_x(m: &[f64], v: &[f64], t: &mut [f64], k: usize) -> bool {
    match k {
        2 => {
            rev_x_k::<2>(m, v, t);
            true
        }
        3 => {
            rev_x_k::<3>(m, v, t);
            true
        }
        4 => {
            rev_x_k::<4>(m, v, t);
            true
        }
        5 => {
            rev_x_k::<5>(m, v, t);
            true
        }
        6 => {
            rev_x_k::<6>(m, v, t);
            true
        }
        7 => {
            rev_x_k::<7>(m, v, t);
            true
        }
        8 => {
            rev_x_k::<8>(m, v, t);
            true
        }
        9 => {
            rev_x_k::<9>(m, v, t);
            true
        }
        10 => {
            rev_x_k::<10>(m, v, t);
            true
        }
        11 => {
            rev_x_k::<11>(m, v, t);
            true
        }
        12 => {
            rev_x_k::<12>(m, v, t);
            true
        }
        13 => {
            rev_x_k::<13>(m, v, t);
            true
        }
        14 => {
            rev_x_k::<14>(m, v, t);
            true
        }
        15 => {
            rev_x_k::<15>(m, v, t);
            true
        }
        16 => {
            rev_x_k::<16>(m, v, t);
            true
        }
        _ => false,
    }
}

fn fwd_k<S: Scalar, const K: usize>(mt: &[S], x: &[S], o: &mut [S]) {
    let mut acc = [S::cst(0.0); K];
    for (col, &xj) in mt.as_chunks::<K>().0.iter().zip(x) {
        for (a, &c) in acc.iter_mut().zip(col) {
            *a += c * xj;
        }
    }
    o.copy_from_slice(&acc);
}

fn rev_x_k<const K: usize>(m: &[f64], v: &[f64], t: &mut [f64]) {
    let mut acc = [0.0f64; K];
    acc.copy_from_slice(t);
    for (row, &vi) in m.as_chunks::<K>().0.iter().zip(v) {
        for (a, &mij) in acc.iter_mut().zip(row) {
            *a += mij * vi;
        }
    }
    t.copy_from_slice(&acc);
}

#[cfg(test)]
mod tests {
    use super::*;
    use summer4_expr::scalar::Dual64;

    use super::super::testkit::Rng;

    fn same_bits(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    fn same_dual(a: Dual64, b: Dual64) -> bool {
        same_bits(a.re, b.re) && same_bits(a.eps, b.eps)
    }

    /// Today's `MatVecT` forward loop (slice accumulator in `o`).
    fn ref_fwd_f64(mt: &[f64], x: &[f64], o: &mut [f64], k: usize) {
        o.fill(0.0);
        for (col, &xj) in mt.chunks_exact(k).zip(x) {
            for (o, &c) in o.iter_mut().zip(col) {
                *o += c * xj;
            }
        }
    }

    fn ref_fwd_dual(mt: &[Dual64], x: &[Dual64], o: &mut [Dual64], k: usize) {
        o.fill(Dual64::cst(0.0));
        for (col, &xj) in mt.chunks_exact(k).zip(x) {
            for (o, &c) in o.iter_mut().zip(col) {
                *o += c * xj;
            }
        }
    }

    /// Today's reverse `x` pass.
    fn ref_rev_x(m: &[f64], v: &[f64], t: &mut [f64], k: usize) {
        for (row, &vi) in m.chunks_exact(k).zip(v) {
            for (t, &mij) in t.iter_mut().zip(row) {
                *t += mij * vi;
            }
        }
    }

    #[test]
    fn blocked_matches_slice_loops() {
        for k in 1..=17 {
            let mut rng = Rng(0xC3_00_00 + k as u64);
            let n = k * k;
            let m: Vec<f64> = (0..n).map(|_| 2.0 * rng.next() - 1.0).collect();
            let mut mt = vec![0.0; n];
            for i in 0..k {
                for j in 0..k {
                    mt[j * k + i] = m[i * k + j];
                }
            }
            let x: Vec<f64> = (0..k).map(|_| 2.0 * rng.next() - 1.0).collect();
            let v: Vec<f64> = (0..k).map(|_| 2.0 * rng.next() - 1.0).collect();
            let t0: Vec<f64> = (0..k).map(|_| 2.0 * rng.next() - 1.0).collect();

            let mut o_ref = vec![0.0; k];
            let mut o_blk = vec![7.0; k];
            ref_fwd_f64(&mt, &x, &mut o_ref, k);
            let ok = matvec_t_fwd(&mt, &x, &mut o_blk, k);
            if (2..=16).contains(&k) {
                assert!(ok, "k={k} forward should dispatch");
                for e in 0..k {
                    assert!(
                        same_bits(o_ref[e], o_blk[e]),
                        "fwd f64 k={k} e={e}: {a:?} vs {b:?}",
                        a = o_ref[e],
                        b = o_blk[e]
                    );
                }
            } else {
                assert!(!ok, "k={k} forward should decline");
                assert!(o_blk.iter().all(|&v| same_bits(v, 7.0)));
            }

            let xd: Vec<Dual64> = x
                .iter()
                .enumerate()
                .map(|(i, &re)| Dual64::new(re, 0.1 * (i as f64 + 1.0)))
                .collect();
            let mtd: Vec<Dual64> = mt
                .iter()
                .enumerate()
                .map(|(i, &re)| Dual64::new(re, -0.05 * (i as f64 + 1.0)))
                .collect();
            let mut od_ref = vec![Dual64::cst(0.0); k];
            let mut od_blk = vec![Dual64::new(7.0, 7.0); k];
            ref_fwd_dual(&mtd, &xd, &mut od_ref, k);
            let ok_d = matvec_t_fwd(&mtd, &xd, &mut od_blk, k);
            if (2..=16).contains(&k) {
                assert!(ok_d, "k={k} Dual64 forward should dispatch");
                for e in 0..k {
                    assert!(
                        same_dual(od_ref[e], od_blk[e]),
                        "fwd Dual64 k={k} e={e}: {:?} vs {:?}",
                        od_ref[e],
                        od_blk[e]
                    );
                }
            } else {
                assert!(!ok_d, "k={k} Dual64 forward should decline");
            }

            let mut t_ref = t0.clone();
            let mut t_blk = t0.clone();
            ref_rev_x(&m, &v, &mut t_ref, k);
            let ok_r = matvec_rev_x(&m, &v, &mut t_blk, k);
            if (2..=16).contains(&k) {
                assert!(ok_r, "k={k} rev_x should dispatch");
                for e in 0..k {
                    assert!(
                        same_bits(t_ref[e], t_blk[e]),
                        "rev_x k={k} e={e}: {a:?} vs {b:?}",
                        a = t_ref[e],
                        b = t_blk[e]
                    );
                }
            } else {
                assert!(!ok_r, "k={k} rev_x should decline");
                for e in 0..k {
                    assert!(same_bits(t_blk[e], t0[e]));
                }
            }
        }
    }
}
