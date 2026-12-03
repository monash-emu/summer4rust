//! Card H1 tests: parity with `smooth.py` (summer4 commit `fab4fa8`), continuity of the claimed
//! order, `monotone` bounds, the linear identity, and the VJP checks of `KnotDerivs` and
//! `HermiteInterp` (finite differences, dual-number JVP, dot-product test).
//!
//! The tapes are built through [`TapeBuilder`] directly: lowering of the Hermite nodes belongs to
//! the lowering card.

use std::path::Path;

use serde_json::Value;
use summer4_expr::hermite::{RuleRef, rules};
use summer4_expr::scalar::Dual64;
use summer4_expr::{InterpKind, Scalar};

use super::instr::Instr;
use super::plan::{InputKind, Slot, Tape, TapeBuilder};
use super::testkit::{In, Rng, check};

/// A tape `KnotDerivs -> HermiteInterp` over inputs `xs` (n), `ys` (n x K) and `x` (1), plus a
/// linear `Interp` on the same knots for the identity test.
struct Harness {
    tape: Tape,
    xs: Slot,
    ys: Slot,
    x: Slot,
    d: Slot,
    out: Slot,
    lin: Slot,
    k: usize,
}

impl Harness {
    fn new(rule: RuleRef, order: u8, n: usize, k: usize) -> Self {
        let mut b = TapeBuilder::new();
        let xs = b.input(InputKind::Params, n);
        let ys = b.input(InputKind::Params, n * k);
        let x = b.input(InputKind::Time, 1);
        let d = b.alloc(if order == 0 {
            1
        } else {
            order as usize * n * k
        });
        if order > 0 {
            b.push(Instr::KnotDerivs {
                rule,
                order,
                xs,
                ys,
                out: d,
            });
        }
        let out = b.alloc(k);
        b.push(Instr::HermiteInterp {
            order,
            x,
            xs,
            ys,
            d,
            out,
        });
        let lin = b.alloc(k);
        b.push(Instr::Interp {
            kind: InterpKind::Linear,
            sharpness: 1.0,
            xp: xs,
            fp: ys,
            k: k as u32,
            x,
            out: lin,
        });
        Harness {
            tape: b.finish(),
            xs,
            ys,
            x,
            d,
            out,
            lin,
            k,
        }
    }

    fn ws<S: Scalar>(&self, xs: &[f64], ys: &[f64], x: S) -> Vec<S> {
        let mut ws = self.tape.new_ws::<S>();
        for (i, v) in xs.iter().enumerate() {
            ws[self.xs.at(i)] = S::cst(*v);
        }
        for (i, v) in ys.iter().enumerate() {
            ws[self.ys.at(i)] = S::cst(*v);
        }
        ws[self.x.at(0)] = x;
        self.tape.forward(&mut ws);
        ws
    }

    fn y(&self, xs: &[f64], ys: &[f64], x: f64) -> Vec<f64> {
        let ws = self.ws(xs, ys, x);
        (0..self.k).map(|c| ws[self.out.at(c)]).collect()
    }

    /// `dy/dx` per column by the dual-number JVP.
    fn dydx(&self, xs: &[f64], ys: &[f64], x: f64) -> Vec<f64> {
        let ws = self.ws(xs, ys, Dual64::new(x, 1.0));
        (0..self.k).map(|c| ws[self.out.at(c)].eps).collect()
    }

    /// `dy/dxs[i]` per column by the dual-number JVP.
    fn dydknot(&self, xs: &[f64], ys: &[f64], x: f64, i: usize) -> Vec<f64> {
        let mut ws = self.tape.new_ws::<Dual64>();
        for (j, v) in xs.iter().enumerate() {
            ws[self.xs.at(j)] = Dual64::new(*v, if i == j { 1.0 } else { 0.0 });
        }
        for (j, v) in ys.iter().enumerate() {
            ws[self.ys.at(j)] = Dual64::from_re(*v);
        }
        ws[self.x.at(0)] = Dual64::from_re(x);
        self.tape.forward(&mut ws);
        (0..self.k).map(|c| ws[self.out.at(c)].eps).collect()
    }
}

fn refs() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../parity/refs/smooth")
}

fn load(name: &str) -> Value {
    let p = refs().join(format!("{name}.json"));
    let s = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("reading {name}.json: {e}"));
    serde_json::from_str(&s).unwrap()
}

fn vec1(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn vec2(v: &Value) -> Vec<Vec<f64>> {
    v.as_array().unwrap().iter().map(vec1).collect()
}

fn vec3(v: &Value) -> Vec<Vec<Vec<f64>>> {
    v.as_array().unwrap().iter().map(vec2).collect()
}

fn rule_named(name: &str, eps: &Value) -> RuleRef {
    match name {
        "flat" => rules::flat(),
        "centred" => rules::centred(),
        "spline" => rules::spline(),
        "monotone" => rules::monotone(eps.as_f64().unwrap()),
        other => panic!("unknown rule {other}"),
    }
}

/// Worst `|a − b| / (atol + rtol·|b|)` over the pairs (at most 1 passes).
struct Worst {
    ratio: f64,
    abs: f64,
}

impl Worst {
    fn new() -> Self {
        Worst {
            ratio: 0.0,
            abs: 0.0,
        }
    }
    fn add(&mut self, a: f64, b: f64, rtol: f64, atol: f64) {
        let e = (a - b).abs();
        self.abs = self.abs.max(e);
        self.ratio = self.ratio.max(e / (atol + rtol * b.abs()));
    }
}

#[test]
fn parity_with_the_reference_module() {
    let mut vals = Worst::new();
    let mut vals_abs = 0.0f64;
    let mut grads = Worst::new();
    let mut d1 = Worst::new();
    let mut d2 = Worst::new();
    let mut ders = Worst::new();
    for case in [
        "uniform",
        "nonuniform",
        "monotone_data",
        "two_knots",
        "columns",
    ] {
        let r = load(case);
        assert_eq!(r["commit"].as_str().unwrap().len(), 40);
        let xs = vec1(&r["xs"]);
        let ys = vec2(&r["ys"]);
        let (n, k) = (xs.len(), ys[0].len());
        let ysf: Vec<f64> = ys.iter().flatten().copied().collect();
        let pts = vec1(&r["x"]);
        let w = vec2(&r["w"]);
        let hmin = xs
            .windows(2)
            .map(|p| p[1] - p[0])
            .fold(f64::INFINITY, f64::min);
        for run in r["runs"].as_array().unwrap() {
            let name = run["rule"].as_str().unwrap();
            let order = run["order"].as_u64().unwrap() as u8;
            let h = Harness::new(rule_named(name, &run["eps_rel"]), order, n, k);
            // Spline: different tridiagonal algorithm (spec §5.2).
            let (rt_v, rt_g): (f64, f64) = if name == "spline" {
                (1e-12, 1e-12)
            } else {
                (1e-14, 1e-12)
            };
            let tag = format!("{case}/{name}/{order}");
            // Knot derivatives D[order][n][K].
            if order > 0 {
                let ws = h.ws(&xs, &ysf, 0.5f64);
                let dref = vec3(&run["D"]);
                for (o, row) in dref.iter().enumerate() {
                    for (i, cols) in row.iter().enumerate() {
                        for (c, &want) in cols.iter().enumerate() {
                            let got = ws[h.d.at((o * n + i) * k + c)];
                            ders.add(got, want, rt_v.max(1e-13), 1e-15);
                        }
                    }
                }
            }
            let y_ref = vec2(&run["y"]);
            let dy_ref = vec2(&run["dydx"]);
            let d2_ref = vec2(&run["d2ydx2"]);
            let mut gx = vec![0.0; n];
            let mut gy = vec![0.0; n * k];
            let d2scale = d2_ref
                .iter()
                .flatten()
                .fold(0.0f64, |m, v| m.max(v.abs()))
                .max(1.0);
            for (j, &x) in pts.iter().enumerate() {
                let y = h.y(&xs, &ysf, x);
                let dy = h.dydx(&xs, &ysf, x);
                for c in 0..k {
                    vals.add(y[c], y_ref[j][c], rt_v, 1e-15);
                    vals_abs = vals_abs.max((y[c] - y_ref[j][c]).abs());
                    d1.add(dy[c], dy_ref[j][c], rt_g, 1e-13);
                }
                // Second derivative: central difference of the exact first derivative, away from
                // knots (a knot inside the stencil would straddle a jump of y'').
                let eps = 1e-5 * hmin;
                if xs.iter().all(|kn| (kn - x).abs() > 3.0 * eps) {
                    let (dp, dm) = (h.dydx(&xs, &ysf, x + eps), h.dydx(&xs, &ysf, x - eps));
                    for c in 0..k {
                        let fd = (dp[c] - dm[c]) / (2.0 * eps);
                        d2.add(fd, d2_ref[j][c], 1e-5, 1e-6 * d2scale);
                    }
                }
                // VJP of Σ w·y with respect to xs and ys, point by point (linear in the cotangent).
                let ws = h.ws(&xs, &ysf, x);
                let mut adj = vec![0.0; ws.len()];
                for c in 0..k {
                    adj[h.out.at(c)] = w[j][c];
                }
                h.tape.reverse(&ws, &mut adj);
                for i in 0..n {
                    gx[i] += adj[h.xs.at(i)];
                }
                for i in 0..n * k {
                    gy[i] += adj[h.ys.at(i)];
                }
            }
            let gx_ref = vec1(&run["vjp_xs"]);
            let gy_ref: Vec<f64> = vec2(&run["vjp_ys"]).into_iter().flatten().collect();
            let gscale = gx_ref
                .iter()
                .chain(&gy_ref)
                .fold(0.0f64, |m, v| m.max(v.abs()))
                .max(1.0);
            for i in 0..n {
                grads.add(gx[i], gx_ref[i], rt_g, 1e-13 * gscale);
            }
            for i in 0..n * k {
                grads.add(gy[i], gy_ref[i], rt_g, 1e-13 * gscale);
            }
            assert!(vals.ratio <= 1.0, "values differ in {tag}: {:e}", vals.abs);
            assert!(
                ders.ratio <= 1.0,
                "derivatives differ in {tag}: {:e}",
                ders.abs
            );
            assert!(
                d1.ratio <= 1.0,
                "first derivatives differ in {tag}: {:e}",
                d1.abs
            );
            assert!(
                d2.ratio <= 1.0,
                "second derivatives differ in {tag}: {:e}",
                d2.abs
            );
            assert!(grads.ratio <= 1.0, "VJPs differ in {tag}: {:e}", grads.abs);
        }
    }
    eprintln!(
        "H1 parity max abs errors: D {:e}, y {:e}, dy/dx {:e}, d2y/dx2 (fd) {:e}, vjp {:e}",
        ders.abs, vals_abs, d1.abs, d2.abs, grads.abs
    );
}

/// `Hermite{order: 0}` equals the existing linear interpolation instruction bit for bit.
#[test]
fn order_zero_equals_linear_bitwise() {
    for (xs, ys) in [
        (vec![0.0, 1.0, 2.0, 3.0, 4.0], vec![0.0, 1.0, 0.5, 2.0, 2.0]),
        (
            vec![0.0, 0.5, 2.0, 2.2, 5.0, 9.0],
            vec![1.0, 3.0, 2.0, 2.0, -1.0, 0.5],
        ),
    ] {
        let h = Harness::new(rules::flat(), 0, xs.len(), 1);
        let last = *xs.last().unwrap();
        let mut grid: Vec<f64> = (0..=500)
            .map(|i| -1.0 + (last + 2.0) * i as f64 / 500.0)
            .collect();
        grid.extend(xs.iter().copied()); // exact knots too
        for x in grid {
            let ws = h.ws(&xs, &ys, x);
            assert_eq!(
                ws[h.out.at(0)].to_bits(),
                ws[h.lin.at(0)].to_bits(),
                "x = {x}: hermite {} vs linear {}",
                ws[h.out.at(0)],
                ws[h.lin.at(0)]
            );
        }
    }
}

const NONUNI: [f64; 6] = [0.0, 0.5, 2.0, 2.2, 5.0, 9.0];
const NONUNI_Y: [f64; 6] = [1.0, 3.0, 2.0, 2.0, -1.0, 0.5];

fn combos() -> Vec<(&'static str, RuleRef, u8)> {
    vec![
        ("flat1", rules::flat(), 1),
        ("flat2", rules::flat(), 2),
        ("centred1", rules::centred(), 1),
        ("centred2", rules::centred(), 2),
        ("spline1", rules::spline(), 1),
        ("monotone1", rules::monotone(1e-9), 1),
    ]
}

/// Continuity of the claimed order either side of every interior knot (spec §5.3).
#[test]
fn continuity_across_knots() {
    let sets: [(&[f64], &[f64]); 2] = [
        (&[0.0, 1.0, 2.0, 3.0, 4.0], &[0.0, 1.0, 0.5, 2.0, 2.0]),
        (&NONUNI, &NONUNI_Y),
    ];
    for (xs, ys) in sets {
        let n = xs.len();
        let hmin = xs
            .windows(2)
            .map(|p| p[1] - p[0])
            .fold(f64::INFINITY, f64::min);
        let dl = 1e-7 * hmin;
        for (name, rule, order) in combos() {
            let h = Harness::new(rule, order, n, 1);
            let ymax = (0..2000)
                .map(|i| {
                    let x = xs[0] + (xs[n - 1] - xs[0]) * (i as f64 + 0.5) / 2000.0;
                    h.dydx(xs, ys, x)[0].abs()
                })
                .fold(0.0, f64::max);
            // y'' by central difference of the dual first derivative.
            let d2 = |x: f64| {
                let e = 1e-7 * hmin;
                (h.dydx(xs, ys, x + e)[0] - h.dydx(xs, ys, x - e)[0]) / (2.0 * e)
            };
            let d2max = (0..2000)
                .map(|i| {
                    let x = xs[0] + (xs[n - 1] - xs[0]) * (i as f64 + 0.5) / 2000.0;
                    d2(x).abs()
                })
                .fold(0.0, f64::max);
            for i in 1..n - 1 {
                let k = xs[i];
                // First derivative in x.
                let (a, b) = (h.dydx(xs, ys, k + dl)[0], h.dydx(xs, ys, k - dl)[0]);
                assert!(
                    (a - b).abs() <= 1e-5 * ymax,
                    "{name} knot {i}: y' jumps {b} -> {a}"
                );
                // Second derivative where the order (or the spline system) promises it.
                let (a2, b2) = (d2(k + 1e-5 * hmin), d2(k - 1e-5 * hmin));
                let c2 = order == 2 || name == "spline1";
                if c2 {
                    assert!(
                        (a2 - b2).abs() <= 1e-3 * d2max,
                        "{name} knot {i}: y'' jumps {b2} -> {a2}"
                    );
                }
                // First derivative in the breakpoint itself, x held at the knot.
                let mut xp = xs.to_vec();
                xp[i] = k + dl;
                let up = h.dydknot(&xp, ys, k, i)[0];
                xp[i] = k - dl;
                let dn = h.dydknot(&xp, ys, k, i)[0];
                assert!(
                    (up - dn).abs() <= 1e-5 * ymax.max(up.abs()),
                    "{name} knot {i}: dy/dx_i jumps {dn} -> {up}"
                );
            }
            // Outer knots: slope just inside is (nearly) zero.
            for x in [xs[0] + 1e-9 * hmin, xs[n - 1] - 1e-9 * hmin] {
                assert!(
                    h.dydx(xs, ys, x)[0].abs() <= 1e-6 * ymax,
                    "{name}: end slope"
                );
            }
            // Outside the knots: constant, with zero derivative.
            assert_eq!(h.dydx(xs, ys, xs[0] - 1.0)[0], 0.0);
            assert_eq!(h.dydx(xs, ys, xs[n - 1] + 1.0)[0], 0.0);
        }
    }
}

/// Control cases: order 0 does jump in y' at a kink, and `centred` order 1 is not `C²`.
#[test]
fn continuity_controls_fail_where_they_should() {
    let n = NONUNI.len();
    let hmin = NONUNI
        .windows(2)
        .map(|p| p[1] - p[0])
        .fold(f64::INFINITY, f64::min);
    let h0 = Harness::new(rules::flat(), 0, n, 1);
    let k = NONUNI[1]; // secants 4 and -0.667 differ
    let dl = 1e-7 * hmin;
    let (a, b) = (
        h0.dydx(&NONUNI, &NONUNI_Y, k + dl)[0],
        h0.dydx(&NONUNI, &NONUNI_Y, k - dl)[0],
    );
    assert!((a - b).abs() > 1.0, "order 0 should jump: {b} -> {a}");

    let h1 = Harness::new(rules::centred(), 1, n, 1);
    let d2 = |x: f64| {
        let e = 1e-7 * hmin;
        (h1.dydx(&NONUNI, &NONUNI_Y, x + e)[0] - h1.dydx(&NONUNI, &NONUNI_Y, x - e)[0]) / (2.0 * e)
    };
    let (a2, b2) = (d2(k + 1e-5 * hmin), d2(k - 1e-5 * hmin));
    assert!(
        (a2 - b2).abs() > 1e-2 * a2.abs().max(b2.abs()),
        "centred order 1 y'': {b2} -> {a2}"
    );
}

/// `monotone` stays within the neighbouring knot values on every segment.
#[test]
fn monotone_stays_in_bounds() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for _ in 0..200 {
        let n = 3 + (rng.next() * 6.0) as usize;
        let mut xs = vec![rng.next() * 2.0 - 1.0];
        for _ in 1..n {
            let last = *xs.last().unwrap();
            xs.push(last + 0.05 + rng.next() * 2.0);
        }
        let mut ys: Vec<f64> = (0..n).map(|_| rng.next() * 10.0 - 5.0).collect();
        if rng.next() < 0.3 {
            // Plateaus and ties.
            let i = (rng.next() * (n - 1) as f64) as usize;
            ys[i + 1] = ys[i];
        }
        ys.sort_by(f64::total_cmp);
        let h = Harness::new(rules::monotone(1e-9), 1, n, 1);
        for i in 0..=1000 {
            let x = xs[0] + (xs[n - 1] - xs[0]) * i as f64 / 1000.0;
            let y = h.y(&xs, &ys, x)[0];
            let j = xs.partition_point(|&k| k <= x).saturating_sub(1).min(n - 2);
            let (lo, hi) = (ys[j].min(ys[j + 1]), ys[j].max(ys[j + 1]));
            assert!(
                y >= lo - 1e-12 && y <= hi + 1e-12,
                "x = {x}: {y} outside [{lo}, {hi}] on segment {j}"
            );
        }
    }
}

/// With a local extremum the knot slope of `monotone` vanishes (the reference's behaviour).
#[test]
fn monotone_flattens_local_extrema() {
    let h = Harness::new(rules::monotone(1e-9), 1, 5, 1);
    let ws = h.ws(
        &[0.0, 1.0, 2.0, 3.0, 4.0],
        &[0.0, 1.0, 0.5, 2.0, 2.0],
        0.5f64,
    );
    // Knot 1 is a maximum: secants +1 and -0.5 have opposite signs.
    let m1 = ws[h.d.at(1)];
    assert!(
        m1.abs() < 0.5,
        "slope at the maximum should be small, got {m1}"
    );
    // Ends are zero.
    assert_eq!(ws[h.d.at(0)], 0.0);
    assert_eq!(ws[h.d.at(4)], 0.0);
}

fn sorted_knots(rng: &mut Rng, n: usize) -> Vec<f64> {
    let mut xs = vec![0.0];
    for _ in 1..n {
        let last = *xs.last().unwrap();
        xs.push(last + 0.7 + rng.next());
    }
    xs
}

/// Each instruction's VJP against finite differences and the dual-number JVP (the dot-product
/// test), for every rule and order, scalar and multi-column, inside and outside the knots.
#[test]
fn vjp_matches_finite_differences_and_dual() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for (name, rule, order) in combos() {
        for (n, k) in [(2usize, 1usize), (3, 1), (6, 1), (6, 3)] {
            let centres = sorted_knots(&mut rng, n);
            for x_centre in [
                // Mid-segment, then below and above the knots.
                Some(0.5 * (centres[0] + centres[1])),
                Some(centres[n - 1] + 1.5),
                Some(centres[0] - 1.5),
                None,
            ] {
                let mut b = TapeBuilder::new();
                let xs = b.input(InputKind::Params, n);
                let ys = b.input(InputKind::Params, n * k);
                let x = b.input(InputKind::Time, 1);
                let d = b.alloc(order as usize * n * k);
                b.push(Instr::KnotDerivs {
                    rule: rule.clone(),
                    order,
                    xs,
                    ys,
                    out: d,
                });
                let out = b.alloc(k);
                b.push(Instr::HermiteInterp {
                    order,
                    x,
                    xs,
                    ys,
                    d,
                    out,
                });
                let tape = b.finish();
                let xc = match x_centre {
                    Some(v) => v,
                    None => centres[n / 2 - 1] + 0.3,
                };
                let ycen: Vec<f64> = (0..n * k).map(|_| 4.0 * rng.next() - 2.0).collect();
                let ins = [
                    In::around(xs, &centres, 0.02),
                    In::around(ys, &ycen, 1.0),
                    In::around(x, &[xc], 0.05),
                ];
                check(&tape, &ins, &[out, d], true, 17 + n as u64 * 31 + k as u64);
                let _ = name;
            }
        }
    }
}

/// `KnotDerivs` layout and zero ends for a multi-column input.
#[test]
fn knot_derivs_layout_and_ends() {
    let (n, k) = (4, 2);
    let h = Harness::new(rules::centred(), 2, n, k);
    let xs = [0.0, 1.0, 3.0, 4.0];
    // Columns: y = x and y = x^2.
    let mut ys = vec![0.0; n * k];
    for i in 0..n {
        ys[i * k] = xs[i];
        ys[i * k + 1] = xs[i] * xs[i];
    }
    let ws = h.ws(&xs, &ys, 0.5f64);
    for c in 0..k {
        for r in 0..2 {
            assert_eq!(ws[h.d.at((r * n) * k + c)], 0.0);
            assert_eq!(ws[h.d.at((r * n + n - 1) * k + c)], 0.0);
        }
    }
    // Linear column: slope 1 everywhere inside, curvature 0.
    for i in 1..n - 1 {
        assert!((ws[h.d.at(i * k)] - 1.0).abs() < 1e-14);
        assert!(ws[h.d.at((n + i) * k)].abs() < 1e-14);
    }
    // The parabola's centred slope at knot 1: (h1*s0 + h0*s1)/(h0+h1) with s0 = 1, s1 = 4.
    let m = (2.0 * 1.0 + 1.0 * 4.0) / 3.0;
    assert!((ws[h.d.at(k + 1)] - m).abs() < 1e-14);
}
