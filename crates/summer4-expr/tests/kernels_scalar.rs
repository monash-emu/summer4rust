//! X3 (kernels against a table of values and JAX JVP edge cases) and X4 (`Scalar` impls:
//! `f64` and `Dual64` agree with each other and with central finite differences).

use summer4_expr::kernels::{apply_binary, apply_unary, binary, unary};
use summer4_expr::scalar::Dual64;
use summer4_expr::{BinaryOp as B, Scalar, UnaryOp as U};

const UNARY: [U; 9] = [
    U::Neg,
    U::Exp,
    U::Log,
    U::Abs,
    U::Tanh,
    U::Sqrt,
    U::Floor,
    U::Sin,
    U::Cos,
];
const BINARY: [B; 7] = [
    B::Add,
    B::Sub,
    B::Mul,
    B::Div,
    B::Pow,
    B::Maximum,
    B::Minimum,
];

fn close(a: f64, b: f64, rtol: f64, atol: f64) -> bool {
    (a - b).abs() <= atol + rtol * a.abs().max(b.abs())
}

#[test]
fn x3_unary_values_and_partials() {
    let (f, d) = unary(U::Exp, 1.0);
    assert_eq!(f, 1f64.exp());
    assert_eq!(d, f);
    assert_eq!(unary(U::Neg, 3.0), (-3.0, -1.0));
    assert_eq!(unary(U::Floor, 2.7), (2.0, 0.0));
    assert_eq!(unary(U::Floor, -0.5), (-1.0, 0.0));
    let (f, d) = unary(U::Tanh, 0.5);
    assert_eq!(f, 0.5f64.tanh());
    assert_eq!(d, 1.0 - f * f);
    assert_eq!(unary(U::Sin, 0.0), (0.0, 1.0));
    assert_eq!(unary(U::Cos, 0.0), (1.0, -0.0));
    // log: x = 0 -> -inf with derivative +inf; x < 0 -> NaN value.
    assert_eq!(unary(U::Log, 0.0), (f64::NEG_INFINITY, f64::INFINITY));
    assert!(unary(U::Log, -1.0).0.is_nan());
    // sqrt at 0: derivative inf.
    assert_eq!(unary(U::Sqrt, 0.0), (0.0, f64::INFINITY));
    assert_eq!(unary(U::Sqrt, 4.0), (2.0, 0.25));
    // abs: sign(0) = 0, sign(NaN) = NaN.
    assert_eq!(unary(U::Abs, -3.0), (3.0, -1.0));
    assert_eq!(unary(U::Abs, 0.0), (0.0, 0.0));
    assert!(unary(U::Abs, f64::NAN).1.is_nan());
}

#[test]
fn x3_arithmetic_partials() {
    assert_eq!(binary(B::Add, 2.0, 3.0), (5.0, 1.0, 1.0));
    assert_eq!(binary(B::Sub, 2.0, 3.0), (-1.0, 1.0, -1.0));
    assert_eq!(binary(B::Mul, 2.0, 3.0), (6.0, 3.0, 2.0));
    assert_eq!(binary(B::Div, 6.0, 3.0), (2.0, 1.0 / 3.0, -6.0 / 9.0));
}

#[test]
fn x3_pow_edge_cases() {
    // JAX _pow_jvp_lhs / _pow_jvp_rhs: zero cases.
    assert_eq!(binary(B::Pow, 0.0, 0.0), (1.0, 0.0, 0.0));
    assert_eq!(binary(B::Pow, 0.0, 2.0), (0.0, 0.0, 0.0));
    let (f, da, db) = binary(B::Pow, 2.0, 0.0);
    assert_eq!((f, da), (1.0, 0.0));
    assert_eq!(db, 2f64.ln());
    let (f, da, db) = binary(B::Pow, 2.0, 3.0);
    assert_eq!((f, da), (8.0, 12.0));
    assert_eq!(db, 2f64.ln() * 8.0);
    // a < 0 with non-integer b: NaN.
    let (f, _, db) = binary(B::Pow, -8.0, 1.0 / 3.0);
    assert!(f.is_nan() && db.is_nan());
    // a = 0, b < 0: lhs partial is infinite.
    let (f, da, _) = binary(B::Pow, 0.0, -1.0);
    assert_eq!(f, f64::INFINITY);
    assert_eq!(da, f64::NEG_INFINITY);
}

#[test]
fn x3_max_min_ties_and_nan() {
    assert_eq!(binary(B::Maximum, 2.0, 1.0), (2.0, 1.0, 0.0));
    assert_eq!(binary(B::Maximum, 1.0, 2.0), (2.0, 0.0, 1.0));
    assert_eq!(binary(B::Maximum, 1.5, 1.5), (1.5, 0.5, 0.5));
    assert_eq!(binary(B::Minimum, 2.0, 1.0), (1.0, 0.0, 1.0));
    assert_eq!(binary(B::Minimum, 1.0, 2.0), (1.0, 1.0, 0.0));
    assert_eq!(binary(B::Minimum, 1.5, 1.5), (1.5, 0.5, 0.5));
    // NaN propagates (unlike f64::max) and gets no cotangent.
    for (a, b) in [(f64::NAN, 1.0), (1.0, f64::NAN), (f64::NAN, f64::NAN)] {
        for op in [B::Maximum, B::Minimum] {
            let (f, da, db) = binary(op, a, b);
            assert!(f.is_nan(), "{op:?}({a}, {b})");
            assert_eq!((da, db), (0.0, 0.0));
        }
    }
    // Infinite ties split too.
    assert_eq!(
        binary(B::Maximum, f64::INFINITY, f64::INFINITY),
        (f64::INFINITY, 0.5, 0.5)
    );
}

fn fd(f: impl Fn(f64) -> f64, x: f64) -> f64 {
    let h = 1e-6;
    (f(x + h) - f(x - h)) / (2.0 * h)
}

#[test]
fn x4_unary_f64_dual_and_fd_agree() {
    for op in UNARY {
        for x in [0.3, 0.7, 1.9] {
            let g = |x: f64| apply_unary::<f64>(op, x);
            let (v, d) = unary(op, x);
            assert_eq!(g(x).to_bits(), v.to_bits(), "{op:?} primal");
            let dual = apply_unary(op, Dual64::new(x, 1.0));
            assert_eq!(dual.re.to_bits(), v.to_bits(), "{op:?} dual primal");
            assert!(
                close(dual.eps, d, 1e-14, 0.0),
                "{op:?} dual eps {} vs {d}",
                dual.eps
            );
            assert!(close(dual.eps, fd(g, x), 1e-7, 1e-9), "{op:?} fd at {x}");
            // Zero tangent in, zero tangent out.
            assert_eq!(apply_unary(op, Dual64::cst(x)).eps, 0.0);
        }
    }
}

#[test]
fn x4_binary_f64_dual_and_fd_agree() {
    for op in BINARY {
        for (a, b) in [(1.3, 0.7), (0.7, 1.3), (2.5, 2.0)] {
            let g = |a: f64, b: f64| apply_binary::<f64>(op, a, b);
            let (v, da, db) = binary(op, a, b);
            assert_eq!(g(a, b).to_bits(), v.to_bits(), "{op:?} primal");
            let ta = apply_binary(op, Dual64::new(a, 1.0), Dual64::cst(b));
            let tb = apply_binary(op, Dual64::cst(a), Dual64::new(b, 1.0));
            assert_eq!(ta.re.to_bits(), v.to_bits());
            assert_eq!(tb.re.to_bits(), v.to_bits());
            assert!(
                close(ta.eps, da, 1e-14, 1e-300),
                "{op:?} da {} vs {da}",
                ta.eps
            );
            assert!(
                close(tb.eps, db, 1e-14, 1e-300),
                "{op:?} db {} vs {db}",
                tb.eps
            );
            assert!(close(ta.eps, fd(|x| g(x, b), a), 1e-7, 1e-9), "{op:?} fd a");
            assert!(close(tb.eps, fd(|x| g(a, x), b), 1e-7, 1e-9), "{op:?} fd b");
            // Both tangents at once add (chain rule).
            let both = apply_binary(op, Dual64::new(a, 1.0), Dual64::new(b, 1.0));
            assert!(close(both.eps, da + db, 1e-12, 1e-12), "{op:?} joint");
        }
    }
}

#[test]
fn x4_scalar_helpers() {
    assert_eq!(<f64 as Scalar>::cst(2.5), 2.5);
    assert_eq!(2.5f64.re(), 2.5);
    assert_eq!(2.5f64.chain1(7.0, 99.0), 7.0);
    assert_eq!(<f64 as Scalar>::chain2(1.0, 2.0, 7.0, 3.0, 4.0), 7.0);
    assert_eq!(<f64 as Scalar>::chain_n(&[1.0, 2.0], 7.0, &[3.0, 4.0]), 7.0);
    let d = <Dual64 as Scalar>::cst(2.5);
    assert_eq!((d.re, d.eps), (2.5, 0.0));
    let x = Dual64::new(1.0, 2.0);
    let y = Dual64::new(3.0, 5.0);
    let c = x.chain1(10.0, 3.0);
    assert_eq!((c.re, c.eps), (10.0, 6.0));
    let c = <Dual64 as Scalar>::chain2(x, y, 10.0, 3.0, 4.0);
    assert_eq!((c.re, c.eps), (10.0, 3.0 * 2.0 + 4.0 * 5.0));
    let c = <Dual64 as Scalar>::chain_n(&[x, y], 10.0, &[3.0, 4.0]);
    assert_eq!((c.re, c.eps), (10.0, 26.0));
    // Dual arithmetic operators match the product / quotient rules.
    let q = x / y;
    assert!(close(q.eps, (2.0 * 3.0 - 1.0 * 5.0) / 9.0, 1e-15, 0.0));
}
