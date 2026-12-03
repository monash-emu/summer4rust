//! Card E2: X7-X9 (registry) and the conditions addendum §5.1 and §5.4 (soft-condition algebra,
//! ramps, staircases, windows, hard conditions).
//!
//! `eval` is a tiny reference evaluator of scalar trees, generic over `Scalar`, so the same trees
//! run in `f64` and in `Dual64` (the tangent shows where a cotangent would go).

use std::collections::HashMap;
use std::sync::Arc;

use summer4_expr::cond::CondNode;
use summer4_expr::expr::stage_of;
use summer4_expr::kernels::{apply_binary, apply_unary};
use summer4_expr::scalar::Dual64;
use summer4_expr::*;

struct Env<S> {
    params: HashMap<&'static str, S>,
    time: S,
}

impl<S: Scalar> Env<S> {
    fn new(params: &[(&'static str, f64)], time: f64) -> Self {
        Env {
            params: params.iter().map(|&(n, v)| (n, S::cst(v))).collect(),
            time: S::cst(time),
        }
    }
}

fn cmp(op: cond::CmpOp, a: f64, b: f64) -> bool {
    match op {
        cond::CmpOp::Lt => a < b,
        cond::CmpOp::Le => a <= b,
        cond::CmpOp::Gt => a > b,
        cond::CmpOp::Ge => a >= b,
    }
}

fn eval_cond<S: Scalar>(c: &CondNode, env: &Env<S>) -> bool {
    match c {
        CondNode::Cmp { op, lhs, rhs } => cmp(*op, eval(lhs, env).re(), eval(rhs, env).re()),
        CondNode::And(a, b) => eval_cond(a, env) && eval_cond(b, env),
        CondNode::Or(a, b) => eval_cond(a, env) || eval_cond(b, env),
        CondNode::Not(a) => !eval_cond(a, env),
    }
}

fn eval<S: Scalar>(n: &Node, env: &Env<S>) -> S {
    match n {
        Node::Const(x) => S::cst(*x),
        Node::Param(p) => env.params[&*p.parts()[0]],
        Node::Time => env.time,
        Node::Unary { op, arg } => apply_unary(*op, eval(arg, env)),
        Node::Binary { op, lhs, rhs } => apply_binary(*op, eval(lhs, env), eval(rhs, env)),
        Node::Where { cond, then, else_ } => {
            if eval_cond(cond, env) {
                eval(then, env)
            } else {
                eval(else_, env)
            }
        }
        Node::Call { f, args } => {
            let vals: Vec<[S; 1]> = args.iter().map(|a| [eval(a, env)]).collect();
            let views: Vec<&[S]> = vals.iter().map(|v| v.as_slice()).collect();
            let mut out = [S::cst(0.0)];
            S::call_dyn(&**f, &views, &mut [&mut out[..]]);
            out[0]
        }
        other => panic!("test evaluator: unsupported node {}", other.py_repr()),
    }
}

fn val<St: Stage>(e: &Expr<St>, params: &[(&'static str, f64)], t: f64) -> f64 {
    eval::<f64>(e.node(), &Env::new(params, t))
}

/// Deterministic uniform numbers in [0, 1).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

// ---- registry (X7-X9)

struct Square;
impl ElementwiseFn for Square {
    fn name(&self) -> &str {
        "test_e2::square_plus"
    }
    fn arity(&self) -> usize {
        2
    }
    fn eval<S: Scalar>(&self, a: &[S]) -> S {
        // sin(a0) * a1^2 + exp(a0)
        apply_unary(UnaryOp::Sin, a[0]) * a[1] * a[1] + apply_unary(UnaryOp::Exp, a[0])
    }
}

register_fn!(elementwise(Square));

struct SumProd {
    hand: bool,
}
impl ArrayFn for SumProd {
    fn name(&self) -> &str {
        if self.hand {
            "test_e2::sumprod_hand"
        } else {
            "test_e2::sumprod_dual"
        }
    }
    fn signature(&self, _: &[Kind]) -> Result<Arc<[FieldSpec]>, ExprError> {
        Ok(Arc::from(vec![
            FieldSpec {
                name: "sum".into(),
                kind: Kind::Scalar,
            },
            FieldSpec {
                name: "prod".into(),
                kind: Kind::Scalar,
            },
        ]))
    }
    fn eval<S: Scalar>(&self, args: &[&[S]], out: &mut [&mut [S]]) {
        out[0][0] = args[0][0] + args[0][1] + args[1][0];
        out[1][0] = args[0][0] * args[0][1] * args[1][0];
    }
    fn vjp(&self, args: &[&[f64]], ob: &[&[f64]], ab: &mut [&mut [f64]]) -> Option<()> {
        if !self.hand {
            return None;
        }
        let (a, b, c) = (args[0][0], args[0][1], args[1][0]);
        ab[0][0] += ob[0][0] + ob[1][0] * b * c;
        ab[0][1] += ob[0][0] + ob[1][0] * a * c;
        ab[1][0] += ob[0][0] + ob[1][0] * a * b;
        Some(())
    }
}

struct Single;
impl ArrayFn for Single {
    fn name(&self) -> &str {
        "test_e2::single"
    }
    fn signature(&self, _: &[Kind]) -> Result<Arc<[FieldSpec]>, ExprError> {
        Ok(Arc::from(vec![FieldSpec {
            name: "".into(),
            kind: Kind::PerCompartment,
        }]))
    }
    fn eval<S: Scalar>(&self, _: &[&[S]], _: &mut [&mut [S]]) {}
}

#[test]
fn x7_register_get_duplicate_unknown() {
    let reg = Registry::new();
    reg.register(elementwise(Square)).unwrap();
    assert_eq!(
        reg.get("test_e2::square_plus").unwrap().name(),
        Square.name()
    );
    let e = reg.register(elementwise(Square)).unwrap_err();
    assert_eq!(
        e.to_string(),
        "Function \"test_e2::square_plus\" is already registered."
    );
    let e = reg.get("nope").unwrap_err();
    assert_eq!(
        e.to_string(),
        "Unknown function \"nope\"; registered functions: test_e2::square_plus."
    );
    reg.register(arrayed(SumProd { hand: true })).unwrap();
    let names: Vec<String> = reg.names().iter().map(|n| n.to_string()).collect();
    assert_eq!(names, ["test_e2::square_plus", "test_e2::sumprod_hand"]);
}

#[test]
fn x7_inventory_registration_is_visible() {
    let f = registry().get("test_e2::square_plus").unwrap();
    assert_eq!(f.name(), "test_e2::square_plus");
    assert!(
        registry()
            .names()
            .iter()
            .any(|n| &**n == "test_e2::square_plus")
    );
    // A second registration of the same name through the global registry is a duplicate.
    assert!(registry().register(elementwise(Square)).is_err());
}

#[test]
fn x7_out_kind_and_call_nodes() {
    let f = elementwise(Square);
    assert_eq!(
        f.out_kind(&[Kind::Scalar, Kind::Scalar]).unwrap(),
        Kind::Scalar
    );
    assert_eq!(
        f.out_kind(&[Kind::Scalar, Kind::PerCompartment]).unwrap(),
        Kind::PerCompartment
    );
    assert!(matches!(
        f.out_kind(&[Kind::Scalar]),
        Err(ExprError::ArityMismatch {
            expected: 2,
            got: 1,
            ..
        })
    ));
    // A field named "" collapses; named fields give a record.
    assert_eq!(arrayed(Single).out_kind(&[]).unwrap(), Kind::PerCompartment);
    assert!(matches!(
        arrayed(SumProd { hand: true }).out_kind(&[]).unwrap(),
        Kind::Record(_)
    ));
    // Stage of a call is the join; call_nodes checks the stage.
    let e: Expr<Step> = call2(f.clone(), time(), param("a"));
    assert_eq!(stage_of(&e), StageKind::Step);
    let run: Expr<Run> = call2(f.clone(), param("a"), 2.0);
    assert_eq!(stage_of(&run), StageKind::Run);
    let bad = call_nodes::<Run>(f, vec![time().into_node(), param("a").into_node()]);
    assert!(matches!(bad, Err(ExprError::StageMismatch { .. })));
}

fn fd(f: impl Fn(f64) -> f64, x: f64) -> f64 {
    let h = 1e-6;
    (f(x + h) - f(x - h)) / (2.0 * h)
}

#[test]
fn x8_elementwise_vjp_matches_finite_differences() {
    let f = elementwise(Square);
    let a = [0.3, -1.1, 2.0];
    let b = [1.7]; // broadcast
    let v = [0.5, -2.0, 1.25];
    let mut abar = [0.0; 3];
    let mut bbar = [0.0; 1];
    f.vjp(&[&a, &b], &[&v], &mut [&mut abar, &mut bbar]);
    let g = |a: f64, b: f64| a.sin() * b * b + a.exp();
    for i in 0..3 {
        let want = v[i] * fd(|x| g(x, b[0]), a[i]);
        assert!((abar[i] - want).abs() < 1e-7 * want.abs().max(1.0), "{i}");
    }
    let want_b: f64 = (0..3).map(|i| v[i] * fd(|x| g(a[i], x), b[0])).sum();
    assert!((bbar[0] - want_b).abs() < 1e-7 * want_b.abs().max(1.0));

    // Forward in f64 and Dual64 agree.
    let mut out = [0.0; 3];
    f.eval_f64(&[&a, &b], &mut [&mut out]);
    for i in 0..3 {
        assert_eq!(out[i], g(a[i], b[0]));
    }
    let da: Vec<Dual64> = a.iter().map(|&x| Dual64::new(x, 1.0)).collect();
    let db = [Dual64::new(b[0], 0.0)];
    let mut dout = [Dual64::new(0.0, 0.0); 3];
    f.eval_dual(&[&da, &db], &mut [&mut dout]);
    for i in 0..3 {
        assert!((dout[i].eps - fd(|x| g(x, b[0]), a[i])).abs() < 1e-7);
    }
}

#[test]
fn x9_array_fn_default_vjp_matches_hand_vjp() {
    let hand = arrayed(SumProd { hand: true });
    let dual = arrayed(SumProd { hand: false });
    let a = [1.5, -0.7];
    let c = [2.5];
    let ob = [0.4];
    let ob2 = [-1.3];
    let (mut h0, mut h1) = ([0.0; 2], [0.0; 1]);
    let (mut d0, mut d1) = ([0.0; 2], [0.0; 1]);
    hand.vjp(&[&a, &c], &[&ob, &ob2], &mut [&mut h0, &mut h1]);
    dual.vjp(&[&a, &c], &[&ob, &ob2], &mut [&mut d0, &mut d1]);
    for (x, y) in h0.iter().chain(&h1).zip(d0.iter().chain(&d1)) {
        assert!((x - y).abs() < 1e-13, "{x} {y}");
    }
    // Accumulates rather than overwrites.
    dual.vjp(&[&a, &c], &[&ob, &ob2], &mut [&mut d0, &mut d1]);
    assert!((d0[0] - 2.0 * h0[0]).abs() < 1e-13);
}

// ---- conditions

#[test]
fn smooth_gt_band_edges_and_monotone() {
    let (at, w) = (3.0, 2.0);
    let c = time().gt(at, w);
    let weight = c.weight();
    let p = [];
    assert_eq!(val(&weight, &p, at - w / 2.0 - 1e-9), 0.0);
    assert_eq!(val(&weight, &p, at + w / 2.0 + 1e-9), 1.0);
    assert_eq!(val(&weight, &p, at), 0.5);
    let mut prev = -1.0;
    for i in 0..=1000 {
        let t = 0.0 + 6.0 * i as f64 / 1000.0;
        let v = val(&weight, &p, t);
        assert!(v >= prev, "t = {t}");
        prev = v;
    }
    // lt is 1 - gt.
    let lt = time().lt(at, w).weight();
    for t in [1.0, 2.5, 3.0, 3.4, 5.0] {
        assert_eq!(val(&lt, &p, t), 1.0 - val(&weight, &p, t));
    }
}

#[test]
fn stages_of_conditions() {
    fn step_cond(_: &SoftCond<Step>) {}
    fn run_cond(_: &SoftCond<Run>) {}
    step_cond(&time().gt(param("t0"), param("w")));
    step_cond(&param("a").gt(time(), 1.0));
    run_cond(&param("a").gt(1.0, 2.0));
    run_cond(&param("a").lt(param("b"), 0.5));
    step_cond(&(param("a").gt(1.0, 2.0) & time().gt(5.0, 1.0)));
    let e: Expr<Step> = where_(time().gt(1.0, 1.0), param("a"), 2.0);
    assert_eq!(stage_of(&e), StageKind::Step);
    let h: Expr<Run> = where_(hard::gt(param("a"), 1.0), 3.0, param("b"));
    assert_eq!(stage_of(&h), StageKind::Run);
}

#[test]
fn ramp_orders_match_polynomials() {
    let at = 1.0;
    for &x in &[0.6, 0.85, 1.0, 1.2, 1.4] {
        let u: f64 = ((x - at) / 1.0 + 0.5_f64).clamp(0.0, 1.0);
        let one = ramp(time(), at, 1.0, RampOrder::One);
        let two = ramp(time(), at, 1.0, RampOrder::Two);
        assert_eq!(val(&one, &[], x), u * u * (3.0 - 2.0 * u));
        assert_eq!(
            val(&two, &[], x),
            (u * u * u) * ((10.0 - 15.0 * u) + 6.0 * u * u)
        );
    }
}

#[test]
fn soft_algebra_5_4() {
    let mut rng = Lcg(7);
    let near = |a: f64, b: f64| (a - b).abs() <= 1e-15 * a.abs().max(b.abs()).max(1.0);
    for _ in 0..1000 {
        let x1 = rng.next() * 3.0 - 1.0;
        let x2 = rng.next() * 3.0 - 1.0;
        let (a, b) = (rng.next() * 10.0 - 5.0, rng.next() * 10.0 - 5.0);
        let p = [("x1", x1), ("x2", x2), ("a", a), ("b", b)];
        let mk = || (param("x1").gt(0.5, 1.0), param("x2").lt(0.4, 1.0));
        let w1 = val(&mk().0.weight(), &p, 0.0);
        let w2 = val(&mk().1.weight(), &p, 0.0);
        assert!((0.0..=1.0).contains(&w1) && (0.0..=1.0).contains(&w2));

        // !!c == c
        let (c1, _) = mk();
        assert!(near(val(&(!!c1).weight(), &p, 0.0), w1));
        // De Morgan.
        let or = val(&(mk().0 | mk().1).weight(), &p, 0.0);
        let dm = val(&(!(!mk().0 & !mk().1)).weight(), &p, 0.0);
        assert!(near(or, dm), "{or} {dm}");
        // Bounds.
        let and = val(&(mk().0 & mk().1).weight(), &p, 0.0);
        assert!(and >= 0.0 && and <= w1.min(w2) + 1e-16);
        assert!(or >= w1.max(w2) - 1e-16 && or <= 1.0 + 1e-16);
        // where_(c, a, a) = a.
        let same = where_(mk().0, param("a"), param("a"));
        assert!(near(val(&same, &p, 0.0), a));
        // Blend value.
        let bl = where_(mk().0, param("a"), param("b"));
        assert!(near(val(&bl, &p, 0.0), w1 * a + (1.0 - w1) * b));
    }
    // Weight exactly 1 or 0 gives a or b bitwise.
    let p = [("x1", 100.0), ("a", 1.2345678901234567), ("b", -9.87654321)];
    let hi = where_(param("x1").gt(0.5, 1.0), param("a"), param("b"));
    assert_eq!(val(&hi, &p, 0.0), 1.2345678901234567);
    let lo = where_(param("x1").lt(0.5, 1.0), param("a"), param("b"));
    assert_eq!(val(&lo, &p, 0.0), -9.87654321);
    // A non-finite branch leaks through a zero weight, unlike a hard select.
    let p = [("x1", 100.0), ("a", f64::INFINITY), ("b", 1.0)];
    let leak = where_(param("x1").lt(0.5, 1.0), param("a"), param("b"));
    assert!(val(&leak, &p, 0.0).is_nan());
    let sel = where_(hard::lt(param("x1"), 0.5), param("a"), param("b"));
    assert_eq!(val(&sel, &p, 0.0), 1.0);
}

#[test]
fn window_is_gt_and_lt_structurally() {
    let x = time();
    let (s, e) = (param("s"), param("e"));
    let w = param("w");
    let composed = (x.gt(&s, &w) & x.lt(&e, &w)).weight();
    let win = window(&x, &s, &e, &w, RampOrder::Two);
    assert_eq!(**composed.node(), **win.node());
    let p = [("s", 2.0), ("e", 6.0), ("w", 1.5)];
    for t in [0.0, 1.9, 2.0, 3.3, 5.5, 6.2, 9.0] {
        assert_eq!(val(&composed, &p, t).to_bits(), val(&win, &p, t).to_bits());
    }
    // End before start: window is identically 0 up to rounding.
    let rev = window(time(), 6.0, 2.0, 1.5, RampOrder::Two);
    assert!(val(&rev, &[], 4.0) <= 0.0 + 1e-300);
}

#[test]
fn staircase_plateaus_and_errors() {
    let times = vec![constant(5.0), constant(1.0), constant(3.0)];
    let levels = vec![constant(0.0), constant(1.0), constant(0.5), constant(2.0)];
    let st = staircase(time(), times, levels, 1.0, RampOrder::Two).unwrap();
    // Plateaus of unordered times: t < 0.5 -> levels[0]; others per the formula.
    assert_eq!(val(&st, &[], -3.0), 0.0);
    // After all ramps: 0 + (1-0) + (0.5-1) + (2-0.5) = 2.
    assert_eq!(val(&st, &[], 20.0), 2.0);

    // Ordered times: bitwise plateaus and bounds.
    let ordered = staircase(
        time(),
        vec![constant(1.0), constant(3.0), constant(5.0)],
        vec![constant(0.0), constant(1.0), constant(0.5), constant(2.0)],
        0.5,
        RampOrder::Two,
    )
    .unwrap();
    for (t, want) in [(-1.0, 0.0), (2.0, 1.0), (4.0, 0.5), (7.0, 2.0)] {
        assert_eq!(
            val(&ordered, &[], t).to_bits(),
            f64::to_bits(want),
            "t = {t}"
        );
    }
    for i in 0..=800 {
        let v = val(&ordered, &[], i as f64 * 0.01);
        assert!((0.0..=2.0).contains(&v) || v.abs() < 1e-12 || (v - 2.0).abs() < 1e-12);
    }

    let e = staircase(
        time(),
        vec![constant(1.0)],
        vec![constant(0.0)],
        1.0,
        RampOrder::One,
    )
    .unwrap_err();
    assert_eq!(
        e,
        ExprError::StaircaseLengths {
            times: 1,
            levels: 1
        }
    );
    assert!(e.to_string().contains("got 1 times and 1 levels"), "{e}");
    let e = staircase::<_, Run, f64>(time(), vec![], vec![constant(0.0)], 1.0, RampOrder::One);
    assert!(e.is_err());
}

#[test]
fn hard_cond_semantics_and_vjp_routing() {
    // Values.
    let p = [("c", 2.0), ("x", 10.0), ("y", 20.0)];
    let t = |c: hard::Cond<Run>| val(&where_(c, 1.0, 0.0), &p, 0.0);
    assert_eq!(t(hard::gt(param("c"), 2.0)), 0.0);
    assert_eq!(t(hard::ge(param("c"), 2.0)), 1.0);
    assert_eq!(t(hard::lt(param("c"), 2.0)), 0.0);
    assert_eq!(t(hard::le(param("c"), 2.0)), 1.0);
    assert_eq!(
        t(hard::gt(param("c"), 1.0) & hard::lt(param("c"), 5.0)),
        1.0
    );
    assert_eq!(
        t(hard::gt(param("c"), 5.0) | hard::lt(param("c"), 1.0)),
        0.0
    );
    assert_eq!(t(!hard::gt(param("c"), 5.0)), 1.0);
    // NaN is false; its negation is true.
    let nanp = [("c", f64::NAN)];
    let tn = |c: hard::Cond<Run>| val(&where_(c, 1.0, 0.0), &nanp, 0.0);
    assert_eq!(tn(hard::gt(param("c"), 1.0)), 0.0);
    assert_eq!(tn(!hard::gt(param("c"), 1.0)), 1.0);

    // as_weight is exactly 0 or 1.
    let w = hard::gt(param("x"), param("y")).as_weight();
    assert_eq!(val(&w, &p, 0.0), 0.0);
    let w = hard::lt(param("x"), param("y")).as_weight();
    assert_eq!(val(&w, &p, 0.0), 1.0);
    // soft.weight() * hard.as_weight() compiles and multiplies.
    let both = time().gt(1.0, 1.0).weight() * hard::gt(time(), 0.0).as_weight();
    assert_eq!(val(&both, &[], 5.0), 1.0);

    // Tangent routing (the dual-number image of the cotangent): taken branch gets it, the other
    // and the condition's operands get none.
    let e = hard::where_(
        hard::gt(param("c"), 1.0),
        param("x") * 3.0,
        param("y") * 5.0,
    );
    let seeded = |seed: &str| {
        let mut env = Env::<Dual64>::new(&[], 0.0);
        for (n, v) in [("c", 2.0), ("x", 10.0), ("y", 20.0)] {
            env.params
                .insert(n, Dual64::new(v, if n == seed { 1.0 } else { 0.0 }));
        }
        eval(e.node(), &env).eps
    };
    assert_eq!(seeded("x"), 3.0);
    assert_eq!(seeded("y"), 0.0);
    assert_eq!(seeded("c"), 0.0);
}
