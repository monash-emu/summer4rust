//! Card H1 in `summer4-expr`: factory validation, node structure and kinds, the rules' hand VJPs
//! against the dual-number fallback, and E2's ramps, windows and staircases against `smooth.py`
//! (summer4 commit `fab4fa8`).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use serde_json::Value;
use summer4_expr::expr::stage_of;
use summer4_expr::hermite::{DynRule, Rule, RuleKey, Ruled};
use summer4_expr::kernels::{apply_binary, apply_unary};
use summer4_expr::scalar::Dual64;
use summer4_expr::*;
use summer4_taxonomy::{Property, PropertyMap};

// ---- factory, nodes, kinds, stages

fn new(order: u8, r: RuleRef) -> Result<Hermite, ExprError> {
    Hermite::new(order, r)
}

#[test]
fn factory_validates_order_against_the_rule() {
    assert_eq!(
        new(3, rules::flat()).unwrap_err().to_string(),
        "Hermite order must be 0, 1 or 2, got 3."
    );
    assert_eq!(
        new(2, rules::spline()).unwrap_err().to_string(),
        "spline is implemented for order=1 (cubic) only"
    );
    assert_eq!(
        new(2, rules::monotone(1e-9)).unwrap_err().to_string(),
        "monotone is implemented for order=1 only"
    );
    for (r, o) in [
        (rules::flat(), 2),
        (rules::centred(), 2),
        (rules::spline(), 1),
        (rules::monotone(1e-9), 1),
        (rules::spline(), 0),
    ] {
        assert_eq!(new(o, r).unwrap().continuity(), o);
    }
}

fn knots(n: usize) -> (Vec<Expr<Run>>, Vec<Expr<Run>>) {
    let xs = (0..n).map(|i| constant(i as f64)).collect();
    let ys = (0..n).map(|i| param(&format!("y{i}"))).collect();
    (xs, ys)
}

#[test]
fn call_validation_errors() {
    let h = new(2, rules::centred()).unwrap();
    let (xs, ys) = knots(3);
    // One knot.
    assert_eq!(
        h.call(time(), vec![constant(0.0)], vec![param("y0")])
            .unwrap_err()
            .to_string(),
        "Hermite interpolation requires at least two breakpoints, got 1."
    );
    // Lengths.
    assert_eq!(
        h.call(time(), xs.clone(), ys[..2].to_vec())
            .unwrap_err()
            .to_string(),
        "Hermite requires len(values) == len(breakpoints); got 2 vs 3."
    );
    // Constant breakpoints must increase.
    let bad = vec![constant(0.0), constant(2.0), constant(1.0)];
    assert_eq!(
        h.call(time(), bad, ys.clone()).unwrap_err().to_string(),
        "breakpoints must be strictly increasing."
    );
    assert!(h.call(time(), xs, ys).is_ok());
}

struct World {
    pmap: PropertyMap,
    layout: ParamLayout,
    age: Property,
}

fn world() -> World {
    let age = Property::new("age", ["young", "old"]).unwrap();
    let pmap = PropertyMap::from_properties(std::slice::from_ref(&age)).unwrap();
    let p = |n: &str| ParamPath::from_name(n);
    let shapes: BTreeMap<ParamPath, Vec<usize>> = BTreeMap::from([
        (p("tab"), vec![4, 2]),
        (p("v4"), vec![4]),
        (p("bad"), vec![3]),
        (p("x0"), vec![]),
        (p("x1"), vec![]),
        (p("x2"), vec![]),
        (p("x3"), vec![]),
        (p("beta"), vec![]),
    ]);
    let layout = ParamLayout::new(
        ["tab", "v4", "bad", "x0", "x1", "x2", "x3", "beta"]
            .iter()
            .map(|n| p(n)),
        &shapes,
    )
    .unwrap();
    World { pmap, layout, age }
}

fn kind_of(w: &World, e: &NodeRef) -> Result<Kind, ExprError> {
    let flows = |_: &str| None;
    let cx = KindCtx {
        pmap: &w.pmap,
        params: &w.layout,
        flows: &flows,
    };
    infer(e, &cx, &mut KindMemo::new())
}

#[test]
fn nodes_kinds_and_stages() {
    let w = world();
    let h = new(2, rules::centred()).unwrap();
    let bps = || (0..4).map(|i| param(&format!("x{i}"))).collect::<Vec<_>>();
    // Scalar knots as expressions: the result is a scalar, stage Step because of `time()`.
    let vals: Vec<Expr<Run>> = (0..4).map(|_| param("beta")).collect();
    let e = h.call(time(), bps(), vals).unwrap();
    assert_eq!(stage_of(&e), StageKind::Step);
    assert_eq!(kind_of(&w, e.node()).unwrap(), Kind::Scalar);
    let Node::HermiteInterp { derivs, order, .. } = &**e.node() else {
        panic!("expected HermiteInterp");
    };
    assert_eq!(*order, 2);
    // Its derivs node is run stage and has shape (order, n).
    assert_eq!(summer4_expr::stage::stage(derivs), StageKind::Run);
    assert_eq!(kind_of(&w, derivs).unwrap(), Kind::array(&[2, 4]));

    // An array of values with K columns.
    let arr = h.call_array(time(), bps(), param("tab")).unwrap();
    assert_eq!(kind_of(&w, arr.node()).unwrap(), Kind::array(&[2]));
    let Node::HermiteInterp { derivs, .. } = &**arr.node() else {
        unreachable!()
    };
    assert_eq!(kind_of(&w, derivs).unwrap(), Kind::array(&[2, 4, 2]));
    // Wrong length of the values vector: caught when kinds are inferred.
    let bad = h.call_array(time(), bps(), param("bad")).unwrap();
    assert!(matches!(
        kind_of(&w, bad.node()).unwrap_err(),
        ExprError::HermiteKinds { .. }
    ));
    // Explicit derivatives of the right and the wrong shape need `derivs` nodes.
    let nd = NdArray::new(&[2, 4], vec![0.0; 8]).unwrap();
    let good = h
        .call_with_derivs(time(), bps(), param("v4"), array(nd))
        .unwrap();
    assert_eq!(kind_of(&w, good.node()).unwrap(), Kind::Scalar);
    let nd = NdArray::new(&[1, 4], vec![0.0; 4]).unwrap();
    let wrong = h
        .call_with_derivs(time(), bps(), param("v4"), array(nd))
        .unwrap();
    assert!(matches!(
        kind_of(&w, wrong.node()).unwrap_err(),
        ExprError::HermiteKinds { .. }
    ));

    // A table is grouped over its property; run-stage knots, so its derivs fold.
    let vals = NdArray::new(&[3, 2], vec![0.0, 1.0, 2.0, 1.0, 0.5, 4.0]).unwrap();
    let tab = h.table(&[0.0, 1.0, 2.0], vals, &w.age, time()).unwrap();
    assert_eq!(
        kind_of(&w, tab.node()).unwrap(),
        Kind::Grouped(w.age.clone())
    );
    // Order 0 is the existing linear interpolation.
    let lin = new(0, rules::flat())
        .unwrap()
        .call(
            time(),
            vec![constant(0.0), constant(1.0)],
            vec![constant(2.0), constant(3.0)],
        )
        .unwrap();
    assert!(matches!(
        &**lin.node(),
        Node::Interp {
            kind: InterpKind::Linear,
            ..
        }
    ));
}

#[test]
fn node_identity_includes_the_rule() {
    let mk = |r: RuleRef, order: u8| {
        let (xs, ys) = knots(3);
        new(order, r).unwrap().call(time(), xs, ys).unwrap()
    };
    let a = mk(rules::centred(), 1);
    let b = mk(rules::centred(), 1);
    assert_eq!(**a.node(), **b.node());
    assert_ne!(**a.node(), *mk(rules::flat(), 1).node().as_ref());
    assert_ne!(**a.node(), *mk(rules::centred(), 2).node().as_ref());
    // Settings are part of the key.
    assert_ne!(
        **mk(rules::monotone(1e-9), 1).node(),
        *mk(rules::monotone(1e-6), 1).node().as_ref()
    );
    // Children: breakpoints, values, derivs, then arg.
    let kids = a.node().children();
    assert_eq!(kids.len(), 3 + 1 + 1 + 1);
}

// ---- hand VJP against the dual-number fallback

struct NoVjp<R: Rule>(R);
impl<R: Rule> Rule for NoVjp<R> {
    fn key(&self) -> RuleKey {
        self.0.key()
    }
    fn max_order(&self) -> u8 {
        self.0.max_order()
    }
    fn derivs<S: Scalar>(&self, xs: &[S], ys: &[S], order: u8, d: &mut [S]) {
        self.0.derivs(xs, ys, order, d);
    }
}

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

#[test]
#[allow(clippy::type_complexity)]
fn hand_vjps_match_the_dual_fallback() {
    use summer4_expr::hermite::{Centred, Flat, Monotone, Spline};
    let mut rng = Lcg(7);
    let pairs: Vec<(&str, Arc<dyn DynRule>, Arc<dyn DynRule>, u8)> = vec![
        (
            "flat",
            Arc::new(Ruled(Flat)),
            Arc::new(Ruled(NoVjp(Flat))),
            2,
        ),
        (
            "centred1",
            Arc::new(Ruled(Centred)),
            Arc::new(Ruled(NoVjp(Centred))),
            1,
        ),
        (
            "centred2",
            Arc::new(Ruled(Centred)),
            Arc::new(Ruled(NoVjp(Centred))),
            2,
        ),
        (
            "spline",
            Arc::new(Ruled(Spline)),
            Arc::new(Ruled(NoVjp(Spline))),
            1,
        ),
        (
            "monotone",
            Arc::new(Ruled(Monotone { eps_rel: 1e-9 })),
            Arc::new(Ruled(NoVjp(Monotone { eps_rel: 1e-9 }))),
            1,
        ),
    ];
    for (name, hand, fallback, order) in pairs {
        for n in [2usize, 3, 4, 7] {
            for _ in 0..5 {
                let mut xs = vec![rng.next()];
                for _ in 1..n {
                    xs.push(xs.last().unwrap() + 0.2 + rng.next());
                }
                let ys: Vec<f64> = (0..n).map(|_| 3.0 * rng.next() - 1.5).collect();
                let mut d = vec![0.0; order as usize * n];
                hand.derivs_f64(&xs, &ys, order, &mut d);
                for r in 0..order as usize {
                    d[r * n] = 0.0;
                    d[r * n + n - 1] = 0.0;
                }
                let mut db: Vec<f64> = (0..d.len()).map(|_| rng.next() - 0.5).collect();
                for r in 0..order as usize {
                    db[r * n] = 0.0;
                    db[r * n + n - 1] = 0.0;
                }
                let run = |rule: &Arc<dyn DynRule>| {
                    let (mut xb, mut yb) = (vec![0.0; n], vec![0.0; n]);
                    rule.vjp(&xs, &ys, order, &d, &db, &mut xb, &mut yb);
                    (xb, yb)
                };
                let (hx, hy) = run(&hand);
                let (fx, fy) = run(&fallback);
                let scale = hx.iter().chain(&hy).fold(1e-300f64, |m, v| m.max(v.abs()));
                for i in 0..n {
                    assert!(
                        (hx[i] - fx[i]).abs() <= 1e-12 * scale
                            && (hy[i] - fy[i]).abs() <= 1e-12 * scale,
                        "{name} n={n}: hand ({}, {}) vs dual ({}, {}) at {i}",
                        hx[i],
                        hy[i],
                        fx[i],
                        fy[i]
                    );
                }
            }
        }
    }
}

// ---- E2's ramps, windows and staircases against the reference

struct Env<S> {
    params: HashMap<String, S>,
    time: S,
}

fn eval<S: Scalar>(n: &Node, env: &Env<S>) -> S {
    match n {
        Node::Const(x) => S::cst(*x),
        Node::Param(p) => env.params[&*p.parts()[0]],
        Node::Time => env.time,
        Node::Unary { op, arg } => apply_unary(*op, eval(arg, env)),
        Node::Binary { op, lhs, rhs } => apply_binary(*op, eval(lhs, env), eval(rhs, env)),
        other => panic!("unsupported node {}", other.py_repr()),
    }
}

fn load_ramps() -> Value {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../parity/refs/smooth/ramps.json");
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn nums(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn order_of(c: &Value) -> RampOrder {
    match c["order"].as_u64().unwrap() {
        1 => RampOrder::One,
        _ => RampOrder::Two,
    }
}

/// Evaluate `e` at `t` with `params`; return the value and the tangent of each differentiated
/// name (`"t"` or a parameter).
fn val_and_grads(e: &NodeRef, t: f64, params: &[(&str, f64)], wrt: &[&str]) -> (f64, Vec<f64>) {
    let env = |seed: Option<&str>| Env::<Dual64> {
        params: params
            .iter()
            .map(|(k, v)| {
                (
                    k.to_string(),
                    Dual64::new(*v, if seed == Some(*k) { 1.0 } else { 0.0 }),
                )
            })
            .collect(),
        time: Dual64::new(t, if seed == Some("t") { 1.0 } else { 0.0 }),
    };
    let v = eval(e, &env(None)).re;
    let g = wrt.iter().map(|w| eval(e, &env(Some(*w))).eps).collect();
    (v, g)
}

#[test]
fn ramps_windows_and_staircases_match_the_reference() {
    let r = load_ramps();
    assert_eq!(r["commit"].as_str().unwrap().len(), 40);
    let mut worst_val = 0.0f64;
    let mut worst_grad = 0.0f64;
    let (mut stairs_total, mut stairs_bitwise) = (0usize, 0usize);
    for c in r["cases"].as_array().unwrap() {
        let kind = c["kind"].as_str().unwrap();
        let order = order_of(c);
        let a = &c["args"];
        let arg = |k: &str| a[k].as_f64().unwrap();
        // The expression and the names to differentiate by.
        let (expr, params, wrt): (NodeRef, Vec<(&str, f64)>, Vec<&str>) = match kind {
            "ramp" => (
                ramp(time(), param("at"), param("width"), order).into_node(),
                vec![("at", arg("at")), ("width", arg("width"))],
                vec!["t", "at", "width"],
            ),
            "window" => (
                window(time(), param("start"), param("end"), param("width"), order).into_node(),
                vec![
                    ("start", arg("start")),
                    ("end", arg("end")),
                    ("width", arg("width")),
                ],
                vec!["t", "start", "end", "width"],
            ),
            "staircase" => {
                let times: Vec<Expr<Run>> = nums(&a["times"]).into_iter().map(constant).collect();
                let levels: Vec<Expr<Run>> = nums(&a["levels"]).into_iter().map(constant).collect();
                (
                    staircase(time(), times, levels, param("width"), order)
                        .unwrap()
                        .into_node(),
                    vec![("width", arg("width"))],
                    vec!["t", "width"],
                )
            }
            other => panic!("unknown case kind {other}"),
        };
        let ts = nums(&c["t"]);
        let yref = nums(&c["y"]);
        let grefs: Vec<Vec<f64>> = wrt.iter().map(|w| nums(&c[format!("d_{w}")])).collect();
        for (j, &t) in ts.iter().enumerate() {
            let (v, g) = val_and_grads(&expr, t, &params, &wrt);
            let err = (v - yref[j]).abs();
            assert!(
                err <= 1e-15 + 1e-14 * yref[j].abs(),
                "{kind} value at t={t}: {v} vs {}",
                yref[j]
            );
            worst_val = worst_val.max(err);
            if kind == "staircase" {
                stairs_total += 1;
                stairs_bitwise += (v.to_bits() == yref[j].to_bits()) as usize;
            }
            for (i, w) in wrt.iter().enumerate() {
                let want = grefs[i][j];
                let e = (g[i] - want).abs();
                assert!(
                    e <= 1e-13 + 1e-12 * want.abs(),
                    "{kind} d/d{w} at t={t}: {} vs {want}",
                    g[i]
                );
                worst_grad = worst_grad.max(e);
            }
        }
    }
    // E2 sums `levels[0] + Σ terms` left to right in ascending order. `smooth.py` uses `jnp.sum`,
    // and on CPU that is also sequential: every staircase value, long (24 steps) included, is
    // bitwise equal. (A pairwise or lane-wise sum would differ in about two thirds of the long
    // staircase's points, as a numpy check of the reference values showed.)
    assert_eq!(
        stairs_bitwise, stairs_total,
        "staircase values not bitwise equal"
    );
    eprintln!(
        "H1 ramps parity: max value err {worst_val:e}, max grad err {worst_grad:e}; staircase values bitwise equal: {stairs_bitwise}/{stairs_total}"
    );
}
