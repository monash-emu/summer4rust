//! The post tape (card O4a): forward equals the eager `Output` evaluation of the same
//! `Expr<Post>`, and the reverse sweep passes finite-difference and adjoint-identity checks for
//! every post op, on synthetic saves (no solver).

use std::collections::HashMap;
use std::sync::Arc;

use summer4_expr::post::{IntegrateRule, Quantity, RollingHow};
use summer4_expr::stage::{StageKind, stage};
use summer4_expr::{
    Expr, NdArray, Node, NodeRef, Post, array, compartments, constant, output_ref, param, time,
};
use summer4_outputs::post_tape::PostTape;
use summer4_outputs::{AxisName, Labels, OutMeta, Output, OutputSet, Strata, TimeAxis};
use summer4_taxonomy::{Property, PropertyMap};

const T: usize = 7;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
    fn vec(&mut self, n: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..n).map(|_| lo + (hi - lo) * self.next()).collect()
    }
}

fn times() -> Vec<f64> {
    (0..T).map(|i| 0.5 * i as f64).collect()
}

struct Fixture {
    state: Property,
    age: Property,
    comp: OutMeta,
    series: OutMeta,
}

fn fixture() -> Fixture {
    let state = Property::new("state", ["S", "I", "R"]).unwrap();
    let age = Property::new("age", ["child", "adult"]).unwrap();
    let pmap = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap();
    let comp = OutMeta {
        times: TimeAxis::new(times()),
        timed: true,
        strata: Some(Strata {
            name: AxisName::Compartment,
            width: pmap.size(),
            labels: Some(Labels::Map(Arc::new(pmap))),
        }),
    };
    let series = OutMeta {
        times: TimeAxis::new(times()),
        timed: true,
        strata: None,
    };
    Fixture {
        state,
        age,
        comp,
        series,
    }
}

fn q_series() -> Quantity {
    Quantity::GroupedOutput("s".into())
}

fn meta_fn<'a>(
    f: &'a Fixture,
    qs: &'a HashMap<Arc<str>, Quantity>,
) -> impl Fn(&str) -> summer4_outputs::Result<OutMeta> + 'a {
    move |k| Ok(meta_for(f, &qs[k]))
}

fn meta_for(f: &Fixture, q: &Quantity) -> OutMeta {
    match q {
        Quantity::Compartments { .. } => f.comp.clone(),
        _ => f.series.clone(),
    }
}

/// Every post op, and the algebra, as named outputs. `(name, expression)`.
fn exprs(f: &Fixture) -> Vec<(&'static str, Expr<Post>)> {
    let comp = compartments(None);
    let s: Expr<Post> = q_series().into();
    let sel_i = comp.select(f.state.sel("I").unwrap());
    let total = comp.total();
    let by_age = comp.sum_by(&[&f.age]);
    let by_both = comp.sum_by(&[&f.age, &f.state]);
    let row = array(NdArray::vector(vec![0.8, 1.3]));
    vec![
        ("sel_i", sel_i.clone()),
        (
            "mask",
            comp.select_mask(&[true, false, true, true, false, true]),
        ),
        ("total", total.clone()),
        ("by_age", by_age.clone()),
        ("by_both", by_both),
        ("series", s.clone()),
        (
            "roll_sum",
            total.rolling(3, RollingHow::Sum, false, Some(1)),
        ),
        (
            "roll_mean_c",
            by_age.rolling(4, RollingHow::Mean, true, Some(1)),
        ),
        ("cumsum", by_age.cumsum(Some(0.5), Some(2.5))),
        ("cumsum_all", total.cumsum(None, None)),
        ("cumint", by_age.cumulative_integral(Some(0.5), None)),
        ("midpoint", s.midpoint()),
        (
            "ii_trap",
            by_age.integrate_intervals(IntegrateRule::Trapezoid),
        ),
        (
            "ii_simp",
            by_age.integrate_intervals(IntegrateRule::Simpson),
        ),
        ("int_trap", by_age.integrate(IntegrateRule::Trapezoid)),
        ("int_simp", total.integrate(IntegrateRule::Simpson)),
        ("at_times", by_age.at_times(&[0.25, 1.1, 2.9])),
        ("at", by_age.at(1.2)),
        ("exp", (&total * 0.1).exp()),
        ("tanh", (&s * 0.3).tanh()),
        ("neg_sqrt", (-(&total)).abs().sqrt()),
        ("ratio", output_ref("by_age") / output_ref("total")),
        ("sq", output_ref("total") * output_ref("total")),
        ("scalar_ops", (2.0 - &s) / 3.0 + 1.0),
        ("pow", total.powf(2.0)),
        ("maxmin", total.max(&s).min(5.0)),
        ("per_time", output_ref("by_age") - output_ref("int_trap")),
        ("closed_scalar", output_ref("by_age") * param("k")),
        ("closed_row", output_ref("sel_i") * row),
        ("refl_closed", param("k") - output_ref("series")),
        ("step_coerced", output_ref("total") + time()),
        ("const_op", output_ref("series") + constant(4.0)),
    ]
}

struct Built {
    set: OutputSet,
    names: Vec<Arc<str>>,
    tape: PostTape,
    closed_nodes: Vec<NodeRef>,
}

/// Quantity of each tape save key, via the set's bindings.
fn quantities(set: &OutputSet) -> HashMap<Arc<str>, Quantity> {
    set.bindings().into_iter().map(|(q, k)| (k, q)).collect()
}

fn build(f: &Fixture) -> Built {
    let mut set = OutputSet::new();
    for (n, e) in exprs(f) {
        set.set(n, e, true).unwrap();
    }
    let names = set.keys();
    let closed_nodes = set.closed_roots(&names).unwrap();
    let lens: Vec<usize> = closed_nodes
        .iter()
        .map(|n| match &**n {
            Node::ArrayConst(a) => a.len(),
            _ => 1,
        })
        .collect();
    let pairs: Vec<_> = closed_nodes.iter().cloned().zip(lens).collect();
    let qs = quantities(&set);
    let meta_of = meta_fn(f, &qs);
    let tape = PostTape::compile_with(&set, &names, &pairs, &meta_of).unwrap();
    Built {
        set,
        names,
        tape,
        closed_nodes,
    }
}

fn closed_values(b: &Built) -> Vec<f64> {
    b.closed_nodes
        .iter()
        .flat_map(|n| match &**n {
            Node::ArrayConst(a) => a.data.to_vec(),
            Node::Param(_) => vec![1.7],
            other => panic!("{other:?}"),
        })
        .collect()
}

fn save_values(f: &Fixture, b: &Built, rng: &mut Rng) -> Vec<Vec<f64>> {
    let qs = quantities(&b.set);
    b.tape
        .save_keys()
        .iter()
        .map(|k| {
            let m = meta_for(f, &qs[k]);
            rng.vec(m.rows() * m.cols(), 0.5, 1.5)
        })
        .collect()
}

// ---- eager reference ------------------------------------------------------------------

enum V {
    O(Output),
    N(Vec<f64>),
}

struct Cx<'a> {
    saves: HashMap<Quantity, Output>,
    done: HashMap<Arc<str>, Output>,
    closed: &'a [NodeRef],
    closed_vals: Vec<Vec<f64>>,
}

fn out(v: V) -> Output {
    match v {
        V::O(o) => o,
        V::N(_) => panic!("not an output"),
    }
}

fn eager(n: &NodeRef, cx: &Cx) -> V {
    if stage(n) != StageKind::Post {
        return match &**n {
            Node::Const(x) => V::N(vec![*x]),
            _ => {
                let i = cx.closed.iter().position(|c| **c == **n).unwrap();
                V::N(cx.closed_vals[i].clone())
            }
        };
    }
    match &**n {
        Node::Saved(q) => V::O(cx.saves[q].clone()),
        Node::OutputRef(r) => V::O(cx.done[r].clone()),
        Node::PostOp { op, arg } => V::O(out(eager(arg, cx)).apply(op).unwrap()),
        Node::Unary { op, arg } => V::O(out(eager(arg, cx)).unary(*op)),
        Node::Binary { op, lhs, rhs } => match (eager(lhs, cx), eager(rhs, cx)) {
            (V::O(a), V::O(b)) => V::O(a.binary(*op, &b).unwrap()),
            (V::O(a), V::N(c)) => V::O(a.binary_array(*op, &c, false).unwrap()),
            (V::N(c), V::O(b)) => V::O(b.binary_array(*op, &c, true).unwrap()),
            _ => panic!("two numbers"),
        },
        other => panic!("{other:?}"),
    }
}

fn eager_all(
    f: &Fixture,
    b: &Built,
    saves: &[Vec<f64>],
    closed: &[f64],
) -> HashMap<Arc<str>, Output> {
    let qs = quantities(&b.set);
    let mut smap = HashMap::new();
    for (k, v) in b.tape.save_keys().iter().zip(saves) {
        let q = qs[k].clone();
        smap.insert(q.clone(), Output::new(meta_for(f, &q), v.clone()).unwrap());
    }
    let mut at = 0;
    let closed_vals: Vec<Vec<f64>> = b
        .closed_nodes
        .iter()
        .map(|n| {
            let len = match &**n {
                Node::ArrayConst(a) => a.len(),
                _ => 1,
            };
            at += len;
            closed[at - len..at].to_vec()
        })
        .collect();
    let mut cx = Cx {
        saves: smap,
        done: HashMap::new(),
        closed: &b.closed_nodes,
        closed_vals,
    };
    for n in b.set.topo().unwrap() {
        let o = out(eager(b.set.get(&n).unwrap().node(), &cx));
        cx.done.insert(n, o);
    }
    cx.done
}

fn run_tape(
    b: &Built,
    ws: &mut summer4_outputs::post_tape::PostWs,
    saves: &[Vec<f64>],
    closed: &[f64],
) {
    let refs: Vec<&[f64]> = saves.iter().map(|v| v.as_slice()).collect();
    b.tape.forward(ws, &refs, closed).unwrap();
}

fn same(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x == y || (x.is_nan() && y.is_nan()))
}

#[test]
fn tape_forward_equals_eager_evaluation() {
    let f = fixture();
    let b = build(&f);
    let mut rng = Rng(1);
    let saves = save_values(&f, &b, &mut rng);
    let closed = closed_values(&b);
    let mut ws = b.tape.new_ws();
    run_tape(&b, &mut ws, &saves, &closed);
    let eager = eager_all(&f, &b, &saves, &closed);
    assert!(b.names.len() > 25);
    for n in &b.names {
        let want = &eager[n];
        let got = b.tape.to_output(&ws, n).unwrap();
        assert!(
            same(&got.values, &want.values),
            "{n}: {:?} vs {:?}",
            got.values,
            want.values
        );
        assert_eq!(got.dims(), want.dims(), "{n}");
        assert_eq!(got.shape(), want.shape(), "{n}");
        assert_eq!(got.labels(), want.labels(), "{n}");
        assert_eq!(got.meta.times, want.meta.times, "{n}");
    }
    // A second run on the same workspace gives the same values (nothing is carried over).
    run_tape(&b, &mut ws, &saves, &closed);
    let again = b.tape.to_output(&ws, "ratio").unwrap();
    assert!(same(&again.values, &eager["ratio"].values));
}

#[test]
fn rolling_with_default_min_periods_gives_nan_rows_like_the_eager_output() {
    let f = fixture();
    let mut set = OutputSet::new();
    set.set(
        "r",
        compartments(None)
            .total()
            .rolling(3, RollingHow::Mean, false, None),
        true,
    )
    .unwrap();
    let qs = quantities(&set);
    let meta_of = meta_fn(&f, &qs);
    let names = set.keys();
    let tape = PostTape::compile_with(&set, &names, &[], &meta_of).unwrap();
    let x: Vec<f64> = (0..T * 6).map(|i| 1.0 + i as f64).collect();
    let mut ws = tape.new_ws();
    tape.forward(&mut ws, &[&x], &[]).unwrap();
    let got = tape.output(&ws, "r").unwrap();
    assert!(got[0].is_nan() && got[1].is_nan() && !got[2].is_nan());
    let want = Output::new(f.comp.clone(), x)
        .unwrap()
        .total()
        .unwrap()
        .rolling(3, RollingHow::Mean, false, None)
        .unwrap();
    assert!(same(got, &want.values));
}

fn loss(
    b: &Built,
    ws: &mut summer4_outputs::post_tape::PostWs,
    saves: &[Vec<f64>],
    closed: &[f64],
    seeds: &[(String, Vec<f64>)],
) -> f64 {
    run_tape(b, ws, saves, closed);
    seeds
        .iter()
        .map(|(n, w)| {
            let o = b.tape.output(ws, n).unwrap();
            o.iter().zip(w).map(|(x, w)| x * w).sum::<f64>()
        })
        .sum()
}

fn seeds_for(b: &Built, rng: &mut Rng) -> Vec<(String, Vec<f64>)> {
    b.names
        .iter()
        .map(|n| {
            let m = b.tape.output_meta(n).unwrap();
            (n.to_string(), rng.vec(m.rows() * m.cols(), -1.0, 1.0))
        })
        .collect()
}

#[test]
fn vjp_matches_central_finite_differences_for_every_op() {
    let f = fixture();
    let b = build(&f);
    let mut rng = Rng(7);
    let saves = save_values(&f, &b, &mut rng);
    let closed = closed_values(&b);
    let seeds = seeds_for(&b, &mut rng);
    let mut ws = b.tape.new_ws();
    let _ = loss(&b, &mut ws, &saves, &closed, &seeds);
    let bars: Vec<(&str, &[f64])> = seeds
        .iter()
        .map(|(n, w)| (n.as_str(), w.as_slice()))
        .collect();
    let g = b.tape.vjp(&mut ws, &bars).unwrap();
    assert_eq!(g.saves.len(), saves.len());
    assert_eq!(g.closed.len(), closed.len());
    let eps = 1e-6;
    let mut worst: f64 = 0.0;
    let mut check = |analytic: f64, fd: f64, what: &str| {
        let err = (analytic - fd).abs() / (1.0 + analytic.abs().max(fd.abs()));
        worst = worst.max(err);
        assert!(err < 1e-5, "{what}: analytic {analytic} vs fd {fd}");
    };
    for i in 0..saves.len() {
        for j in 0..saves[i].len() {
            let (mut p, mut m) = (saves.clone(), saves.clone());
            p[i][j] += eps;
            m[i][j] -= eps;
            let fd = (loss(&b, &mut ws, &p, &closed, &seeds)
                - loss(&b, &mut ws, &m, &closed, &seeds))
                / (2.0 * eps);
            check(g.saves[i][j], fd, &format!("save {i}[{j}]"));
        }
    }
    for j in 0..closed.len() {
        let (mut p, mut m) = (closed.clone(), closed.clone());
        p[j] += eps;
        m[j] -= eps;
        let fd = (loss(&b, &mut ws, &saves, &p, &seeds) - loss(&b, &mut ws, &saves, &m, &seeds))
            / (2.0 * eps);
        check(g.closed[j], fd, &format!("closed {j}"));
    }
    assert!(worst < 1e-5);
}

/// Linear in the saves (no closed roots, no constants added): `<v, f(x)> = <vjp(v), x>`.
#[test]
fn linear_post_ops_pass_the_adjoint_identity() {
    let f = fixture();
    let comp = compartments(None);
    let total = comp.total();
    let by_age = comp.sum_by(&[&f.age]);
    let s: Expr<Post> = q_series().into();
    let linear: Vec<(&str, Expr<Post>)> = vec![
        ("sel", comp.select(f.state.sel("S").unwrap())),
        (
            "mask",
            comp.select_mask(&[false, true, true, false, true, true]),
        ),
        ("total", total.clone()),
        ("by_age", by_age.clone()),
        ("roll", by_age.rolling(3, RollingHow::Sum, true, Some(1))),
        ("cumsum", by_age.cumsum(Some(0.5), Some(2.0))),
        ("cumint", by_age.cumulative_integral(Some(1.0), Some(2.5))),
        ("midpoint", by_age.midpoint()),
        ("ii_t", by_age.integrate_intervals(IntegrateRule::Trapezoid)),
        ("ii_s", by_age.integrate_intervals(IntegrateRule::Simpson)),
        ("i_t", by_age.integrate(IntegrateRule::Trapezoid)),
        ("i_s", by_age.integrate(IntegrateRule::Simpson)),
        ("lerp", by_age.at_times(&[0.1, 1.3, 3.0])),
        ("at", by_age.at(2.0)),
        ("combo", 2.0 * &total - 0.5 * &s + output_ref("total")),
    ];
    let mut rng = Rng(11);
    for (name, e) in linear {
        let mut set = OutputSet::new();
        if name == "combo" {
            set.set("total", total.clone(), true).unwrap();
        }
        set.set(name, e, true).unwrap();
        let names = set.keys();
        let qs = quantities(&set);
        let meta_of = meta_fn(&f, &qs);
        let tape = PostTape::compile_with(&set, &names, &[], &meta_of).unwrap();
        let xs: Vec<Vec<f64>> = tape
            .save_keys()
            .iter()
            .map(|k| {
                let m = meta_for(&f, &qs[k]);
                rng.vec(m.rows() * m.cols(), -1.0, 1.0)
            })
            .collect();
        let refs: Vec<&[f64]> = xs.iter().map(|v| v.as_slice()).collect();
        let mut ws = tape.new_ws();
        tape.forward(&mut ws, &refs, &[]).unwrap();
        let y = tape.output(&ws, name).unwrap().to_vec();
        let v = rng.vec(y.len(), -1.0, 1.0);
        let g = tape.vjp(&mut ws, &[(name, &v)]).unwrap();
        let lhs: f64 = v.iter().zip(&y).map(|(a, b)| a * b).sum();
        let rhs: f64 = g
            .saves
            .iter()
            .zip(&xs)
            .map(|(gb, x)| gb.iter().zip(x).map(|(a, b)| a * b).sum::<f64>())
            .sum();
        assert!(
            (lhs - rhs).abs() <= 1e-12 * (1.0 + lhs.abs()),
            "{name}: {lhs} vs {rhs}"
        );
    }
}

#[test]
fn compile_errors_are_the_eager_errors() {
    let f = fixture();
    let mut set = OutputSet::new();
    // at_times on a time-free output
    set.set(
        "bad",
        compartments(None)
            .total()
            .integrate(IntegrateRule::Trapezoid)
            .at_times(&[1.0]),
        true,
    )
    .unwrap();
    let qs = quantities(&set);
    let meta_of = meta_fn(&f, &qs);
    let names = set.keys();
    let e = PostTape::compile_with(&set, &names, &[], &meta_of).unwrap_err();
    assert!(
        e.to_string().contains("at_times() needs a 'time' axis"),
        "{e}"
    );

    // a run-stage root that is not among the closed roots
    let mut set = OutputSet::new();
    set.set("c", compartments(None).total() * param("k"), true)
        .unwrap();
    let qs = quantities(&set);
    let meta_of = meta_fn(&f, &qs);
    let names = set.keys();
    let e = PostTape::compile_with(&set, &names, &[], &meta_of).unwrap_err();
    assert!(e.to_string().contains("closed roots"), "{e}");

    // forward refuses mismatched inputs; reverse needs a forward first
    let mut set = OutputSet::new();
    set.set("t", compartments(None).total(), true).unwrap();
    let qs = quantities(&set);
    let meta_of = meta_fn(&f, &qs);
    let names = set.keys();
    let tape = PostTape::compile_with(&set, &names, &[], &meta_of).unwrap();
    let mut ws = tape.new_ws();
    assert!(tape.forward(&mut ws, &[&[1.0, 2.0]], &[]).is_err());
    assert!(tape.vjp(&mut ws, &[]).is_err());
}

#[test]
fn constants_alone_are_not_outputs() {
    let mut set = OutputSet::new();
    let e = set.set("c", constant(2.0), true).unwrap_err();
    assert!(e.to_string().contains("is a constant"), "{e}");
    let e = set.set("p", param("k"), true).unwrap_err();
    assert!(e.to_string().contains("is a constant"), "{e}");
}
