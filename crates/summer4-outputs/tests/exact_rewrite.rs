//! Exact-observation rewrite tests (spec cumulative-outputs.md section 6.3, card X2): the
//! structure of the rewritten P9 set, its bindings, what stays untouched, the rolling rules and
//! the planned index tables. End-to-end runs are card X3's.

#[path = "common/p9.rs"]
mod p9;

use std::sync::Arc;

use summer4_expr::post::{IncRow, IntegrateRule, PostOpKind, Quantity, RollingHow};
use summer4_expr::stage::{StageKind, stage};
use summer4_expr::{BinaryOp, F64Bits, Node, compartments, flow_mass, output_ref, param};
use summer4_model::SavePlan;
use summer4_outputs::kernels::{ROW_NAN, ROW_ZERO};
use summer4_outputs::plan::{Kernel, plan_op};
use summer4_outputs::{Observation, OutMeta, OutputSet, TimeAxis};
use summer4_parity::p9::{age_traits, groups};
use summer4_parity::prop;
use summer4_taxonomy::EdgeSelector;

const NAMES: [&str; 3] = ["cases_0_19", "cases_20_59", "cases_60p"];

#[test]
fn p9_rewrite_shape() {
    let set = p9::output_set_exact(16);
    let report = set.exact_report();
    let expect: Vec<(Arc<str>, &str)> = NAMES
        .iter()
        .map(|n| (Arc::from(*n), "integrate_intervals"))
        .collect();
    assert_eq!(report.exact, expect);
    assert!(report.kept.is_empty());

    let traits = age_traits(16);
    let tr: Vec<&str> = traits.iter().map(String::as_str).collect();
    let age = prop("age", &tr);
    let eff = set.effective();
    for ((name, (_, bands)), full) in NAMES.iter().zip(groups(16)).zip(NAMES) {
        assert_eq!(*name, full);
        let sel = EdgeSelector::Dest(age.isin(&bands).unwrap());
        let node = eff.get(name).unwrap().node().clone();
        // The time-free factor sits on the cumulative series, under the row difference, so the
        // difference alone makes the warm-up NaN rows.
        let Node::PostOp { op, arg: scaled } = &*node else {
            panic!("{name}: not an increment op: {node:?}");
        };
        assert_eq!(
            *op,
            PostOpKind::IntervalIncrements {
                rule: IntegrateRule::Trapezoid,
                window: 7,
                min_periods: 7
            }
        );
        let Node::Binary { op, lhs: arg, rhs } = &**scaled else {
            panic!("{name}: increments do not scale a binary node: {scaled:?}");
        };
        assert_eq!(*op, summer4_expr::BinaryOp::Mul);
        assert!(matches!(&**rhs, Node::Param(_)), "{name}: rhs");
        let Node::Saved(Quantity::FlowCumulative {
            flows,
            where_,
            group_by,
            total,
        }) = &**arg
        else {
            panic!("{name}: leaf is not FlowCumulative: {arg:?}");
        };
        assert_eq!(flows.as_slice(), [Arc::<str>::from("onset")]);
        assert_eq!(where_.as_ref(), Some(&sel));
        assert!(group_by.is_none());
        assert!(*total);
    }
}

#[test]
fn p9_bindings() {
    let set = p9::output_set_exact(16);
    let plan = set.plan(&SavePlan::default()).unwrap();
    let keys: Vec<&str> = plan.requests.keys().map(|k| &**k).collect();
    assert_eq!(
        keys,
        [
            "onset",
            "cases_0_19__cumulative",
            "cases_20_59__cumulative",
            "cases_60p__cumulative"
        ]
    );
    assert!(matches!(
        plan.requests["onset"].what,
        Quantity::FlowMass { .. }
    ));
    for k in &keys[1..] {
        assert!(
            matches!(plan.requests[*k].what, Quantity::FlowCumulative { .. }),
            "{k}"
        );
    }
}

#[test]
fn trapezoid_is_untouched() {
    let reference = p9::output_set(16);
    let toggled = p9::output_set_exact(16).with_observation(Observation::Trapezoid);
    assert_eq!(toggled.observation(), Observation::Trapezoid);
    assert_eq!(toggled.exact_report(), Default::default());
    assert_eq!(reference.exact_report(), Default::default());
    assert_eq!(toggled.bindings(), reference.bindings());
    let (pa, pb) = (
        toggled.plan(&SavePlan::default()).unwrap(),
        reference.plan(&SavePlan::default()).unwrap(),
    );
    let whats = |p: &SavePlan| -> Vec<(Arc<str>, Quantity)> {
        p.requests
            .iter()
            .map(|(k, r)| (k.clone(), r.what.clone()))
            .collect()
    };
    assert_eq!(whats(&pa), whats(&pb));
    for n in reference.keys() {
        assert_eq!(
            **toggled.effective().get(&n).unwrap().node(),
            **reference.get(&n).unwrap().node(),
            "{n}"
        );
    }
}

#[test]
fn non_flow_kept() {
    let mut set = OutputSet::new().with_observation(Observation::Exact);
    set.set(
        "comp",
        compartments(None)
            .total()
            .integrate_intervals(IntegrateRule::Trapezoid),
        true,
    )
    .unwrap();
    set.set(
        "arith",
        (flow_mass("f").total() * 2.0).integrate_intervals(IntegrateRule::Trapezoid),
        true,
    )
    .unwrap();
    let report = set.exact_report();
    assert!(report.exact.is_empty());
    let expect: Vec<(Arc<str>, &str)> = vec![
        (Arc::from("comp"), "integrate_intervals"),
        (Arc::from("arith"), "integrate_intervals"),
    ];
    assert_eq!(report.kept, expect);
    for n in ["comp", "arith"] {
        assert_eq!(
            **set.effective().get(n).unwrap().node(),
            **set.get(n).unwrap().node(),
            "{n}"
        );
    }
}

#[test]
fn multi_flow_ungrouped_is_summed() {
    let multi = summer4_expr::Expr::<summer4_expr::Post>::from_node(Arc::new(Node::Saved(
        Quantity::FlowMass {
            flows: [Arc::<str>::from("a"), Arc::<str>::from("b")]
                .into_iter()
                .collect(),
            where_: None,
            group_by: None,
        },
    )))
    .unwrap();
    let mut set = OutputSet::new().with_observation(Observation::Exact);
    set.set(
        "m",
        multi.integrate_intervals(IntegrateRule::Trapezoid),
        true,
    )
    .unwrap();
    let report = set.exact_report();
    assert_eq!(report.exact.len(), 1);
    assert!(report.kept.is_empty());
    let eff = set.effective();
    let Node::PostOp { arg, .. } = &**eff.get("m").unwrap().node() else {
        panic!("not a post op");
    };
    let Node::Saved(Quantity::FlowCumulative { flows, total, .. }) = &**arg else {
        panic!("leaf is not FlowCumulative: {arg:?}");
    };
    assert_eq!(flows.len(), 2);
    assert!(*total);
}

#[test]
fn set_after_effective_clone_rewrites_the_new_output() {
    let q = || {
        flow_mass("f")
            .total()
            .integrate_intervals(IntegrateRule::Trapezoid)
    };
    let mut set = OutputSet::new().with_observation(Observation::Exact);
    set.set("a", q(), true).unwrap();
    let mut owned = set.effective().into_owned();
    owned.set("b", q(), true).unwrap();
    // "a" was rewritten already; only the new "b" still holds a quadrature.
    let expect: Vec<(Arc<str>, &str)> = vec![(Arc::from("b"), "integrate_intervals")];
    assert_eq!(owned.exact_report().exact, expect);
    let eff = owned.effective();
    assert_eq!(inc_params(eff.get("b").unwrap().node()), Some((1, 1)));
    assert!(matches!(
        &**eff.get("b").unwrap().node(),
        Node::PostOp {
            op: PostOpKind::IntervalIncrements { .. },
            ..
        }
    ));
}

/// The window and min_periods of the first `IntervalIncrements` found under `node`.
fn inc_params(node: &Node) -> Option<(usize, usize)> {
    if let Node::PostOp {
        op:
            PostOpKind::IntervalIncrements {
                window,
                min_periods,
                ..
            },
        ..
    } = node
    {
        return Some((*window, *min_periods));
    }
    node.children().into_iter().find_map(|c| inc_params(c))
}

fn is_rolling(node: &Node) -> bool {
    matches!(
        node,
        Node::PostOp {
            op: PostOpKind::Rolling { .. },
            ..
        }
    )
}

fn effective_of(e: summer4_expr::Expr<summer4_expr::Post>) -> (summer4_expr::NodeRef, usize) {
    let mut set = OutputSet::new().with_observation(Observation::Exact);
    set.set("c", e, true).unwrap();
    let eff = set.effective();
    let node = eff.get("c").unwrap().node().clone();
    let n = set.exact_report().exact.len();
    (node, n)
}

#[test]
fn rolling_rules() {
    let inc = || {
        flow_mass("f")
            .total()
            .integrate_intervals(IntegrateRule::Trapezoid)
    };
    // not telescoped: centred, mean, min_periods = 0
    for e in [
        inc().rolling(7, RollingHow::Sum, true, None),
        inc().rolling(7, RollingHow::Mean, false, None),
        inc().rolling(7, RollingHow::Sum, false, Some(0)),
    ] {
        let (node, exact) = effective_of(e);
        assert_eq!(exact, 1);
        assert!(is_rolling(&node), "{node:?}");
        assert_eq!(inc_params(&node), Some((1, 1)));
    }
    // telescoped with min_periods 3
    let (node, _) = effective_of(inc().rolling(7, RollingHow::Sum, false, Some(3)));
    assert!(!is_rolling(&node));
    assert_eq!(inc_params(&node), Some((7, 3)));
    // default min_periods is the window
    let (node, _) = effective_of(inc().rolling(7, RollingHow::Sum, false, None));
    assert_eq!(inc_params(&node), Some((7, 7)));
    // through both time-free factors
    let e = (inc() / 2.0 * param("rho")).rolling(7, RollingHow::Sum, false, None);
    let (node, _) = effective_of(e);
    assert!(!is_rolling(&node));
    assert_eq!(inc_params(&node), Some((7, 7)));
    // The factors (`/ 2`, `* rho`) are applied to the cumulative series under the increments.
    let Node::PostOp { arg, .. } = &*node else {
        panic!("{node:?}");
    };
    let Node::Binary { lhs, .. } = &**arg else {
        panic!("{arg:?}");
    };
    assert!(matches!(&**lhs, Node::Binary { .. }));
    // through an output reference
    let mut set = OutputSet::new().with_observation(Observation::Exact);
    set.set("inc", inc(), true).unwrap();
    set.set(
        "w",
        (output_ref("inc") * param("rho")).rolling(7, RollingHow::Sum, false, None),
        true,
    )
    .unwrap();
    let eff = set.effective();
    assert_eq!(
        inc_params(eff.get("w").unwrap().node()),
        Some((7, 7)),
        "reference seen through"
    );
    // the referenced output keeps its one-panel form
    assert_eq!(inc_params(eff.get("inc").unwrap().node()), Some((1, 1)));
}

fn meta(times: &[f64]) -> OutMeta {
    OutMeta {
        times: TimeAxis::new(times.to_vec()),
        timed: true,
        strata: None,
    }
}

fn row_diff(m: &OutMeta, op: &PostOpKind) -> (OutMeta, Vec<u32>, Vec<u32>) {
    let (out, ins) = plan_op(m, op).unwrap();
    let Kernel::RowDiff { hi, lo } = ins.kernel else {
        panic!("not RowDiff");
    };
    (out, hi.to_vec(), lo.to_vec())
}

fn err(m: &OutMeta, op: PostOpKind) -> String {
    plan_op(m, &op).unwrap_err().to_string()
}

#[test]
fn post_factor_not_moved_below_increment() {
    // After coerce, Post trees have no Step nodes; a compartments total is Post (not Run), so
    // `is_time_free` is false and the telescope must not peel it under the increment.
    let inc = flow_mass("f")
        .total()
        .integrate_intervals(IntegrateRule::Trapezoid);
    let factor = compartments(None).total();
    let e = (inc * factor).rolling(7, RollingHow::Sum, false, None);
    let (node, exact) = effective_of(e);
    assert_eq!(exact, 1);
    assert!(
        is_rolling(&node),
        "rolling stays when the factor is Post: {node:?}"
    );
    let Node::PostOp { arg, .. } = &*node else {
        panic!("{node:?}");
    };
    let Node::Binary {
        op: BinaryOp::Mul,
        lhs,
        rhs,
    } = &**arg
    else {
        panic!("expected mul of increments × post factor: {arg:?}");
    };
    let (inc_side, factor_side) = if inc_params(lhs) == Some((1, 1)) {
        (lhs, rhs)
    } else if inc_params(rhs) == Some((1, 1)) {
        (rhs, lhs)
    } else {
        panic!("one-panel increments stay above the rolling: {arg:?}");
    };
    assert_eq!(
        stage(factor_side),
        StageKind::Post,
        "factor is not time-free (Run): {factor_side:?}"
    );
    assert!(
        matches!(
            &**factor_side,
            Node::PostOp {
                op: PostOpKind::Total,
                ..
            }
        ),
        "post factor remains a Total outside the increment: {factor_side:?}"
    );
    let Node::PostOp { arg: cum, .. } = &**inc_side else {
        panic!("{inc_side:?}");
    };
    assert!(
        matches!(&**cum, Node::Saved(Quantity::FlowCumulative { .. })),
        "increment leaf has no factor below it: {cum:?}"
    );
}

#[test]
fn div_numerator_factor_stays_above_increment() {
    // `a / increment` must not move `a` below the increment (only a divisor factor may).
    let e = (param("a")
        / flow_mass("f")
            .total()
            .integrate_intervals(IntegrateRule::Trapezoid))
    .rolling(7, RollingHow::Sum, false, None);
    let (node, _) = effective_of(e);
    assert!(is_rolling(&node), "rolling stays: {node:?}");
    let Node::PostOp { arg, .. } = &*node else {
        panic!("{node:?}");
    };
    let Node::Binary {
        op: BinaryOp::Div,
        lhs,
        rhs,
    } = &**arg
    else {
        panic!("expected a / increments above the rolling arg: {arg:?}");
    };
    assert!(
        matches!(&**lhs, Node::Param(_)),
        "numerator stays a param: {lhs:?}"
    );
    assert_eq!(
        inc_params(rhs),
        Some((1, 1)),
        "increments stay one-panel under the div"
    );
}

#[test]
fn nested_factors_rewrite_below_increment() {
    // `a * (b * rolling_sum)` → IntervalIncrements(a * (b * cumulative)), same order as the
    // full path's peel (outermost factor outermost under the increment).
    let inc = flow_mass("f")
        .total()
        .integrate_intervals(IntegrateRule::Trapezoid);
    let e = (param("a") * (param("b") * inc)).rolling(7, RollingHow::Sum, false, None);
    let (node, _) = effective_of(e);
    assert!(!is_rolling(&node));
    assert_eq!(inc_params(&node), Some((7, 7)));
    let Node::PostOp { arg, .. } = &*node else {
        panic!("{node:?}");
    };
    let Node::Binary {
        op: BinaryOp::Mul,
        lhs: a,
        rhs: inner,
    } = &**arg
    else {
        panic!("outer factor under increment: {arg:?}");
    };
    assert!(matches!(&**a, Node::Param(_)), "outer a: {a:?}");
    let Node::Binary {
        op: BinaryOp::Mul,
        lhs: b,
        rhs: cum,
    } = &**inner
    else {
        panic!("inner factor: {inner:?}");
    };
    assert!(matches!(&**b, Node::Param(_)), "inner b: {b:?}");
    assert!(
        matches!(&**cum, Node::Saved(Quantity::FlowCumulative { .. })),
        "leaf: {cum:?}"
    );
}

#[test]
fn plan_rows() {
    const N: u32 = ROW_NAN;
    const Z: u32 = ROW_ZERO;
    let t8: Vec<f64> = (0..8).map(f64::from).collect();
    let m8 = meta(&t8);
    let (out, hi, lo) = row_diff(
        &m8,
        &PostOpKind::IntervalIncrements {
            rule: IntegrateRule::Trapezoid,
            window: 3,
            min_periods: 3,
        },
    );
    assert_eq!(hi, [1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(lo, [N, N, 0, 1, 2, 3, 4]);
    assert_eq!(out.times.values.to_vec(), t8[1..].to_vec());

    let t9: Vec<f64> = (0..9).map(f64::from).collect();
    let (out, hi, lo) = row_diff(
        &meta(&t9),
        &PostOpKind::IntervalIncrements {
            rule: IntegrateRule::Simpson,
            window: 1,
            min_periods: 1,
        },
    );
    assert_eq!(hi, [2, 4, 6, 8]);
    assert_eq!(lo, [0, 2, 4, 6]);
    assert_eq!(out.times.values.to_vec(), vec![2.0, 4.0, 6.0, 8.0]);

    let (_, hi, lo) = row_diff(
        &m8,
        &PostOpKind::CumulativeIncrement {
            start: Some(F64Bits(2.0)),
            end: Some(F64Bits(5.0)),
        },
    );
    assert_eq!(hi, [Z, Z, 2, 3, 4, 5, Z, Z]);
    assert_eq!(lo, [2; 8]);

    let (out, hi, lo) = row_diff(&m8, &PostOpKind::TotalIncrement(IntegrateRule::Trapezoid));
    assert_eq!((hi, lo), (vec![7], vec![0]));
    assert!(!out.timed);
    assert_eq!(out.times.values.to_vec(), vec![7.0]);

    // increments_at
    let rows: Arc<[IncRow]> = Arc::from(vec![
        IncRow {
            t: F64Bits(7.0),
            hi: Some(F64Bits(7.0)),
            lo: Some(F64Bits(0.0)),
        },
        IncRow {
            t: F64Bits(3.0),
            hi: None,
            lo: Some(F64Bits(0.0)),
        },
        IncRow {
            t: F64Bits(4.0),
            hi: Some(F64Bits(4.0)),
            lo: None,
        },
    ]);
    let (out, hi, lo) = row_diff(&m8, &PostOpKind::IncrementsAt(rows));
    assert_eq!((hi, lo), (vec![7, Z, 4], vec![0, 0, N]));
    assert_eq!(out.times.values.to_vec(), vec![7.0, 3.0, 4.0]);
    assert!(out.timed);

    // errors
    let one = meta(&[0.0]);
    assert_eq!(
        err(
            &one,
            PostOpKind::IntervalIncrements {
                rule: IntegrateRule::Trapezoid,
                window: 1,
                min_periods: 1
            }
        ),
        "integrate_intervals() needs at least 2 time points."
    );
    assert_eq!(
        err(&one, PostOpKind::TotalIncrement(IntegrateRule::Trapezoid)),
        "integrate() needs at least 2 time points."
    );
    assert_eq!(
        err(
            &meta(&t8),
            PostOpKind::IntervalIncrements {
                rule: IntegrateRule::Simpson,
                window: 1,
                min_periods: 1
            }
        ),
        "integrate_intervals(method='simpson') requires an odd number of time points (even \
         number of intervals), got 8."
    );
    assert_eq!(
        err(&m8, PostOpKind::TotalIncrement(IntegrateRule::Simpson)),
        "integrate(method='simpson') requires an odd number of time points (even number of \
         intervals), got 8."
    );
    assert!(
        err(
            &m8,
            PostOpKind::CumulativeIncrement {
                start: Some(F64Bits(5.0)),
                end: Some(F64Bits(2.0))
            }
        )
        .starts_with("cumulative_integral")
    );
    assert_eq!(
        err(
            &m8,
            PostOpKind::IntervalIncrements {
                rule: IntegrateRule::Trapezoid,
                window: 3,
                min_periods: 4
            }
        ),
        "rolling() min_periods must be between 1 and window."
    );
    let bad: Arc<[IncRow]> = Arc::from(vec![IncRow {
        t: F64Bits(1.0),
        hi: Some(F64Bits(0.5)),
        lo: None,
    }]);
    assert_eq!(
        err(&m8, PostOpKind::IncrementsAt(bad)),
        "increments_at: time 0.5 is not a save time of its input."
    );
}
