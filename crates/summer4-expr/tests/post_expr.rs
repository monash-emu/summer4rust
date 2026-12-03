//! `Expr<Post>`: construction, stage joins, coercion and the leaf/ref walks (decision 0001,
//! spec §6.1).

use summer4_expr::post::{IntegrateRule, OutputSelector, PostOpKind, Quantity, RollingHow};
use summer4_expr::stage::{StageKind, stage};
use summer4_expr::{
    Expr, Node, Post, Run, Step, compartments, constant, flow_mass, output_ref, param, time,
};
use summer4_taxonomy::Property;

#[test]
fn post_leaves_and_ops_have_stage_post() {
    let e = flow_mass("infection").total().midpoint();
    assert_eq!(stage(e.node()), StageKind::Post);
    assert_eq!(stage(output_ref("x").node()), StageKind::Post);
    let age = Property::new("age", ["young", "old"]).unwrap();
    let by = compartments(None).sum_by(&[&age]);
    match &**by.node() {
        Node::PostOp {
            op: PostOpKind::SumBy { props, side },
            ..
        } => {
            assert_eq!(&*props[0], "age");
            assert!(side.is_none());
        }
        n => panic!("{n:?}"),
    }
    // sum_by with no properties is the total
    let none: [&str; 0] = [];
    match &**compartments(None).sum_by(&none).node() {
        Node::PostOp {
            op: PostOpKind::Total,
            ..
        } => {}
        n => panic!("{n:?}"),
    }
}

#[test]
fn every_post_op_builds_its_kind() {
    let e = output_ref("x");
    let kinds: Vec<(Expr<Post>, &str)> = vec![
        (e.select_mask(&[true, false]), "select"),
        (e.rolling(3, RollingHow::Mean, true, None), "rolling"),
        (e.cumsum(Some(1.0), None), "cumsum"),
        (
            e.cumulative_integral(None, Some(4.0)),
            "cumulative_integral",
        ),
        (e.midpoint(), "midpoint"),
        (
            e.integrate_intervals(IntegrateRule::Simpson),
            "integrate_intervals",
        ),
        (e.integrate(IntegrateRule::Trapezoid), "integrate"),
        (e.at_times(&[1.0, 2.5]), "at_times"),
        (e.at(3.0), "at"),
        (e.total(), "total"),
    ];
    for (x, name) in kinds {
        match &**x.node() {
            Node::PostOp { op, .. } => assert_eq!(op.method(), name),
            n => panic!("{n:?}"),
        }
    }
    match &**e.select_mask(&[true]).node() {
        Node::PostOp {
            op: PostOpKind::Select(OutputSelector::Mask(m)),
            ..
        } => assert_eq!(&**m, &[true]),
        n => panic!("{n:?}"),
    }
}

#[test]
fn stages_join_to_post() {
    let a: Expr<Post> = output_ref("x") * param("beta");
    let b: Expr<Post> = time() + output_ref("x");
    let c: Expr<Post> = 2.0 * output_ref("x") - constant(1.0);
    for e in [&a, &b, &c] {
        assert_eq!(stage(e.node()), StageKind::Post);
    }
    let _: Expr<Step> = time() * param("beta");
    let _: Expr<Run> = param("a") + param("b");
}

#[test]
fn coerce_saves_step_operands_and_keeps_run_operands() {
    let e = (output_ref("x") + time()) * param("beta");
    let c = e.coerce().unwrap();
    let leaves = c.leaves();
    assert_eq!(leaves.len(), 1);
    match &leaves[0] {
        Quantity::SavedExpr { expr, over } => {
            assert!(matches!(**expr, Node::Time));
            assert!(over.is_none());
        }
        q => panic!("{q:?}"),
    }
    // The run operand is untouched: still a `Param` under the multiplication.
    match &**c.node() {
        Node::Binary { rhs, .. } => assert!(matches!(**rhs, Node::Param(_))),
        n => panic!("{n:?}"),
    }
    // Idempotent.
    let c2 = c.coerce().unwrap();
    assert_eq!(**c.node(), **c2.node());
    // A step expression converted with `.into()` is already a saved leaf.
    let s: Expr<Post> = time().into();
    assert_eq!(s.leaves().len(), 1);
    assert_eq!(s.refs().len(), 0);
}

#[test]
fn leaves_and_refs_walk_in_preorder() {
    let e = output_ref("a") / output_ref("b") + flow_mass("f").total() * compartments(None).total();
    let refs: Vec<String> = e.refs().iter().map(|r| r.to_string()).collect();
    assert_eq!(refs, ["a", "b"]);
    let leaves = e.leaves();
    assert!(matches!(leaves[0], Quantity::FlowMass { .. }));
    assert!(matches!(leaves[1], Quantity::Compartments { .. }));
}

#[test]
fn only_post_nodes_make_an_output() {
    assert!(!Expr::<Post>::from(constant(2.0)).is_output());
    assert!(!Expr::<Post>::from(param("k")).is_output());
    assert!(output_ref("a").is_output());
    assert!((output_ref("a") * 2.0).is_output());
}

#[test]
fn coerce_refuses_a_post_node_it_cannot_lower() {
    // An interpolation of an output is not an output expression.
    let e = summer4_expr::linear(
        output_ref("x"),
        vec![constant(0.0), constant(1.0)],
        vec![constant(0.0), constant(1.0)],
    )
    .unwrap();
    let err = e.coerce().unwrap_err().to_string();
    assert!(
        err.contains("post-stage expression cannot go through"),
        "{err}"
    );
}
