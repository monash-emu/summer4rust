//! X1, X2 and ports: stage joins, operator structure, constructors, node identity.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use summer4_expr::node::py_float_repr;
use summer4_expr::ops::{DENY_OPS, clip, maximum};
use summer4_expr::*;
use summer4_taxonomy::{Property, PyExc};

fn is_step(_: &Expr<Step>) {}
fn is_run(_: &Expr<Run>) {}
fn is_post(_: &Expr<Post>) {}

fn hash_of(n: &Node) -> u64 {
    let mut h = DefaultHasher::new();
    n.hash(&mut h);
    h.finish()
}

#[test]
fn x1_stage_joins_are_typed() {
    let a = param("a");
    is_run(&(&a + &a));
    is_run(&(a.clone() * 2.0));
    is_run(&(2.0 * &a));
    let t = time();
    is_step(&(&a * &t));
    is_step(&(&t * &a));
    is_step(&(t.clone() + 1.0));
    is_step(&(-&t));
    is_step(&a.clone().up::<Step>());
    let p: Expr<Post> = t.clone().into();
    is_post(&(p * &a));
    is_run(&a.powf(2.0));
    is_step(&t.max(&a));
}

#[test]
fn x1_from_node_checks_stage() {
    let step_node = time().into_node();
    let err = Expr::<Run>::from_node(step_node.clone()).unwrap_err();
    assert_eq!(
        err,
        ExprError::StageMismatch {
            found: StageKind::Step,
            wanted: StageKind::Run
        }
    );
    assert_eq!(err.py_exc(), PyExc::TypeError);
    assert!(Expr::<Step>::from_node(step_node.clone()).is_ok());
    assert!(Expr::<Post>::from_node(step_node).is_ok());
    assert!(Expr::<Run>::from_node(param("x").into_node()).is_ok());
    // A step leaf buried in an arithmetic tree is still step.
    let tree = (param("x") * 2.0 + time()).into_node();
    assert_eq!(stage(&tree), StageKind::Step);
    assert!(Expr::<Run>::from_node(tree).is_err());
}

#[test]
fn runtime_stage_rules() {
    let run = constant(1.0);
    // Capture and Foi are Step even over run-stage children.
    assert_eq!(stage(capture("c", run.clone()).node()), StageKind::Step);
    assert_eq!(stage(run.node()), StageKind::Run);
    let post = Arc::new(Node::OutputRef("o".into()));
    assert_eq!(stage(&post), StageKind::Post);
    let over_post = Arc::new(Node::Unary {
        op: UnaryOp::Neg,
        arg: post,
    });
    assert_eq!(stage(&over_post), StageKind::Post);
    // TableInterp takes its argument's stage.
    let age = Property::new("age", ["young", "old"]).unwrap();
    let vals = NdArray::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let ti_run = table_interp(
        InterpKind::Linear,
        vec![0.0, 1.0],
        vals.clone(),
        &age,
        param("t"),
        1.0,
    )
    .unwrap();
    assert_eq!(stage(ti_run.node()), StageKind::Run);
    let ti_step =
        table_interp(InterpKind::Linear, vec![0.0, 1.0], vals, &age, time(), 1.0).unwrap();
    assert_eq!(stage(ti_step.node()), StageKind::Step);
}

#[test]
fn x2_operator_structure_is_verbatim() {
    let x = param("x");
    // `2.0 * x` is Binary(Mul, Const 2, x), matching __rmul__.
    match &**(2.0 * &x).node() {
        Node::Binary { op, lhs, rhs } => {
            assert_eq!(*op, BinaryOp::Mul);
            assert_eq!(**lhs, Node::Const(2.0));
            assert_eq!(**rhs, **x.node());
        }
        other => panic!("{other:?}"),
    }
    match &**(&x - 1.0).node() {
        Node::Binary { op, lhs, rhs } => {
            assert_eq!(*op, BinaryOp::Sub);
            assert_eq!(**lhs, **x.node());
            assert_eq!(**rhs, Node::Const(1.0));
        }
        other => panic!("{other:?}"),
    }
    match &**(-&x).node() {
        Node::Unary { op, .. } => assert_eq!(*op, UnaryOp::Neg),
        other => panic!("{other:?}"),
    }
}

/// Port of `test_rate_math.py::test_clip_is_maximum_minimum`.
#[test]
fn test_clip_is_maximum_minimum() {
    let e = clip(param("x"), Some(0.0), Some(param("hi"))).unwrap();
    match &**e.node() {
        Node::Binary { op, lhs, .. } => {
            assert_eq!(*op, BinaryOp::Minimum);
            match &**lhs {
                Node::Binary { op, .. } => assert_eq!(*op, BinaryOp::Maximum),
                other => panic!("{other:?}"),
            }
        }
        other => panic!("{other:?}"),
    }
    let err = clip(param("x"), None::<f64>, None::<f64>).unwrap_err();
    assert!(err.to_string().contains("lower bound"));
    assert_eq!(err.py_exc(), PyExc::ValueError);
    // The method form agrees.
    let m = param("x").clip(Some(0.0), None::<f64>).unwrap();
    assert_eq!(
        m.node(),
        maximum(param("x"), 0.0).node(),
        "clip with one bound is one maximum"
    );
}

/// Port of `test_time_varying.py::test_all_const_breakpoints_must_increase`.
#[test]
fn test_all_const_breakpoints_must_increase() {
    let k = |xs: &[f64]| xs.iter().map(|x| constant(*x)).collect::<Vec<_>>();
    let e = linear(time(), k(&[0.0, 1.0, 1.0]), k(&[0.0, 1.0, 2.0])).unwrap_err();
    assert!(e.to_string().contains("strictly increasing"));
    let e = step(time(), k(&[2.0, 1.0]), k(&[0.0, 1.0, 2.0])).unwrap_err();
    assert!(e.to_string().contains("strictly increasing"));
    // Parameter breakpoints skip the host-side order check.
    let ok = linear(time(), vec![param("t0"), param("t1")], k(&[0.0, 1.0])).unwrap();
    match &**ok.node() {
        Node::Interp { breakpoints, .. } => assert_eq!(breakpoints.len(), 2),
        other => panic!("{other:?}"),
    }
}

#[test]
fn interp_constructor_errors_match_summer4() {
    let k = |xs: &[f64]| xs.iter().map(|x| constant(*x)).collect::<Vec<_>>();
    assert_eq!(
        linear(time(), vec![], k(&[1.0])).unwrap_err().to_string(),
        "breakpoints must be non-empty."
    );
    assert_eq!(
        linear(time(), k(&[0.0]), vec![]).unwrap_err().to_string(),
        "values must be non-empty."
    );
    assert_eq!(
        linear(time(), k(&[0.0, 1.0]), k(&[0.0]))
            .unwrap_err()
            .to_string(),
        "linear requires len(values) == len(breakpoints); got 1 vs 2."
    );
    assert_eq!(
        step(time(), k(&[0.0, 1.0]), k(&[0.0, 1.0]))
            .unwrap_err()
            .to_string(),
        "step requires len(values) == len(breakpoints) + 1; got 2 vs 2 + 1."
    );
    assert_eq!(
        sigmoidal(time(), k(&[0.0]), k(&[1.0]), 1.0)
            .unwrap_err()
            .to_string(),
        "sigmoidal requires at least two breakpoints."
    );
    assert_eq!(
        sigmoidal(time(), k(&[0.0, 1.0]), k(&[1.0]), 1.0)
            .unwrap_err()
            .to_string(),
        "sigmoidal requires len(values) == len(breakpoints); got 1 vs 2."
    );
    let pw = piecewise(time(), k(&[0.0]), k(&[1.0, 2.0])).unwrap();
    let st = step(time(), k(&[0.0]), k(&[1.0, 2.0])).unwrap();
    assert_eq!(pw.node(), st.node());
}

/// Port of `test_table_interp.py::test_table_columns_must_match_traits` (the rates-level part;
/// the `columns=` reorder check belongs to the data layer).
#[test]
fn test_table_columns_must_match_traits() {
    let age = Property::new("age", ["0", "15"]).unwrap();
    let three = NdArray::new(&[2, 3], vec![1.0; 6]).unwrap();
    let e = table_interp(InterpKind::Linear, vec![0.0, 1.0], three, &age, time(), 1.0).unwrap_err();
    assert_eq!(
        e.to_string(),
        "TableInterp has 3 columns but property 'age' has traits ('0', '15')."
    );
    assert!(e.to_string().contains("traits"));
}

#[test]
fn table_interp_validation() {
    let age = Property::new("age", ["0", "15"]).unwrap();
    let m = |r: usize| NdArray::new(&[r, 2], vec![1.0; r * 2]).unwrap();
    let ti = |kind, times: Vec<f64>, v: NdArray| table_interp(kind, times, v, &age, time(), 1.0);
    assert_eq!(
        ti(InterpKind::Linear, vec![], m(1)).unwrap_err(),
        ExprError::TableNoTimes
    );
    assert_eq!(
        ti(
            InterpKind::Linear,
            vec![0.0, 1.0],
            NdArray::vector(vec![1.0, 2.0])
        )
        .unwrap_err()
        .to_string(),
        "TableInterp values must have shape (n_times, n_traits), got (2,)."
    );
    assert_eq!(
        ti(InterpKind::Step, vec![0.0, 1.0], m(2))
            .unwrap_err()
            .to_string(),
        "step TableInterp requires len(values) == len(times) + 1; got 2 vs 2 + 1."
    );
    assert!(ti(InterpKind::Step, vec![0.0, 1.0], m(3)).is_ok());
    assert_eq!(
        ti(InterpKind::Linear, vec![0.0], m(1))
            .unwrap_err()
            .to_string(),
        "linear TableInterp requires at least two times."
    );
    assert_eq!(
        ti(InterpKind::Sigmoidal, vec![0.0, 1.0], m(3))
            .unwrap_err()
            .to_string(),
        "sigmoidal TableInterp requires one value row per time; got 3 rows and 2 times."
    );
    assert_eq!(
        ti(InterpKind::Linear, vec![1.0, 1.0], m(2))
            .unwrap_err()
            .to_string(),
        "TableInterp times must be strictly increasing."
    );
}

#[test]
fn lookup_scalar_table_is_a_type_error() {
    let e = lookup(constant(2.0), time(), true).unwrap_err();
    assert_eq!(e.py_exc(), PyExc::TypeError);
    assert!(e.to_string().ends_with("got the scalar 2.0."));
    assert!(lookup(param("tab"), time().floor(), true).is_ok());
}

#[test]
fn node_identity_is_structural_and_bitwise() {
    let build = || (param("a") * 2.0 + time()).into_node();
    let (x, y) = (build(), build());
    assert!(!Arc::ptr_eq(&x, &y));
    assert_eq!(x, y);
    assert_eq!(hash_of(&x), hash_of(&y));
    assert_ne!(Node::Const(0.0), Node::Const(-0.0), "compared by to_bits");
    assert_eq!(Node::Const(f64::NAN), Node::Const(f64::NAN));
    assert_ne!(
        (param("a") * 2.0).into_node(),
        (param("a") * 3.0).into_node()
    );
    assert_ne!(
        (param("a") * 2.0).into_node(),
        (param("a") + 2.0).into_node()
    );
}

#[test]
fn children_order_and_walks() {
    let e = linear(
        time(),
        vec![param("t0").up::<Step>(), param("t1").up::<Step>()],
        vec![
            param("v0").up::<Step>(),
            flow_ref("f", FlowReduce::Sum) * 0.0 + param("v1"),
        ],
    )
    .unwrap();
    let kids = e.node().children();
    assert_eq!(kids.len(), 5); // 2 breakpoints, 2 values, arg
    assert_eq!(**kids[4], Node::Time);
    let paths: Vec<String> = e
        .node()
        .param_paths()
        .iter()
        .map(|p| p.to_string())
        .collect();
    assert_eq!(paths, ["t0", "t1", "v0", "v1"]);
    let flows: Vec<String> = e.node().flow_refs().iter().map(|f| f.to_string()).collect();
    assert_eq!(flows, ["f"]);
}

#[test]
fn op_names_and_denials() {
    assert_eq!(
        Op::from_name("multiply").unwrap(),
        Op::Binary(BinaryOp::Mul)
    );
    assert_eq!(
        Op::from_name("true_divide").unwrap(),
        Op::Binary(BinaryOp::Div)
    );
    assert_eq!(
        Op::from_name("float_power").unwrap(),
        Op::Binary(BinaryOp::Pow)
    );
    assert_eq!(Op::from_name("fabs").unwrap(), Op::Unary(UnaryOp::Abs));
    assert_eq!(Op::from_name("negative").unwrap(), Op::Unary(UnaryOp::Neg));
    for name in [
        "neg", "exp", "log", "abs", "tanh", "sqrt", "floor", "sin", "cos",
    ] {
        let Op::Unary(u) = Op::from_name(name).unwrap() else {
            panic!()
        };
        assert_eq!(u.name(), name);
    }
    for name in ["add", "sub", "mul", "div", "pow", "maximum", "minimum"] {
        let Op::Binary(b) = Op::from_name(name).unwrap() else {
            panic!()
        };
        assert_eq!(b.name(), name);
    }
    let e = Op::from_name("greater").unwrap_err();
    assert!(matches!(e, ExprError::DeniedOp { .. }));
    assert!(e.to_string().starts_with("Op 'greater' cannot be a rate."));
    assert!(e.to_string().contains(&DENY_OPS.join(", ")));
    let e = Op::from_name("arctan2").unwrap_err();
    assert!(matches!(e, ExprError::UnknownOp { .. }));
    assert!(
        e.to_string()
            .starts_with("Op 'arctan2' has no jax.numpy equivalent.")
    );
}

#[test]
fn python_float_repr() {
    for (x, s) in [
        (1.0, "1.0"),
        (0.1, "0.1"),
        (-2.5, "-2.5"),
        (100.0, "100.0"),
        (1e-5, "1e-05"),
        (0.0001, "0.0001"),
        (1.5e-7, "1.5e-07"),
        (1e16, "1e+16"),
        (1.2345e15, "1234500000000000.0"),
        (123.456, "123.456"),
        (0.0, "0.0"),
        (f64::INFINITY, "inf"),
        (f64::NAN, "nan"),
    ] {
        assert_eq!(py_float_repr(x), s);
    }
    assert_eq!(
        (param("b") * 0.5).node().py_repr(),
        "BinOp(op='mul', left=FieldRef(path=('b',)), right=Const(value=0.5))"
    );
}
