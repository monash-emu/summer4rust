//! X5 (kind inference, row by row, with each error) and X6 (`ParamLayout`).

use std::collections::BTreeMap;
use std::sync::Arc;

use summer4_expr::ops::maximum;
use summer4_expr::registry::DynFn;
use summer4_expr::*;
use summer4_taxonomy::{Property, PropertyMap, PyExc, Selector};

struct World {
    age: Property,
    sex: Property,
    pmap: PropertyMap,
    layout: ParamLayout,
}

fn world() -> World {
    let age = Property::new("age", ["young", "old"]).unwrap();
    let sex = Property::new("sex", ["f", "m"]).unwrap();
    let loc = Property::new("location", ["north", "south"]).unwrap();
    let pmap = PropertyMap::from_properties(&[age.clone(), sex.clone(), loc]).unwrap();
    assert_eq!(pmap.size(), 8);
    let p = |n: &str| ParamPath::from_name(n);
    let shapes: BTreeMap<ParamPath, Vec<usize>> = BTreeMap::from([
        (p("mixing"), vec![2, 2]),
        (p("vec2"), vec![2]),
        (p("vec3"), vec![3]),
        (p("per_comp"), vec![8]),
        (p("tab"), vec![3, 2, 2]),
        (p("tab1"), vec![3]),
        (p("one"), vec![1]),
    ]);
    let names = [
        "beta", "mixing", "vec2", "vec3", "per_comp", "tab", "tab1", "one",
    ];
    let layout = ParamLayout::new(names.iter().map(|n| p(n)), &shapes).unwrap();
    World {
        age,
        sex,
        pmap,
        layout,
    }
}

fn kind_of(w: &World, e: &NodeRef) -> Result<Kind, ExprError> {
    let flows = |n: &str| match n {
        "inf" | "rec" => Some(FlowInfo { n_edges: 3 }),
        _ => None,
    };
    let cx = KindCtx {
        pmap: &w.pmap,
        params: &w.layout,
        flows: &flows,
    };
    infer(e, &cx, &mut KindMemo::new())
}

fn sum_by(p: &str) -> Expr<Step> {
    flow_ref("inf", FlowReduce::SumBy(p.into()))
}

#[test]
fn x5_leaf_and_reduction_rows() {
    let w = world();
    let k = |e: NodeRef| kind_of(&w, &e).unwrap();
    assert_eq!(k(constant(1.0).into_node()), Kind::Scalar);
    assert_eq!(k(time().into_node()), Kind::Scalar);
    assert_eq!(
        k(flow_ref("inf", FlowReduce::Sum).into_node()),
        Kind::Scalar
    );
    assert_eq!(k(reduce(None).into_node()), Kind::Scalar);
    assert_eq!(
        k(reduce(Some(Selector::Everything)).into_node()),
        Kind::Scalar
    );
    // ArrayConst / Param take their shape; [] and [1] are scalars.
    let m = NdArray::new(&[2, 2], vec![0.0; 4]).unwrap();
    assert_eq!(
        k(array(m).into_node()),
        Kind::Array([2, 2].into_iter().collect())
    );
    assert_eq!(
        k(array(NdArray::vector(vec![1.0])).into_node()),
        Kind::Scalar
    );
    assert_eq!(k(param("beta").into_node()), Kind::Scalar);
    assert_eq!(k(param("one").into_node()), Kind::Scalar);
    assert_eq!(
        k(param("mixing").into_node()),
        Kind::Array([2, 2].into_iter().collect())
    );
    assert_eq!(k(state().into_node()), Kind::PerCompartment);
    assert_eq!(
        k(flow_ref("inf", FlowReduce::Identity).into_node()),
        Kind::PerEdge("inf".into())
    );
    assert_eq!(k(sum_by("age").into_node()), Kind::Grouped(w.age.clone()));
    assert_eq!(
        k(reduce_by(&w.sex, None).into_node()),
        Kind::Grouped(w.sex.clone())
    );
    let vals = NdArray::new(&[2, 2], vec![0.0; 4]).unwrap();
    let ti = table_interp(
        InterpKind::Linear,
        vec![0.0, 1.0],
        vals,
        &w.age,
        time(),
        1.0,
    )
    .unwrap();
    assert_eq!(k(ti.into_node()), Kind::Grouped(w.age.clone()));
}

#[test]
fn x5_leaf_errors() {
    let w = world();
    let e = kind_of(&w, flow_ref("nope", FlowReduce::Sum).node()).unwrap_err();
    assert_eq!(e.to_string(), "Unknown flow 'nope'.");
    assert_eq!(e.py_exc(), PyExc::KeyError);
    let e = kind_of(&w, param("missing").node()).unwrap_err();
    assert_eq!(e.to_string(), "Parameters have no field ('missing',).");
    assert!(kind_of(&w, sum_by("nosuch").node()).is_err());
    assert!(kind_of(&w, reduce_by(&w.age, None).up::<Step>().node()).is_ok());
}

#[test]
fn x5_foi_and_capture() {
    let w = world();
    let mk = |group: Option<&Property>| {
        let mut f = ForceOfInfection::new(
            "foi",
            Selector::Everything,
            FoiKind::Frequency,
            constant(1.0).into_node(),
        );
        f.group_by = group.cloned();
        foi(f).unwrap()
    };
    assert_eq!(kind_of(&w, mk(None).node()).unwrap(), Kind::Scalar);
    assert_eq!(
        kind_of(&w, mk(Some(&w.age)).node()).unwrap(),
        Kind::Grouped(w.age.clone())
    );
    // Capture needs a grouped inner value.
    let ok = capture("c", sum_by("age"));
    assert_eq!(
        kind_of(&w, ok.node()).unwrap(),
        Kind::Grouped(w.age.clone())
    );
    let e = kind_of(&w, capture("c", constant(1.0)).node()).unwrap_err();
    assert_eq!(
        e.to_string(),
        "Capture('c') inner must evaluate to GroupedRate, got Array."
    );
    assert_eq!(e.py_exc(), PyExc::TypeError);
}

#[test]
fn x5_broadcast_rows() {
    let w = world();
    let k = |e: NodeRef| kind_of(&w, &e);
    let g_age = sum_by("age");
    let g_sex = sum_by("sex");
    // Scalar with anything.
    assert_eq!(
        k((&g_age * 2.0).into_node()).unwrap(),
        Kind::Grouped(w.age.clone())
    );
    assert_eq!(
        k((param("beta") * &g_age).into_node()).unwrap(),
        Kind::Grouped(w.age.clone())
    );
    // Grouped with same / different property.
    assert_eq!(
        k((&g_age + &g_age).into_node()).unwrap(),
        Kind::Grouped(w.age.clone())
    );
    let e = k((&g_age * &g_sex).into_node()).unwrap_err();
    assert_eq!(
        e.to_string(),
        "GroupedRate groupings differ: (age) vs (sex)."
    );
    assert_eq!(e.py_exc(), PyExc::ValueError);
    // Grouped with an array of that property's length.
    assert_eq!(
        k((&g_age * param("vec2")).into_node()).unwrap(),
        Kind::Grouped(w.age.clone())
    );
    assert_eq!(
        k((param("vec2") * &g_age).into_node()).unwrap(),
        Kind::Grouped(w.age.clone())
    );
    assert!(matches!(
        k((&g_age * param("vec3")).into_node()).unwrap_err(),
        ExprError::IncompatibleKinds { .. }
    ));
    // PerCompartment.
    assert_eq!(
        k((state() * param("per_comp")).into_node()).unwrap(),
        Kind::PerCompartment
    );
    assert_eq!(
        k((state() + state()).into_node()).unwrap(),
        Kind::PerCompartment
    );
    assert!(k((state() * param("vec2")).into_node()).is_err());
    // PerEdge of the same flow only.
    let e_inf = flow_ref("inf", FlowReduce::Identity);
    let e_rec = flow_ref("rec", FlowReduce::Identity);
    assert_eq!(
        k((&e_inf * &e_inf).into_node()).unwrap(),
        Kind::PerEdge("inf".into())
    );
    let e = k((&e_inf * &e_rec).into_node()).unwrap_err();
    assert_eq!(
        e.to_string(),
        "Incompatible value kinds PerEdge(inf) and PerEdge(rec)."
    );
    // Arrays of equal shape only (break N9).
    assert_eq!(
        k((param("vec3") * param("vec3")).into_node()).unwrap(),
        Kind::Array([3].into_iter().collect())
    );
    assert!(k((param("vec3") * param("vec2")).into_node()).is_err());
    assert!(k((param("mixing") * param("vec2")).into_node()).is_err());
    // Unary keeps the kind.
    assert_eq!(
        k(g_age.exp().into_node()).unwrap(),
        Kind::Grouped(w.age.clone())
    );
    // Gaussian pulse broadcasts its four operands.
    let gp = gaussian_pulse(
        time(),
        param("beta").up::<Step>(),
        param("beta").up::<Step>(),
        param("beta").up::<Step>(),
    );
    assert_eq!(k(gp.into_node()).unwrap(), Kind::Scalar);
}

/// Port of `test_rate_math.py::test_mismatched_grouped_rate_still_raises`.
#[test]
fn test_mismatched_grouped_rate_still_raises() {
    let w = world();
    let e = maximum(sum_by("age"), sum_by("sex"));
    let err = kind_of(&w, e.node()).unwrap_err();
    assert!(err.to_string().contains("groupings differ"));
    assert_eq!(err.py_exc(), PyExc::ValueError);
}

/// Port of `test_grouped_rates.py::test_mismatched_groupings_raise_naming_both`.
#[test]
fn test_mismatched_groupings_raise_naming_both() {
    let w = world();
    let e = sum_by("age") * sum_by("location");
    let msg = kind_of(&w, e.node()).unwrap_err().to_string();
    let (a, l) = (msg.find("age").unwrap(), msg.find("location").unwrap());
    assert!(a < l, "{msg}");
}

#[test]
fn x5_lookup_and_interp_rows() {
    let w = world();
    let k = |e: NodeRef| kind_of(&w, &e);
    let floor_t = time().floor();
    assert_eq!(
        k(lookup(param("tab"), floor_t.clone(), true)
            .unwrap()
            .into_node())
        .unwrap(),
        Kind::Array([2, 2].into_iter().collect())
    );
    assert_eq!(
        k(lookup(param("tab1"), floor_t.clone(), false)
            .unwrap()
            .into_node())
        .unwrap(),
        Kind::Scalar
    );
    let e = k(lookup(param("tab"), sum_by("age"), true)
        .unwrap()
        .into_node())
    .unwrap_err();
    assert!(matches!(e, ExprError::LookupIndexNotScalar { .. }));
    let e = k(lookup(param("beta"), floor_t, true).unwrap().into_node()).unwrap_err();
    assert!(matches!(e, ExprError::LookupTableKind { .. }));

    let c = |x: f64| constant(x);
    let lin = |vals: Vec<Expr<Run>>| linear(time(), vec![c(0.0), c(1.0)], vals).unwrap();
    assert_eq!(
        k(lin(vec![c(1.0), param("beta")]).into_node()).unwrap(),
        Kind::Scalar
    );
    assert_eq!(
        k(lin(vec![param("vec2"), param("vec2")]).into_node()).unwrap(),
        Kind::Array([2].into_iter().collect())
    );
    let e = k(lin(vec![param("vec2"), param("vec3")]).into_node()).unwrap_err();
    assert!(matches!(e, ExprError::InterpValueKinds { .. }));
    let e = k(lin(vec![param("beta"), param("vec2")]).into_node()).unwrap_err();
    assert!(matches!(e, ExprError::InterpValueKinds { .. }));
    let e = k(lin(vec![param("mixing"), param("mixing")]).into_node()).unwrap_err();
    assert!(matches!(e, ExprError::InterpValueKinds { .. }));
    let e = k(
        linear(time(), vec![param("vec2"), c(1.0)], vec![c(0.0), c(1.0)])
            .unwrap()
            .into_node(),
    )
    .unwrap_err();
    assert!(matches!(e, ExprError::InterpBreakpointKinds { .. }));
}

/// A registry-like function for the `Call` / `Field` rows (the real registry is card E2).
struct Rec;
impl DynFn for Rec {
    fn name(&self) -> &str {
        "test::rec"
    }
    fn out_kind(&self, args: &[Kind]) -> Result<Kind, ExprError> {
        assert_eq!(args.len(), 1);
        Ok(Kind::Record(Arc::from(vec![
            FieldSpec {
                name: "a".into(),
                kind: Kind::Scalar,
            },
            FieldSpec {
                name: "b".into(),
                kind: Kind::PerCompartment,
            },
        ])))
    }
    fn eval_f64(&self, _: &[&[f64]], _: &mut [&mut [f64]]) {}
    #[cfg(feature = "dual")]
    fn eval_dual(
        &self,
        _: &[&[summer4_expr::scalar::Dual64]],
        _: &mut [&mut [summer4_expr::scalar::Dual64]],
    ) {
    }
    fn vjp(&self, _: &[&[f64]], _: &[&[f64]], _: &mut [&mut [f64]]) {}
}

#[test]
fn x5_call_field_and_record_rows() {
    let w = world();
    let call: NodeRef = Arc::new(Node::Call {
        f: Arc::new(Rec),
        args: vec![param("beta").into_node()].into_boxed_slice(),
    });
    let field_of = |n: &str| -> NodeRef {
        Arc::new(Node::Field {
            arg: call.clone(),
            name: n.into(),
        })
    };
    assert_eq!(kind_of(&w, &field_of("a")).unwrap(), Kind::Scalar);
    assert_eq!(kind_of(&w, &field_of("b")).unwrap(), Kind::PerCompartment);
    let e = kind_of(&w, &field_of("zzz")).unwrap_err();
    assert_eq!(
        e.to_string(),
        "Unknown field 'zzz' of a record-valued call."
    );
    assert_eq!(e.py_exc(), PyExc::KeyError);
    // A record is consumed only by Field.
    let neg = Arc::new(Node::Unary {
        op: UnaryOp::Neg,
        arg: call.clone(),
    });
    assert_eq!(kind_of(&w, &neg).unwrap_err(), ExprError::RecordKind);
    let sum: NodeRef = Arc::new(Node::Binary {
        op: BinaryOp::Add,
        lhs: call.clone(),
        rhs: param("beta").into_node(),
    });
    assert_eq!(kind_of(&w, &sum).unwrap_err(), ExprError::RecordKind);
    // Field of a non-record.
    let bad: NodeRef = Arc::new(Node::Field {
        arg: param("beta").into_node(),
        name: "a".into(),
    });
    assert!(matches!(
        kind_of(&w, &bad).unwrap_err(),
        ExprError::FieldOnNonRecord { .. }
    ));
    // Call nodes are equal by function name and arguments.
    let call2: NodeRef = Arc::new(Node::Call {
        f: Arc::new(Rec),
        args: vec![param("beta").into_node()].into_boxed_slice(),
    });
    assert_eq!(call, call2);
}

#[test]
fn x5_post_nodes_have_no_kind_here() {
    let w = world();
    let n: NodeRef = Arc::new(Node::OutputRef("x".into()));
    assert!(matches!(
        kind_of(&w, &n).unwrap_err(),
        ExprError::PostKind { .. }
    ));
}

#[test]
fn x5_infer_is_memoised_by_node() {
    let w = world();
    let shared = sum_by("age").into_node();
    let e: NodeRef = Arc::new(Node::Binary {
        op: BinaryOp::Add,
        lhs: shared.clone(),
        rhs: shared.clone(),
    });
    let flows = |_: &str| Some(FlowInfo { n_edges: 1 });
    let cx = KindCtx {
        pmap: &w.pmap,
        params: &w.layout,
        flows: &flows,
    };
    let mut memo = KindMemo::new();
    infer(&e, &cx, &mut memo).unwrap();
    assert_eq!(memo.len(), 2, "the shared child is inferred once");
}

// ---- X6

fn pp(parts: &[&str]) -> ParamPath {
    ParamPath::new(parts.iter().copied()).unwrap()
}

#[test]
fn x6_layout_is_sorted_and_contiguous() {
    let shapes = BTreeMap::from([(pp(&["b"]), vec![2, 2]), (pp(&["a"]), vec![3])]);
    let paths = [
        pp(&["b"]),
        pp(&["a", "z"]),
        pp(&["a"]),
        pp(&["D", "migration", "baseline"]),
        pp(&["unread_shape_only"]),
    ];
    // `unread_shape_only` is in `paths` but not declared: scalar. A declared-but-unused path
    // is dropped (below).
    let mut shapes2 = shapes.clone();
    shapes2.insert(pp(&["never_read"]), vec![9]);
    let layout = ParamLayout::new(paths.clone(), &shapes2).unwrap();
    let order: Vec<(String, usize, usize)> = layout
        .entries()
        .map(|(p, e)| (p.to_string(), e.offset, e.len))
        .collect();
    assert_eq!(
        order,
        [
            ("D.migration.baseline".to_string(), 0, 1),
            ("a".to_string(), 1, 3),
            ("a.z".to_string(), 4, 1),
            ("b".to_string(), 5, 4),
            ("unread_shape_only".to_string(), 9, 1),
        ]
    );
    assert_eq!(layout.len(), 10);
    assert!(layout.get(&pp(&["never_read"])).is_err());
    assert_eq!(layout.get(&pp(&["b"])).unwrap().shape.as_slice(), &[2, 2]);
    // Input order does not matter.
    let mut rev = paths.to_vec();
    rev.reverse();
    assert_eq!(ParamLayout::new(rev, &shapes2).unwrap(), layout);
}

#[test]
fn x6_missing_param_message() {
    let layout = ParamLayout::new([pp(&["beta"])], &BTreeMap::new()).unwrap();
    let e = layout
        .flatten(&ParamValues::new(), ExtraParams::Ignore)
        .unwrap_err();
    assert_eq!(e.to_string(), "Parameters have no field ('beta',).");
    assert_eq!(e.py_exc(), PyExc::KeyError);
    let e = layout.get(&pp(&["gamma", "x"])).unwrap_err();
    assert_eq!(e.to_string(), "Parameters have no field ('gamma', 'x').");
}

#[test]
fn x6_flatten_unflatten_shapes_and_extras() {
    let shapes = BTreeMap::from([(pp(&["m"]), vec![2, 2])]);
    let layout = ParamLayout::new([pp(&["beta"]), pp(&["m"])], &shapes).unwrap();
    let mut vals = ParamValues::new();
    vals.insert(
        pp(&["m"]),
        NdArray::new(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
    );
    vals.insert(pp(&["beta"]), NdArray::scalar(0.5));
    let flat = layout.flatten(&vals, ExtraParams::Error).unwrap();
    assert_eq!(flat, [0.5, 1.0, 2.0, 3.0, 4.0]);
    let back = layout.unflatten(&flat);
    assert_eq!(back.get(&pp(&["m"])), vals.get(&pp(&["m"])));
    assert_eq!(back.get(&pp(&["beta"])), vals.get(&pp(&["beta"])));
    // A length-1 vector is a scalar.
    vals.insert(pp(&["beta"]), NdArray::vector(vec![0.5]));
    assert!(layout.flatten(&vals, ExtraParams::Error).is_ok());
    // Wrong shape.
    vals.insert(pp(&["m"]), NdArray::vector(vec![1.0, 2.0, 3.0, 4.0]));
    let e = layout.flatten(&vals, ExtraParams::Ignore).unwrap_err();
    assert_eq!(
        e.to_string(),
        "Parameter ('m',) has shape (4,), expected (2, 2)."
    );
    // Extras: ignored or an error.
    vals.insert(pp(&["m"]), NdArray::new(&[2, 2], vec![0.0; 4]).unwrap());
    vals.insert(pp(&["sigma"]), NdArray::scalar(1.0));
    assert!(layout.flatten(&vals, ExtraParams::Ignore).is_ok());
    let e = layout.flatten(&vals, ExtraParams::Error).unwrap_err();
    assert_eq!(e.to_string(), "Unexpected parameter ('sigma',).");
}

#[test]
fn x6_param_path_validation() {
    assert_eq!(
        ParamPath::new(Vec::<&str>::new()).unwrap_err(),
        ExprError::EmptyParamPath
    );
    assert_eq!(pp(&["a", "b"]).py_repr(), "('a', 'b')");
    assert!(pp(&["a"]) < pp(&["a", "b"]));
    assert!(pp(&["a", "z"]) < pp(&["b"]));
}

#[test]
fn foi_validation_messages() {
    let w = world();
    let base =
        |kind| ForceOfInfection::new("foi", Selector::Everything, kind, constant(1.0).into_node());
    let e = foi(base(FoiKind::Generalised)).unwrap_err();
    assert_eq!(
        e.to_string(),
        "ForceOfInfection kind=FOIKind.GENERALISED requires exponent= (a float, Param, or other rate expression)."
    );
    let mut f = base(FoiKind::Density);
    f.exponent = Some(constant(2.0).into_node());
    assert_eq!(
        foi(f).unwrap_err().to_string(),
        "ForceOfInfection exponent= is only valid with kind=FOIKind.GENERALISED, not kind=<FOIKind.DENSITY: 'density'>."
    );
    let mut f = base(FoiKind::Generalised);
    f.exponent = Some(constant(2.0).into_node());
    assert!(foi(f).is_ok());

    let mm = MixingMatrix::from_array(
        w.age.clone(),
        NdArray::new(&[2, 2], vec![1.0, 1.0, 0.0, 2.0]).unwrap(),
        MixingNormalize::Rows,
        false,
    )
    .unwrap();
    match &mm.matrix {
        MixingSource::Static(a) => assert_eq!(&*a.data, &[0.5, 0.5, 0.0, 1.0]),
        MixingSource::Expr(_) => panic!(),
    }
    let mut f = base(FoiKind::Frequency);
    f.mixing = Some(mm.clone());
    assert_eq!(
        foi(f.clone()).unwrap_err().to_string(),
        "ForceOfInfection mixing= needs group_by=: with group_by=None the whole population is one group, so there is nothing to mix between."
    );
    f.group_by = Some(w.sex.clone());
    assert_eq!(
        foi(f.clone()).unwrap_err().to_string(),
        "MixingMatrix property 'age' does not match ForceOfInfection group_by 'sex'."
    );
    f.group_by = Some(w.age.clone());
    assert!(foi(f).is_ok());

    let bad_shape = MixingMatrix::from_array(
        w.age.clone(),
        NdArray::new(&[3], vec![1.0; 3]).unwrap(),
        MixingNormalize::Rows,
        false,
    )
    .unwrap_err();
    assert_eq!(
        bad_shape.to_string(),
        "MixingMatrix for 'age' expects shape (2, 2), got (3,)."
    );
    let zero_row = MixingMatrix::from_array(
        w.age.clone(),
        NdArray::new(&[2, 2], vec![1.0, 1.0, 0.0, 0.0]).unwrap(),
        MixingNormalize::Rows,
        false,
    )
    .unwrap_err();
    assert_eq!(
        zero_row.to_string(),
        "MixingMatrix for 'age': cannot normalize rows with a zero sum."
    );
    // With no normalisation a zero row is fine.
    assert!(
        MixingMatrix::from_array(
            w.age.clone(),
            NdArray::new(&[2, 2], vec![1.0, 1.0, 0.0, 0.0]).unwrap(),
            MixingNormalize::None,
            true,
        )
        .is_ok()
    );
}
