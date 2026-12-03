//! L0 parity: build each ladder model with the Rust builder API (transcribed from the summer4
//! notebook or test named in `parity/refs/models/<case>/meta.json["source"]`) and compare the
//! actualized structure with summer4's export, exactly: property-map codes, topological order,
//! per-flow src/dest indices, weights, scales, adjustment masks, pairing codes and
//! dynamic-split arrays.
//!
//! Skips (with a message) when `parity/refs/models/<case>` is absent. Keys used, from
//! `parity/README.md`: `meta.json` `flow_order`; `arrays.npz` `L0.pmap.codes` and
//! `L0.flow.<f>.{src_idx,dest_idx,weight,scale,adjust_mask.<k>,pair_src_codes,pair_dest_codes,
//! dynsplit.codes,dynsplit.group,dynsplit.singleton}`.
mod common;

use std::fs::File;
use std::path::PathBuf;

use common::*;
use ndarray::{Array1, Array2, OwnedRepr};
use ndarray_npy::NpzReader;
use summer4_expr::{
    Expr, FlowReduce, FoiKind, ForceOfInfection, MixingMatrix, MixingNormalize, NdArray, Step,
    flow_ref, foi, param, reduce,
};
use summer4_model::{
    Adjustment, ChainRate, CompileOptions, EntryFlow, ExitFlow, FlowModel, Pairing, SplitSpec,
    SplitValue, TraitChain, TransitionFlow,
};
use summer4_taxonomy::{EdgeSelector, Property, PropertyMap, Selector};

type Npz = NpzReader<File>;

fn case_dir(case: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../parity/refs/models")
        .join(case)
}

fn has(npz: &mut Npz, key: &str) -> bool {
    npz.names()
        .unwrap()
        .iter()
        .any(|n| n.trim_end_matches(".npy") == key)
}

fn get1<T: ndarray_npy::ReadableElement + Clone>(npz: &mut Npz, key: &str) -> Option<Vec<T>> {
    if !has(npz, key) {
        return None;
    }
    let a: Array1<T> = npz
        .by_name::<OwnedRepr<T>, _>(key)
        .unwrap_or_else(|e| panic!("{key}: {e}"));
    Some(a.to_vec())
}

fn get2<T: ndarray_npy::ReadableElement + Clone>(npz: &mut Npz, key: &str) -> Option<Vec<Vec<T>>> {
    if !has(npz, key) {
        return None;
    }
    let a: Array2<T> = npz
        .by_name::<OwnedRepr<T>, _>(key)
        .unwrap_or_else(|e| panic!("{key}: {e}"));
    Some(a.outer_iter().map(|r| r.to_vec()).collect())
}

fn close(a: &[f64], b: &[f64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        // L0 is exact; allow 1e-15 relative for the one division the platforms may round alike.
        let tol = 1e-15 * x.abs().max(y.abs());
        assert!((x - y).abs() <= tol, "{what}[{i}]: {x} vs {y}");
    }
}

fn check(case: &str, model: &FlowModel) {
    let dir = case_dir(case);
    if !dir.is_dir() {
        eprintln!("skipping {case}: {} is absent", dir.display());
        return;
    }
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json")).unwrap()).unwrap();
    let mut npz = NpzReader::new(File::open(dir.join("arrays.npz")).unwrap()).unwrap();
    let am = model
        .actualize(&CompileOptions::default())
        .unwrap_or_else(|e| panic!("{case}: {e}"));

    let codes_arr: Array2<i16> = npz.by_name::<OwnedRepr<i16>, _>("L0.pmap.codes").unwrap();
    let codes: Vec<i16> = codes_arr.iter().copied().collect();
    assert_eq!(am.pmap.codes(), &codes[..], "{case}: pmap codes");

    let order: Vec<String> = meta["flow_order"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let got: Vec<String> = am.order.iter().map(|n| n.to_string()).collect();
    assert_eq!(got, order, "{case}: topological order");

    for f in &am.flows {
        let p = format!("L0.flow.{}.", f.name);
        let w = format!("{case}/{}", f.name);
        let idx = |v: &Option<Box<[u32]>>| -> Option<Vec<i32>> {
            v.as_ref().map(|b| b.iter().map(|&x| x as i32).collect())
        };
        assert_eq!(
            get1::<i32>(&mut npz, &format!("{p}src_idx")),
            idx(&f.src_idx),
            "{w}: src_idx"
        );
        assert_eq!(
            get1::<i32>(&mut npz, &format!("{p}dest_idx")),
            idx(&f.dest_idx),
            "{w}: dest_idx"
        );
        close(
            &get1::<f64>(&mut npz, &format!("{p}weight")).unwrap(),
            &f.weight,
            &format!("{w}: weight"),
        );
        close(
            &get1::<f64>(&mut npz, &format!("{p}scale")).unwrap(),
            &f.scale,
            &format!("{w}: scale"),
        );

        for (k, m) in f.adjust_masks.iter().enumerate() {
            let want = get1::<u8>(&mut npz, &format!("{p}adjust_mask.{k}"));
            let have: Option<Vec<u8>> = m.as_ref().map(|b| b.iter().map(|&x| x as u8).collect());
            assert_eq!(want, have, "{w}: adjust_mask.{k}");
        }
        assert!(
            !has(
                &mut npz,
                &format!("{p}adjust_mask.{}", f.adjust_masks.len())
            ),
            "{w}: extra adjust masks exported"
        );

        let want_ps = get1::<i32>(&mut npz, &format!("{p}pair_src_codes"));
        let have_ps: Option<Vec<i32>> = f
            .pair
            .as_ref()
            .map(|c| c.src.iter().map(|&x| x as i32).collect());
        assert_eq!(want_ps, have_ps, "{w}: pair_src_codes");
        let want_pd = get1::<i32>(&mut npz, &format!("{p}pair_dest_codes"));
        let have_pd: Option<Vec<i32>> = f
            .pair
            .as_ref()
            .map(|c| c.dest.iter().map(|&x| x as i32).collect());
        assert_eq!(want_pd, have_pd, "{w}: pair_dest_codes");

        let want_codes = get2::<i32>(&mut npz, &format!("{p}dynsplit.codes"));
        let want_group = get1::<i32>(&mut npz, &format!("{p}dynsplit.group"));
        let want_single = get1::<u8>(&mut npz, &format!("{p}dynsplit.singleton"));
        match &f.dynamic_split {
            None => {
                assert!(
                    want_codes.is_none() && want_group.is_none(),
                    "{w}: dynsplit exported"
                );
            }
            Some(d) => {
                let have: Vec<Vec<i32>> = d.codes.iter().map(|r| r.to_vec()).collect();
                assert_eq!(want_codes.unwrap(), have, "{w}: dynsplit.codes");
                let g: Vec<i32> = d.group.iter().map(|&x| x as i32).collect();
                assert_eq!(want_group.unwrap(), g, "{w}: dynsplit.group");
                let s: Vec<u8> = d.singleton.iter().map(|&x| x as u8).collect();
                assert_eq!(want_single.unwrap(), s, "{w}: dynsplit.singleton");
            }
        }
    }
}

// ---- model builders

fn foi_rate(
    name: &str,
    infectious: Selector,
    group_by: Option<Property>,
    mixing: Option<MixingMatrix>,
    contact: &str,
) -> Expr<Step> {
    let mut f = ForceOfInfection::new(
        name,
        infectious,
        FoiKind::Frequency,
        param(contact).node().clone(),
    );
    f.group_by = group_by;
    f.mixing = mixing;
    foi(f).unwrap()
}

fn sir() -> (Property, PropertyMap) {
    let state = prop("state", &["S", "I", "R"]);
    let pm = PropertyMap::from_property(&state);
    (state, pm)
}

/// `docs/guide/01-basic-model.ipynb` (P2) and `08-calibration.ipynb` (P7, recovery 0.2).
fn basic_sir(recovery: Expr<Step>) -> FlowModel {
    let (state, pm) = sir();
    let mut model = FlowModel::new(pm);
    model
        .add_flow(TransitionFlow::new(
            "infection",
            sel(&state, "S"),
            sel(&state, "I"),
            foi_rate("infection", sel(&state, "I"), None, None, "contact_rate"),
        ))
        .unwrap();
    model
        .add_flow(TransitionFlow::new(
            "recovery",
            sel(&state, "I"),
            sel(&state, "R"),
            recovery,
        ))
        .unwrap();
    model
}

#[test]
fn parity_l0_p1() {
    // tests/helpers/loss.py::analytic_sir_model
    let (state, pm) = sir();
    let mut model = FlowModel::new(pm);
    model
        .add_flow(TransitionFlow::new(
            "infection",
            sel(&state, "S"),
            sel(&state, "I"),
            0.3,
        ))
        .unwrap();
    model
        .add_flow(TransitionFlow::new(
            "recovery",
            sel(&state, "I"),
            sel(&state, "R"),
            0.1,
        ))
        .unwrap();
    check("P1", &model);
}

#[test]
fn parity_l0_p2() {
    check("P2", &basic_sir(param("recovery_rate").up()));
}

#[test]
fn parity_l0_p7() {
    check("P7", &basic_sir(Expr::from(0.2)));
}

#[test]
fn parity_l0_p3() {
    // docs/guide/09-predator-prey.ipynb
    let species = prop("species", &["prey", "predator"]);
    let mut model = FlowModel::new(PropertyMap::from_property(&species));
    let prey = sel(&species, "prey");
    let predator = sel(&species, "predator");
    model
        .add_flow(EntryFlow::new(
            "prey_birth",
            prey.clone(),
            param("alpha") * reduce(Some(prey.clone())),
        ))
        .unwrap();
    model
        .add_flow(ExitFlow::new("prey_death", prey.clone(), param("mu")))
        .unwrap();
    model
        .add_flow(ExitFlow::new(
            "predation",
            prey.clone(),
            param("a") * reduce(Some(predator.clone())),
        ))
        .unwrap();
    model
        .add_flow(EntryFlow::new(
            "predator_birth",
            predator.clone(),
            param("e") * flow_ref("predation", FlowReduce::Sum),
        ))
        .unwrap();
    model
        .add_flow(ExitFlow::new("predator_death", predator, param("d")))
        .unwrap();
    check("P3", &model);
}

#[test]
fn parity_l0_p5a() {
    // docs/guide/05-stratification.ipynb, cells 2-6
    let (state, pm) = sir();
    let age = prop("age", &["young", "old"]);
    let mut model = FlowModel::new(pm);
    model
        .add_flow(TransitionFlow::new(
            "infection",
            sel(&state, "S"),
            sel(&state, "I"),
            foi_rate("foi", sel(&state, "I"), None, None, "beta"),
        ))
        .unwrap();
    model
        .add_flow(TransitionFlow::new(
            "recovery",
            sel(&state, "I"),
            sel(&state, "R"),
            param("gamma"),
        ))
        .unwrap();
    model.stratify(age.clone(), None).unwrap();
    model
        .adjust_flow(
            "infection",
            vec![Adjustment::multiply(0.5).where_compartment(sel(&age, "young"))],
        )
        .unwrap();
    model
        .adjust_flow(
            "recovery",
            vec![Adjustment::multiply(0.5).where_compartment(sel(&age, "old"))],
        )
        .unwrap();
    check("P5a", &model);
}

fn tb(adjusted: bool) -> FlowModel {
    // docs/guide/05-stratification.ipynb, cells 14 and 18
    let stage = prop("stage", &["incipient", "active", "cleared"]);
    let focus = prop("focus", &["low", "high"]);
    let pm = PropertyMap::from_property(&stage)
        .stratify(&focus, Some(&sel(&stage, "active")))
        .unwrap();
    let mut model = FlowModel::new(pm);
    let p = param("prop_infectious");
    let mut progression = TransitionFlow::new(
        "progression",
        sel(&stage, "incipient"),
        sel(&stage, "active"),
        param("progression_rate"),
    );
    if adjusted {
        progression.adjust = vec![
            Adjustment::multiply(2.0 * (1.0 - &p))
                .where_edges(EdgeSelector::Dest(sel(&focus, "low"))),
            Adjustment::multiply(2.0 * &p).where_edges(EdgeSelector::Dest(sel(&focus, "high"))),
        ];
    } else {
        progression.split = Some(
            SplitSpec::from_entries([(
                "focus",
                vec![
                    ("low", SplitValue::from(1.0 - &p)),
                    ("high", SplitValue::from(p.clone())),
                ],
            )])
            .unwrap(),
        );
    }
    model.add_flow(progression).unwrap();
    let mut clearance = TransitionFlow::new(
        "clearance",
        sel(&stage, "active"),
        sel(&stage, "cleared"),
        param("clearance_rate"),
    );
    clearance.adjust = vec![
        Adjustment::multiply(param("high_focus_clearance")).where_compartment(sel(&focus, "high")),
    ];
    model.add_flow(clearance).unwrap();
    model
}

#[test]
fn parity_l0_p5b() {
    check("P5b", &tb(false));
}

#[test]
fn parity_l0_p5b_adjust() {
    check("P5b_adjust", &tb(true));
}

fn mixing_model(matrix: Vec<f64>) -> FlowModel {
    // docs/guide/06-mixing.ipynb, build_model
    let state = prop("state", &["S", "I", "R"]);
    let age = prop("age", &["child", "adult", "elder"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap();
    let mixing = MixingMatrix::from_array(
        age.clone(),
        NdArray::new(&[3, 3], matrix).unwrap(),
        MixingNormalize::Rows,
        true,
    )
    .unwrap();
    let mut model = FlowModel::new(pm);
    model
        .add_flow(TransitionFlow::new(
            "infection",
            sel(&state, "S"),
            sel(&state, "I"),
            foi_rate(
                "foi",
                sel(&state, "I"),
                Some(age.clone()),
                Some(mixing),
                "contact_rate",
            ),
        ))
        .unwrap();
    model
        .add_flow(TransitionFlow::new(
            "recovery",
            sel(&state, "I"),
            sel(&state, "R"),
            0.2,
        ))
        .unwrap();
    let mut ageing = TransitionFlow::new("ageing", age.present(), age.present(), 1.0);
    ageing.pairing = Some(Pairing::Chain(
        TraitChain::new(
            age,
            [("child", "adult"), ("adult", "elder")],
            Some(vec![
                ChainRate::Number(1.0 / 15.0),
                ChainRate::Number(1.0 / 45.0),
            ]),
        )
        .unwrap(),
    ));
    model.add_flow(ageing).unwrap();
    model
}

#[test]
fn parity_l0_p6_proportionate() {
    check("P6_proportionate", &mixing_model(vec![1.0; 9]));
}

#[test]
fn parity_l0_p6_assortative() {
    check(
        "P6_assortative",
        &mixing_model(vec![0.8, 0.15, 0.05, 0.1, 0.8, 0.1, 0.05, 0.15, 0.8]),
    );
}
