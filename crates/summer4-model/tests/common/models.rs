//! The ladder models of `parity/refs/models`, built with the Rust builder API (transcribed from
//! the summer4 notebook or test named in each case's `meta.json["source"]`). Shared by the L0
//! and the L1-L2 parity tests.

use summer4_expr::{
    Expr, FlowReduce, FoiKind, ForceOfInfection, MixingMatrix, MixingNormalize, NdArray, Step,
    flow_ref, foi, param, reduce,
};
use summer4_model::{
    Adjustment, ChainRate, EntryFlow, ExitFlow, FlowModel, Pairing, SplitSpec, SplitValue,
    TraitChain, TransitionFlow,
};
use summer4_taxonomy::{EdgeSelector, Property, PropertyMap, Selector};

use super::*;

pub fn foi_rate(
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

pub fn sir() -> (Property, PropertyMap) {
    let state = prop("state", &["S", "I", "R"]);
    let pm = PropertyMap::from_property(&state);
    (state, pm)
}

/// `docs/guide/01-basic-model.ipynb` (P2) and `08-calibration.ipynb` (P7, recovery 0.2).
pub fn basic_sir(recovery: Expr<Step>) -> FlowModel {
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

/// P1: `tests/helpers/loss.py::analytic_sir_model`.
pub fn p1() -> FlowModel {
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
    model
}

/// P3: `docs/guide/09-predator-prey.ipynb`.
pub fn p3() -> FlowModel {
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
    model
}

/// P5a: `docs/guide/05-stratification.ipynb`, cells 2-6 (uses a force of infection).
pub fn p5a() -> FlowModel {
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
    model
}

/// P5b (`adjusted = false`, a dynamic split) and P5b_adjust (`Dest` adjustments):
/// `docs/guide/05-stratification.ipynb`, cells 14 and 18.
pub fn tb(adjusted: bool) -> FlowModel {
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

/// P6: `docs/guide/06-mixing.ipynb`, `build_model`.
pub fn mixing_model(matrix: Vec<f64>) -> FlowModel {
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
