//! The ladder models of `parity/refs/models`, built with the Rust builder API (transcribed from
//! the summer4 notebook or test named in each case's `meta.json["source"]`). Shared by the L0,
//! L1 and L2 parity tests. Models that summer4's export runs from an initial population carry
//! it here, so one builder serves every ladder level.

use summer4_expr::{
    Expr, FlowReduce, FoiKind, ForceOfInfection, MixingMatrix, MixingNormalize, NdArray, Step,
    flow_ref, foi, param, reduce,
};
use summer4_model::{
    Adjustment, ChainRate, EntryFlow, ExitFlow, FlowModel, InitSplit, InitWeight, InitWeights,
    InitialPopulation, Pairing, SplitSpec, SplitValue, TraitChain, TransitionFlow,
};
use summer4_taxonomy::{EdgeSelector, Property, PropertyMap, Selector};

use crate::{prop, sel};

/// A force-of-infection rate expression over `infectious`, grouped and mixed as given.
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

/// The SIR property map (`state` with `S`, `I`, `R`) and the property.
pub fn sir() -> (Property, PropertyMap) {
    let state = prop("state", &["S", "I", "R"]);
    let pm = PropertyMap::from_property(&state);
    (state, pm)
}

fn pop(items: Vec<(Selector, f64)>) -> InitialPopulation {
    InitialPopulation::new(items)
}

/// P1: `tests/helpers/loss.py::analytic_sir_model`. summer4's export runs it from an explicit
/// y0 of `[999, 1, 0]`; the population `{S: 999, I: 1}` gives the same vector.
pub fn p1() -> FlowModel {
    let (state, pm) = sir();
    let mut model = FlowModel::new(pm);
    for (n, a, b, r) in [("infection", "S", "I", 0.3), ("recovery", "I", "R", 0.1)] {
        model
            .add_flow(TransitionFlow::new(n, sel(&state, a), sel(&state, b), r))
            .unwrap();
    }
    model.set_initial_population(pop(vec![
        (sel(&state, "S"), 999.0),
        (sel(&state, "I"), 1.0),
    ]));
    model
}

fn basic_sir(recovery: Expr<Step>, s: f64, i: f64) -> FlowModel {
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
    model.set_initial_population(pop(vec![(sel(&state, "S"), s), (sel(&state, "I"), i)]));
    model
}

/// P2 (`01-basic-model.ipynb`): initial population 990 / 10.
pub fn p2() -> FlowModel {
    basic_sir(param("recovery_rate").up(), 990.0, 10.0)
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

/// P5a (`05-stratification.ipynb`): SIR x age with `Split(state, ...)`.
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
    model.set_initial_population(
        pop(vec![(sel(&age, "young"), 700.0), (sel(&age, "old"), 300.0)]).with_split(
            InitSplit::new(
                &state,
                InitWeights::map([
                    ("S", InitWeight::Number(0.99)),
                    ("I", InitWeight::Number(0.01)),
                    ("R", InitWeight::Number(0.0)),
                ]),
            ),
        ),
    );
    model
}

/// P7 (`08-calibration.ipynb`): recovery 0.2, initial population 9990 / 10.
pub fn p7() -> FlowModel {
    basic_sir(Expr::from(0.2), 9990.0, 10.0)
}

/// P5b and P5b_adjust (`05-stratification.ipynb`): ragged stage x focus. `adjusted = false` is
/// the dynamic split; `true` is the `Dest` adjustments.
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
    model.set_initial_population(pop(vec![(sel(&stage, "incipient"), 1000.0)]));
    model
}

/// P6 (`06-mixing.ipynb`): proportionate (`vec![1.0; 9]`) or assortative mixing.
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
            age.clone(),
            [("child", "adult"), ("adult", "elder")],
            Some(vec![
                ChainRate::Number(1.0 / 15.0),
                ChainRate::Number(1.0 / 45.0),
            ]),
        )
        .unwrap(),
    ));
    model.add_flow(ageing).unwrap();
    model.set_initial_population(pop(vec![
        (sel(&state, "S") & sel(&age, "child"), 2990.0),
        (sel(&state, "I") & sel(&age, "child"), 10.0),
        (sel(&state, "S") & sel(&age, "adult"), 5000.0),
        (sel(&state, "S") & sel(&age, "elder"), 2000.0),
    ]));
    model
}
