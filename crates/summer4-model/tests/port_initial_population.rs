//! Ports of summer4 `tests/test_initial_population.py` (all but the jaxpr/jit tests) and of the
//! initial-population part of `test_param_split.py` (none: that file has no initial-population
//! cases). `defer(lambda)` weights become array parameters (break N6).
mod common;

use std::collections::BTreeMap;

use common::*;
use summer4_expr::{
    Expr, ExprError, Node, ParamLayout, ParamPath, Run, StageKind, constant, param,
};
use summer4_model::{EntryFlow, FlowModel, InitSplit, InitWeight, InitWeights, InitialPopulation};
use summer4_taxonomy::{Property, PropertyMap, Selector};

fn num(x: f64) -> Expr<Run> {
    constant(x)
}

fn layout(pop: &InitialPopulation, shapes: &[(&str, Vec<usize>)]) -> ParamLayout {
    let shapes: BTreeMap<ParamPath, Vec<usize>> = shapes
        .iter()
        .map(|(n, s)| (ParamPath::from_name(n), s.clone()))
        .collect();
    ParamLayout::new(pop.param_paths(), &shapes).unwrap()
}

fn y0(pop: &InitialPopulation, pm: &PropertyMap) -> Vec<f64> {
    pop.compile(pm, &layout(pop, &[]))
        .unwrap()
        .eval(&[])
        .unwrap()
}

fn err(pop: &InitialPopulation, pm: &PropertyMap) -> String {
    pop.host_plan(pm).unwrap_err().to_string()
}

fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0),
        "{a} vs {b}"
    );
}

fn rows(pm: &PropertyMap, s: &Selector) -> Vec<usize> {
    pm.select(s)
        .unwrap()
        .into_iter()
        .map(|r| r as usize)
        .collect()
}

fn age_state_infect() -> (Property, Property, Property, PropertyMap) {
    let age = prop("age", &["0", "5", "15"]);
    let state = prop("state", &["naive", "incipient", "active"]);
    let infect = prop("infect", &["low", "high"]);
    let pm = PropertyMap::from_property(&age)
        .stratify(&state, None)
        .unwrap()
        .stratify(&infect, Some(&sel(&state, "active")))
        .unwrap();
    (age, state, infect, pm)
}

fn w2(a: &str, x: f64, b: &str, y: f64) -> InitWeights {
    InitWeights::map([(a, InitWeight::Number(x)), (b, InitWeight::Number(y))])
}

#[test]
fn unknown_property_raises() {
    let age = prop("age", &["0", "5"]);
    let other = prop("other", &["a", "b"]);
    let pm = PropertyMap::from_property(&age);
    let pop = InitialPopulation::new([(sel(&age, "0"), 1.0)])
        .with_split(InitSplit::new(&other, w2("a", 0.5, "b", 0.5)));
    assert!(err(&pop, &pm).contains("Unknown property"));
}

#[test]
fn by_equals_prop_raises() {
    let age = prop("age", &["0", "5"]);
    let pm = PropertyMap::from_property(&age);
    let pop = InitialPopulation::new([(Selector::everything(), 1.0)])
        .with_split(InitSplit::new(&age, InitWeights::Expr(param("x"))).by([age.clone()]));
    assert!(err(&pop, &pm).contains("must not equal"));
}

#[test]
fn where_mentions_prop_raises() {
    let age = prop("age", &["0", "5"]);
    let pm = PropertyMap::from_property(&age);
    let pop = InitialPopulation::new([(Selector::everything(), 1.0)])
        .with_split(InitSplit::new(&age, w2("0", 0.5, "5", 0.5)).where_(sel(&age, "0")));
    assert!(err(&pop, &pm).contains("where must not mention"));
}

#[test]
fn missing_mapping_keys_raises() {
    let age = prop("age", &["0", "5"]);
    let pm = PropertyMap::from_property(&age);
    let pop = InitialPopulation::new([(Selector::everything(), 1.0)])
        .with_split(InitSplit::new(&age, InitWeights::map([("0", 1.0)])));
    assert_eq!(
        err(&pop, &pm),
        "Split on 'age': mapping keys missing ['5']."
    );
}

#[test]
fn two_remainders_raises() {
    let age = prop("age", &["0", "5", "15"]);
    let pm = PropertyMap::from_property(&age);
    let pop = InitialPopulation::new([(Selector::everything(), 1.0)]).with_split(InitSplit::new(
        &age,
        InitWeights::map([
            ("0", InitWeight::Remainder),
            ("5", InitWeight::Remainder),
            ("15", InitWeight::Number(0.1)),
        ]),
    ));
    assert!(err(&pop, &pm).contains("REMAINDER"));
}

#[test]
fn negative_weight_raises() {
    let age = prop("age", &["0", "5"]);
    let pm = PropertyMap::from_property(&age);
    let pop = InitialPopulation::new([(Selector::everything(), 1.0)])
        .with_split(InitSplit::new(&age, w2("0", -0.1, "5", 1.1)));
    assert!(err(&pop, &pm).contains("negative"));
}

#[test]
fn weights_not_sum_one_raises() {
    let age = prop("age", &["0", "5"]);
    let pm = PropertyMap::from_property(&age);
    let pop = InitialPopulation::new([(Selector::everything(), 1.0)])
        .with_split(InitSplit::new(&age, w2("0", 0.2, "5", 0.2)));
    assert_eq!(
        err(&pop, &pm),
        "Split on 'age': concrete weights sum to 0.4, not 1 (pass normalize=True to allow)."
    );
}

#[test]
fn remainder_over_one_raises() {
    let age = prop("age", &["0", "5"]);
    let pm = PropertyMap::from_property(&age);
    let pop = InitialPopulation::new([(Selector::everything(), 1.0)]).with_split(InitSplit::new(
        &age,
        InitWeights::map([("0", InitWeight::Number(1.5)), ("5", InitWeight::Remainder)]),
    ));
    assert!(err(&pop, &pm).contains("more than 1"));
}

#[test]
fn step_stage_base_raises() {
    // `Expr<Run>` cannot hold a step node; the dynamic door rejects it.
    let e = Expr::<Run>::from_node(std::sync::Arc::new(Node::Time)).unwrap_err();
    assert!(matches!(
        e,
        ExprError::StageMismatch {
            found: StageKind::Step,
            wanted: StageKind::Run
        }
    ));
}

#[test]
fn empty_base_selector_raises() {
    let age = prop("age", &["0", "5"]);
    let pm = PropertyMap::from_property(&age);
    let pop = InitialPopulation::new([(Selector::nothing(), 1.0)]);
    assert_eq!(
        err(&pop, &pm),
        "Base entry selector matches no compartments: Nothing()."
    );
    let none: [(Selector, f64); 0] = [];
    assert_eq!(
        err(&InitialPopulation::new(none), &pm),
        "InitialPopulation.base must have at least one entry."
    );
}

#[test]
fn free_matrix_pinning_and_ragged() {
    let (age, state, _infect, pm) = age_state_infect();
    let free = |pop: &InitialPopulation, name: &str| {
        let h = pop.host_plan(&pm).unwrap();
        let i = h.prop_names.iter().position(|p| &**p == name).unwrap();
        h.plan.free[i]
    };
    let pin = InitialPopulation::new([(sel(&age, "0") & sel(&state, "naive"), 100.0)]);
    assert!(!free(&pin, "age"));
    let fr = InitialPopulation::new([(sel(&state, "naive"), 100.0)]);
    assert!(free(&fr, "age"));
    let rag = InitialPopulation::new([(sel(&state, "active"), 100.0)]);
    assert!(free(&rag, "infect"));
    assert!(!free(&fr, "infect"));
}

#[test]
fn rows_j_later_override() {
    let age = prop("age", &["young", "old"]);
    let vacc = prop("vacc", &["one", "two", "none"]);
    let pm = PropertyMap::from_property(&age)
        .stratify(&vacc, None)
        .unwrap();
    let w = |a, b, c| {
        InitWeights::map([
            ("one", InitWeight::Number(a)),
            ("two", InitWeight::Number(b)),
            ("none", InitWeight::Number(c)),
        ])
    };
    let pop = InitialPopulation::new([(Selector::everything(), 1.0)])
        .with_split(InitSplit::new(&vacc, w(0.5, 0.3, 0.2)))
        .with_split(InitSplit::new(&vacc, w(0.7, 0.2, 0.1)).where_(sel(&age, "old")));
    let h = pop.host_plan(&pm).unwrap();
    let got =
        |j: usize| -> Vec<usize> { h.plan.splits[j].rows.iter().map(|&r| r as usize).collect() };
    assert_eq!(got(0), rows(&pm, &sel(&age, "young")));
    assert_eq!(got(1), rows(&pm, &sel(&age, "old")));
}

#[test]
fn ragged_even_default_tm6() {
    let (age, state, infect, pm) = age_state_infect();
    let pop = InitialPopulation::new(
        age.traits()
            .iter()
            .map(|a| (sel(&age, a), 1000.0))
            .collect::<Vec<_>>(),
    );
    let y = y0(&pop, &pm);
    for a in age.traits() {
        let at = |s: Selector| y[rows(&pm, &(sel(&age, a) & s))[0]];
        let tot: f64 = rows(&pm, &sel(&age, a)).iter().map(|&r| y[r]).sum();
        close(tot, 1000.0);
        close(at(sel(&state, "naive")), 1000.0 / 3.0);
        close(at(sel(&state, "incipient")), 1000.0 / 3.0);
        close(
            at(sel(&state, "active") & sel(&infect, "low")),
            1000.0 / 6.0,
        );
        close(
            at(sel(&state, "active") & sel(&infect, "high")),
            1000.0 / 6.0,
        );
    }
}

#[test]
fn absolute_by_age_tm6() {
    let (age, state, _infect, pm) = age_state_infect();
    let pop = InitialPopulation::new(
        age.traits()
            .iter()
            .map(|a| (sel(&state, "naive") & sel(&age, a), 1000.0))
            .collect::<Vec<_>>(),
    );
    let y = y0(&pop, &pm);
    for a in age.traits() {
        close(
            y[rows(&pm, &(sel(&state, "naive") & sel(&age, a)))[0]],
            1000.0,
        );
    }
    for s in ["incipient", "active"] {
        let t: f64 = rows(&pm, &sel(&state, s)).iter().map(|&r| y[r]).sum();
        assert_eq!(t, 0.0);
    }
}

type Summer2 = (InitialPopulation, Property, Property, Property, PropertyMap);

fn summer2_pop(vacc_where: impl Fn(&Property, &Property) -> Selector) -> Summer2 {
    let state = prop("state", &["S", "I", "R"]);
    let age = prop("age", &["young", "old"]);
    let loc = prop("loc", &["urban", "rural"]);
    let vacc = prop("vacc", &["one_dose", "two_dose", "unvacc"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap()
        .stratify(&loc, None)
        .unwrap()
        .stratify(&vacc, None)
        .unwrap();
    let pop = InitialPopulation::new([(sel(&state, "S"), 990.0), (sel(&state, "I"), 10.0)])
        .with_split(InitSplit::new(&age, w2("young", 0.6, "old", 0.4)))
        .with_split(InitSplit::new(&loc, w2("urban", 0.8, "rural", 0.2)))
        .with_split(
            InitSplit::new(
                &vacc,
                InitWeights::map([("one_dose", 0.7), ("two_dose", 0.2), ("unvacc", 0.1)]),
            )
            .where_(vacc_where(&age, &loc)),
        );
    (pop, state, age, loc, pm)
}

#[test]
fn summer2_adjust_fixture() {
    let (pop, state, age, loc, pm) = summer2_pop(|a, _| sel(a, "old"));
    let y = y0(&pop, &pm);
    close(y.iter().sum(), 1000.0);
    let got: Vec<f64> = rows(
        &pm,
        &(sel(&state, "S") & sel(&age, "old") & sel(&loc, "urban")),
    )
    .iter()
    .map(|&r| y[r])
    .collect();
    for (g, w) in got.iter().zip([0.7, 0.2, 0.1]) {
        close(*g, 990.0 * 0.4 * 0.8 * w);
    }
    for (l, lw) in [("urban", 0.8), ("rural", 0.2)] {
        for r in rows(&pm, &(sel(&state, "S") & sel(&age, "young") & sel(&loc, l))) {
            close(y[r], 990.0 * 0.6 * lw / 3.0);
        }
    }
}

#[test]
fn summer2_adjust_multi_filter() {
    let (pop, state, age, loc, pm) = summer2_pop(|a, l| sel(a, "old") & sel(l, "urban"));
    let y = y0(&pop, &pm);
    close(y.iter().sum(), 1000.0);
    let got: Vec<f64> = rows(
        &pm,
        &(sel(&state, "S") & sel(&age, "old") & sel(&loc, "urban")),
    )
    .iter()
    .map(|&r| y[r])
    .collect();
    for (g, w) in got.iter().zip([0.7, 0.2, 0.1]) {
        close(*g, 990.0 * 0.4 * 0.8 * w);
    }
    for r in rows(
        &pm,
        &(sel(&state, "S") & sel(&age, "old") & sel(&loc, "rural")),
    ) {
        close(y[r], 990.0 * 0.4 * 0.2 / 3.0);
    }
}

#[test]
fn kiribati_shape_ki3() {
    let state = prop("state", &["mtb_naive", "clin_inf", "other"]);
    let age_names: Vec<String> = (0..8).map(|i| i.to_string()).collect();
    let age = prop(
        "age",
        &age_names.iter().map(String::as_str).collect::<Vec<_>>(),
    );
    let reach = prop("reach", &["reachable", "unreachable"]);
    let pm = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap()
        .stratify(&reach, None)
        .unwrap();
    let pop = InitialPopulation::new([
        (sel(&state, "mtb_naive"), param("pop") - param("seed")),
        (sel(&state, "clin_inf"), param("seed")),
    ])
    .with_split(InitSplit::new(
        &reach,
        InitWeights::map([
            ("reachable", InitWeight::Expr(param("frac"))),
            ("unreachable", InitWeight::Remainder),
        ]),
    ));
    let prog = pop.compile(&pm, &layout(&pop, &[])).unwrap();
    // Layout is sorted: frac, pop, seed.
    let p = [0.25, 8000.0, 16.0];
    let y = prog.eval(&p).unwrap();
    let want = (8000.0 - 16.0) / 8.0 * 0.25;
    for a in age.traits() {
        let r = rows(
            &pm,
            &(sel(&state, "mtb_naive") & sel(&age, a) & sel(&reach, "reachable")),
        );
        close(y[r[0]], want);
    }
    // Loss = reachable mass = pop * frac; d/dfrac = 8000.
    let mut ybar = vec![0.0; y.len()];
    for r in rows(&pm, &sel(&reach, "reachable")) {
        ybar[r] = 1.0;
    }
    let g = prog.vjp(&p, &ybar).unwrap();
    assert!((g[0] - 8000.0).abs() <= 1e-9 * 8000.0, "{g:?}");
}

#[test]
fn by_function_and_wrong_shape() {
    let age = prop("age", &["young", "old"]);
    let imm = prop("imm", &["yes", "no"]);
    let pm = PropertyMap::from_property(&age)
        .stratify(&imm, None)
        .unwrap();
    let mk = |shape: Vec<usize>| {
        let pop = InitialPopulation::new([(Selector::everything(), 100.0)])
            .with_split(InitSplit::new(&imm, InitWeights::Expr(param("tab"))).by([age.clone()]));
        let lay = layout(&pop, &[("tab", shape)]);
        pop.compile(&pm, &lay)
    };
    let prog = mk(vec![2, 2]).unwrap();
    // [[vy, 1 - vy], [vo, 1 - vo]] with vy = 0.8, vo = 0.3.
    let y = prog.eval(&[0.8, 0.2, 0.3, 0.7]).unwrap();
    close(
        y[rows(&pm, &(sel(&age, "young") & sel(&imm, "yes")))[0]],
        40.0,
    );
    close(
        y[rows(&pm, &(sel(&age, "old") & sel(&imm, "yes")))[0]],
        15.0,
    );
    let e = mk(vec![2]).unwrap_err().to_string();
    assert_eq!(
        e,
        "Split weight array rank 1 does not match expected 2 (by + trait)."
    );
    let e = mk(vec![3, 2]).unwrap_err().to_string();
    assert_eq!(
        e,
        "Split weight shape (3, 2) does not match expected (2, 2)."
    );
}

#[test]
fn selector_pinning_ignores_zero_weight() {
    let age = prop("age", &["0", "5"]);
    let state = prop("state", &["S", "I"]);
    let pm = PropertyMap::from_property(&age)
        .stratify(&state, None)
        .unwrap();
    let pop = InitialPopulation::new([(sel(&age, "0") & sel(&state, "S"), 100.0)])
        .with_split(InitSplit::new(&age, w2("0", 0.0, "5", 1.0)).normalize());
    let y = y0(&pop, &pm);
    close(y[rows(&pm, &(sel(&age, "0") & sel(&state, "S")))[0]], 100.0);
}

#[test]
fn overlap_adds() {
    let state = prop("state", &["S", "I"]);
    let pm = PropertyMap::from_property(&state);
    let pop = InitialPopulation::new([
        (sel(&state, "S"), num(10.0)),
        (Selector::everything(), num(30.0)),
    ]);
    let y = y0(&pop, &pm);
    close(y[0], 25.0);
    close(y[1], 15.0);
}

#[test]
fn normalize_true() {
    let age = prop("age", &["a", "b"]);
    let pm = PropertyMap::from_property(&age);
    let pop = InitialPopulation::new([(Selector::everything(), 100.0)])
        .with_split(InitSplit::new(&age, w2("a", 2.0, "b", 6.0)).normalize());
    let y = y0(&pop, &pm);
    close(y[0], 25.0);
    close(y[1], 75.0);
}

#[test]
fn mapping_weights_use_trait_code_order_n4() {
    let age = prop("age", &["a", "b"]);
    let pm = PropertyMap::from_property(&age);
    let pop = InitialPopulation::new([(Selector::everything(), 100.0)])
        .with_split(InitSplit::new(&age, w2("b", 0.75, "a", 0.25)));
    let y = y0(&pop, &pm);
    close(y[0], 25.0);
    close(y[1], 75.0);
}

#[test]
fn model_wiring() {
    let state = prop("state", &["Y"]);
    let pm = PropertyMap::from_property(&state);
    let mut model = FlowModel::new(pm);
    model
        .add_flow(EntryFlow::new("in", sel(&state, "Y"), 0.0))
        .unwrap();
    assert!(model.initial_population().is_none());
    model.set_initial_population(InitialPopulation::new([(sel(&state, "Y"), 7.0)]));
    let pop = model.initial_population().unwrap();
    assert_eq!(y0(pop, model.pmap()), vec![7.0]);
}
