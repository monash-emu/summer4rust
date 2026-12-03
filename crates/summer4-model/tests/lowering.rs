//! Card M2 tests: the compiled model's vector field and its reverse mode.
//!
//! * `rhs_vjp` against the dual-number JVP (dot-product identity, rtol 1e-12) and against
//!   central finite differences (`h = 1e-6 * max(1, |x|)`, rtol 1e-6), on P1, P3, P5b,
//!   P5b_adjust and a synthetic model that adds grouped reductions, `FlowRef` sums, a Gaussian
//!   pulse, a hard condition and an array parameter.
//! * `run_vjp` against finite differences of `H(p)`, and the chain `run_vjp(rhs_vjp.p_bar)`
//!   against finite differences of `sum(v . dy)` as a function of `p`.
//! * Card M4: the same two checks on P2, P6 (both mixing matrices) and P7, which read a force of
//!   infection (grouped sums, mixing matrix, `MatVec`), and on a Hermite-interpolated rate.
//! * Card M3's wiring: `run_vjp` through the initial population (`prepare(p)`), against finite
//!   differences.
//! * Hand-computed `dy`, mass conservation and the alignment errors.
mod common;
#[path = "common/parity_models.rs"]
mod parity_models;

use common::grad::*;
use common::models::*;
use common::*;
use summer4_expr::{
    FlowReduce, ParamPath, flow_ref, gaussian_pulse, hard, param, reduce, reduce_by, time, where_,
};
use summer4_model::{CompileOptions, EntryFlow, FlowModel, ModelError, TransitionFlow};
use summer4_solve::OdeSystem;
use summer4_taxonomy::Property;

fn p3_case() -> Case {
    case(
        &p3(),
        &[
            ("alpha", 0.6),
            ("mu", 0.1),
            ("a", 0.02),
            ("e", 0.5),
            ("d", 0.25),
        ],
        3,
    )
}

fn tb_case(adjusted: bool) -> Case {
    case(
        &tb(adjusted),
        &[
            ("progression_rate", 0.1),
            ("prop_infectious", 0.3),
            ("clearance_rate", 0.2),
            ("high_focus_clearance", 0.5),
        ],
        5,
    )
}

/// `state x age` with grouped reductions, `FlowRef` sums, a Gaussian pulse, a hard condition,
/// `FlowRef` grouped sums into an entry flow.
fn grouped_model() -> (FlowModel, Property) {
    let (state, age, pm) = sir_age();
    let mut m = FlowModel::new(pm);
    let i_sel = sel(&state, "I");
    let force = param("beta") * reduce_by(&age, Some(i_sel)) / reduce_by(&age, None);
    let pulse = 1.0 + gaussian_pulse(time(), param("c"), param("w"), param("h"));
    m.add_flow(TransitionFlow::new(
        "infection",
        sel(&state, "S"),
        sel(&state, "I"),
        force * pulse,
    ))
    .unwrap();
    m.add_flow(TransitionFlow::new(
        "recovery",
        sel(&state, "I"),
        sel(&state, "R"),
        where_(
            hard::gt(time(), param("t_switch")),
            param("g1"),
            param("g2"),
        ),
    ))
    .unwrap();
    m.add_flow(TransitionFlow::new(
        "waning",
        sel(&state, "R"),
        sel(&state, "S"),
        param("omega") * flow_ref("recovery", FlowReduce::Sum) / (1.0 + reduce(None)),
    ))
    .unwrap();
    m.add_flow(EntryFlow::new(
        "births",
        sel(&state, "S"),
        param("b") * flow_ref("infection", FlowReduce::SumBy("age".into())),
    ))
    .unwrap();
    (m, age)
}

fn grouped_case() -> Case {
    let (m, _) = grouped_model();
    case(
        &m,
        &[
            ("beta", 0.8),
            ("c", 4.0),
            ("w", 2.0),
            ("h", 0.7),
            ("t_switch", 3.0),
            ("g1", 0.3),
            ("g2", 0.1),
            ("omega", 0.05),
            ("b", 0.02),
        ],
        7,
    )
}

#[test]
fn rhs_vjp_p3() {
    check_rhs_vjp(&p3_case(), "P3");
}

#[test]
fn rhs_vjp_p5b() {
    check_rhs_vjp(&tb_case(false), "P5b");
}

#[test]
fn rhs_vjp_p5b_adjust() {
    check_rhs_vjp(&tb_case(true), "P5b_adjust");
}

#[test]
fn rhs_vjp_p1() {
    let c = case(&p1(), &[], 11);
    assert_eq!(c.cm.n_h(), 0);
    check_rhs_vjp(&c, "P1");
}

#[test]
fn rhs_vjp_grouped_model() {
    check_rhs_vjp(&grouped_case(), "grouped");
}

#[test]
fn run_vjp_p3() {
    check_run_vjp(&p3_case(), "P3");
}

#[test]
fn run_vjp_p5b() {
    check_run_vjp(&tb_case(false), "P5b");
}

#[test]
fn run_vjp_p5b_adjust() {
    check_run_vjp(&tb_case(true), "P5b_adjust");
}

#[test]
fn run_vjp_grouped_model() {
    check_run_vjp(&grouped_case(), "grouped");
}

#[test]
fn p1_vector_field_by_hand() {
    // S -> I at 0.3 per capita of S, I -> R at 0.1 per capita of I.
    let c = case(&p1(), &[], 1);
    let prep = c.cm.prepare_with_y0(&c.p, &[0.7, 0.2, 0.1]).unwrap();
    let mut ws = prep.workspace();
    let mut dy = vec![0.0; 3];
    prep.rhs(&mut ws, 0.0, &[0.7, 0.2, 0.1], &mut dy);
    assert_eq!(dy, vec![-(0.3 * 0.7), 0.3 * 0.7 - 0.1 * 0.2, 0.1 * 0.2]);
    assert!(dy.iter().sum::<f64>().abs() < 1e-15);
}

#[test]
fn transition_flows_conserve_mass() {
    // Every flow of the grouped model but the entry flow is a transition: their dy sums to
    // zero; with births it sums to the births' total mass.
    let c = grouped_case();
    let prep = c.cm.prepare_with_y0(&c.p, &c.y).unwrap();
    let mut ws = prep.workspace();
    let mut dy = vec![0.0; c.cm.n_states()];
    prep.rhs(&mut ws, c.t, &c.y, &mut dy);
    let births = c.cm.flow_mass_slot("births").unwrap();
    let total: f64 = births.range().map(|i| ws.vals[i]).sum();
    assert!((dy.iter().sum::<f64>() - total).abs() <= 1e-13 * (1.0 + total.abs()));
}

#[test]
fn array_parameter_is_gathered_per_compartment() {
    // `v` has one value per compartment: S -> I uses v[S row], I -> R uses v[I row].
    let (state, pm) = sir();
    let mut m = FlowModel::new(pm);
    m.add_flow(TransitionFlow::new(
        "a",
        sel(&state, "S"),
        sel(&state, "I"),
        param("v"),
    ))
    .unwrap();
    m.add_flow(TransitionFlow::new(
        "b",
        sel(&state, "I"),
        sel(&state, "R"),
        param("v"),
    ))
    .unwrap();
    let mut opts = CompileOptions::default();
    opts.param_shapes.insert(ParamPath::from_name("v"), vec![3]);
    let cm = m.compile(&opts).unwrap();
    assert_eq!(cm.n_h(), 3);
    let prep = cm
        .prepare_with_y0(&[0.5, 0.25, 0.125], &[1.0, 2.0, 3.0])
        .unwrap();
    let mut ws = prep.workspace();
    let mut dy = vec![0.0; 3];
    prep.rhs(&mut ws, 0.0, &[1.0, 2.0, 3.0], &mut dy);
    assert_eq!(dy, vec![-0.5, 0.5 - 0.5, 0.5]);
    // And the gradient reaches every element of `v`.
    check_run_vjp(
        &Case {
            cm,
            p: vec![0.5, 0.25, 0.125],
            y: vec![1.0, 2.0, 3.0],
            t: 0.0,
        },
        "array param",
    );
}

#[test]
fn rate_of_the_wrong_length_is_an_error() {
    let (state, pm) = sir();
    let mut m = FlowModel::new(pm);
    m.add_flow(TransitionFlow::new(
        "a",
        sel(&state, "S"),
        sel(&state, "I"),
        param("v"),
    ))
    .unwrap();
    let mut opts = CompileOptions::default();
    opts.param_shapes.insert(ParamPath::from_name("v"), vec![5]);
    let err = m.compile(&opts).unwrap_err();
    assert_eq!(
        err.to_string(),
        "Rate last axis 5 matches neither pmap.size 3 nor n_edges 1."
    );
}

#[test]
fn grouped_rate_over_an_absent_property_is_an_error() {
    // `severity` exists only on I rows, so a flow leaving S cannot read a severity-grouped rate.
    let (state, sev, pm) = sir_severity();
    let mut m = FlowModel::new(pm);
    m.add_flow(TransitionFlow::new(
        "a",
        sel(&state, "S"),
        sel(&state, "I"),
        reduce_by(&sev, None),
    ))
    .unwrap();
    let err = m.compile(&CompileOptions::default()).unwrap_err();
    assert_eq!(
        err.to_string(),
        "Cannot align grouped rate over 'severity': some gather rows lack that property."
    );
}

#[test]
fn prepare_checks_lengths_and_needs_an_initial_population() {
    let c = p3_case();
    assert_eq!(
        c.cm.prepare_with_y0(&[0.0], &c.y).unwrap_err(),
        ModelError::ParamLen {
            expected: 5,
            got: 1
        }
    );
    assert_eq!(
        c.cm.prepare_with_y0(&c.p, &[0.0]).unwrap_err(),
        ModelError::StateLen {
            expected: 2,
            got: 1
        }
    );
    assert_eq!(
        c.cm.prepare(&c.p).unwrap_err(),
        ModelError::NoInitialPopulation
    );
    assert!(matches!(
        c.cm.edges("nope").unwrap_err(),
        ModelError::UnknownFlowKnown { .. }
    ));
}

#[test]
fn hoisting_is_the_frontier_of_run_stage_values() {
    // P5b: H holds the four parameter copies and the split table [1 - p, p]; nothing is
    // computed per step that depends on parameters only.
    let c = tb_case(false);
    let prep = c.cm.prepare_with_y0(&c.p, &[1.0; 4]).unwrap();
    let h: Vec<f64> = prep.h().to_vec();
    for want in [0.1, 0.2, 0.5, 0.7, 0.3] {
        assert!(
            h.iter().any(|x| (x - want).abs() < 1e-15),
            "H = {h:?} lacks {want}"
        );
    }
}

// ---- card M4: force of infection

fn p2_case() -> Case {
    case(
        &parity_models::p2(),
        &[("contact_rate", 0.5), ("recovery_rate", 0.2)],
        21,
    )
}

fn p6_case(matrix: Vec<f64>) -> Case {
    case(
        &parity_models::mixing_model(matrix),
        &[("contact_rate", 0.6)],
        23,
    )
}

fn p7_case() -> Case {
    case(&parity_models::p7(), &[("contact_rate", 0.5)], 25)
}

const ASSORTATIVE: [f64; 9] = [0.8, 0.15, 0.05, 0.1, 0.8, 0.1, 0.05, 0.15, 0.8];

#[test]
fn rhs_vjp_p2() {
    check_rhs_vjp(&p2_case(), "P2");
}

#[test]
fn rhs_vjp_p6() {
    check_rhs_vjp(&p6_case(vec![1.0; 9]), "P6 proportionate");
    check_rhs_vjp(&p6_case(ASSORTATIVE.to_vec()), "P6 assortative");
}

#[test]
fn rhs_vjp_p7() {
    check_rhs_vjp(&p7_case(), "P7");
}

#[test]
fn run_vjp_p2() {
    check_run_vjp(&p2_case(), "P2");
}

#[test]
fn run_vjp_p6() {
    check_run_vjp(&p6_case(vec![1.0; 9]), "P6 proportionate");
    check_run_vjp(&p6_case(ASSORTATIVE.to_vec()), "P6 assortative");
}

#[test]
fn run_vjp_p7() {
    check_run_vjp(&p7_case(), "P7");
}

// ---- card M3 wiring: y0 on the run tape

/// SIR with `S = pop - seed`, `I = seed` and a force of infection: `y0` and `H` depend on `p`.
fn param_init_model() -> FlowModel {
    let state = prop("state", &["S", "I", "R"]);
    let pm = summer4_taxonomy::PropertyMap::from_property(&state);
    let mut m = FlowModel::new(pm);
    let f = summer4_expr::ForceOfInfection::new(
        "infection",
        sel(&state, "I"),
        summer4_expr::FoiKind::Frequency,
        param("contact_rate").node().clone(),
    );
    m.add_flow(TransitionFlow::new(
        "infection",
        sel(&state, "S"),
        sel(&state, "I"),
        summer4_expr::foi(f).unwrap(),
    ))
    .unwrap();
    m.add_flow(TransitionFlow::new(
        "recovery",
        sel(&state, "I"),
        sel(&state, "R"),
        param("gamma"),
    ))
    .unwrap();
    m.set_initial_population(summer4_model::InitialPopulation::new([
        (sel(&state, "S"), param("pop") - param("seed")),
        (sel(&state, "I"), param("seed")),
    ]));
    m
}

#[test]
fn prepare_uses_the_run_tape_y0_and_run_vjp_seeds_it() {
    let m = param_init_model();
    let cm = m.compile(&CompileOptions::default()).unwrap();
    // Layout order: contact_rate, gamma, pop, seed.
    let p = flat(
        &cm,
        &values(&[
            ("contact_rate", 0.5),
            ("gamma", 0.2),
            ("pop", 1000.0),
            ("seed", 10.0),
        ]),
    );
    let prep = cm.prepare(&p).unwrap();
    assert_eq!(prep.y0(), &[990.0, 10.0, 0.0]);
    assert!(cm.run_layout().y0.is_some());

    let (n, n_h) = (cm.n_states(), cm.n_h());
    let mut rng = Rng(77);
    let (w, u) = (rng.vec(n, -1.0, 1.0), rng.vec(n_h, -1.0, 1.0));
    let g = prep.run_vjp(&u, &w);
    let l = |p: &[f64]| {
        let pr = cm.prepare(p).unwrap();
        dot(&w, pr.y0()) + dot(&u, pr.h())
    };
    for i in 0..p.len() {
        let (mut a, mut b) = (p.clone(), p.clone());
        let d = 1e-6 * p[i].abs().max(1.0);
        a[i] += d;
        b[i] -= d;
        let fd = (l(&a) - l(&b)) / (2.0 * d);
        assert!(
            (fd - g[i]).abs() <= 1e-6 * (1.0 + fd.abs()),
            "p[{i}]: FD {fd} vs run_vjp {}",
            g[i]
        );
    }
    // d(w . y0)/d pop = w_S, d/d seed = w_I - w_S: nonzero through the run tape.
    let g_y0 = prep.run_vjp(&vec![0.0; n_h], &w);
    assert!((g_y0[2] - w[0]).abs() < 1e-12 && (g_y0[3] - (w[1] - w[0])).abs() < 1e-12);

    // With the caller's y0 the cotangent of y0 is the caller's business.
    let ex = cm.prepare_with_y0(&p, &[1.0, 2.0, 3.0]).unwrap();
    assert_eq!(ex.run_vjp(&vec![0.0; n_h], &w), vec![0.0; p.len()]);
}
