//! Card M2 tests: the compiled model's vector field and its reverse mode.
//!
//! * `rhs_vjp` against the dual-number JVP (dot-product identity, rtol 1e-12) and against
//!   central finite differences (`h = 1e-6 * max(1, |x|)`, rtol 1e-6), on P1, P3, P5b,
//!   P5b_adjust and a synthetic model that adds grouped reductions, `FlowRef` sums, a Gaussian
//!   pulse, a hard condition and an array parameter.
//! * `run_vjp` against finite differences of `H(p)`, and the chain `run_vjp(rhs_vjp.p_bar)`
//!   against finite differences of `sum(v . dy)` as a function of `p`.
//! * Hand-computed `dy`, mass conservation and the alignment errors.
mod common;

use common::models::*;
use common::*;
use summer4_expr::scalar::Dual64;
use summer4_expr::{
    ExtraParams, FlowReduce, NdArray, ParamPath, ParamValues, flow_ref, gaussian_pulse, hard,
    param, reduce, reduce_by, time, where_,
};
use summer4_model::{
    CompileOptions, CompiledModel, EntryFlow, FlowModel, ModelError, TransitionFlow,
};
use summer4_solve::{OdeSystem, OdeVjp};
use summer4_taxonomy::Property;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn vec(&mut self, n: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..n).map(|_| lo + (hi - lo) * self.next()).collect()
    }
}

fn values(pairs: &[(&str, f64)]) -> ParamValues {
    pairs
        .iter()
        .map(|(k, v)| (ParamPath::from_name(k), NdArray::scalar(*v)))
        .collect()
}

fn flat(cm: &CompiledModel, v: &ParamValues) -> Vec<f64> {
    cm.params().flatten(v, ExtraParams::Error).unwrap()
}

/// One model under test: compiled, parameters, a random state.
struct Case {
    cm: CompiledModel,
    p: Vec<f64>,
    y: Vec<f64>,
    t: f64,
}

fn case(model: &FlowModel, pairs: &[(&str, f64)], seed: u64) -> Case {
    case_with(model, &CompileOptions::default(), pairs, seed)
}

fn case_with(model: &FlowModel, opts: &CompileOptions, pairs: &[(&str, f64)], seed: u64) -> Case {
    let cm = model.compile(opts).unwrap();
    let p = flat(&cm, &values(pairs));
    let y = Rng(seed | 1).vec(cm.n_states(), 0.5, 2.0);
    Case { cm, p, y, t: 3.7 }
}

/// `dy` at an explicit `H`, through the generic step interpreter.
fn dy_at(cm: &CompiledModel, t: f64, y: &[f64], h: &[f64]) -> Vec<f64> {
    let mut ws = cm.new_step_ws::<f64>();
    let mut dy = vec![0.0; cm.n_states()];
    cm.step_forward(&mut ws, t, y, h, &mut dy);
    dy
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `rhs_vjp` against the dual-number JVP and central finite differences.
fn check_rhs_vjp(c: &Case, what: &str) {
    let cm = &c.cm;
    let prep = cm.prepare_with_y0(&c.p, &c.y).unwrap();
    let (n, n_h) = (cm.n_states(), cm.n_h());
    let mut rng = Rng(0x9E37_79B9);
    let v = rng.vec(n, -1.0, 1.0);

    let mut ws = prep.workspace();
    let (mut y_bar, mut h_bar) = (vec![0.0; n], vec![0.0; n_h]);
    prep.rhs_vjp(&mut ws, c.t, &c.y, &v, &mut y_bar, &mut h_bar);

    // Accumulation: a second call adds the same again.
    let (mut y2, mut h2) = (y_bar.clone(), h_bar.clone());
    prep.rhs_vjp(&mut ws, c.t, &c.y, &v, &mut y2, &mut h2);
    for i in 0..n {
        assert!(
            (y2[i] - 2.0 * y_bar[i]).abs() <= 1e-14 * (1.0 + y_bar[i].abs()),
            "{what}: y_bar accumulates"
        );
    }
    for j in 0..n_h {
        assert!(
            (h2[j] - 2.0 * h_bar[j]).abs() <= 1e-14 * (1.0 + h_bar[j].abs()),
            "{what}: h_bar accumulates"
        );
    }

    // Dot-product identity against the dual-number forward, in a few random directions.
    for _ in 0..3 {
        let (uy, uh) = (rng.vec(n, -1.0, 1.0), rng.vec(n_h, -1.0, 1.0));
        let yd: Vec<Dual64> =
            c.y.iter()
                .zip(&uy)
                .map(|(a, b)| Dual64::new(*a, *b))
                .collect();
        let hd: Vec<Dual64> = prep
            .h()
            .iter()
            .zip(&uh)
            .map(|(a, b)| Dual64::new(*a, *b))
            .collect();
        let mut wsd = cm.new_step_ws::<Dual64>();
        let mut dyd = vec![Dual64::from_re(0.0); n];
        cm.step_forward(&mut wsd, Dual64::from_re(c.t), &yd, &hd, &mut dyd);
        // The dual primal equals the f64 primal.
        let mut dy = vec![0.0; n];
        prep.rhs(&mut ws, c.t, &c.y, &mut dy);
        for i in 0..n {
            assert_eq!(dyd[i].re.to_bits(), dy[i].to_bits(), "{what}: dual primal");
        }
        let lhs: f64 = (0..n).map(|i| v[i] * dyd[i].eps).sum();
        let rhs = dot(&uy, &y_bar) + dot(&uh, &h_bar);
        let scale: f64 = (0..n).map(|i| (v[i] * dyd[i].eps).abs()).sum::<f64>() + 1e-300;
        assert!(
            (lhs - rhs).abs() <= 1e-12 * scale,
            "{what}: dot test <Ju,v> = {lhs}, <u,J^T v> = {rhs}"
        );
    }

    // Central finite differences of L = v . dy in every y_i and H_j.
    let loss = |y: &[f64], h: &[f64]| dot(&v, &dy_at(cm, c.t, y, h));
    let fd = |x0: f64| 1e-6 * x0.abs().max(1.0);
    for i in 0..n {
        let (mut yp, mut ym) = (c.y.clone(), c.y.clone());
        let d = fd(c.y[i]);
        yp[i] += d;
        ym[i] -= d;
        let g = (loss(&yp, prep.h()) - loss(&ym, prep.h())) / (2.0 * d);
        assert!(
            (g - y_bar[i]).abs() <= 1e-6 * (1.0 + g.abs()),
            "{what}: FD y[{i}]: {g} vs {}",
            y_bar[i]
        );
    }
    for j in 0..n_h {
        let (mut hp, mut hm) = (prep.h().to_vec(), prep.h().to_vec());
        let d = fd(prep.h()[j]);
        hp[j] += d;
        hm[j] -= d;
        let g = (loss(&c.y, &hp) - loss(&c.y, &hm)) / (2.0 * d);
        assert!(
            (g - h_bar[j]).abs() <= 1e-6 * (1.0 + g.abs()),
            "{what}: FD H[{j}]: {g} vs {}",
            h_bar[j]
        );
    }
}

/// `run_vjp` against finite differences of `H(p)`, then the chain `p_bar = run_vjp(h_bar)`
/// against finite differences of `v . dy` as a function of `p`.
fn check_run_vjp(c: &Case, what: &str) {
    let cm = &c.cm;
    let prep = cm.prepare_with_y0(&c.p, &c.y).unwrap();
    let (n, n_h) = (cm.n_states(), cm.n_h());
    let mut rng = Rng(0xC0FF_EE11);
    let fd = |x0: f64| 1e-6 * x0.abs().max(1.0);

    // L(p) = w . H(p).
    let w = rng.vec(n_h, -1.0, 1.0);
    let g = prep.run_vjp(&w, &[]);
    assert_eq!(g.len(), c.p.len());
    let l = |p: &[f64]| dot(&w, cm.prepare_with_y0(p, &c.y).unwrap().h());
    for i in 0..c.p.len() {
        let (mut pp, mut pm) = (c.p.clone(), c.p.clone());
        let d = fd(c.p[i]);
        pp[i] += d;
        pm[i] -= d;
        let want = (l(&pp) - l(&pm)) / (2.0 * d);
        assert!(
            (want - g[i]).abs() <= 1e-6 * (1.0 + want.abs()),
            "{what}: run_vjp p[{i}]: FD {want} vs {}",
            g[i]
        );
    }

    // The chain: G(p) = v . dy(t, y; H(p)).
    let v = rng.vec(n, -1.0, 1.0);
    let mut ws = prep.workspace();
    let (mut y_bar, mut h_bar) = (vec![0.0; n], vec![0.0; n_h]);
    prep.rhs_vjp(&mut ws, c.t, &c.y, &v, &mut y_bar, &mut h_bar);
    let g = prep.run_vjp(&h_bar, &[]);
    let gl = |p: &[f64]| {
        let pr = cm.prepare_with_y0(p, &c.y).unwrap();
        dot(&v, &dy_at(cm, c.t, &c.y, pr.h()))
    };
    for i in 0..c.p.len() {
        let (mut pp, mut pm) = (c.p.clone(), c.p.clone());
        let d = fd(c.p[i]);
        pp[i] += d;
        pm[i] -= d;
        let want = (gl(&pp) - gl(&pm)) / (2.0 * d);
        assert!(
            (want - g[i]).abs() <= 1e-6 * (1.0 + want.abs()),
            "{what}: chain p[{i}]: FD {want} vs {}",
            g[i]
        );
    }
}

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
