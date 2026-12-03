//! Card M5a: the save tape. Saves evaluated at the exported states agree with summer4's raw saves
//! (decision 0005 envelope `10 * (atol + rtol * |y|)`), the plan machinery and its errors, and
//! the save-tape VJP (dot test against the dual-number forward, finite differences).
//!
//! The parity part skips when `parity/refs/models/<case>` is absent. Run with `-- --nocapture`
//! for the worst error ratios.
mod common;

use std::sync::Arc;

use summer4_expr::post::Quantity;
use summer4_expr::scalar::Dual64;
use summer4_expr::{ExtraParams, FlowReduce, NdArray, ParamPath, ParamValues, flow_ref, param};
use summer4_expr::{constant, reduce_by, state, time};
use summer4_model::{
    CompileOptions, FlowModel, ModelError, PlanOptions, SaveAxis, SavePlan, SavedModel,
};
use summer4_parity::models::*;
use summer4_parity::npz::*;
use summer4_parity::{prop, sel};
use summer4_solve::OdeSystem;
use summer4_taxonomy::{EdgeSelector, PropRef, Side};

use common::grad::{Rng, dot};

fn comp(w: Option<summer4_taxonomy::Selector>) -> Quantity {
    Quantity::Compartments {
        where_: w,
        group_by: None,
    }
}

fn fm(name: &str) -> Quantity {
    Quantity::FlowMass {
        flows: [Arc::<str>::from(name)].into_iter().collect(),
        where_: None,
        group_by: None,
    }
}

fn params_of(run: &serde_json::Value) -> ParamValues {
    run["params"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| {
            (
                ParamPath::from_name(k),
                NdArray::scalar(v.as_f64().unwrap()),
            )
        })
        .collect()
}

fn values(pairs: &[(&str, f64)]) -> ParamValues {
    pairs
        .iter()
        .map(|(k, v)| (ParamPath::from_name(k), NdArray::scalar(*v)))
        .collect()
}

fn saved(model: &FlowModel, plan: &SavePlan, opts: &PlanOptions) -> SavedModel {
    let cm = model.compile(&CompileOptions::default()).unwrap();
    cm.plan_saves(plan, opts).unwrap()
}

// ---- parity at the exported states -----------------------------------------------------------

/// Evaluate the save tape at the exported states and compare every listed key with the exported
/// raw saves. `state_run` names the run whose `compartments` give the states.
fn check(
    case: &str,
    model: &FlowModel,
    plan: &SavePlan,
    keys: &[&str],
    state_run: impl Fn(&str) -> String,
) {
    let Some((meta, mut npz)) = open_case(case) else {
        return;
    };
    let sm = saved(model, plan, &PlanOptions::default());
    for run in meta["runs"].as_array().unwrap() {
        let name = run["name"].as_str().unwrap();
        if !has(&mut npz, &format!("L3.{name}.{}", keys[0])) {
            continue;
        }
        let ctl = &run["solver"]["controller"];
        let rtol = ctl["rtol"].as_f64().unwrap_or(1e-6);
        let atol = ctl["atol"].as_f64().unwrap_or(1e-9);
        let srun = state_run(name);
        let ts = get1::<f64>(&mut npz, &format!("L3.{srun}.compartments.times")).unwrap();
        let ys = get_rows(&mut npz, &format!("L3.{srun}.compartments"), ts.len()).unwrap();
        let p = sm
            .params()
            .flatten(&params_of(run), ExtraParams::Ignore)
            .unwrap();
        let prep = sm.prepare(&p, Some(&ys[0])).unwrap();
        let mut ws = prep.workspace();
        let mut s = vec![0.0; sm.layout().width];
        let mut worst = vec![0.0_f64; keys.len()];
        let mut worst_rel = vec![0.0_f64; keys.len()];
        for (k, &t) in ts.iter().enumerate() {
            prep.save(&mut ws, t, &ys[k], &mut s);
            for (ki, key) in keys.iter().enumerate() {
                let want = get_rows(&mut npz, &format!("L3.{name}.{key}"), ts.len()).unwrap();
                let slot = &sm.layout().requests[*key];
                assert_eq!(slot.width, want[k].len(), "{case}/{name}/{key}: width");
                for i in 0..slot.width {
                    let (g, w) = (s[slot.offset + i], want[k][i]);
                    let env = atol + rtol * w.abs();
                    let ratio = (g - w).abs() / env;
                    assert!(
                        ratio <= 10.0,
                        "{case}/{name}/{key}[{k}][{i}] = {g} vs {w} (envelope ratio {ratio})"
                    );
                    worst[ki] = worst[ki].max(ratio);
                    worst_rel[ki] = worst_rel[ki].max((g - w).abs() / w.abs().max(1e-300));
                }
            }
        }
        eprintln!(
            "{case}/{name}: {} points; envelope ratio / max rel err per key: {}",
            ts.len(),
            keys.iter()
                .enumerate()
                .map(|(i, k)| format!("{k} {:.1e}/{:.1e}", worst[i], worst_rel[i]))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
}

fn same(n: &str) -> String {
    n.to_string()
}

#[test]
fn saves_p1() {
    let (state, _) = sir();
    let plan = SavePlan::everything()
        .with("compartments", comp(None))
        .with("infected", comp(Some(sel(&state, "I"))));
    check("P1", &p1(), &plan, &["compartments", "infected"], same);
}

#[test]
fn saves_p2() {
    let plan = SavePlan::everything().with("compartments", comp(None));
    check("P2", &p2(), &plan, &["compartments"], same);
}

#[test]
fn saves_p3() {
    let names = [
        "prey_birth",
        "prey_death",
        "predation",
        "predator_birth",
        "predator_death",
    ];
    let mut plan = SavePlan::everything().with("compartments", comp(None));
    for n in names {
        plan = plan.with(n, fm(n));
    }
    // The `main` run saves the states; the `flows` run saves the flows, at the same times and
    // parameters, so its states are `main`'s.
    check("P3", &p3(), &plan, &["compartments"], same);
    check("P3", &p3(), &plan, &names, |_| "main".to_string());
}

#[test]
fn saves_p5a() {
    let (state, _) = sir();
    let plan = SavePlan::everything()
        .with("compartments", comp(None))
        .with("infectious", comp(Some(sel(&state, "I"))))
        .with("population_by_age", comp(None))
        .with("incidence_by_age", fm("infection"));
    check(
        "P5a",
        &p5a(),
        &plan,
        &[
            "compartments",
            "infectious",
            "population_by_age",
            "incidence_by_age",
        ],
        same,
    );
}

fn tb_plan() -> SavePlan {
    let stage = prop("stage", &["incipient", "active", "cleared"]);
    SavePlan::everything()
        .with("compartments", comp(None))
        .with("progression_by_focus", fm("progression"))
        .with("active_by_focus", comp(Some(sel(&stage, "active"))))
}

#[test]
fn saves_p5b() {
    let keys = ["compartments", "progression_by_focus", "active_by_focus"];
    check("P5b", &tb(false), &tb_plan(), &keys, same);
    check("P5b_adjust", &tb(true), &tb_plan(), &keys, same);
}

#[test]
fn saves_p6() {
    let keys = ["compartments", "ageing", "infection", "recovery", "foi"];
    check(
        "P6_proportionate",
        &mixing_model(vec![1.0; 9]),
        &SavePlan::everything(),
        &keys,
        same,
    );
    check(
        "P6_assortative",
        &mixing_model(vec![0.8, 0.15, 0.05, 0.1, 0.8, 0.1, 0.05, 0.15, 0.8]),
        &SavePlan::everything(),
        &keys,
        same,
    );
}

// ---- plans -----------------------------------------------------------------------------------

#[test]
fn expand_p6_is_the_five_keys_in_order() {
    let cm = mixing_model(vec![1.0; 9])
        .compile(&CompileOptions::default())
        .unwrap();
    let plan = summer4_model::expand(&cm, &SavePlan::everything()).unwrap();
    let keys: Vec<&str> = plan.requests.keys().map(|k| &**k).collect();
    assert_eq!(
        keys,
        ["compartments", "ageing", "infection", "recovery", "foi"]
    );
    let sm = cm.plan_saves(&SavePlan::everything(), &PlanOptions::default());
    let sm = sm.unwrap();
    assert_eq!(sm.layout().width, 9 + 6 + 3 + 3 + 3);
    assert!(matches!(
        sm.layout().requests["foi"].axis,
        SaveAxis::Prop(ref p) if p.name() == "age"
    ));
    assert!(matches!(
        sm.layout().requests["ageing"].axis,
        SaveAxis::Edges { .. }
    ));
}

#[test]
fn ts_and_flow_reads_of_a_plan() {
    let plan = SavePlan::everything()
        .with_ts("a", fm("infection"), &[0.0, 1.0])
        .with("b", comp(None))
        .grid(&[0.0, 2.0]);
    assert_eq!(plan.requests["a"].ts.as_deref(), Some(&[0.0, 1.0][..]));
    assert_eq!(plan.ts.as_deref(), Some(&[0.0, 2.0][..]));
    let reads: Vec<String> = plan.flow_reads().iter().map(|s| s.to_string()).collect();
    assert_eq!(reads, ["infection"]);
}

// ---- hand computations -----------------------------------------------------------------------

#[test]
fn hand_computed_saves_on_p5a() {
    let model = p5a();
    let (state, age) = (
        prop("state", &["S", "I", "R"]),
        prop("age", &["young", "old"]),
    );
    let by_age = Quantity::Compartments {
        where_: Some(sel(&state, "I")),
        group_by: Some(age.clone()),
    };
    let dest_age = Quantity::FlowMass {
        flows: [Arc::<str>::from("infection")].into_iter().collect(),
        where_: None,
        group_by: Some((age.clone(), Side::Dest)),
    };
    let twice = Quantity::FlowMass {
        flows: [Arc::<str>::from("infection"), Arc::<str>::from("infection")]
            .into_iter()
            .collect(),
        where_: None,
        group_by: None,
    };
    let kept = Quantity::FlowMass {
        flows: [Arc::<str>::from("infection")].into_iter().collect(),
        where_: Some(EdgeSelector::Dest(sel(&age, "old"))),
        group_by: None,
    };
    let plan = SavePlan::everything()
        .with("by_age", by_age)
        .with("dest_age", dest_age)
        .with("mass", fm("infection"))
        .with("twice", twice)
        .with("kept", kept);
    let sm = saved(&model, &plan, &PlanOptions::default());
    let p = sm
        .params()
        .flatten(
            &values(&[("beta", 0.5), ("gamma", 0.2)]),
            ExtraParams::Error,
        )
        .unwrap();
    let y = Rng(7).vec(6, 0.5, 2.0);
    let prep = sm.prepare(&p, None).unwrap();
    let mut ws = prep.workspace();
    let mut s = vec![0.0; sm.layout().width];
    prep.save(&mut ws, 1.5, &y, &mut s);
    let get = |k: &str| {
        let r = &sm.layout().requests[k];
        s[r.offset..r.offset + r.width].to_vec()
    };
    let pm = sm.model().pmap();
    let st = pm.column(PropRef::Name("state")).unwrap();
    let ag = pm.column(PropRef::Name("age")).unwrap();
    let mut want = [0.0; 2];
    for c in 0..6 {
        if st[c] == 1 {
            want[ag[c] as usize] += y[c];
        }
    }
    assert_eq!(get("by_age"), want);
    let mass = get("mass");
    let edges = sm.model().edges("infection").unwrap();
    let dest = edges.dest_idx().unwrap();
    let mut want = [0.0; 2];
    for (e, &d) in dest.iter().enumerate() {
        want[ag[d as usize] as usize] += mass[e];
    }
    assert_eq!(get("dest_age"), want);
    let twice = get("twice");
    for (a, b) in twice.iter().zip(&mass) {
        assert_eq!(*a, b + b);
    }
    assert_eq!(get("kept").len(), 1);
    let old_edge = dest.iter().position(|&d| ag[d as usize] == 1).unwrap();
    assert_eq!(get("kept")[0], mass[old_edge]);
    match &sm.layout().requests["kept"].axis {
        SaveAxis::Edges { rows, .. } => assert_eq!(rows.as_deref(), Some(&[old_edge as u32][..])),
        a => panic!("{a:?}"),
    }
}

// ---- errors, saved expressions, closed roots ---------------------------------------------------

fn plan_err(model: &FlowModel, plan: SavePlan) -> ModelError {
    let cm = model.compile(&CompileOptions::default()).unwrap();
    cm.plan_saves(&plan, &PlanOptions::default()).unwrap_err()
}

fn saved_expr(e: &summer4_expr::NodeRef, over: Option<summer4_taxonomy::Property>) -> Quantity {
    Quantity::SavedExpr {
        expr: e.clone(),
        over,
    }
}

#[test]
fn save_errors_have_summer4_messages() {
    let m = mixing_model(vec![1.0; 9]);
    let e = plan_err(
        &m,
        SavePlan::everything().with("x", Quantity::GroupedOutput("nope".into())),
    );
    assert_eq!(
        e.to_string(),
        "GroupedOutput 'nope' not captured. Known: foi."
    );
    let e = plan_err(&m, SavePlan::everything().with("x", fm("zzz")));
    assert_eq!(e.to_string(), "Flow 'zzz' not in SaveContext.flows.");
    let both = Quantity::FlowMass {
        flows: [Arc::<str>::from("infection"), Arc::<str>::from("recovery")]
            .into_iter()
            .collect(),
        where_: None,
        group_by: None,
    };
    let e = plan_err(&m, SavePlan::everything().with("x", both));
    assert_eq!(
        e.to_string(),
        "FlowMass flows 'infection' and 'recovery' do not share selected dims after where/group_by."
    );
    // Per-compartment values, and grouped values with the wrong `over`.
    let e = plan_err(
        &m,
        SavePlan::everything().with("x", saved_expr(state().node(), None)),
    );
    assert_eq!(
        e.to_string(),
        "A saved expression must give one value, or one per trait of a property; this one has shape (9,). Save per-compartment or per-edge values with Compartments or FlowMass."
    );
    let age = prop("age", &["child", "adult", "elder"]);
    let state_p = prop("state", &["S", "I", "R"]);
    let by_age = reduce_by(&age, None);
    let e = plan_err(
        &m,
        SavePlan::everything().with("x", saved_expr(by_age.node(), Some(state_p))),
    );
    assert_eq!(
        e.to_string(),
        "A saved expression evaluated to values grouped by ['age'], but its over= is state. Pass SavedExpr(expr, over=age) (or check the expression)."
    );
    // Inferred `over`: no error, and the axis is the age property.
    let ok = m
        .compile(&CompileOptions::default())
        .unwrap()
        .plan_saves(
            &SavePlan::everything().with("x", saved_expr(by_age.node(), None)),
            &PlanOptions::default(),
        )
        .unwrap();
    assert!(matches!(
        ok.layout().requests["x"].axis,
        SaveAxis::Prop(ref p) if p.name() == "age"
    ));
}

#[test]
fn saved_expressions_and_closed_roots_on_p2() {
    let model = p2();
    let cm = model.compile(&CompileOptions::default()).unwrap();
    // A parameter expression saved as a constant series; time as a step-stage scalar.
    let doubled = (param("contact_rate") * 2.0).node().clone();
    let plan = SavePlan::everything()
        .with("compartments", comp(None))
        .with("doubled", saved_expr(&doubled, None))
        .with("t", saved_expr(time().node(), None))
        .with(
            "flow_sum",
            saved_expr(flow_ref("infection", FlowReduce::Sum).node(), None),
        );
    let closed = vec![
        param("recovery_rate").exp().node().clone(),
        constant(3.0).node().clone(),
    ];
    let sm = cm
        .plan_saves(
            &plan,
            &PlanOptions {
                closed: closed.clone(),
                ..Default::default()
            },
        )
        .unwrap();
    let p = sm
        .params()
        .flatten(
            &values(&[("contact_rate", 0.5), ("recovery_rate", 0.2)]),
            ExtraParams::Error,
        )
        .unwrap();
    let prep = sm.prepare(&p, None).unwrap();
    assert_eq!(prep.closed(), &[0.2_f64.exp(), 3.0]);
    let mut ws = prep.workspace();
    let mut s = vec![0.0; sm.layout().width];
    let y = [900.0, 100.0, 0.0];
    prep.save(&mut ws, 4.25, &y, &mut s);
    let l = sm.layout();
    assert_eq!(s[l.requests["doubled"].offset], 1.0);
    assert_eq!(s[l.requests["t"].offset], 4.25);
    let mut dy = [0.0; 3];
    prep.rhs(&mut ws, 4.25, &y, &mut dy);
    let fs = s[l.requests["flow_sum"].offset];
    assert!((fs - 45.0).abs() <= 1e-12 * 45.0, "{fs}");

    // step_forward of a planned model equals the base model's, bitwise.
    let base_p = cm
        .params()
        .flatten(
            &values(&[("contact_rate", 0.5), ("recovery_rate", 0.2)]),
            ExtraParams::Error,
        )
        .unwrap();
    let base = cm.prepare(&base_p).unwrap();
    let mut bws = base.workspace();
    let mut bdy = [0.0; 3];
    base.rhs(&mut bws, 4.25, &y, &mut bdy);
    for i in 0..3 {
        assert_eq!(bdy[i].to_bits(), dy[i].to_bits());
    }

    // A closed root that reads time or state is refused.
    for bad in [time().node().clone(), state().node().clone()] {
        let e = cm
            .plan_saves(
                &SavePlan::everything(),
                &PlanOptions {
                    closed: vec![bad],
                    ..Default::default()
                },
            )
            .unwrap_err();
        assert!(matches!(e, ModelError::ClosedNotRun { .. }));
        assert!(e.to_string().starts_with("eval_closed only evaluates"));
    }
}

// ---- gradients -------------------------------------------------------------------------------

/// `<J u, w> = <u, J^T w>` against the dual-number forward through the save tape, plus central
/// finite differences in `y`, with a plan that shares a slot between two requests.
fn check_save_vjp(model: &FlowModel, plan: &SavePlan, pairs: &[(&str, f64)], what: &str) {
    let sm = saved(model, plan, &PlanOptions::default());
    let p = sm
        .params()
        .flatten(&values(pairs), ExtraParams::Error)
        .unwrap();
    let n = sm.model().n_states();
    let (w_s, n_h) = (sm.layout().width, sm.model().n_h());
    let mut rng = Rng(0xABCD_EF01);
    let y = rng.vec(n, 0.5, 2.0);
    let t = 3.7;
    let prep = sm.prepare(&p, Some(&y)).unwrap();
    let mut ws = prep.workspace();
    let st = sm.model().save_tape().unwrap();
    let l = sm.model().step_layout();

    // Dual forward over (y, H) in direction (uy, uh); returns (values, tangent) of s.
    let dual = |uy: &[f64], uh: &[f64]| -> (Vec<f64>, Vec<f64>) {
        let mut wsd = sm.model().new_step_ws::<Dual64>();
        wsd[l.t.at(0)] = Dual64::from_re(t);
        for i in 0..n {
            wsd[l.y.at(i)] = Dual64::new(y[i], uy[i]);
        }
        for j in 0..n_h {
            wsd[l.h.at(j)] = Dual64::new(prep.h()[j], uh[j]);
        }
        st.tape.forward(&mut wsd);
        let (mut v, mut d) = (vec![0.0; w_s], vec![0.0; w_s]);
        for r in st.layout.requests.values() {
            for i in 0..r.width {
                v[r.offset + i] = wsd[r.slot.at(i)].re;
                d[r.offset + i] = wsd[r.slot.at(i)].eps;
            }
        }
        (v, d)
    };

    let mut s = vec![0.0; w_s];
    prep.save(&mut ws, t, &y, &mut s);
    let w = rng.vec(w_s, -1.0, 1.0);
    let (mut y_bar, mut h_bar) = (vec![0.0; n], vec![0.0; n_h]);
    prep.save_vjp(&mut ws, t, &y, &w, &mut y_bar, &mut h_bar);
    // Accumulates.
    let (mut y2, mut h2) = (y_bar.clone(), h_bar.clone());
    prep.save_vjp(&mut ws, t, &y, &w, &mut y2, &mut h2);
    for i in 0..n {
        assert!(
            (y2[i] - 2.0 * y_bar[i]).abs() <= 1e-14 * (1.0 + y_bar[i].abs()),
            "{what}"
        );
    }
    for _ in 0..3 {
        let (uy, uh) = (rng.vec(n, -1.0, 1.0), rng.vec(n_h, -1.0, 1.0));
        let (v, d) = dual(&uy, &uh);
        for i in 0..w_s {
            assert_eq!(v[i].to_bits(), s[i].to_bits(), "{what}: dual primal");
        }
        let lhs = dot(&w, &d);
        let rhs = dot(&uy, &y_bar) + dot(&uh, &h_bar);
        let scale: f64 = (0..w_s).map(|i| (w[i] * d[i]).abs()).sum::<f64>() + 1e-300;
        assert!(
            (lhs - rhs).abs() <= 1e-12 * scale,
            "{what}: dot test <Ju,w> = {lhs}, <u,J^T w> = {rhs}"
        );
    }
    // Central differences in y.
    let loss = |yy: &[f64]| {
        let mut ws = prep.workspace();
        let mut s = vec![0.0; w_s];
        prep.save(&mut ws, t, yy, &mut s);
        dot(&w, &s)
    };
    for i in 0..n {
        let (mut yp, mut ym) = (y.clone(), y.clone());
        let d = 1e-6 * y[i].abs().max(1.0);
        yp[i] += d;
        ym[i] -= d;
        let g = (loss(&yp) - loss(&ym)) / (2.0 * d);
        assert!(
            (g - y_bar[i]).abs() <= 1e-6 * (1.0 + g.abs()),
            "{what}: FD y[{i}]: {g} vs {}",
            y_bar[i]
        );
    }
}

#[test]
fn save_vjp_on_p5a() {
    let (state, age) = (
        prop("state", &["S", "I", "R"]),
        prop("age", &["young", "old"]),
    );
    let by_age = Quantity::Compartments {
        where_: Some(sel(&state, "I")),
        group_by: Some(age.clone()),
    };
    let grouped_flow = Quantity::FlowMass {
        flows: [Arc::<str>::from("infection")].into_iter().collect(),
        where_: None,
        group_by: Some((age.clone(), Side::Dest)),
    };
    let expr = (param("beta") * reduce_by(&age, None)).node().clone();
    let plan = SavePlan::everything()
        .with("compartments", comp(None))
        .with("population_by_age", comp(None))
        .with("infectious", comp(Some(sel(&state, "I"))))
        .with("by_age", by_age)
        .with("incidence", fm("infection"))
        .with("recovery", fm("recovery"))
        .with("dest_age", grouped_flow)
        .with("foi", Quantity::GroupedOutput("foi".into()))
        .with("scaled", saved_expr(&expr, None));
    check_save_vjp(&p5a(), &plan, &[("beta", 0.5), ("gamma", 0.2)], "P5a");
}

#[test]
fn save_vjp_on_p6() {
    let model = mixing_model(vec![0.8, 0.15, 0.05, 0.1, 0.8, 0.1, 0.05, 0.15, 0.8]);
    check_save_vjp(
        &model,
        &SavePlan::everything(),
        &[("contact_rate", 0.6)],
        "P6",
    );
}

#[test]
fn hard_sites_in_saves_are_diagnosed() {
    use summer4_model::{Diagnostic, RootLoc};
    let model = p2();
    let cm = model.compile(&CompileOptions::default()).unwrap();
    // `floor(t)` is a discontinuity in a saved expression.
    let e = time().floor();
    let sm = cm
        .plan_saves(
            &SavePlan::everything().with("fl", saved_expr(e.node(), None)),
            &PlanOptions::default(),
        )
        .unwrap();
    assert!(sm.model().diagnostics().iter().any(|d| matches!(
        d,
        Diagnostic::Discontinuity { location: RootLoc::Save(k), .. } if &**k == "fl"
    )));
}
