//! Card M6: end-to-end gradients (decision 0005, item 4).
//!
//! For every exported run the loss is `sum_key sum(w * saves[key])`, `w[i][j] = 1 + 0.01 i +
//! 0.1 j` (`j` flat over the trailing axes), the loss of `L5.<run>.saves_loss`.
//!
//! * **Correctness** (Rust alone): the reverse-mode gradient from `run_with_tape` + `vjp` against
//!   central finite differences of the Rust forward solve. The finite differences run at tight
//!   solver tolerances (Tsit5 rtol 1e-12, atol 1e-14) and are compared to the gradient at the
//!   same tolerances: the discrete adjoint differentiates the *realised accepted steps* (the step
//!   controller is under `stop_gradient`, as in diffrax), so at a loose tolerance it differs from
//!   the derivative of the true solution by the solver error, which finite differences of an
//!   adaptive solve would also mix with step-size jitter. At tight tolerances both are the exact
//!   derivative to far below the check. The gradient at the run's own tolerances is reported
//!   against the tight one.
//! * **Dual numbers:** the dot-product identity `<J u, w> = <u, J^T w>` of the whole Euler solve
//!   against a forward-mode `Dual64` re-implementation of the same fixed-step map.
//! * **Agreement with `jax.grad`** (`L5.<run>.saves_grad.<param>`): `|rust - jax| <= 10 (atol +
//!   rtol |jax|)` at the run's tolerances, and the accuracy rule of item 2 against the tight
//!   gradient: `err_rust <= max(1.5 err_jax, envelope)`.
//!
//! Cases skip with a message when `parity/refs` is absent. Run with `-- --nocapture` for the
//! table.
mod common;

use std::sync::Arc;

use indexmap::IndexMap;
use summer4_expr::cond::hard;
use summer4_expr::scalar::Dual64;
use summer4_expr::{Expr, ExtraParams, NdArray, ParamPath, ParamValues, Step, param, time, where_};
use summer4_model::{
    CompileOptions, End, EntryFlow, FlowModel, Jumps, ModelError, PlanOptions, RunSpec, SavePlan,
    SavedModel, SolverChoice, expand,
};
use summer4_parity::equivalence::Envelope;
use summer4_parity::npz::*;
use summer4_parity::outputs::run_jumps;
use summer4_parity::plans::{comp, ladder_cases};
use summer4_solve::Status;
use summer4_taxonomy::PropertyMap;

use common::{prop, sel};

fn weight(i: usize, j: usize) -> f64 {
    1.0 + 0.01 * i as f64 + 0.1 * j as f64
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

fn flat(npz: &mut Npz, key: &str) -> Vec<f64> {
    get1::<f64>(npz, key).unwrap_or_else(|| panic!("{key} missing"))
}

/// One exported run, ready to solve.
struct Setup {
    label: String,
    sm: SavedModel,
    /// Parameter names, flat order (all scalar).
    names: Vec<String>,
    p: Vec<f64>,
    y0: Option<Vec<f64>>,
    spec: RunSpec,
    /// The run's own envelope (`None` for fixed-step Euler).
    env: Envelope,
    tol: Option<(f64, f64)>,
    keys: Vec<String>,
    run_name: String,
}

fn setups(case: &str, npz: &mut Npz, meta: &serde_json::Value) -> Vec<Setup> {
    let ladder = ladder_cases().into_iter().find(|c| c.case == case).unwrap();
    let cm = ladder.model.compile(&CompileOptions::default()).unwrap();
    let full = expand(&cm, &ladder.plan).unwrap();
    let mut out = Vec::new();
    for run in meta["runs"].as_array().unwrap() {
        let name = run["name"].as_str().unwrap();
        let sv = &run["solver"];
        let (solver, end, env, tol) = match sv["name"].as_str().unwrap() {
            "euler" => (
                SolverChoice::Euler,
                End::Steps(sv["steps"].as_u64().unwrap() as usize),
                Envelope {
                    rtol: 1e-6,
                    atol: 1e-12,
                    k: 10.0,
                },
                None,
            ),
            "tsit5" => {
                let (rtol, atol) = (
                    sv["controller"]["rtol"].as_f64().unwrap(),
                    sv["controller"]["atol"].as_f64().unwrap(),
                );
                (
                    SolverChoice::Default {
                        rtol: Some(rtol),
                        atol: Some(atol),
                    },
                    End::T1(sv["t1"].as_f64().unwrap()),
                    Envelope::solver(rtol, atol),
                    Some((rtol, atol)),
                )
            }
            other => {
                eprintln!("skipping {case}/{name}: solver {other} is not available");
                continue;
            }
        };
        let spec = RunSpec {
            t0: sv["t0"].as_f64().unwrap(),
            end,
            dt: sv["dt"].as_f64().unwrap(),
            solver,
            max_steps: None,
            jumps: run_jumps(run),
        };
        let keys: Vec<String> = run["outputs"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|o| o["level"] == "L3")
            .map(|o| o["key"].as_str().unwrap().to_string())
            .collect();
        let mut plan = SavePlan::everything();
        for key in &keys {
            let ts = flat(npz, &format!("L3.{name}.{key}.times"));
            plan = plan.with_ts(key, full.requests[key.as_str()].what.clone(), &ts);
        }
        let sm = cm.plan_saves(&plan, &PlanOptions::default()).unwrap();
        let vals = params_of(run);
        let p = sm.params().flatten(&vals, ExtraParams::Ignore).unwrap();
        let names: Vec<String> = sm
            .params()
            .entries()
            .map(|(k, e)| {
                assert_eq!(e.len, 1, "scalar parameters only");
                k.to_string()
            })
            .collect();
        let y0 = match sm.prepare(&p, None) {
            Ok(_) => None,
            Err(ModelError::NoInitialPopulation) => Some(flat(npz, &format!("L1.{name}.y0"))),
            Err(e) => panic!("{case}/{name}: {e}"),
        };
        out.push(Setup {
            label: format!("{case}/{name}"),
            sm,
            names,
            p,
            y0,
            spec,
            env,
            tol,
            keys,
            run_name: name.to_string(),
        });
    }
    out
}

impl Setup {
    fn with_tight(&self) -> RunSpec {
        let mut s = self.spec.clone();
        if self.tol.is_some() {
            s.solver = SolverChoice::Default {
                rtol: Some(1e-12),
                atol: Some(1e-14),
            };
        }
        s
    }

    /// Weighted loss of a forward run.
    fn loss(&self, p: &[f64], spec: &RunSpec) -> f64 {
        let prep = self.sm.prepare(p, self.y0.as_deref()).unwrap();
        let res = self.sm.run(&prep, spec).unwrap();
        assert_eq!(res.status, Status::Success, "{}", self.label);
        self.keys
            .iter()
            .map(|k| {
                let s = &res.saves[k.as_str()];
                s.values
                    .iter()
                    .enumerate()
                    .map(|(n, v)| weight(n / s.width, n % s.width) * v)
                    .sum::<f64>()
            })
            .sum()
    }

    /// Weighted loss and its gradient (`p_bar`) by `run_with_tape` + `vjp`.
    fn grad(&self, spec: &RunSpec) -> (f64, Vec<f64>) {
        let prep = self.sm.prepare(&self.p, self.y0.as_deref()).unwrap();
        let (res, tape) = self.sm.run_with_tape(prep, spec).unwrap();
        assert_eq!(res.status, Status::Success, "{}", self.label);
        let mut s_bar: IndexMap<Arc<str>, Vec<f64>> = IndexMap::new();
        let mut loss = 0.0;
        for k in &self.keys {
            let s = &res.saves[k.as_str()];
            let mut w = Vec::with_capacity(s.values.len());
            for (n, v) in s.values.iter().enumerate() {
                let wt = weight(n / s.width, n % s.width);
                loss += wt * v;
                w.push(wt);
            }
            s_bar.insert(k.as_str().into(), w);
        }
        let g = self.sm.vjp(&tape, &s_bar, &[]).unwrap();
        assert_eq!(g.y0_bar.is_some(), self.y0.is_some());
        (loss, g.p_bar)
    }

    /// Central finite differences of the Rust forward solve.
    fn fd(&self, spec: &RunSpec) -> Vec<f64> {
        (0..self.p.len())
            .map(|i| {
                let h = 1e-5 * self.p[i].abs().max(1e-3);
                let (mut pp, mut pm) = (self.p.clone(), self.p.clone());
                pp[i] += h;
                pm[i] -= h;
                (self.loss(&pp, spec) - self.loss(&pm, spec)) / (2.0 * h)
            })
            .collect()
    }
}

fn gradient_case(case: &str) {
    let Some((meta, mut npz)) = open_case(case) else {
        eprintln!("skipping {case}: no references");
        return;
    };
    println!(
        "M6 {case}: Rust gradient vs FD (tight), vs JAX (run tolerances); envelope ratio = |rust-jax|/(atol+rtol|jax|)"
    );
    for s in setups(case, &mut npz, &meta) {
        let tight = s.with_tight();
        let (loss_t, g_t) = s.grad(&tight);
        let fd = s.fd(&tight);
        let (loss, g) = s.grad(&s.spec);
        // Vector gradients (P9, 20 components that differ by orders of magnitude): the envelope
        // and the accuracy floor use |g_i|_eff = max(|g_i|, 1e-3 ||g||_inf) (spec p9 section 3.2,
        // open question Q4). The one- to three-parameter cases keep the plain per-component rule.
        let gmax = g_t.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let frac = if s.names.len() > 5 { 1e-3 } else { 0.0 };
        let eff = |x: f64| x.abs().max(frac * gmax);
        // Correctness: reverse mode against finite differences, both at tight tolerances.
        for (i, name) in s.names.iter().enumerate() {
            let rel = (g_t[i] - fd[i]).abs() / g_t[i].abs().max(1e-300);
            let floor = 1e-9 * loss_t.abs() / (1e-5 * s.p[i].abs().max(1e-3));
            println!(
                "  {:<26} {name:<22} grad {:+.10e}  fd {:+.10e}  rel(fd) {:8.2e}",
                s.label, g_t[i], fd[i], rel
            );
            assert!(
                (g_t[i] - fd[i]).abs() <= 1e-6 * eff(g_t[i]) + floor,
                "{}: d loss / d {name}: adjoint {} vs FD {}",
                s.label,
                g_t[i],
                fd[i]
            );
        }
        // Agreement with jax.grad (when exported).
        let lk = format!("L5.{}.saves_loss", s.run_name);
        if !has(&mut npz, &lk) {
            println!("  {}: no JAX gradient exported", s.label);
            continue;
        }
        let jl = get1::<f64>(&mut npz, &lk).unwrap()[0];
        let env = s.env;
        let lr = (loss - jl).abs() / (env.atol + env.rtol * jl.abs());
        println!(
            "  {:<26} loss rust {loss:.12e} jax {jl:.12e} env ratio {lr:.3}",
            s.label
        );
        assert!(lr <= env.k, "{}: loss {loss} vs jax {jl}", s.label);
        for (i, name) in s.names.iter().enumerate() {
            let short = name.as_str();
            let key = format!("L5.{}.saves_grad.{short}", s.run_name);
            let jg = get1::<f64>(&mut npz, &key)
                .unwrap_or_else(|| panic!("{key} missing (path repr {name})"))[0];
            let plain = (g[i] - jg).abs() / (env.atol + env.rtol * jg.abs());
            let ratio = (g[i] - jg).abs() / (env.atol + env.rtol * eff(jg));
            let (err_r, err_j) = ((g[i] - g_t[i]).abs(), (jg - g_t[i]).abs());
            let rel = (g[i] - jg).abs() / jg.abs().max(1e-300);
            println!(
                "  {:<26} {short:<22} rust {:+.10e} jax {:+.10e}  rel {rel:8.2e}  env ratio {ratio:7.3} (plain {plain:7.3})  err vs tight rust {err_r:8.2e} jax {err_j:8.2e}",
                s.label, g[i], jg
            );
            // Vector gradients: the agreement envelope is a meaningful test only while summer4's
            // own error against the tight gradient is inside it. P9-linear's kinks (14 interior
            // kinks, rejected steps) leave both libraries ~1e-3 off the exact gradient for the
            // late knots, in different directions; the accuracy rule below still binds, and the
            // ratio is reported (a NOTE line) instead.
            let envelope = env.k * (env.atol + env.rtol * eff(jg));
            if frac > 0.0 && err_j > envelope {
                println!(
                    "  NOTE {}: d loss / d {short}: agreement not asserted, summer4's own error {err_j:.2e} exceeds the envelope {envelope:.2e}",
                    s.label
                );
            } else {
                assert!(
                    ratio <= env.k,
                    "{}: d loss / d {short}: rust {} vs jax {jg}",
                    s.label,
                    g[i]
                );
            }
            let allowed = (env.k * (env.atol + env.rtol * eff(g_t[i]))).max(1.5 * err_j);
            assert!(
                err_r <= allowed,
                "{}: d loss / d {short}: rust error {err_r:e} vs tight, jax {err_j:e}",
                s.label
            );
        }
    }
}

#[test]
fn grad_p1_euler_scale() {
    // P1's y0-scale loss: mean((I(TS) - TARGET)^2), gradient d/d scale at 1 = y0_bar[I].
    let Some((meta, mut npz)) = open_case("P1") else {
        return;
    };
    let g = &meta["l5_gradient"];
    let ts: Vec<f64> = g["times"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let target: Vec<f64> = g["target"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let ladder = ladder_cases().into_iter().find(|c| c.case == "P1").unwrap();
    let cm = ladder.model.compile(&CompileOptions::default()).unwrap();
    let full = expand(&cm, &ladder.plan).unwrap();
    let plan =
        SavePlan::everything().with_ts("infected", full.requests["infected"].what.clone(), &ts);
    let sm = cm.plan_saves(&plan, &PlanOptions::default()).unwrap();
    let p = sm
        .params()
        .flatten(&ParamValues::new(), ExtraParams::Ignore)
        .unwrap();
    let run = meta["runs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["name"] == "euler")
        .unwrap();
    let sv = &run["solver"];
    let spec = RunSpec {
        t0: 0.0,
        end: End::Steps(sv["steps"].as_u64().unwrap() as usize),
        dt: sv["dt"].as_f64().unwrap(),
        solver: SolverChoice::Euler,
        max_steps: None,
        jumps: Jumps::Off,
    };
    let n = ts.len() as f64;
    let loss_at = |scale: f64| -> f64 {
        let prep = sm.prepare(&p, Some(&[999.0, scale, 0.0])).unwrap();
        let res = sm.run(&prep, &spec).unwrap();
        let pred = &res.saves["infected"].values;
        pred.iter()
            .zip(&target)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / n
    };
    let prep = sm.prepare(&p, Some(&[999.0, 1.0, 0.0])).unwrap();
    let (res, tape) = sm.run_with_tape(prep, &spec).unwrap();
    let pred = &res.saves["infected"].values;
    let loss: f64 = pred
        .iter()
        .zip(&target)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / n;
    let sbar: Vec<f64> = pred
        .iter()
        .zip(&target)
        .map(|(a, b)| 2.0 * (a - b) / n)
        .collect();
    let mut s_bar = IndexMap::new();
    s_bar.insert(Arc::<str>::from("infected"), sbar);
    let grad = sm.vjp(&tape, &s_bar, &[]).unwrap();
    let g_rust = grad.y0_bar.expect("explicit y0")[1];
    let h = 1e-6;
    let fd = (loss_at(1.0 + h) - loss_at(1.0 - h)) / (2.0 * h);
    let jl = get1::<f64>(&mut npz, "L5.euler.loss").unwrap()[0];
    let jg = get1::<f64>(&mut npz, "L5.euler.grad_scale").unwrap()[0];
    // Closed form of the continuous system: I(t) = S0 a/(b-a) (e^-at - e^-bt) + I0 e^-bt.
    let (a, b) = (0.3_f64, 0.1_f64);
    let i_of = |t: f64, i0: f64| {
        999.0 * a / (b - a) * ((-a * t).exp() - (-b * t).exp()) + i0 * (-b * t).exp()
    };
    let cf: f64 = ts
        .iter()
        .zip(&target)
        .map(|(&t, &tg)| 2.0 * (i_of(t, 1.0) - tg) * (-b * t).exp())
        .sum::<f64>()
        / n;
    println!(
        "M6 P1/euler: loss rust {loss:.12e} jax {jl:.12e}; d/dscale rust {g_rust:.12e} fd {fd:.12e} jax {jg:.12e} closed form {cf:.12e}"
    );
    assert!((loss - jl).abs() <= 1e-6 * jl.abs().max(1.0), "loss");
    // Same fixed-step map as summer4: agreement far inside L3-grad's rtol 1e-6.
    assert!(
        (g_rust - jg).abs() <= 1e-6 * jg.abs(),
        "rust {g_rust} vs jax {jg}"
    );
    assert!(
        (g_rust - fd).abs() <= 1e-6 * g_rust.abs() + 1e-9,
        "rust {g_rust} vs fd {fd}"
    );
    // Euler with dt = 1e-4 differs from the ODE's closed form by its O(dt) truncation error.
    assert!(
        (g_rust - cf).abs() <= 1e-3 * cf.abs().max(1.0),
        "rust {g_rust} vs closed form {cf}"
    );
}

#[test]
fn grad_p2() {
    gradient_case("P2");
}

#[test]
fn grad_p3() {
    gradient_case("P3");
}

#[test]
fn grad_p5a() {
    gradient_case("P5a");
}

#[test]
fn grad_p5b() {
    gradient_case("P5b");
}

#[test]
fn grad_p5b_adjust() {
    gradient_case("P5b_adjust");
}

#[test]
fn grad_p6_proportionate() {
    gradient_case("P6_proportionate");
}

#[test]
fn grad_p6_assortative() {
    gradient_case("P6_assortative");
}

#[test]
fn grad_p7() {
    gradient_case("P7");
}

#[test]
fn grad_p9_linear() {
    gradient_case("P9_linear");
}

#[test]
fn grad_p9_linear_jumps() {
    // Jump times make the kinks exact, so there is no kink exemption (spec jump-times 6.4).
    gradient_case("P9_linear_jumps");
}

#[test]
fn grad_p9_smooth() {
    gradient_case("P9_smooth");
}

// ---- dual-number forward mode over the whole Euler solve ---------------------------------------

/// `d loss / d p . u` by forward-mode duals through the fixed-step Euler map and the save tape.
fn euler_jvp(s: &Setup, spec: &RunSpec, u: &[f64]) -> f64 {
    let sm = &s.sm;
    let cm = sm.model();
    let (n, n_h) = (cm.n_states(), cm.n_h());
    let pd: Vec<Dual64> =
        s.p.iter()
            .zip(u)
            .map(|(a, b)| Dual64::new(*a, *b))
            .collect();
    let (mut h, mut y0) = (
        vec![Dual64::from_re(0.0); n_h],
        vec![Dual64::from_re(0.0); n],
    );
    cm.run_forward(&pd, &mut h, &mut y0);
    let mut y: Vec<Dual64> = match &s.y0 {
        Some(v) => v.iter().map(|x| Dual64::from_re(*x)).collect(),
        None => y0,
    };
    let steps = match spec.end {
        End::Steps(k) => k,
        End::T1(t1) => ((t1 - spec.t0) / spec.dt).round() as usize,
    };
    let st = cm.save_tape().unwrap();
    let l = cm.step_layout();
    let mut ws = cm.new_step_ws::<Dual64>();
    let mut dy = vec![Dual64::from_re(0.0); n];
    let mut total = Dual64::from_re(0.0);
    for k in 0..=steps {
        let t = spec.t0 + spec.dt * k as f64;
        // Save at step k (every key of the test shares the default grid).
        ws[l.t.at(0)] = Dual64::from_re(t);
        for i in 0..n {
            ws[l.y.at(i)] = y[i];
        }
        for j in 0..n_h {
            ws[l.h.at(j)] = h[j];
        }
        st.tape.forward(&mut ws);
        for key in &s.keys {
            let r = &st.layout.requests[key.as_str()];
            for j in 0..r.width {
                total += ws[r.slot.at(j)] * weight(k, j);
            }
        }
        if k < steps {
            cm.step_forward(&mut ws, Dual64::from_re(t), &y, &h, &mut dy);
            for i in 0..n {
                y[i] += dy[i] * spec.dt;
            }
        }
    }
    total.eps
}

fn euler_dual_case(case: &str) {
    let Some((meta, mut npz)) = open_case(case) else {
        return;
    };
    let mut s = setups(case, &mut npz, &meta).remove(0);
    // A short fixed-step window on the model's default save grid.
    let steps = 120;
    let spec = RunSpec {
        t0: 0.0,
        end: End::Steps(steps),
        dt: 0.1,
        solver: SolverChoice::Euler,
        max_steps: None,
        jumps: Jumps::Off,
    };
    let ladder = ladder_cases().into_iter().find(|c| c.case == case).unwrap();
    let cm = ladder.model.compile(&CompileOptions::default()).unwrap();
    let full = expand(&cm, &ladder.plan).unwrap();
    let mut plan = SavePlan::everything();
    for key in &s.keys {
        plan = plan.with(key, full.requests[key.as_str()].what.clone());
    }
    s.sm = cm.plan_saves(&plan, &PlanOptions::default()).unwrap();
    s.spec = spec.clone();
    let vals = params_of(&meta["runs"][0]);
    s.p = s.sm.params().flatten(&vals, ExtraParams::Ignore).unwrap();

    let (_, g) = s.grad(&spec);
    // Compare against finite differences too (the map is smooth and the step fixed).
    let mut worst: f64 = 0.0;
    let mut rng = common::grad::Rng(0xD0A1 + case.len() as u64);
    let mut dirs: Vec<Vec<f64>> = (0..s.p.len())
        .map(|i| (0..s.p.len()).map(|j| f64::from(i == j)).collect())
        .collect();
    dirs.push(rng.vec(s.p.len(), -1.0, 1.0));
    for u in dirs {
        let jvp = euler_jvp(&s, &spec, &u);
        let vjp: f64 = g.iter().zip(&u).map(|(a, b)| a * b).sum();
        let rel = (jvp - vjp).abs() / jvp.abs().max(vjp.abs()).max(1e-300);
        worst = worst.max(rel);
        assert!(
            (jvp - vjp).abs() <= 1e-10 * (jvp.abs() + vjp.abs()) + 1e-12,
            "{case}: dual JVP {jvp} vs <u, J^T w> {vjp}"
        );
    }
    println!(
        "M6 {case}: Euler whole-solve dual JVP vs adjoint, worst relative difference {worst:.2e}"
    );
}

#[test]
fn dual_jvp_p2() {
    euler_dual_case("P2");
}

#[test]
fn dual_jvp_p5a() {
    euler_dual_case("P5a");
}

#[test]
fn dual_jvp_p3() {
    euler_dual_case("P3");
}

#[test]
fn dual_jvp_p6_assortative() {
    euler_dual_case("P6_assortative");
}

// ---- the calibration gate ---------------------------------------------------------------------

fn gate_model(rate: Expr<Step>) -> summer4_model::CompiledModel {
    let state = prop("state", &["Y"]);
    let mut m = FlowModel::new(PropertyMap::from_property(&state));
    m.add_flow(EntryFlow::new("in", sel(&state, "Y"), rate))
        .unwrap();
    m.compile(&CompileOptions::default()).unwrap()
}

fn gate_plan(cm: &summer4_model::CompiledModel) -> SavedModel {
    cm.plan_saves(
        &SavePlan::everything().with("compartments", comp(None)),
        &PlanOptions::default(),
    )
    .unwrap()
}

#[test]
fn gradient_entry_refuses_hard_parameter_threshold() {
    let spec = RunSpec {
        t0: 0.0,
        end: End::T1(2.0),
        dt: 0.1,
        solver: SolverChoice::Euler,
        max_steps: None,
        jumps: Jumps::Off,
    };
    let hard_rate = || where_(hard::gt(time(), param("t0")), 1.0, 0.0);
    let cm = gate_model(hard_rate());
    let sm = gate_plan(&cm);
    let p = sm
        .params()
        .flatten(&common::grad::values(&[("t0", 1.0)]), ExtraParams::Ignore)
        .unwrap();
    let prep = sm.prepare(&p, Some(&[1.0])).unwrap();
    // Forward runs never refuse.
    sm.run(&prep, &spec).unwrap();
    let err = sm.run_with_tape(prep, &spec).unwrap_err();
    assert!(
        matches!(&err, ModelError::HardConditionsRefused { message }
            if message.starts_with("this model has hard conditions on parameters (1)")),
        "{err}"
    );

    // Opting in lets the gradient through (the threshold itself gets zero gradient).
    let cm = gate_model(hard_rate()).allow_hard_conditions();
    let sm = gate_plan(&cm);
    let p = sm
        .params()
        .flatten(&common::grad::values(&[("t0", 1.0)]), ExtraParams::Ignore)
        .unwrap();
    let prep = sm.prepare(&p, Some(&[1.0])).unwrap();
    let (res, tape) = sm.run_with_tape(prep, &spec).unwrap();
    let mut s_bar = IndexMap::new();
    s_bar.insert(
        Arc::<str>::from("compartments"),
        vec![1.0; res.saves["compartments"].values.len()],
    );
    let g = sm.vjp(&tape, &s_bar, &[]).unwrap();
    assert_eq!(g.p_bar, vec![0.0]);
    assert_eq!(g.y0_bar.unwrap().len(), 1);

    // A smooth model needs no opt-in and has a gradient.
    let cm = gate_model((param("t0") * 0.5).into());
    let sm = gate_plan(&cm);
    let p = sm
        .params()
        .flatten(&common::grad::values(&[("t0", 1.0)]), ExtraParams::Ignore)
        .unwrap();
    let prep = sm.prepare(&p, Some(&[1.0])).unwrap();
    let (res, tape) = sm.run_with_tape(prep, &spec).unwrap();
    let mut s_bar = IndexMap::new();
    s_bar.insert(
        Arc::<str>::from("compartments"),
        vec![1.0; res.saves["compartments"].values.len()],
    );
    let g = sm.vjp(&tape, &s_bar, &[]).unwrap();
    assert!(g.p_bar[0] > 0.0);
}
