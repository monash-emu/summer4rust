//! Card Y4b: `Problem::vjp` for every export kind on P7.
//!
//! * `Outputs` and `Targets` exports against central finite differences of `forward` at tight
//!   solver tolerances (rtol 1e-12, atol 1e-14, 4-point Richardson stencil), rtol 1e-6;
//! * `Targets` with the Poisson score's own cotangents equals `log_likelihood_and_grad`;
//! * `LogLik` equals `cot * log_likelihood_and_grad`;
//! * a failed solve gives an exactly zero `theta_bar`; `Taped` serves forward and VJP from one
//!   solve and equals the one-shot calls.

mod common;

use common::{P7, load_p7};
use summer4_expr::ParamPath;
use summer4_model::{RunSpec, SolverChoice};
use summer4_outputs::{Export, Problem, ProblemBuilder, TargetSet};

fn tight(spec: &RunSpec) -> RunSpec {
    RunSpec {
        solver: SolverChoice::Default {
            rtol: Some(1e-12),
            atol: Some(1e-14),
        },
        ..spec.clone()
    }
}

fn build(p7: &P7, t: &TargetSet, spec: RunSpec, export: Export) -> Problem {
    ProblemBuilder::new(&p7.cm, spec)
        .outputs(&p7.set)
        .targets(t)
        .free(vec![ParamPath::from_name("contact_rate")])
        .export(export)
        .build()
        .unwrap()
}

fn fwd(p: &Problem, x: f64) -> Vec<f64> {
    let mut out = vec![0.0; p.export_len().unwrap()];
    p.forward(&[x], &mut out).unwrap();
    out
}

/// `d (cot . forward(x)) / dx` by a 4-point stencil.
fn fd(p: &Problem, cot: &[f64], x: f64, h: f64) -> f64 {
    let f = |t: f64| fwd(p, t).iter().zip(cot).map(|(a, b)| a * b).sum::<f64>();
    (8.0 * (f(x + h) - f(x - h)) - (f(x + 2.0 * h) - f(x - 2.0 * h))) / (12.0 * h)
}

fn cot_of(m: usize) -> Vec<f64> {
    (0..m)
        .map(|i| ((i * 7 + 3) % 11) as f64 / 11.0 - 0.4)
        .collect()
}

fn check(p: &Problem, label: &str) {
    let m = p.export_len().unwrap();
    let cot = cot_of(m);
    for x in [0.3, 0.5, 0.9] {
        let mut bar = [0.0];
        p.vjp(&[x], &cot, &mut bar).unwrap();
        let f = fd(p, &cot, x, 1e-3);
        let rel = (bar[0] - f).abs() / f.abs().max(1.0);
        println!(
            "{label} theta {x}: vjp {:.9e} fd {f:.9e} rel {rel:.2e}",
            bar[0]
        );
        assert!(rel < 1e-6, "{label} theta {x}: vjp {} vs fd {f}", bar[0]);
    }
}

#[test]
fn outputs_export_matches_finite_differences() {
    let Some(p7) = load_p7() else { return };
    let t = p7.poisson_targets();
    let p = build(
        &p7,
        &t,
        tight(&p7.spec),
        Export::Outputs(vec!["new_infections".into()]),
    );
    check(&p, "outputs");
}

#[test]
fn targets_export_matches_finite_differences() {
    let Some(p7) = load_p7() else { return };
    let t = p7.poisson_targets();
    check(
        &build(&p7, &t, tight(&p7.spec), Export::Targets),
        "targets/poisson",
    );
    // A scale expression adds a scale slot to the export vector.
    let t = p7.normal_expr_targets();
    let p = build(&p7, &t, tight(&p7.spec), Export::Targets);
    assert_eq!(p.export_len().unwrap(), p7.obs_t.len() + 1);
    check(&p, "targets/normal-expr");
}

#[test]
fn targets_vjp_with_the_poisson_cotangent_is_the_loglik_gradient() {
    let Some(p7) = load_p7() else { return };
    let t = p7.poisson_targets();
    let p = build(&p7, &t, p7.spec.clone(), Export::Targets);
    let ll = build(&p7, &t, p7.spec.clone(), Export::LogLik);
    for x in [0.3, 0.5, 0.9] {
        let pred = fwd(&p, x);
        let cot: Vec<f64> = pred
            .iter()
            .zip(&p7.obs_v)
            .map(|(m, y)| y / m - 1.0)
            .collect();
        let mut bar = [0.0];
        p.vjp(&[x], &cot, &mut bar).unwrap();
        let (_, g, _) = ll.log_likelihood_and_grad(&[x]).unwrap();
        assert!(
            (bar[0] - g[0]).abs() <= 1e-10 * g[0].abs().max(1.0),
            "{} vs {}",
            bar[0],
            g[0]
        );
    }
}

#[test]
fn loglik_export_is_cot_times_the_gradient() {
    let Some(p7) = load_p7() else { return };
    let t = p7.poisson_targets();
    let p = build(&p7, &t, p7.spec.clone(), Export::LogLik);
    let (v, g, _) = p.log_likelihood_and_grad(&[0.5]).unwrap();
    let mut bar = [0.0];
    p.vjp(&[0.5], &[2.5], &mut bar).unwrap();
    assert_eq!(bar[0], 2.5 * g[0]);
    // One taped solve serves the value, the export and the VJP.
    let taped = p.run_taped(&[0.5]).unwrap();
    let mut out = [0.0];
    taped.export(&mut out).unwrap();
    assert_eq!(out[0], v);
    let mut bar2 = [0.0];
    taped.vjp(&[2.5], &mut bar2).unwrap();
    assert_eq!(bar2, bar);
}

#[test]
fn taped_forward_and_vjp_equal_the_one_shot_calls() {
    let Some(p7) = load_p7() else { return };
    let t = p7.normal_expr_targets();
    let p = build(&p7, &t, p7.spec.clone(), Export::Targets);
    let m = p.export_len().unwrap();
    let cot = cot_of(m);
    let taped = p.run_taped(&[0.4]).unwrap();
    let mut a = vec![0.0; m];
    taped.export(&mut a).unwrap();
    assert_eq!(a, fwd(&p, 0.4));
    let (mut b1, mut b2) = ([0.0], [0.0]);
    taped.vjp(&cot, &mut b1).unwrap();
    // Reusable: a second reverse pass on the same tape gives the same answer.
    taped.vjp(&cot, &mut b2).unwrap();
    let mut b3 = [0.0];
    p.vjp(&[0.4], &cot, &mut b3).unwrap();
    assert_eq!(b1, b2);
    assert_eq!(b1, b3);
}

#[test]
fn a_failed_solve_gives_a_zero_vjp_and_wrong_lengths_are_refused() {
    let Some(p7) = load_p7() else { return };
    let t = p7.poisson_targets();
    let spec = RunSpec {
        max_steps: Some(5),
        ..p7.spec.clone()
    };
    for export in [
        Export::Targets,
        Export::Outputs(vec!["new_infections".into()]),
    ] {
        let p = build(&p7, &t, spec.clone(), export);
        let m = p.export_len().unwrap();
        let mut bar = [1.0];
        p.vjp(&[0.5], &vec![1.0; m], &mut bar).unwrap();
        assert_eq!(bar, [0.0]);
        assert!(p.vjp(&[0.5], &vec![1.0; m + 1], &mut bar).is_err());
    }
}
