//! Bitwise equivalence of [`crate::SolverKernels`] combinations (perf-phase-b.md section 7.1).

use crate::solve::SaveRec;
use crate::spec::{Method, PidController, SolveSpec, SolverKernels, Status, StepControl};
use crate::system::{OdeSystem, OdeVjp};
use crate::testing::{
    Checked, ExpDecay, ForcedLinear, ForcedStep, Logistic, LotkaVolterra, Sir, forced_jumps,
};
use crate::tsit5::STAGES;
use crate::{Solution, Tape, adjoint_with_kernels, solve_with_kernels, solve_with_tape_kernels};

fn same_bits(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn assert_bits_slice(label: &str, what: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}: {what} length");
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(same_bits(x, y), "{label}: {what}[{i}]: {x:e} vs {y:e}");
    }
}

fn assert_bits_f64(label: &str, what: &str, a: f64, b: f64) {
    assert!(same_bits(a, b), "{label}: {what}: {a:e} vs {b:e}");
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
        .collect()
}

fn kernel_sets() -> [SolverKernels; 4] {
    [
        SolverKernels::reference(),
        SolverKernels::default(),
        SolverKernels {
            vector_loops: false,
            ..Default::default()
        },
        SolverKernels {
            reuse_stages: false,
            ..Default::default()
        },
    ]
}

fn ys_bar(n_save: usize, dim: usize) -> Vec<f64> {
    (0..n_save * dim)
        .map(|f| 1.0 + 0.01 * (f / dim) as f64 + 0.1 * (f % dim) as f64)
        .collect()
}

fn assert_solution_bits(label: &str, a: &Solution, b: &Solution) {
    assert_eq!(a.dim, b.dim, "{label}: dim");
    assert_eq!(a.stats, b.stats, "{label}: stats");
    assert_eq!(a.status, b.status, "{label}: status");
    assert_bits_slice(label, "ts", &a.ts, &b.ts);
    assert_bits_slice(label, "ys", &a.ys, &b.ys);
    assert_bits_slice(label, "y_final", &a.y_final, &b.y_final);
    assert_bits_f64(label, "t_final", a.t_final, b.t_final);
}

fn assert_tape_bits(label: &str, a: &Tape, b: &Tape) {
    assert_eq!(a.dim, b.dim, "{label}: tape.dim");
    assert_bits_slice(label, "tape.ts", &a.ts, &b.ts);
    assert_bits_slice(label, "tape.t_ends", &a.t_ends, &b.t_ends);
    assert_bits_slice(label, "tape.y_starts", &a.y_starts, &b.y_starts);
    assert_eq!(a.saves.len(), b.saves.len(), "{label}: tape.saves len");
    for (i, (sa, sb)) in a.saves.iter().zip(&b.saves).enumerate() {
        match (sa, sb) {
            (SaveRec::Unreached, SaveRec::Unreached) | (SaveRec::Initial, SaveRec::Initial) => {}
            (
                SaveRec::InStep {
                    step: sa_step,
                    theta: sa_th,
                },
                SaveRec::InStep {
                    step: sb_step,
                    theta: sb_th,
                },
            ) => {
                assert_eq!(sa_step, sb_step, "{label}: saves[{i}].step");
                assert_bits_f64(label, &format!("saves[{i}].theta"), *sa_th, *sb_th);
            }
            _ => panic!("{label}: saves[{i}] variant mismatch: {sa:?} vs {sb:?}"),
        }
    }
}

fn fsal_reuse_count(tape: &Tape) -> usize {
    let a = tape.accepted_steps();
    if a == 0 {
        return 0;
    }
    (0..a - 1)
        .filter(|&s| tape.ts[s + 1].to_bits() == tape.t_ends[s].to_bits())
        .count()
}

fn check_case<S: OdeVjp<Workspace = ()> + Clone>(
    label: &str,
    sys: &S,
    y0: &[f64],
    spec: &SolveSpec,
    expect_jumps: Option<bool>,
) {
    let sets = kernel_sets();
    let refr = SolverKernels::reference();
    let (sol_ref, tape_ref) = solve_with_tape_kernels(sys, &mut (), y0, spec, refr);
    let sol_ref_plain = solve_with_kernels(sys, &mut (), y0, spec, refr);
    assert_solution_bits(&format!("{label}/ref-plain"), &sol_ref, &sol_ref_plain);

    for &kernels in &sets {
        let tag = format!("{label}/{kernels:?}");
        let (sol, tape) = solve_with_tape_kernels(sys, &mut (), y0, spec, kernels);
        let sol_plain = solve_with_kernels(sys, &mut (), y0, spec, kernels);
        assert_solution_bits(&tag, &sol, &sol_ref);
        assert_solution_bits(&format!("{tag}/plain"), &sol_plain, &sol_ref);
        assert_tape_bits(&tag, &tape, &tape_ref);
    }

    let n = sys.dim();
    let bar = ys_bar(spec.save_ts.len(), n);
    let y_final_bars: [Option<Vec<f64>>; 2] = [None, Some(vec![0.3; n])];
    for yfb in &y_final_bars {
        let yfb_s = yfb.as_deref();
        let (y0_ref, p_ref) =
            adjoint_with_kernels(sys, &mut (), &tape_ref, spec, &bar, yfb_s, refr);
        for &kernels in &sets {
            let tag = format!("{label}/adj/{kernels:?}/yfb={}", yfb.is_some());
            let (y0_b, p_b) =
                adjoint_with_kernels(sys, &mut (), &tape_ref, spec, &bar, yfb_s, kernels);
            assert_bits_slice(&tag, "y0_bar", &y0_b, &y0_ref);
            assert_bits_slice(&tag, "p_bar", &p_b, &p_ref);
        }
    }

    // Contract and counts (Checked).
    let a = tape_ref.accepted_steps();
    let checked = Checked::new(sys.clone());
    let mut ws = checked.workspace();
    if spec.method == Method::Euler {
        let (y0_c, p_c) = adjoint_with_kernels(
            &checked,
            &mut ws,
            &tape_ref,
            spec,
            &bar,
            None,
            SolverKernels::default(),
        );
        let (y0_b, p_b) = adjoint_with_kernels(
            sys,
            &mut (),
            &tape_ref,
            spec,
            &bar,
            None,
            SolverKernels::default(),
        );
        assert_bits_slice(&format!("{label}/checked/euler"), "y0_bar", &y0_c, &y0_b);
        assert_bits_slice(&format!("{label}/checked/euler"), "p_bar", &p_c, &p_b);
        assert_eq!(checked.vjp_calls.get(), a, "{label}: euler vjp_calls");
        assert_eq!(
            checked.after_rhs_calls.get(),
            0,
            "{label}: euler after_rhs_calls"
        );
        return;
    }

    // Tsit5
    if a >= 1 {
        checked.rhs_calls.set(0);
        checked.vjp_calls.set(0);
        checked.after_rhs_calls.set(0);
        let (y0_c, p_c) = adjoint_with_kernels(
            &checked,
            &mut ws,
            &tape_ref,
            spec,
            &bar,
            None,
            SolverKernels::default(),
        );
        let (y0_b, p_b) = adjoint_with_kernels(
            sys,
            &mut (),
            &tape_ref,
            spec,
            &bar,
            None,
            SolverKernels::default(),
        );
        assert_bits_slice(&format!("{label}/checked/default"), "y0_bar", &y0_c, &y0_b);
        assert_bits_slice(&format!("{label}/checked/default"), "p_bar", &p_c, &p_b);
        assert_eq!(checked.vjp_calls.get(), 0, "{label}: default vjp_calls");
        assert_eq!(
            checked.after_rhs_calls.get(),
            STAGES * a,
            "{label}: default after_rhs_calls"
        );
        let c = fsal_reuse_count(&tape_ref);
        assert_eq!(
            checked.rhs_calls.get(),
            STAGES * a - c,
            "{label}: default rhs_calls (C={c})"
        );
        match expect_jumps {
            Some(true) => {
                assert!(sol_ref.stats.jumps > 0, "{label}: expected jumps");
                assert_eq!(c, a - 1 - sol_ref.stats.jumps, "{label}: C == A-1-jumps");
            }
            Some(false) => {
                assert_eq!(sol_ref.stats.jumps, 0, "{label}: expected no jumps");
                assert_eq!(c, a - 1, "{label}: C == A-1");
            }
            None => {}
        }

        checked.rhs_calls.set(0);
        checked.vjp_calls.set(0);
        checked.after_rhs_calls.set(0);
        let _ = adjoint_with_kernels(
            &checked,
            &mut ws,
            &tape_ref,
            spec,
            &bar,
            None,
            SolverKernels::reference(),
        );
        assert_eq!(
            checked.rhs_calls.get(),
            STAGES * a,
            "{label}: reference rhs_calls"
        );
        assert_eq!(
            checked.vjp_calls.get(),
            STAGES * a,
            "{label}: reference vjp_calls"
        );
        assert_eq!(
            checked.after_rhs_calls.get(),
            0,
            "{label}: reference after_rhs_calls"
        );
    }
}

fn forced_spec(jumps: bool) -> SolveSpec {
    let mut spec = SolveSpec::new(0.0, 20.0, 0.1, linspace(0.0, 20.0, 41));
    spec.control = StepControl::Pid(PidController::with_tolerances(1e-6, 1e-9));
    if jumps {
        spec.jump_ts = forced_jumps();
    }
    spec
}

fn specs_for(t0: f64, t1: f64) -> Vec<(&'static str, SolveSpec, Option<bool>)> {
    let saves = linspace(t0, t1, 11);
    let mut out = Vec::new();

    out.push((
        "pid_default",
        SolveSpec::new(t0, t1, 0.1, saves.clone()),
        Some(false),
    ));

    let mut tight = SolveSpec::new(t0, t1, 0.1, saves.clone());
    tight.control = StepControl::Pid(PidController::with_tolerances(1e-10, 1e-13));
    out.push(("pid_tight", tight, Some(false)));

    let mut tsit_const = SolveSpec::new(t0, t1, 0.1, saves.clone());
    tsit_const.control = StepControl::Constant;
    out.push(("tsit5_const", tsit_const, Some(false)));

    let mut euler = SolveSpec::new(t0, t1, 0.1, saves.clone());
    euler.method = Method::Euler;
    euler.control = StepControl::Constant;
    out.push(("euler_const", euler, None));

    let mut max5 = SolveSpec::new(t0, t1, 0.1, saves.clone());
    max5.max_steps = 5;
    out.push(("max_steps_5", max5, None));

    let zero = SolveSpec::new(t0, t0, 0.1, vec![t0; 11]);
    out.push(("t0_eq_t1", zero, None));

    out
}

#[test]
fn kernels_equiv_exp_decay() {
    let sys = ExpDecay { k: 0.7 };
    for (name, spec, jumps) in specs_for(0.0, 10.0) {
        check_case(&format!("exp_decay/{name}"), &sys, &[1.0], &spec, jumps);
    }
}

#[test]
fn kernels_equiv_logistic() {
    let sys = Logistic { r: 1.3, k: 10.0 };
    for (name, spec, jumps) in specs_for(0.0, 20.0) {
        check_case(&format!("logistic/{name}"), &sys, &[0.1], &spec, jumps);
    }
}

#[test]
fn kernels_equiv_sir() {
    let sys = Sir {
        beta: 0.4,
        gamma: 0.1,
        n: 1000.0,
    };
    for (name, spec, jumps) in specs_for(0.0, 100.0) {
        check_case(
            &format!("sir/{name}"),
            &sys,
            &[990.0, 10.0, 0.0],
            &spec,
            jumps,
        );
    }
}

#[test]
fn kernels_equiv_lotka_volterra() {
    let sys = LotkaVolterra {
        a: 1.1,
        b: 0.4,
        c: 0.1,
        d: 0.4,
    };
    for (name, spec, jumps) in specs_for(0.0, 50.0) {
        check_case(&format!("lotka/{name}"), &sys, &[10.0, 10.0], &spec, jumps);
    }
}

#[test]
fn kernels_equiv_forced() {
    for (sys_name, linear) in [("forced_linear", true), ("forced_step", false)] {
        for jumps in [false, true] {
            let spec = forced_spec(jumps);
            let label = format!("{sys_name}/jumps={jumps}");
            if linear {
                check_case(&label, &ForcedLinear { k: 0.5 }, &[0.0], &spec, Some(jumps));
            } else {
                check_case(&label, &ForcedStep { k: 0.5 }, &[0.0], &spec, Some(jumps));
            }
        }
        // forced_spec(true) with a save at a jump time.
        let mut spec = forced_spec(true);
        spec.save_ts = vec![4.0];
        let label = format!("{sys_name}/save_at_jump");
        if linear {
            check_case(&label, &ForcedLinear { k: 0.5 }, &[0.0], &spec, Some(true));
        } else {
            check_case(&label, &ForcedStep { k: 0.5 }, &[0.0], &spec, Some(true));
        }
    }
}

#[test]
fn max_steps_status_is_reached() {
    // Sanity: the max_steps=5 arm used above actually hits MaxStepsReached on ExpDecay.
    let sys = ExpDecay { k: 0.7 };
    let mut spec = SolveSpec::new(0.0, 10.0, 0.1, linspace(0.0, 10.0, 11));
    spec.max_steps = 5;
    let sol = solve_with_kernels(&sys, &mut (), &[1.0], &spec, SolverKernels::default());
    assert_eq!(sol.status, Status::MaxStepsReached);
}
