//! L1-L2 parity (card M2): compile each ladder model built with the Rust builder and compare with
//! summer4's export.
//!
//! * **L1** (rtol 1e-14): the hoisted run-stage values. summer4's hoist table holds expression
//!   node values (`L1.<run>.hoisted.<i>`); our `H` holds every run-stage operand of a step
//!   instruction (parameters are copied in, split proportions are stacked), so each exported
//!   value must appear as a contiguous run of elements of `H`. For a model with an initial
//!   population (card M3's wiring) `prepare(p)` computes `y0` on the run tape and it must equal
//!   `L1.<run>.y0`; P3 has none and takes the exported `y0` through `prepare_with_y0`.
//! * **L2** (rtol 1e-12): `dy` and the per-flow masses at the exported `(t, y)` sample points.
//!
//! Covered: P1, P2, P3, P5a, P5b, P5b_adjust, P6 (proportionate and assortative), P7.
//! Skips when `parity/refs/models/<case>` is absent. Run with `-- --nocapture` for the maximum
//! relative errors.
use summer4_expr::{ExtraParams, NdArray, ParamPath, ParamValues};
use summer4_model::{CompileOptions, FlowModel};
use summer4_parity::models::*;
use summer4_parity::npz::*;
use summer4_parity::p9::{BetaShape, KNOT_SPACING, N_KNOTS, p9};
use summer4_solve::OdeSystem;

const L1_RTOL: f64 = 1e-14;
const L2_RTOL: f64 = 1e-12;

/// `|a - b| <= rtol * |b|` with a floor of `1e-15 * scale` for components that cancel to zero.
fn rel_err(a: f64, b: f64, scale: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-15 * scale).max(1e-300)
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

fn check(case: &str, model: &FlowModel) {
    let Some((meta, mut npz)) = open_case(case) else {
        return;
    };
    let cm = model
        .compile(&CompileOptions::default())
        .unwrap_or_else(|e| panic!("{case}: {e}"));
    let n = cm.n_states();
    for run in meta["runs"].as_array().unwrap() {
        let name = run["name"].as_str().unwrap();
        let w = format!("{case}/{name}");
        let p = cm
            .params()
            .flatten(&params_of(run), ExtraParams::Ignore)
            .unwrap();
        let y0 = get1::<f64>(&mut npz, &format!("L1.{name}.y0")).unwrap();
        let mut max_y0: f64 = 0.0;
        let prep = if model.initial_population().is_some() {
            // The run tape computes y0 (card M3 wiring); it must equal summer4's.
            let prep = cm.prepare(&p).unwrap();
            for (i, (g, w)) in prep.y0().iter().zip(&y0).enumerate() {
                let e = if g == w { 0.0 } else { rel_err(*g, *w, 1.0) };
                assert!(
                    e <= L1_RTOL,
                    "{w_}: y0[{i}] = {g} vs {w} (rel {e})",
                    w_ = case
                );
                max_y0 = max_y0.max(e);
            }
            assert_eq!(prep.y0().len(), y0.len());
            prep
        } else {
            cm.prepare_with_y0(&p, &y0).unwrap()
        };

        // L1: every exported hoisted value is a contiguous run of H.
        let mut max_l1: f64 = 0.0;
        let mut n_hoisted = 0;
        while let Some(want) = get1::<f64>(&mut npz, &format!("L1.{name}.hoisted.{n_hoisted}")) {
            let h = prep.h();
            // summer4 hoists the constant knot-time array; summer4rust embeds constants in the
            // instruction, so P9's knot times (`14 k`) are not in H. Check them as constants.
            if case.starts_with("P9") && want.len() == N_KNOTS {
                let times: Vec<f64> = (0..N_KNOTS).map(|k| KNOT_SPACING * k as f64).collect();
                if want == times {
                    n_hoisted += 1;
                    continue;
                }
            }
            let best = (0..=h.len().saturating_sub(want.len()))
                .map(|s| {
                    (0..want.len())
                        .map(|i| rel_err(h[s + i], want[i], 1.0))
                        .fold(0.0, f64::max)
                })
                .fold(f64::INFINITY, f64::min);
            assert!(
                best <= L1_RTOL,
                "{w}: hoisted.{n_hoisted} = {want:?} not found in H = {h:?} (best rel err {best})"
            );
            max_l1 = max_l1.max(best);
            n_hoisted += 1;
        }

        // L2: dy and the flow masses at the sample points.
        let p9_case = case.starts_with("P9");
        let ts = get1::<f64>(&mut npz, &format!("L2.{name}.t")).unwrap();
        let ys = get_rows(&mut npz, &format!("L2.{name}.y"), ts.len()).unwrap();
        let dys = get_rows(&mut npz, &format!("L2.{name}.dy"), ts.len()).unwrap();
        let mut ws = prep.workspace();
        let mut dy = vec![0.0; n];
        let (mut max_dy, mut max_mass): (f64, f64) = (0.0, 0.0);
        for (k, &t) in ts.iter().enumerate() {
            prep.rhs(&mut ws, t, &ys[k], &mut dy);
            let scale = dys[k].iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            // P9 (64 states): a component that is the difference of two large flows (E a20:
            // infection in, onset out) carries rounding of those flows, so `dy` may also differ
            // by `1e-14` of the largest flow mass at the sample (an absolute allowance on top of
            // L2_RTOL; zero for the other cases).
            let mut allow = 0.0;
            if p9_case {
                let mut fscale = 0.0_f64;
                for f in cm.order() {
                    let want =
                        get_rows(&mut npz, &format!("L2.{name}.flow.{f}"), ts.len()).unwrap();
                    fscale = want[k].iter().fold(fscale, |m, x| m.max(x.abs()));
                }
                allow = 1e-14 * fscale;
            }
            for i in 0..n {
                let diff = ((dy[i] - dys[k][i]).abs() - allow).max(0.0);
                let e = diff / dys[k][i].abs().max(1e-15 * scale).max(1e-300);
                assert!(
                    e <= L2_RTOL,
                    "{w}: dy[{k}][{i}] = {} vs {} (rel {e})",
                    dy[i],
                    dys[k][i]
                );
                max_dy = max_dy.max(e);
            }
            for f in cm.order() {
                let want = get_rows(&mut npz, &format!("L2.{name}.flow.{f}"), ts.len()).unwrap();
                let slot = cm.flow_mass_slot(f).unwrap();
                let scale = want[k].iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                for (i, wv) in want[k].iter().enumerate() {
                    let e = rel_err(ws.vals[slot.at(i)], *wv, scale);
                    assert!(
                        e <= L2_RTOL,
                        "{w}: flow {f}[{k}][{i}] = {} vs {wv} (rel {e})",
                        ws.vals[slot.at(i)]
                    );
                    max_mass = max_mass.max(e);
                }
            }
        }
        eprintln!(
            "{w}: L1 y0 {max_y0:.2e}, hoisted {n_hoisted} values {max_l1:.2e}; L2 {} points dy {max_dy:.2e}, flow masses {max_mass:.2e}",
            ts.len()
        );
    }
}

#[test]
fn parity_l1_l2_p1() {
    check("P1", &p1());
}

#[test]
fn parity_l1_l2_p2() {
    check("P2", &p2());
}

#[test]
fn parity_l1_l2_p3() {
    check("P3", &p3());
}

#[test]
fn parity_l1_l2_p5a() {
    check("P5a", &p5a());
}

#[test]
fn parity_l1_l2_p5b() {
    check("P5b", &tb(false));
}

#[test]
fn parity_l1_l2_p5b_adjust() {
    check("P5b_adjust", &tb(true));
}

#[test]
fn parity_l1_l2_p6() {
    check("P6_proportionate", &mixing_model(vec![1.0; 9]));
    check(
        "P6_assortative",
        &mixing_model(vec![0.8, 0.15, 0.05, 0.1, 0.8, 0.1, 0.05, 0.15, 0.8]),
    );
}

#[test]
fn parity_l1_l2_p9_linear() {
    check("P9_linear", &p9(BetaShape::Linear, 16));
}

#[test]
fn parity_l1_l2_p9_smooth() {
    check("P9_smooth", &p9(BetaShape::Smooth, 16));
}

#[test]
fn parity_l1_l2_p7() {
    check("P7", &p7());
}
