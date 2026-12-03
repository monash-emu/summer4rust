//! L1-L2 parity (card M2): compile each ladder model built with the Rust builder and compare with
//! summer4's export.
//!
//! * **L1** (rtol 1e-14): the hoisted run-stage values. summer4's hoist table holds expression
//!   node values (`L1.<run>.hoisted.<i>`); our `H` holds every run-stage operand of a step
//!   instruction (parameters are copied in, split proportions are stacked), so each exported
//!   value must appear as a contiguous run of elements of `H`. `y0` comes from the export
//!   (`L1.<run>.y0`; the initial population is card M3).
//! * **L2** (rtol 1e-12): `dy` and the per-flow masses at the exported `(t, y)` sample points.
//!
//! Covered: P1, P3, P5b, P5b_adjust. P5a (and P2, P6, P7) need force of infection (card M4).
//! Skips when `parity/refs/models/<case>` is absent. Run with `-- --nocapture` for the maximum
//! relative errors.
mod common;

use common::models::*;
use common::npz::*;
use summer4_expr::{ExtraParams, NdArray, ParamPath, ParamValues};
use summer4_model::{CompileOptions, FlowModel, ModelError};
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
        let prep = cm.prepare_with_y0(&p, &y0).unwrap();

        // L1: every exported hoisted value is a contiguous run of H.
        let mut max_l1: f64 = 0.0;
        let mut n_hoisted = 0;
        while let Some(want) = get1::<f64>(&mut npz, &format!("L1.{name}.hoisted.{n_hoisted}")) {
            let h = prep.h();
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
        let ts = get1::<f64>(&mut npz, &format!("L2.{name}.t")).unwrap();
        let ys = get_rows(&mut npz, &format!("L2.{name}.y"), ts.len()).unwrap();
        let dys = get_rows(&mut npz, &format!("L2.{name}.dy"), ts.len()).unwrap();
        let mut ws = prep.workspace();
        let mut dy = vec![0.0; n];
        let (mut max_dy, mut max_mass): (f64, f64) = (0.0, 0.0);
        for (k, &t) in ts.iter().enumerate() {
            prep.rhs(&mut ws, t, &ys[k], &mut dy);
            let scale = dys[k].iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            for i in 0..n {
                let e = rel_err(dy[i], dys[k][i], scale);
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
            "{w}: L1 hoisted {n_hoisted} values max rel err {max_l1:.2e}; L2 {} points dy {max_dy:.2e}, flow masses {max_mass:.2e}",
            ts.len()
        );
    }
}

#[test]
fn parity_l1_l2_p1() {
    check("P1", &p1());
}

#[test]
fn parity_l1_l2_p3() {
    check("P3", &p3());
}

#[test]
fn parity_l1_l2_p5b() {
    check("P5b", &tb(false));
}

#[test]
fn parity_l1_l2_p5b_adjust() {
    check("P5b_adjust", &tb(true));
}

/// P5a (and P2, P6, P7) read a force of infection, which card M4 lowers.
#[test]
fn force_of_infection_is_not_lowered_yet() {
    let err = p5a().compile(&CompileOptions::default()).unwrap_err();
    assert_eq!(err, ModelError::NotLowered { node: "Foi" });
}
