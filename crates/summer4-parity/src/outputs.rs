//! Helpers for the L4 (named outputs) and L5 (log-likelihood) equivalence tests: reading a
//! run's exported outputs with their truth and summer4's error baseline, and the run
//! parameters from `meta.json`.

use summer4_expr::{NdArray, ParamPath, ParamValues};
use summer4_model::{End, Jumps, RunSpec, SolverChoice};

use crate::equivalence::{Envelope, JaxError};
use crate::npz::{Npz, get1};

/// One exported named output (`L4.<run>.<name>`) with its truth and summer4's baseline error.
pub struct OutputRefs {
    /// `L4.<run>.<name>.times`.
    pub times: Vec<f64>,
    /// summer4's values, flattened row-major.
    pub jax: Vec<f64>,
    /// `TRUTH.<run>.outputs.<name>`.
    pub truth: Vec<f64>,
    /// `TRUTH.<run>.err.outputs.<name>.{max_abs,max_rel}`, when exported.
    pub jax_err: Option<JaxError>,
}

/// Load the references of output `name` of run `run`; `None` when `L4.<run>.<name>` is absent.
pub fn load_output_refs(npz: &mut Npz, run: &str, name: &str) -> Option<OutputRefs> {
    let jax = get1::<f64>(npz, &format!("L4.{run}.{name}"))?;
    let times = get1::<f64>(npz, &format!("L4.{run}.{name}.times"))?;
    let truth = get1::<f64>(npz, &format!("TRUTH.{run}.outputs.{name}"))?;
    let jax_err = get1::<f64>(npz, &format!("TRUTH.{run}.err.outputs.{name}.max_abs"))
        .zip(get1::<f64>(
            npz,
            &format!("TRUTH.{run}.err.outputs.{name}.max_rel"),
        ))
        .map(|(max_abs, max_rel)| JaxError { max_abs, max_rel });
    Some(OutputRefs {
        times,
        jax,
        truth,
        jax_err,
    })
}

/// Names of the run's L4 outputs, from `meta.json` (`runs[*].outputs` with `level == "L4"`).
pub fn l4_names(run: &serde_json::Value) -> Vec<String> {
    run["outputs"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter(|o| o["level"] == "L4")
                .map(|o| o["key"].as_str().unwrap().to_string())
                .collect()
        })
        .unwrap_or_default()
}

/// The run's scalar parameters from `meta.json`.
pub fn run_params(run: &serde_json::Value) -> ParamValues {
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

/// The jump times summer4 passed to its controller for this run (`solver.controller.jump_ts`),
/// or `None` when it had none (spec `docs/specs/jump-times.md` section 4.4).
pub fn run_jump_ts(run: &serde_json::Value) -> Option<Vec<f64>> {
    run["solver"]["controller"]["jump_ts"]
        .as_array()
        .map(|a| a.iter().map(|v| v.as_f64().unwrap()).collect())
}

/// The jump option a run compared with summer4's reference uses: exactly the jump times summer4
/// used, so `Auto` when the reference's controller had `jump_ts` and `Off` otherwise (spec
/// section 4.4).
pub fn run_jumps(run: &serde_json::Value) -> Jumps {
    if run_jump_ts(run).is_some() {
        Jumps::Auto
    } else {
        Jumps::Off
    }
}

/// The `RunSpec` and agreement envelope of an exported adaptive (Tsit5 + PID) run. `jumps` is
/// [`run_jumps`].
///
/// # Panics
/// If the run is not a Tsit5 run with a PID controller.
pub fn tsit5_run(run: &serde_json::Value) -> (RunSpec, Envelope) {
    let sv = &run["solver"];
    assert_eq!(sv["name"].as_str(), Some("tsit5"), "not a tsit5 run");
    let rtol = sv["controller"]["rtol"].as_f64().unwrap();
    let atol = sv["controller"]["atol"].as_f64().unwrap();
    let spec = RunSpec {
        t0: sv["t0"].as_f64().unwrap(),
        end: End::T1(sv["t1"].as_f64().unwrap()),
        dt: sv["dt"].as_f64().unwrap(),
        solver: SolverChoice::Default {
            rtol: Some(rtol),
            atol: Some(atol),
        },
        max_steps: None,
        jumps: run_jumps(run),
    };
    (spec, Envelope::solver(rtol, atol))
}
