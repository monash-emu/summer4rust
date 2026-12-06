//! Shared P7 setup for the L5 gradient and inference tests.
#![allow(dead_code)]

use summer4_expr::{ParamPath, flow_mass, param};
use summer4_model::{CompileOptions, CompiledModel, RunSpec};
use summer4_outputs::likelihood::{Aggregate, Likelihood, Scale};
use summer4_outputs::{OutputSet, Problem, ProblemBuilder, Target, TargetSet};
use summer4_parity::npz::{Npz, get1, open_case};
use summer4_parity::outputs::tsit5_run;
use summer4_parity::plans::ladder_cases;

/// Everything of the exported P7 case the tests read.
pub struct P7 {
    pub cm: CompiledModel,
    pub set: OutputSet,
    pub obs_t: Vec<f64>,
    pub obs_v: Vec<f64>,
    pub spec: RunSpec,
    pub atol: f64,
    pub rtol: f64,
    pub k: f64,
    pub npz: Npz,
}

/// Open P7 (`None` when `parity/refs` is absent).
pub fn load_p7() -> Option<P7> {
    load_p7_with(&CompileOptions::default())
}

/// [`load_p7`] compiled with `opts` (the equivalence tests pass `TapeOptions::reference()`).
pub fn load_p7_with(opts: &CompileOptions) -> Option<P7> {
    let (meta, mut npz) = open_case("P7")?;
    let ladder = ladder_cases().into_iter().find(|c| c.case == "P7").unwrap();
    let cm = ladder.model.compile(opts).unwrap();
    let mut set = OutputSet::new();
    set.set("new_infections", flow_mass("infection").total(), true)
        .unwrap();
    let obs_t = get1::<f64>(&mut npz, "L5.obs_times").unwrap();
    let obs_v = get1::<f64>(&mut npz, "L5.obs_values").unwrap();
    let (spec, env) = tsit5_run(&meta["runs"][0]);
    Some(P7 {
        cm,
        set,
        obs_t,
        obs_v,
        spec,
        atol: env.atol,
        rtol: env.rtol,
        k: env.k,
        npz,
    })
}

impl P7 {
    /// The Poisson('sum') target of the summer4 calibration.
    pub fn poisson_targets(&self) -> TargetSet {
        TargetSet::new(vec![
            Target::new("new_infections", &self.obs_t, &self.obs_v)
                .unwrap()
                .with_likelihood(Likelihood::Poisson {
                    aggregate: Aggregate::Sum,
                }),
        ])
    }

    /// A Normal target whose sd is the closed expression `3 + 20 * contact_rate`.
    pub fn normal_expr_targets(&self) -> TargetSet {
        let sd = param("contact_rate") * 20.0 + 3.0;
        TargetSet::new(vec![
            Target::new("new_infections", &self.obs_t, &self.obs_v)
                .unwrap()
                .with_likelihood(Likelihood::Normal {
                    sd: Scale::Expr(sd),
                    aggregate: Aggregate::Mean,
                }),
        ])
    }

    /// The problem with `contact_rate` free, run as `spec`.
    pub fn problem(&self, targets: &TargetSet, spec: RunSpec) -> Problem {
        ProblemBuilder::new(&self.cm, spec)
            .outputs(&self.set)
            .targets(targets)
            .free(vec![ParamPath::from_name("contact_rate")])
            .build()
            .unwrap()
    }
}
