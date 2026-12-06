//! The P9 `OutputSet` (spec `docs/specs/p9-age16-random-walk.md` section 1.5), shared by the L4
//! test and (card R9b) the L5 and inference tests. Mirrors `tools/p9_model.py::output_set`.
#![allow(dead_code)]

use summer4_expr::post::{IntegrateRule, RollingHow};
use summer4_expr::{flow_mass, output_ref, param};
use summer4_outputs::{Observation, OutputSet};
use summer4_parity::p9::{GROUP_NAMES, age_traits, groups};
use summer4_parity::prop;
use summer4_taxonomy::EdgeSelector;

/// `onset` (the 16 `E -> I` edges, people per day) and, per reporting group `g`,
/// `cases_<g> = (integrate_intervals(onset into g) * rho).rolling(7, sum)`.
///
/// `rho` multiplies before the rolling sum (the same values as multiplying after): summer4
/// v0.3.0a6 returns a NaN gradient for a parameter multiplied after `rolling` (NaN warm-up rows
/// times a zero cotangent), so both libraries use this order.
pub fn output_set(n_age: usize) -> OutputSet {
    let traits = age_traits(n_age);
    let tr: Vec<&str> = traits.iter().map(String::as_str).collect();
    let age = prop("age", &tr);
    let mut o = OutputSet::new();
    o.set("onset", flow_mass("onset"), true).unwrap();
    for (name, bands) in groups(n_age) {
        let daily = output_ref("onset")
            .select_edges(EdgeSelector::Dest(age.isin(&bands).unwrap()))
            .total();
        let cases = (daily.integrate_intervals(IntegrateRule::Trapezoid) * param("rho")).rolling(
            7,
            RollingHow::Sum,
            false,
            None,
        );
        o.set(&format!("cases_{name}"), cases, true).unwrap();
    }
    debug_assert_eq!(GROUP_NAMES.len(), 3);
    o.with_observation(Observation::Trapezoid)
}

/// [`output_set`] with `Observation::Exact` (spec cumulative-outputs.md section 6.3).
pub fn output_set_exact(n_age: usize) -> OutputSet {
    output_set(n_age).with_observation(Observation::Exact)
}

// ---- the P9 likelihood problem (card R9b) --------------------------------------------------

use summer4_expr::ParamPath;
use summer4_model::{CompileOptions, CompiledModel, RunSpec, SolverChoice};
use summer4_outputs::likelihood::{Aggregate, Likelihood, Scale};
use summer4_outputs::{Problem, ProblemBuilder, Target, TargetSet};
use summer4_parity::equivalence::Envelope;
use summer4_parity::npz::{Npz, get1, open_case};
use summer4_parity::outputs::tsit5_run;
use summer4_parity::plans::ladder_cases;

/// Everything of an exported P9 case the L5 and inference tests read.
pub struct P9Case {
    pub cm: CompiledModel,
    pub set: OutputSet,
    pub targets: TargetSet,
    pub spec: RunSpec,
    pub env: Envelope,
    /// The 20 free sites, in `theta` order (`meta.p9.sites`).
    pub sites: Vec<String>,
    /// The L5 points' names (`truth`, `near`, `prior_median`).
    pub points: Vec<String>,
    pub npz: Npz,
}

/// Open `P9_linear` or `P9_smooth` (`None`, with a message, when `parity/refs` lacks it).
pub fn load(case: &str) -> Option<P9Case> {
    load_with(case, &CompileOptions::default())
}

/// [`load`] compiled with `opts` (the equivalence tests pass `TapeOptions::reference()`).
pub fn load_with(case: &str, opts: &CompileOptions) -> Option<P9Case> {
    let Some((meta, mut npz)) = open_case(case) else {
        eprintln!("skipping {case}: parity/refs lacks the case");
        return None;
    };
    let ladder = ladder_cases().into_iter().find(|c| c.case == case).unwrap();
    let cm = ladder.model.compile(opts).unwrap();
    let set = output_set(16);
    let strs = |v: &serde_json::Value| -> Vec<String> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap().to_string())
            .collect()
    };
    let sites = strs(&meta["p9"]["sites"]);
    let points = strs(&meta["p9"]["L5_points"]);
    let obs_t = get1::<f64>(&mut npz, "L5.obs_times").unwrap();
    let targets = TargetSet::new(
        GROUP_NAMES
            .iter()
            .map(|g| {
                let v = get1::<f64>(&mut npz, &format!("L5.obs.{g}.values")).unwrap();
                Target::new(&format!("cases_{g}"), &obs_t, &v)
                    .unwrap()
                    .with_likelihood(Likelihood::NegativeBinomial {
                        dispersion: Scale::Expr(param("nb_phi")),
                        aggregate: Aggregate::Sum,
                    })
            })
            .collect(),
    );
    let (spec, env) = tsit5_run(&meta["runs"][0]);
    Some(P9Case {
        cm,
        set,
        targets,
        spec,
        env,
        sites,
        points,
        npz,
    })
}

impl P9Case {
    /// The problem with the 20 sites free, run as `spec`.
    pub fn problem(&self, spec: RunSpec) -> Problem {
        ProblemBuilder::new(&self.cm, spec)
            .outputs(&self.set)
            .targets(&self.targets)
            .free(self.sites.iter().map(|s| ParamPath::from_name(s)).collect())
            .build()
            .unwrap()
    }

    /// `spec` at rtol 1e-12 / atol 1e-14.
    pub fn tight(&self) -> RunSpec {
        RunSpec {
            solver: SolverChoice::Default {
                rtol: Some(1e-12),
                atol: Some(1e-14),
            },
            ..self.spec.clone()
        }
    }

    /// The `i`-th row of the `(points x sites)` array `key`.
    pub fn row(&mut self, key: &str, i: usize) -> Vec<f64> {
        let n = self.sites.len();
        get1::<f64>(&mut self.npz, key).unwrap_or_else(|| panic!("{key} missing"))
            [i * n..(i + 1) * n]
            .to_vec()
    }

    /// The `i`-th entry of the per-point array `key`.
    pub fn at(&mut self, key: &str, i: usize) -> f64 {
        get1::<f64>(&mut self.npz, key).unwrap_or_else(|| panic!("{key} missing"))[i]
    }
}
