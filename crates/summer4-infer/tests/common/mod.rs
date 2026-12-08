//! Shared P9 fixture helpers for summer4-infer tests.
#![allow(dead_code)]

#[path = "../../../summer4-outputs/tests/common/p9.rs"]
pub mod p9;

use summer4_expr::ParamPath;
use summer4_infer::{Prior, Site};
use summer4_model::RunSpec;
use summer4_outputs::{Observation, Problem, ProblemBuilder};
use summer4_parity::npz::open_case;
use summer4_parity::p9::N_KNOTS;

use p9::P9Case;

/// `beta0` / `nb_phi` locations from the exported P9 meta (not a guessed constant).
pub fn p9_prior_locs(case: &str) -> Option<(f64, f64)> {
    let (meta, _) = open_case(case)?;
    let beta0 = meta["p9"]["BETA0_TRUE"].as_f64()?;
    let phi = meta["p9"]["constants"]["PHI_TRUE"].as_f64()?;
    Some((beta0, phi))
}

/// Priors mirroring `tools/p9_model.py::priors` plus the `nb_phi` LogNormal there.
pub fn p9_sites(beta0: f64, phi: f64) -> Vec<Site> {
    let mut sites = vec![
        Site {
            name: "beta0".into(),
            prior: Prior::LogNormal {
                loc: beta0.ln(),
                scale: 0.5,
            },
        },
        Site {
            name: "rw_sigma".into(),
            prior: Prior::TruncatedNormal {
                loc: 0.0,
                scale: 0.3,
                low: Some(0.0),
                high: None,
            },
        },
    ];
    for k in 1..N_KNOTS {
        sites.push(Site {
            name: format!("rw_z_{k:02}"),
            prior: Prior::Normal {
                loc: 0.0,
                scale: 1.0,
            },
        });
    }
    sites.push(Site {
        name: "rho".into(),
        prior: Prior::Beta { a: 4.0, b: 6.0 },
    });
    sites.push(Site {
        name: "susc_young".into(),
        prior: Prior::LogNormal {
            loc: 0.75_f64.ln(),
            scale: 0.3,
        },
    });
    sites.push(Site {
        name: "nb_phi".into(),
        prior: Prior::LogNormal {
            loc: phi.ln(),
            scale: 0.75,
        },
    });
    sites
}

/// P9 problem with the given run spec and observation rule.
pub fn p9_problem(c: &P9Case, spec: RunSpec, observation: Observation) -> Problem {
    ProblemBuilder::new(&c.cm, spec)
        .outputs(&c.set)
        .observation(observation)
        .targets(&c.targets)
        .free(c.sites.iter().map(|s| ParamPath::from_name(s)).collect())
        .build()
        .unwrap()
}

/// Load `P9_linear_jumps` plus prior locations, or `None` when parity/refs lacks it.
pub fn load_p9_jumps() -> Option<(P9Case, f64, f64)> {
    let case = "P9_linear_jumps";
    let c = p9::load(case)?;
    let (beta0, phi) = p9_prior_locs(case)?;
    Some((c, beta0, phi))
}
