//! Native NUTS binding (`docs/specs/native-nuts.md` §2.1, card N3).
//!
//! `_native.sample_nuts` and `_native.posterior_log_density` release the GIL around Rust work.

use std::sync::Arc;

use numpy::{IntoPyArray, PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use summer4_infer::{
    InferError, Init, LogDensityError, Mass, NutsOptions, Posterior, Prior, Site, sample,
};

use crate::calibration::PyProblem;
use crate::convert::{array1, array2, freeze};
use crate::outputs::type_name;

fn infer_err(e: InferError) -> PyErr {
    match &e {
        InferError::InvalidPrior { .. }
        | InferError::UnmatchedFree(_)
        | InferError::DuplicateSite(_)
        | InferError::InvalidOptions(_) => PyValueError::new_err(e.to_string()),
        InferError::Init { .. } | InferError::Sampler { .. } => {
            PyRuntimeError::new_err(e.to_string())
        }
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

fn log_density_err(e: LogDensityError) -> PyErr {
    match &e {
        LogDensityError::Recoverable(msg) => PyValueError::new_err(msg.clone()),
        LogDensityError::Unrecoverable(msg) => PyRuntimeError::new_err(msg.clone()),
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

fn prior_from_tuple(obj: &Bound<'_, PyAny>) -> PyResult<Prior> {
    let t = obj.cast::<PyTuple>().map_err(|_| {
        PyTypeError::new_err(format!(
            "each site prior must be a tuple, got {}",
            type_name(obj)
        ))
    })?;
    let kind: String = t.get_item(0)?.extract()?;
    match kind.as_str() {
        "uniform" => {
            if t.len() != 3 {
                return Err(PyValueError::new_err(
                    "uniform prior tuple must be ('uniform', lo, hi)",
                ));
            }
            Ok(Prior::Uniform {
                lo: t.get_item(1)?.extract()?,
                hi: t.get_item(2)?.extract()?,
            })
        }
        "normal" => {
            if t.len() != 3 {
                return Err(PyValueError::new_err(
                    "normal prior tuple must be ('normal', loc, scale)",
                ));
            }
            Ok(Prior::Normal {
                loc: t.get_item(1)?.extract()?,
                scale: t.get_item(2)?.extract()?,
            })
        }
        "lognormal" => {
            if t.len() != 3 {
                return Err(PyValueError::new_err(
                    "lognormal prior tuple must be ('lognormal', loc, scale)",
                ));
            }
            Ok(Prior::LogNormal {
                loc: t.get_item(1)?.extract()?,
                scale: t.get_item(2)?.extract()?,
            })
        }
        "truncnorm" => {
            if t.len() != 5 {
                return Err(PyValueError::new_err(
                    "truncnorm prior tuple must be ('truncnorm', loc, scale, low, high)",
                ));
            }
            Ok(Prior::TruncatedNormal {
                loc: t.get_item(1)?.extract()?,
                scale: t.get_item(2)?.extract()?,
                low: t.get_item(3)?.extract()?,
                high: t.get_item(4)?.extract()?,
            })
        }
        "beta" => {
            if t.len() != 3 {
                return Err(PyValueError::new_err(
                    "beta prior tuple must be ('beta', a, b)",
                ));
            }
            Ok(Prior::Beta {
                a: t.get_item(1)?.extract()?,
                b: t.get_item(2)?.extract()?,
            })
        }
        "gamma" => {
            if t.len() != 3 {
                return Err(PyValueError::new_err(
                    "gamma prior tuple must be ('gamma', concentration, rate)",
                ));
            }
            Ok(Prior::Gamma {
                concentration: t.get_item(1)?.extract()?,
                rate: t.get_item(2)?.extract()?,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "unknown native prior kind '{other}'"
        ))),
    }
}

fn sites_from_list(sites: &Bound<'_, PyAny>) -> PyResult<Vec<Site>> {
    let mut out = Vec::new();
    for item in sites.try_iter()? {
        let item = item?;
        let pair = item.cast::<PyTuple>().map_err(|_| {
            PyTypeError::new_err("sites must be a list of (name, prior_tuple) pairs")
        })?;
        if pair.len() != 2 {
            return Err(PyValueError::new_err(
                "each site must be a (name, prior_tuple) pair",
            ));
        }
        let name: String = pair.get_item(0)?.extract()?;
        let prior = prior_from_tuple(&pair.get_item(1)?)?;
        out.push(Site { name, prior });
    }
    Ok(out)
}

fn opt_item<'py>(opts: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    match opts.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(v)),
        _ => Ok(None),
    }
}

fn options_from_dict(opts: &Bound<'_, PyDict>) -> PyResult<NutsOptions> {
    const KNOWN: [&str; 13] = [
        "num_warmup",
        "num_samples",
        "num_chains",
        "max_tree_depth",
        "min_tree_depth",
        "target_accept",
        "seed",
        "mass",
        "init",
        "init_num_samples",
        "init_radius",
        "low_rank_gamma",
        "low_rank_eigval_cutoff",
    ];
    for key in opts.keys() {
        let key: String = key.extract()?;
        if !KNOWN.contains(&key.as_str()) {
            return Err(PyValueError::new_err(format!("unknown option '{key}'")));
        }
    }
    let mut o = NutsOptions::default();
    if let Some(v) = opt_item(opts, "num_warmup")? {
        o.num_warmup = v.extract()?;
    }
    if let Some(v) = opt_item(opts, "num_samples")? {
        o.num_samples = v.extract()?;
    }
    if let Some(v) = opt_item(opts, "num_chains")? {
        o.num_chains = v.extract()?;
    }
    if let Some(v) = opt_item(opts, "max_tree_depth")? {
        o.max_tree_depth = v.extract()?;
    }
    if let Some(v) = opt_item(opts, "min_tree_depth")? {
        o.min_tree_depth = v.extract()?;
    }
    if let Some(v) = opt_item(opts, "target_accept")? {
        o.target_accept = v.extract()?;
    }
    if let Some(v) = opt_item(opts, "seed")? {
        o.seed = v.extract()?;
    }
    if let Some(v) = opt_item(opts, "low_rank_gamma")? {
        o.low_rank_gamma = v.extract()?;
    }
    if let Some(v) = opt_item(opts, "low_rank_eigval_cutoff")? {
        o.low_rank_eigval_cutoff = v.extract()?;
    }
    if let Some(v) = opt_item(opts, "mass")? {
        let mass: String = v.extract()?;
        o.mass = match mass.as_str() {
            "low_rank" => Mass::LowRank,
            "diag" => Mass::Diag,
            other => {
                return Err(PyValueError::new_err(format!(
                    "mass must be 'low_rank' or 'diag', got '{other}'"
                )));
            }
        };
    }
    let init_kind: String = match opt_item(opts, "init")? {
        Some(v) => v.extract()?,
        None => "median".into(),
    };
    let init_num_samples: usize = match opt_item(opts, "init_num_samples")? {
        Some(v) => v.extract()?,
        None => 15,
    };
    let init_radius: f64 = match opt_item(opts, "init_radius")? {
        Some(v) => v.extract()?,
        None => 2.0,
    };
    o.init = match init_kind.as_str() {
        "median" => Init::PriorMedian {
            num_samples: init_num_samples,
        },
        "uniform" => Init::UniformUnconstrained {
            radius: init_radius,
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "init must be 'median' or 'uniform', got '{other}'"
            )));
        }
    };
    Ok(o)
}

fn stats_to_dict<'py>(
    py: Python<'py>,
    stats: &summer4_infer::DrawStats,
    n_chains: usize,
    n_draws: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let n = n_chains * n_draws;
    debug_assert_eq!(stats.diverging.len(), n);
    d.set_item(
        "diverging",
        freeze(
            stats
                .diverging
                .clone()
                .into_pyarray(py)
                .reshape([n_chains, n_draws])?,
        )?,
    )?;
    d.set_item(
        "tree_depth",
        freeze(
            stats
                .tree_depth
                .iter()
                .map(|&x| x as i64)
                .collect::<Vec<_>>()
                .into_pyarray(py)
                .reshape([n_chains, n_draws])?,
        )?,
    )?;
    d.set_item(
        "num_steps",
        freeze(
            stats
                .num_steps
                .iter()
                .map(|&x| x as i64)
                .collect::<Vec<_>>()
                .into_pyarray(py)
                .reshape([n_chains, n_draws])?,
        )?,
    )?;
    d.set_item(
        "step_size",
        array2(py, stats.step_size.clone(), n_chains, n_draws)?,
    )?;
    d.set_item(
        "log_density",
        array2(py, stats.log_density.clone(), n_chains, n_draws)?,
    )?;
    Ok(d)
}

/// Sample the posterior with native NUTS. Releases the GIL while the sampler runs.
///
/// `sites` is a list of `(name, prior_tuple)`; `options` holds [`NutsOptions`] fields plus
/// `init_num_samples` / `init_radius` for the init strategy.
#[pyfunction]
fn sample_nuts<'py>(
    py: Python<'py>,
    problem: &Bound<'_, PyProblem>,
    sites: &Bound<'_, PyAny>,
    options: &Bound<'_, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let problem = problem.get().problem();
    let sites = sites_from_list(sites)?;
    let opts = options_from_dict(options)?;
    let post = Arc::new(Posterior::from_static(problem, sites).map_err(infer_err)?);
    let samples = py.detach(|| sample(&post, &opts)).map_err(infer_err)?;

    let n_chains = samples.num_chains;
    let n_samples = samples.num_samples;
    let n_sites = samples.names.len();
    let n_warmup = opts.num_warmup as usize;

    let out = PyDict::new(py);
    let draws: Bound<'py, PyArray3<f64>> = freeze(
        samples
            .draws
            .into_pyarray(py)
            .reshape([n_chains, n_samples, n_sites])?,
    )?;
    out.set_item("draws", draws)?;
    out.set_item(
        "stats",
        stats_to_dict(py, &samples.stats, n_chains, n_samples)?,
    )?;
    out.set_item(
        "warmup_stats",
        stats_to_dict(py, &samples.warmup_stats, n_chains, n_warmup)?,
    )?;
    out.set_item(
        "names",
        PyList::new(py, samples.names.iter().map(|s| s.as_str()))?,
    )?;
    out.set_item("wall_seconds", samples.wall_seconds)?;
    out.set_item(
        "gradient_evals",
        array1(
            py,
            samples
                .gradient_evals
                .into_iter()
                .map(|x| x as i64)
                .collect(),
        )?,
    )?;
    Ok(out)
}

/// Unconstrained log density and gradient for tests (`docs/specs/native-nuts.md` §4.1).
///
/// Returns `(value, grad, x)` where `x` is the native constrained draw in site order
/// (for splitting prior+Jacobian from the likelihood in density parity tests).
/// Recoverable log-density errors raise ``ValueError`` (never return `-inf` / NaN).
#[pyfunction]
fn posterior_log_density<'py>(
    py: Python<'py>,
    problem: &Bound<'_, PyProblem>,
    sites: &Bound<'_, PyAny>,
    u: PyReadonlyArray1<'py, f64>,
) -> PyResult<DensityOut<'py>> {
    let problem = problem.get().problem();
    let sites = sites_from_list(sites)?;
    let post = Posterior::from_static(problem, sites).map_err(infer_err)?;
    let u_vec: Vec<f64> = u.as_array().iter().copied().collect();
    if u_vec.len() != post.dim() {
        return Err(PyValueError::new_err(format!(
            "u has length {}, expected {} (one entry per site)",
            u_vec.len(),
            post.dim()
        )));
    }
    let mut grad = vec![0.0; post.dim()];
    let (value, x) = py
        .detach(|| {
            let value = post.log_density_and_grad(&u_vec, &mut grad)?;
            let x = post.constrain(&u_vec);
            Ok::<_, summer4_infer::LogDensityError>((value, x))
        })
        .map_err(log_density_err)?;
    Ok((value, array1(py, grad)?, array1(py, x)?))
}

/// `(value, grad, x)` returned by `posterior_log_density`.
type DensityOut<'py> = (f64, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

/// Register native NUTS helpers on the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sample_nuts, m)?)?;
    m.add_function(wrap_pyfunction!(posterior_log_density, m)?)?;
    Ok(())
}
