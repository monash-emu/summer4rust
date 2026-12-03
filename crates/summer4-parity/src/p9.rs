//! The P9 model (SEIR x age(16), heterogeneous mixing, random-walk transmission rate), built with
//! the Rust builder API. Specification: `docs/specs/p9-age16-random-walk.md` section 1; the Python
//! twin is `tools/p9_model.py`, whose references are `parity/refs/models/P9_{linear,smooth}`.
//!
//! The generators ([`contact_matrix`], [`population`], ...) follow the Python module's operation
//! order, so the two agree to a few ulp (numpy's pairwise sum is reproduced by [`np_sum`]).

use summer4_expr::hermite::{Hermite, rules};
use summer4_expr::{
    Expr, FoiKind, ForceOfInfection, MixingMatrix, MixingNormalize, NdArray, Run, Step, constant,
    foi, linear, param, time,
};
use summer4_model::{
    Adjustment, ChainRate, FlowModel, InitialPopulation, Pairing, TraitChain, TransitionFlow,
};
use summer4_taxonomy::{PropertyMap, Selector};

use crate::{prop, sel};

/// Number of random-walk knots.
pub const N_KNOTS: usize = 16;
/// Days between knots (`knot k` is at `14 k`).
pub const KNOT_SPACING: f64 = 14.0;
/// Initially infectious people in total.
pub const SEED_TOTAL: f64 = 10.0;
/// E to I rate, per day.
pub const INCUBATION_RATE: f64 = 1.0 / 3.0;
/// I to R rate, per day.
pub const RECOVERY_RATE: f64 = 1.0 / 5.0;
/// Ageing rate of every link of the chain, per day.
pub const AGEING_RATE: f64 = 1.0 / (5.0 * 365.25);
/// Fixed relative susceptibility of the bands with lower age of 60 or more.
pub const SUSC_OLD: f64 = 1.25;
/// Background contacts of the generator.
pub const C_BG: f64 = 0.4;
/// Same-age contacts.
pub const C_DIAG: f64 = 2.0;
/// Parent-child contacts.
pub const C_PC: f64 = 0.6;
/// Extra school-age contacts.
pub const C_SCHOOL: f64 = 3.0;
/// The five-year population of the 16 bands (sum 1,000,000).
pub const POP_16: [f64; 16] = [
    62000.0, 64000.0, 63000.0, 61000.0, 66000.0, 72000.0, 74000.0, 71000.0, 66000.0, 65000.0,
    64000.0, 62000.0, 58000.0, 52000.0, 44000.0, 56000.0,
];
/// The three reporting groups, in the order used everywhere.
pub const GROUP_NAMES: [&str; 3] = ["0_19", "20_59", "60p"];

/// How `x(t)` is interpolated between the knots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BetaShape {
    /// Linear (`timevarying.linear`), the P9-linear case.
    Linear,
    /// Hermite order 2, rule `centred`, the P9-smooth case.
    Smooth,
}

impl BetaShape {
    /// The reference case directory under `parity/refs/models`.
    pub fn case(self) -> &'static str {
        match self {
            BetaShape::Linear => "P9_linear",
            BetaShape::Smooth => "P9_smooth",
        }
    }
}

/// Lower age of every band: `i * 80 / n_age`.
pub fn lower_ages(n_age: usize) -> Vec<f64> {
    let w = 80 / n_age;
    (0..n_age).map(|i| (i * w) as f64).collect()
}

/// Trait names `a00, a05, ...` of `n_age` bands.
pub fn age_traits(n_age: usize) -> Vec<String> {
    lower_ages(n_age)
        .iter()
        .map(|a| format!("a{:02}", *a as usize))
        .collect()
}

/// Population per band; coarser bands sum consecutive entries of [`POP_16`].
pub fn population(n_age: usize) -> Vec<f64> {
    let k = 16 / n_age;
    POP_16.chunks(k).map(|c| c.iter().sum()).collect()
}

/// The three reporting groups as trait names (`0_19`, `20_59`, `60p`).
pub fn groups(n_age: usize) -> [(&'static str, Vec<String>); 3] {
    let (lo, tr) = (lower_ages(n_age), age_traits(n_age));
    let pick = |f: &dyn Fn(f64) -> bool| -> Vec<String> {
        lo.iter()
            .zip(&tr)
            .filter(|(a, _)| f(**a))
            .map(|(_, t)| t.clone())
            .collect()
    };
    [
        (GROUP_NAMES[0], pick(&|a| a < 20.0)),
        (GROUP_NAMES[1], pick(&|a| (20.0..60.0).contains(&a))),
        (GROUP_NAMES[2], pick(&|a| a >= 60.0)),
    ]
}

/// The bands that start the epidemic (lower age in `[20, 45)`) with their seeds.
pub fn seed_bands(n_age: usize) -> Vec<(String, f64)> {
    let sel: Vec<String> = lower_ages(n_age)
        .iter()
        .zip(age_traits(n_age))
        .filter(|(a, _)| (20.0..45.0).contains(*a))
        .map(|(_, t)| t)
        .collect();
    let each = SEED_TOTAL / sel.len() as f64;
    sel.into_iter().map(|t| (t, each)).collect()
}

/// numpy's `np.sum` of a contiguous `f64` slice (pairwise summation with eight accumulators), so
/// the generators round like the Python module's.
pub fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for v in a {
            res += *v;
        }
        res
    } else if n <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i + 8 <= n - n % 8 {
            for (j, rj) in r.iter_mut().enumerate() {
                *rj += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for v in &a[i..] {
            res += *v;
        }
        res
    } else {
        let n2 = (n / 2) - (n / 2) % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

/// The reciprocal POLYMOD-shaped contact matrix (spec section 1.3), row-major `n_age x n_age`,
/// scaled so the population-weighted mean number of contacts is 1.
pub fn contact_matrix(n_age: usize) -> Vec<f64> {
    let n = population(n_age);
    let w = 80.0 / n_age as f64;
    let m: Vec<f64> = lower_ages(n_age).iter().map(|a| a + w / 2.0).collect();
    let g = |x: f64| (-(x * x) / 50.0).exp();
    let school: Vec<f64> = m
        .iter()
        .map(|&a| if (5.0..20.0).contains(&a) { 1.0 } else { 0.0 })
        .collect();
    let mean_n = np_sum(&n) / n_age as f64;
    let mut c = vec![0.0; n_age * n_age];
    for a in 0..n_age {
        for b in 0..n_age {
            let d = m[a] - m[b];
            let k = C_BG
                + C_DIAG * g(d)
                + C_PC * (g(d - 30.0) + g(d + 30.0))
                + C_SCHOOL * g(d) * school[a] * school[b];
            c[a * n_age + b] = k * (n[b] / mean_n);
        }
    }
    let rows: Vec<f64> = (0..n_age)
        .map(|a| n[a] * np_sum(&c[a * n_age..(a + 1) * n_age]))
        .collect();
    let s = np_sum(&rows) / np_sum(&n);
    c.iter().map(|v| v / s).collect()
}

/// `[0, x_1, ..., x_15]`: the non-centred random walk `x_k = rw_sigma * (z_1 + ... + z_k)` at the
/// knots (summed left to right, as in the Python module).
pub fn knot_values() -> Vec<Expr<Run>> {
    let sigma = param("rw_sigma");
    let mut xs = vec![constant(0.0)];
    let mut acc: Option<Expr<Run>> = None;
    for k in 1..N_KNOTS {
        let z = param(&format!("rw_z_{k:02}"));
        let a = match acc.take() {
            None => z,
            Some(a) => a + z,
        };
        xs.push(&sigma * &a);
        acc = Some(a);
    }
    xs
}

/// The knot times `0, 14, ..., 210` as constants.
pub fn knot_times() -> Vec<Expr<Run>> {
    (0..N_KNOTS)
        .map(|k| constant(KNOT_SPACING * k as f64))
        .collect()
}

/// `beta(t) = beta0 * exp(x(t))`.
pub fn beta(shape: BetaShape) -> Expr<Step> {
    let xt = match shape {
        BetaShape::Linear => linear(time(), knot_times(), knot_values()).unwrap(),
        BetaShape::Smooth => Hermite::new(2, rules::centred())
            .unwrap()
            .call(time(), knot_times(), knot_values())
            .unwrap(),
    };
    param("beta0").up::<Step>() * xt.exp()
}

/// The P9 model with `n_age` age bands (spec section 1.2), initial population included.
pub fn p9(shape: BetaShape, n_age: usize) -> FlowModel {
    let state = prop("state", &["S", "E", "I", "R"]);
    let traits = age_traits(n_age);
    let tr: Vec<&str> = traits.iter().map(String::as_str).collect();
    let age = prop("age", &tr);
    let pm = PropertyMap::from_property(&state)
        .stratify(&age, None)
        .unwrap();
    let mut model = FlowModel::new(pm);
    let [(_, young), _, (_, old)] = groups(n_age);

    let mixing = MixingMatrix::from_array(
        age.clone(),
        NdArray::new(&[n_age, n_age], contact_matrix(n_age)).unwrap(),
        MixingNormalize::None,
        false,
    )
    .unwrap();
    let mut f = ForceOfInfection::new(
        "foi",
        sel(&state, "I"),
        FoiKind::Frequency,
        beta(shape).node().clone(),
    );
    f.group_by = Some(age.clone());
    f.mixing = Some(mixing);
    let mut infection = TransitionFlow::new(
        "infection",
        sel(&state, "S"),
        sel(&state, "E"),
        foi(f).unwrap(),
    );
    infection.adjust = vec![
        Adjustment::multiply(param("susc_young")).where_compartment(age.isin(&young).unwrap()),
        Adjustment::multiply(SUSC_OLD).where_compartment(age.isin(&old).unwrap()),
    ];
    model.add_flow(infection).unwrap();
    model
        .add_flow(TransitionFlow::new(
            "onset",
            sel(&state, "E"),
            sel(&state, "I"),
            INCUBATION_RATE,
        ))
        .unwrap();
    model
        .add_flow(TransitionFlow::new(
            "recovery",
            sel(&state, "I"),
            sel(&state, "R"),
            RECOVERY_RATE,
        ))
        .unwrap();
    let mut ageing = TransitionFlow::new("ageing", age.present(), age.present(), 1.0);
    ageing.pairing = Some(Pairing::Chain(
        TraitChain::new(
            age.clone(),
            traits.windows(2).map(|w| (w[0].as_str(), w[1].as_str())),
            Some(vec![ChainRate::Number(AGEING_RATE); n_age - 1]),
        )
        .unwrap(),
    ));
    model.add_flow(ageing).unwrap();

    let seeds = seed_bands(n_age);
    let mut items: Vec<(Selector, f64)> = Vec::new();
    for (t, nt) in traits.iter().zip(population(n_age)) {
        let seed = seeds.iter().find(|(s, _)| s == t).map_or(0.0, |(_, v)| *v);
        items.push((sel(&state, "S") & sel(&age, t), nt - seed));
    }
    for (t, v) in &seeds {
        items.push((sel(&state, "I") & sel(&age, t), *v));
    }
    model.set_initial_population(InitialPopulation::new(items));
    model
}
