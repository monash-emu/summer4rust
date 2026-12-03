//! The P9 `OutputSet` (spec `docs/specs/p9-age16-random-walk.md` section 1.5), shared by the L4
//! test and (card R9b) the L5 and inference tests. Mirrors `tools/p9_model.py::output_set`.
#![allow(dead_code)]

use summer4_expr::post::{IntegrateRule, RollingHow};
use summer4_expr::{flow_mass, output_ref, param};
use summer4_outputs::OutputSet;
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
    o
}
