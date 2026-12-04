//! The L3 ladder cases: each case's model and the save plan `tools/export_summer4.py` used, keyed
//! as in `L3.<run>.<key>` (`docs/specs/saves-outputs-likelihood.md` section 9.2). A run of the
//! case saves the subset of the plan's keys that its `meta.json` lists.

use std::sync::Arc;

use summer4_expr::post::Quantity;
use summer4_model::{FlowModel, SavePlan};
use summer4_taxonomy::Selector;

use crate::models::*;
use crate::p9::{BetaShape, beta, p9};
use crate::{prop, sel};

/// One ladder case: its name under `parity/refs/models`, the model and the full plan.
pub struct LadderCase {
    /// Case directory name (`P2`, `P6_assortative`, ...).
    pub case: &'static str,
    /// The model, with its initial population.
    pub model: FlowModel,
    /// Every key any run of the case saves, in export order. Empty means
    /// [`SavePlan::everything`] (P6).
    pub plan: SavePlan,
}

/// `Compartments(where=w)`.
pub fn comp(w: Option<Selector>) -> Quantity {
    Quantity::Compartments {
        where_: w,
        group_by: None,
    }
}

/// `FlowMass(name)`.
pub fn flow_mass(name: &str) -> Quantity {
    Quantity::FlowMass {
        flows: [Arc::<str>::from(name)].into_iter().collect(),
        where_: None,
        group_by: None,
    }
}

/// Every ladder case that has L3 saves, in ladder order.
pub fn ladder_cases() -> Vec<LadderCase> {
    let (state, _) = sir();
    let stage = prop("stage", &["incipient", "active", "cleared"]);
    let p3_flows = [
        "prey_birth",
        "prey_death",
        "predation",
        "predator_birth",
        "predator_death",
    ];
    let tb_plan = || {
        SavePlan::everything()
            .with("compartments", comp(None))
            .with("progression_by_focus", flow_mass("progression"))
            .with("active_by_focus", comp(Some(sel(&stage, "active"))))
    };
    let p9_plan = |shape: BetaShape| {
        SavePlan::everything()
            .with("compartments", comp(None))
            .with(
                "beta_t",
                Quantity::SavedExpr {
                    expr: beta(shape).node().clone(),
                    over: None,
                },
            )
            .with("onset", flow_mass("onset"))
    };
    vec![
        LadderCase {
            case: "P1",
            model: p1(),
            plan: SavePlan::everything()
                .with("compartments", comp(None))
                .with("infected", comp(Some(sel(&state, "I")))),
        },
        LadderCase {
            case: "P2",
            model: p2(),
            plan: SavePlan::everything().with("compartments", comp(None)),
        },
        LadderCase {
            case: "P3",
            model: p3(),
            plan: p3_flows.iter().fold(
                SavePlan::everything().with("compartments", comp(None)),
                |plan, n| plan.with(n, flow_mass(n)),
            ),
        },
        LadderCase {
            case: "P5a",
            model: p5a(),
            plan: SavePlan::everything()
                .with("compartments", comp(None))
                .with("infectious", comp(Some(sel(&state, "I"))))
                .with("population_by_age", comp(None))
                .with("incidence_by_age", flow_mass("infection")),
        },
        LadderCase {
            case: "P5b",
            model: tb(false),
            plan: tb_plan(),
        },
        LadderCase {
            case: "P5b_adjust",
            model: tb(true),
            plan: tb_plan(),
        },
        LadderCase {
            case: "P6_proportionate",
            model: mixing_model(vec![1.0; 9]),
            plan: SavePlan::everything(),
        },
        LadderCase {
            case: "P6_assortative",
            model: mixing_model(vec![0.8, 0.15, 0.05, 0.1, 0.8, 0.1, 0.05, 0.15, 0.8]),
            plan: SavePlan::everything(),
        },
        LadderCase {
            case: "P7",
            model: p7(),
            plan: SavePlan::everything().with("new_infections", flow_mass("infection")),
        },
        LadderCase {
            case: "P9_linear",
            model: p9(BetaShape::Linear, 16),
            plan: p9_plan(BetaShape::Linear),
        },
        LadderCase {
            case: "P9_linear_jumps",
            model: p9(BetaShape::Linear, 16),
            plan: p9_plan(BetaShape::Linear),
        },
        LadderCase {
            case: "P9_smooth",
            model: p9(BetaShape::Smooth, 16),
            plan: p9_plan(BetaShape::Smooth),
        },
    ]
}
