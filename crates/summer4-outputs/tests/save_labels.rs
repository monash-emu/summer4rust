//! Grouped saves carry their property's trait labels (summer4 wraps them as
//! `PropertyData(PropertyMap.from_property(prop), ..)`, `results/eval.py`): P6's grouped `foi`
//! capture and a saved expression with a group-by.

use std::sync::Arc;

use summer4_expr::post::Quantity;
use summer4_expr::reduce_by;
use summer4_model::{CompileOptions, PlanOptions, SavePlan};
use summer4_outputs::raw::save_meta;
use summer4_outputs::{AxisName, Labels};
use summer4_parity::models::mixing_model;
use summer4_parity::prop;

fn labels_of(plan: &SavePlan, key: &str) -> (AxisName, Vec<String>) {
    let cm = mixing_model(vec![1.0; 9])
        .compile(&CompileOptions::default())
        .unwrap();
    let saved = cm.plan_saves(plan, &PlanOptions::default()).unwrap();
    let slot = &saved.layout().requests[key];
    let ts: Arc<[f64]> = Arc::from(vec![0.0, 1.0]);
    let meta = save_meta(&ts, slot.width, &slot.axis, saved.model()).unwrap();
    let strata = meta.strata.unwrap();
    assert_eq!(strata.width, 3);
    let labels = strata.labels.expect("grouped save has labels");
    assert!(matches!(labels, Labels::Map(_)));
    (strata.name, labels.labels())
}

#[test]
fn p6_foi_capture_is_labelled_by_age() {
    let (name, labels) = labels_of(&SavePlan::everything(), "foi");
    assert_eq!(name, AxisName::Prop("age".into()));
    assert_eq!(labels, ["age=child", "age=adult", "age=elder"]);
}

#[test]
fn grouped_saved_expression_is_labelled_by_its_property() {
    let age = prop("age", &["child", "adult", "elder"]);
    let plan = SavePlan::everything().with(
        "by_age",
        Quantity::SavedExpr {
            expr: reduce_by(&age, None).node().clone(),
            over: None,
        },
    );
    let (name, labels) = labels_of(&plan, "by_age");
    assert_eq!(name, AxisName::Prop("age".into()));
    assert_eq!(labels, ["age=child", "age=adult", "age=elder"]);
}
