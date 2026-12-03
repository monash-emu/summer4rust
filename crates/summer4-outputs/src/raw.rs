//! [`Output::from_raw`]: a saved quantity of a run as an [`Output`] with its axes (spec §6.3,
//! "meta from `Output::from_raw` metadata").

use std::sync::Arc;

use summer4_model::{CompiledModel, RawSave, SaveAxis};
use summer4_taxonomy::PropertyMap;

use crate::axes::{AxisName, Labels, Strata, TimeAxis};
use crate::error::{OutputError, Result};
use crate::output::{OutMeta, Output};

/// The axes of a save with `width` values per time on `ts`, following its [`SaveAxis`]
/// (compartments, edges of a flow, a group-by, a property or none). No values are needed, so
/// the post tape can be compiled before any run.
///
/// `model` is the model the save was planned on (its edge maps label `Edges` axes).
pub fn save_meta(
    ts: &Arc<[f64]>,
    width: usize,
    axis: &SaveAxis,
    model: &CompiledModel,
) -> Result<OutMeta> {
    let strata = match axis {
        SaveAxis::Scalar => None,
        SaveAxis::Compartments(pm) => Some(Strata {
            name: AxisName::Compartment,
            width,
            labels: Some(Labels::Map(pm.clone())),
        }),
        SaveAxis::Group(pm) => Some(Strata {
            name: AxisName::Group,
            width,
            labels: Some(Labels::Map(pm.clone())),
        }),
        SaveAxis::Edges { flow, rows } => {
            let map = model
                .edges(flow)
                .map_err(|e| OutputError::Model(e.to_string()))?;
            Some(Strata {
                name: AxisName::Edge,
                width,
                labels: Some(Labels::Edges {
                    map: Arc::new(map.clone()),
                    rows: rows.clone(),
                }),
            })
        }
        SaveAxis::Prop(p) => Some(Strata {
            name: AxisName::Prop(p.name_arc().clone()),
            width,
            // summer4 wraps grouped captures and saved expressions with `over` as
            // `PropertyData(PropertyMap.from_property(prop), ..)` (`results/eval.py`).
            labels: Some(Labels::Map(Arc::new(PropertyMap::from_property(p)))),
        }),
    };
    Ok(OutMeta {
        times: TimeAxis::new(ts.clone()),
        timed: true,
        strata,
    })
}

impl Output {
    /// The output of one raw save: times are the save's own, the strata axis follows the save's
    /// [`SaveAxis`] (see [`save_meta`]). Rows the solver never reached stay `+inf`.
    pub fn from_raw(save: &RawSave, model: &CompiledModel) -> Result<Output> {
        let meta = save_meta(&save.ts, save.width, &save.axis, model)?;
        Output::new(meta, save.values.clone())
    }
}
