//! [`Output::from_raw`]: a saved quantity of a run as an [`Output`] with its axes (spec §6.3,
//! "meta from `Output::from_raw` metadata").

use std::sync::Arc;

use summer4_model::{CompiledModel, RawSave, SaveAxis};

use crate::axes::{AxisName, Labels, Strata, TimeAxis};
use crate::error::{OutputError, Result};
use crate::output::{OutMeta, Output};

impl Output {
    /// The output of one raw save: times are the save's own, the strata axis follows the save's
    /// [`SaveAxis`] (compartments, edges of a flow, a group-by, a property or none).
    ///
    /// `model` is the model the save was planned on (its edge maps label `Edges` axes). Rows the
    /// solver never reached stay `+inf`.
    pub fn from_raw(save: &RawSave, model: &CompiledModel) -> Result<Output> {
        let strata = match &save.axis {
            SaveAxis::Scalar => None,
            SaveAxis::Compartments(pm) => Some(Strata {
                name: AxisName::Compartment,
                width: save.width,
                labels: Some(Labels::Map(pm.clone())),
            }),
            SaveAxis::Group(pm) => Some(Strata {
                name: AxisName::Group,
                width: save.width,
                labels: Some(Labels::Map(pm.clone())),
            }),
            SaveAxis::Edges { flow, rows } => {
                let map = model
                    .edges(flow)
                    .map_err(|e| OutputError::Model(e.to_string()))?;
                Some(Strata {
                    name: AxisName::Edge,
                    width: save.width,
                    labels: Some(Labels::Edges {
                        map: Arc::new(map.clone()),
                        rows: rows.clone(),
                    }),
                })
            }
            SaveAxis::Prop(p) => Some(Strata {
                name: AxisName::Prop(p.name_arc().clone()),
                width: save.width,
                labels: None,
            }),
        };
        let meta = OutMeta {
            times: TimeAxis::new(save.ts.clone()),
            timed: true,
            strata,
        };
        Output::new(meta, save.values.clone())
    }
}
