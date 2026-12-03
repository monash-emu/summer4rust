//! Force-of-infection and mixing-matrix data (spec §2.9). Data only: lowering lives in
//! `summer4-model`. Constructors validate with summer4's messages
//! (`infection.py:226-262`, `mixing.py:42-74`).

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use summer4_taxonomy::{Property, Selector};

use crate::error::ExprError;
use crate::node::{NdArray, NodeRef};
use crate::registry::FnRef;

/// Shape of the force of infection.
#[derive(Clone, Debug)]
pub enum FoiKind {
    /// Divide by the per-group denominator.
    Frequency,
    /// No division.
    Density,
    /// `infectious / denominator ** exponent` (needs `exponent`).
    Generalised,
    /// A registered elementwise function `(I_g, N_g) -> shedding_g` (no Python, decision 0003).
    Custom(FnRef),
}

impl PartialEq for FoiKind {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (FoiKind::Frequency, FoiKind::Frequency)
            | (FoiKind::Density, FoiKind::Density)
            | (FoiKind::Generalised, FoiKind::Generalised) => true,
            (FoiKind::Custom(a), FoiKind::Custom(b)) => a.name() == b.name(),
            _ => false,
        }
    }
}
impl Eq for FoiKind {}
impl Hash for FoiKind {
    fn hash<H: Hasher>(&self, h: &mut H) {
        std::mem::discriminant(self).hash(h);
        if let FoiKind::Custom(f) = self {
            f.name().hash(h);
        }
    }
}

impl FoiKind {
    /// Python `repr` of the equivalent `FOIKind` member (for error messages).
    pub fn py_repr(&self) -> String {
        match self {
            FoiKind::Frequency => "<FOIKind.FREQUENCY: 'frequency'>".into(),
            FoiKind::Density => "<FOIKind.DENSITY: 'density'>".into(),
            FoiKind::Generalised => "<FOIKind.GENERALISED: 'generalised'>".into(),
            FoiKind::Custom(f) => format!("<custom {}>", f.name()),
        }
    }
}

/// How the infectious pool is rescaled after weighting.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum InfectiousnessNormalize {
    /// Divide by the population-weighted mean weight.
    Population,
    /// Divide by the mean weight.
    Mean,
}

/// Row normalisation of a mixing matrix.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MixingNormalize {
    /// Rows sum to one.
    Rows,
    /// Used as given.
    None,
}

/// Where a mixing matrix comes from.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum MixingSource {
    /// A literal `(K, K)` matrix, already row-normalised when `normalize` is `Rows`.
    Static(Arc<NdArray>),
    /// An expression (usually a `Param`, or a `Lookup` of a table).
    Expr(NodeRef),
}

/// A contact (mixing) matrix between the traits of one property.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct MixingMatrix {
    /// The property mixed over.
    pub prop: Property,
    /// The matrix.
    pub matrix: MixingSource,
    /// Normalisation.
    pub normalize: MixingNormalize,
    /// Checked host-side by `CompiledModel::check_reciprocity` (break N10).
    pub check_reciprocal: bool,
}

impl MixingMatrix {
    /// A literal matrix, row-normalised now when `normalize` is `Rows`.
    ///
    /// `matrix` must have shape `(K, K)` for `prop`'s `K` traits, and no zero row under `Rows`.
    pub fn from_array(
        prop: Property,
        matrix: NdArray,
        normalize: MixingNormalize,
        check_reciprocal: bool,
    ) -> Result<Self, ExprError> {
        let n = prop.n_traits();
        if matrix.shape.len() != 2 || matrix.shape[0] != n || matrix.shape[1] != n {
            return Err(ExprError::MixingShape {
                prop: prop.name().to_string(),
                n,
                got: matrix.shape.to_vec(),
            });
        }
        let mut arr = matrix;
        if normalize == MixingNormalize::Rows {
            let mut data = arr.data.to_vec();
            for row in data.chunks_mut(n) {
                let s: f64 = row.iter().sum();
                if s == 0.0 {
                    return Err(ExprError::MixingZeroRow {
                        prop: prop.name().to_string(),
                    });
                }
                for x in row {
                    *x /= s;
                }
            }
            arr.data = data.into_boxed_slice();
        }
        Ok(MixingMatrix {
            prop,
            matrix: MixingSource::Static(Arc::new(arr)),
            normalize,
            check_reciprocal,
        })
    }

    /// A matrix given by an expression (kept in the parameters: no recompile to swap it).
    pub fn from_expr(
        prop: Property,
        matrix: NodeRef,
        normalize: MixingNormalize,
        check_reciprocal: bool,
    ) -> Self {
        MixingMatrix {
            prop,
            matrix: MixingSource::Expr(matrix),
            normalize,
            check_reciprocal,
        }
    }
}

/// A force of infection, usable directly as a flow rate (node `Foi`).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ForceOfInfection {
    /// Capture name.
    pub name: Arc<str>,
    /// Infectious compartments (keep polarity: true and unknown rows, break N5).
    pub infectious: Selector,
    /// Group by this property; `None` is homogeneous mixing.
    pub group_by: Option<Property>,
    /// Mixing between groups (needs `group_by`).
    pub mixing: Option<MixingMatrix>,
    /// Shape.
    pub kind: FoiKind,
    /// Contact rate expression.
    pub contact_rate: NodeRef,
    /// Denominator compartments (default: everyone).
    pub denominator: Option<Selector>,
    /// Per-compartment infectiousness weights `(selector, weight)`, applied multiplicatively.
    pub infectiousness: Vec<(Selector, NodeRef)>,
    /// Rescaling of the weighted pool.
    pub normalize: Option<InfectiousnessNormalize>,
    /// Exponent (generalised kind only).
    pub exponent: Option<NodeRef>,
}

impl ForceOfInfection {
    /// A force of infection with defaults: no grouping, mixing, denominator, weights,
    /// normalisation or exponent. Fill the `pub` fields, then call [`ForceOfInfection::validate`]
    /// (the `foi` expression constructor does).
    pub fn new(
        name: impl Into<Arc<str>>,
        infectious: Selector,
        kind: FoiKind,
        contact_rate: NodeRef,
    ) -> Self {
        ForceOfInfection {
            name: name.into(),
            infectious,
            group_by: None,
            mixing: None,
            kind,
            contact_rate,
            denominator: None,
            infectiousness: Vec::new(),
            normalize: None,
            exponent: None,
        }
    }

    /// Validate as `ForceOfInfection.__init__` does, with its messages and order.
    pub fn validate(&self) -> Result<(), ExprError> {
        match (&self.kind, &self.exponent) {
            (FoiKind::Generalised, None) => return Err(ExprError::FoiNeedsExponent),
            (FoiKind::Generalised, Some(_)) | (_, None) => {}
            (k, Some(_)) => {
                return Err(ExprError::FoiExponentNotAllowed { kind: k.py_repr() });
            }
        }
        match (&self.mixing, &self.group_by) {
            (Some(_), None) => Err(ExprError::FoiMixingNeedsGroupBy),
            (Some(m), Some(g)) if m.prop.name() != g.name() => Err(ExprError::FoiMixingProperty {
                mixing: m.prop.name().to_string(),
                group_by: g.name().to_string(),
            }),
            _ => Ok(()),
        }
    }
}
