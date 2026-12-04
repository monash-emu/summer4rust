//! Value kinds (break B5): what shape of value a node evaluates to, inferred bottom-up.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use smallvec::SmallVec;
use summer4_taxonomy::{Property, PropertyMap};

use crate::error::ExprError;
use crate::node::{FlowReduce, Node};
use crate::param::ParamLayout;

/// One named field of a record-valued call.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FieldSpec {
    /// Field name (`""` for the single field of a collapsed record).
    pub name: Arc<str>,
    /// Its kind.
    pub kind: Kind,
}

/// The kind of a value.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Kind {
    /// One number.
    Scalar,
    /// One value per trait of one property (dense, `K`).
    Grouped(Property),
    /// One value per compartment, in property-map row order.
    PerCompartment,
    /// One value per edge of the named flow.
    PerEdge(Arc<str>),
    /// An array of this shape; `[]` and `[1]` normalise to `Scalar` (see [`Kind::array`]).
    Array(SmallVec<[usize; 3]>),
    /// A record-valued call; only `Field` may consume it.
    Record(Arc<[FieldSpec]>),
}

impl Kind {
    /// An array kind, normalising shapes `[]` and `[1]` to [`Kind::Scalar`].
    pub fn array(shape: &[usize]) -> Kind {
        match shape {
            [] | [1] => Kind::Scalar,
            s => Kind::Array(s.iter().copied().collect()),
        }
    }
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Kind::Scalar => write!(f, "Scalar"),
            Kind::Grouped(p) => write!(f, "Grouped({})", p.name()),
            Kind::PerCompartment => write!(f, "PerCompartment"),
            Kind::PerEdge(n) => write!(f, "PerEdge({n})"),
            Kind::Array(s) => write!(f, "Array{}", crate::error::shape_repr(s)),
            Kind::Record(_) => write!(f, "Record"),
        }
    }
}

/// What kind inference needs to know about a flow.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FlowInfo {
    /// Number of edges.
    pub n_edges: usize,
}

/// Context for [`infer`].
pub struct KindCtx<'a> {
    /// The compartment map.
    pub pmap: &'a PropertyMap,
    /// The parameter layout (array parameter shapes).
    pub params: &'a ParamLayout,
    /// Flow lookup by name.
    pub flows: &'a dyn Fn(&str) -> Option<FlowInfo>,
}

/// Memo for [`infer`], keyed by node address.
pub type KindMemo = HashMap<*const Node, Kind>;

/// Broadcast two kinds (spec §2.5). Symmetric except for the operand order in error messages.
pub fn bcast(a: &Kind, b: &Kind, cx: &KindCtx) -> Result<Kind, ExprError> {
    use Kind::*;
    if matches!(a, Record(_)) || matches!(b, Record(_)) {
        return Err(ExprError::RecordKind);
    }
    let n = cx.pmap.size();
    let one_axis = |s: &SmallVec<[usize; 3]>, len: usize| s.len() == 1 && s[0] == len;
    match (a, b) {
        (Scalar, x) | (x, Scalar) => Ok(x.clone()),
        (Grouped(p), Grouped(q)) => {
            if p == q {
                Ok(Grouped(p.clone()))
            } else {
                Err(ExprError::GroupingsDiffer {
                    a: p.name().into(),
                    b: q.name().into(),
                })
            }
        }
        (Grouped(p), Array(s)) | (Array(s), Grouped(p)) if one_axis(s, p.n_traits()) => {
            Ok(Grouped(p.clone()))
        }
        (PerCompartment, PerCompartment) => Ok(PerCompartment),
        (PerCompartment, Array(s)) | (Array(s), PerCompartment) if one_axis(s, n) => {
            Ok(PerCompartment)
        }
        (PerEdge(f), PerEdge(g)) if f == g => Ok(PerEdge(f.clone())),
        (Array(s), Array(t)) if s == t => Ok(Array(s.clone())),
        _ => Err(ExprError::IncompatibleKinds {
            a: a.to_string(),
            b: b.to_string(),
        }),
    }
}

fn flow_info(cx: &KindCtx, name: &str) -> Result<FlowInfo, ExprError> {
    (cx.flows)(name).ok_or_else(|| ExprError::UnknownFlow { name: name.into() })
}

/// Check the knots of a Hermite node: scalar breakpoints, `values` of kind `Array([n])` or
/// `Array([n, K])` with `n = breakpoints.len()`, and (when given) `derivs` of kind
/// `Array([order, n])` / `Array([order, n, K])`. Returns `(n, K)`.
fn hermite_knots(
    breakpoints: &[crate::node::NodeRef],
    values: &Node,
    derivs: Option<(&crate::node::NodeRef, u8)>,
    cx: &KindCtx,
    memo: &mut KindMemo,
) -> Result<(usize, Option<usize>), ExprError> {
    for b in breakpoints {
        let k = infer(b, cx, memo)?;
        if k != Kind::Scalar {
            return Err(ExprError::InterpBreakpointKinds {
                kind: k.to_string(),
            });
        }
    }
    let n = breakpoints.len();
    let bad = |what: &str, got: &Kind| ExprError::HermiteKinds {
        detail: format!("{what} must have shape (n,) or (n, K) with n = {n}, got {got}"),
    };
    let vk = infer(values, cx, memo)?;
    let k = match &vk {
        Kind::Array(s) if s.len() == 1 && s[0] == n => None,
        Kind::Array(s) if s.len() == 2 && s[0] == n => Some(s[1]),
        other => return Err(bad("values", other)),
    };
    if let Some((d, order)) = derivs {
        let dk = infer(d, cx, memo)?;
        let mut want: Vec<usize> = vec![order as usize, n];
        want.extend(k);
        if dk != Kind::Array(want.iter().copied().collect()) {
            return Err(ExprError::HermiteKinds {
                detail: format!(
                    "derivs must have shape {}, got {dk}",
                    crate::error::shape_repr(&want)
                ),
            });
        }
    }
    Ok((n, k))
}

/// Infer the kind of `node` (spec §2.5 table), memoised by node address.
pub fn infer(node: &Node, cx: &KindCtx, memo: &mut KindMemo) -> Result<Kind, ExprError> {
    let key = node as *const Node;
    if let Some(k) = memo.get(&key) {
        return Ok(k.clone());
    }
    let k = infer_uncached(node, cx, memo)?;
    memo.insert(key, k.clone());
    Ok(k)
}

fn infer_uncached(node: &Node, cx: &KindCtx, memo: &mut KindMemo) -> Result<Kind, ExprError> {
    use Node::*;
    Ok(match node {
        Const(_) | Time => Kind::Scalar,
        ArrayConst(a) => Kind::array(&a.shape),
        Param(p) => Kind::array(&cx.params.get(p)?.shape),
        State => Kind::PerCompartment,
        FlowRef { flow, reduce } => {
            flow_info(cx, flow)?;
            match reduce {
                FlowReduce::Identity => Kind::PerEdge(flow.clone()),
                FlowReduce::Sum => Kind::Scalar,
                FlowReduce::SumBy(p) => Kind::Grouped(cx.pmap.get_property(p)?.clone()),
            }
        }
        Reduce { group_by, .. } => match group_by {
            None => Kind::Scalar,
            Some(p) => Kind::Grouped(cx.pmap.get_property(p)?.clone()),
        },
        TableInterp { over, arg, .. } => {
            infer(arg, cx, memo)?;
            Kind::Grouped(over.clone())
        }
        Foi(f) => match &f.group_by {
            None => Kind::Scalar,
            Some(p) => Kind::Grouped(p.clone()),
        },
        Capture { name, inner } => {
            let k = infer(inner, cx, memo)?;
            if matches!(k, Kind::Grouped(_)) {
                k
            } else {
                return Err(ExprError::CaptureNotGrouped {
                    name: name.to_string(),
                    got: "Array".into(),
                });
            }
        }
        Unary { arg, .. } => {
            let k = infer(arg, cx, memo)?;
            if matches!(k, Kind::Record(_)) {
                return Err(ExprError::RecordKind);
            }
            k
        }
        Binary { lhs, rhs, .. } => {
            let a = infer(lhs, cx, memo)?;
            let b = infer(rhs, cx, memo)?;
            bcast(&a, &b, cx)?
        }
        Where { cond, then, else_ } => {
            // The condition's leaves broadcast with both branches (decision 0004).
            let mut leaves = Vec::new();
            cond.leaves(&mut leaves);
            let mut acc = infer(then, cx, memo)?;
            acc = bcast(&acc, &infer(else_, cx, memo)?, cx)?;
            for l in leaves {
                acc = bcast(&acc, &infer(l, cx, memo)?, cx)?;
            }
            acc
        }
        GaussianPulse {
            arg,
            centre,
            width,
            height,
        } => {
            let mut acc = infer(arg, cx, memo)?;
            for c in [centre, width, height] {
                acc = bcast(&acc, &infer(c, cx, memo)?, cx)?;
            }
            acc
        }
        Lookup { table, index, .. } => {
            let t = infer(table, cx, memo)?;
            let i = infer(index, cx, memo)?;
            if i != Kind::Scalar {
                return Err(ExprError::LookupIndexNotScalar {
                    kind: i.to_string(),
                });
            }
            match t {
                Kind::Array(s) if !s.is_empty() => Kind::array(&s[1..]),
                other => {
                    return Err(ExprError::LookupTableKind {
                        kind: other.to_string(),
                    });
                }
            }
        }
        Interp {
            breakpoints,
            values,
            arg,
            ..
        } => {
            for b in breakpoints.iter().chain(std::iter::once(arg)) {
                let k = infer(b, cx, memo)?;
                if k != Kind::Scalar {
                    return Err(ExprError::InterpBreakpointKinds {
                        kind: k.to_string(),
                    });
                }
            }
            let kinds = values
                .iter()
                .map(|v| infer(v, cx, memo))
                .collect::<Result<Vec<_>, _>>()?;
            let first = kinds.first().cloned().unwrap_or(Kind::Scalar);
            let ok = match &first {
                Kind::Scalar => true,
                Kind::Array(s) => s.len() == 1,
                _ => false,
            };
            if ok && kinds.iter().all(|k| *k == first) {
                first
            } else {
                let names: Vec<String> = kinds.iter().map(ToString::to_string).collect();
                return Err(ExprError::InterpValueKinds {
                    kinds: names.join(", "),
                });
            }
        }
        Stack(parts) => {
            let kinds = parts
                .iter()
                .map(|p| infer(p, cx, memo))
                .collect::<Result<Vec<_>, _>>()?;
            let first = kinds.first().cloned().unwrap_or(Kind::Scalar);
            let width = match &first {
                Kind::Scalar => None,
                Kind::Array(s) if s.len() == 1 => Some(s[0]),
                _ => None,
            };
            let uniform = kinds.iter().all(|k| *k == first)
                && matches!(&first, Kind::Scalar | Kind::Array(_))
                && (matches!(&first, Kind::Scalar) || width.is_some());
            if !uniform {
                let names: Vec<String> = kinds.iter().map(ToString::to_string).collect();
                return Err(ExprError::HermiteKinds {
                    detail: format!(
                        "stacked values must be all scalars or all one-axis arrays of one length, got {}",
                        names.join(", ")
                    ),
                });
            }
            match width {
                None => Kind::array(&[kinds.len()]),
                Some(k) => Kind::array(&[kinds.len(), k]),
            }
        }
        KnotDerivs {
            order,
            breakpoints,
            values,
            ..
        } => {
            let (n, k) = hermite_knots(breakpoints, values, None, cx, memo)?;
            let mut shape: Vec<usize> = vec![*order as usize, n];
            shape.extend(k);
            Kind::Array(shape.into_iter().collect())
        }
        HermiteInterp {
            order,
            arg,
            breakpoints,
            values,
            derivs,
            over,
        } => {
            let ak = infer(arg, cx, memo)?;
            if ak != Kind::Scalar {
                return Err(ExprError::InterpBreakpointKinds {
                    kind: ak.to_string(),
                });
            }
            let want = (*order > 0).then_some(derivs);
            let (_, k) = hermite_knots(breakpoints, values, want.map(|d| (d, *order)), cx, memo)?;
            match (k, over) {
                (None, None) => Kind::Scalar,
                (Some(k), None) => Kind::array(&[k]),
                (Some(k), Some(p)) if k == p.n_traits() => Kind::Grouped(p.clone()),
                (k, Some(p)) => {
                    return Err(ExprError::HermiteKinds {
                        detail: format!(
                            "values have {} columns but property {} has {} traits",
                            k.unwrap_or(1),
                            p.name(),
                            p.n_traits()
                        ),
                    });
                }
            }
        }
        Call { f, args } => {
            let kinds = args
                .iter()
                .map(|a| infer(a, cx, memo))
                .collect::<Result<Vec<_>, _>>()?;
            f.out_kind(&kinds)?
        }
        Field { arg, name } => match infer(arg, cx, memo)? {
            Kind::Record(fields) => fields
                .iter()
                .find(|f| *f.name == **name)
                .map(|f| f.kind.clone())
                .ok_or_else(|| ExprError::UnknownField {
                    name: name.to_string(),
                })?,
            other => {
                return Err(ExprError::FieldOnNonRecord {
                    name: name.to_string(),
                    kind: other.to_string(),
                });
            }
        },
        Item { arg, index } => match infer(arg, cx, memo)? {
            Kind::Array(shape) if *index < shape[0] => Kind::array(&shape[1..]),
            Kind::Array(shape) => {
                return Err(ExprError::ItemIndex {
                    index: *index,
                    len: shape[0],
                });
            }
            other => {
                return Err(ExprError::ItemOnNonArray {
                    kind: other.to_string(),
                });
            }
        },
        Saved(_) => return Err(ExprError::PostKind { node: "Saved" }),
        OutputRef(_) => return Err(ExprError::PostKind { node: "OutputRef" }),
        PostOp { .. } => return Err(ExprError::PostKind { node: "PostOp" }),
    })
}
