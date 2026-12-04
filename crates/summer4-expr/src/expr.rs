//! Typed expressions `Expr<S>` over the stage markers (decision 0001), operators, leaves and the
//! time-varying constructors of `summer4/timevarying.py`.

use std::fmt;
use std::marker::PhantomData;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::Arc;

use summer4_taxonomy::{EdgeSelector, Property, Selector, Side};

use crate::error::ExprError;
use crate::foi::ForceOfInfection;
use crate::node::{F64Bits, FlowReduce, InterpKind, NdArray, Node, NodeRef, py_float_repr};
use crate::ops::{BinaryOp, UnaryOp};
use crate::param::ParamPath;
use crate::post::{IntegrateRule, OutputSelector, PostOpKind, PropName, Quantity, RollingHow};
use crate::stage::{AtMost, Join, Post, Run, Stage, StageKind, Step, stage};

/// A rate expression whose stage `S` is checked by the compiler.
///
/// `time()` cannot be used as a run-stage value:
///
/// ```compile_fail
/// use summer4_expr::{Expr, Run, time};
/// let _x: Expr<Run> = time();
/// ```
#[derive(Clone)]
pub struct Expr<S: Stage> {
    node: NodeRef,
    _s: PhantomData<S>,
}

impl<S: Stage> fmt::Debug for Expr<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Expr<{:?}>({})", S::KIND, self.node.py_repr())
    }
}

impl<S: Stage> Expr<S> {
    pub(crate) fn from_parts(node: Node) -> Self {
        Self::from_parts_ref(Arc::new(node))
    }

    pub(crate) fn from_parts_ref(node: NodeRef) -> Self {
        Expr {
            node,
            _s: PhantomData,
        }
    }

    /// The untyped tree.
    pub fn node(&self) -> &NodeRef {
        &self.node
    }

    /// Consume into the untyped tree.
    pub fn into_node(self) -> NodeRef {
        self.node
    }

    /// Raise the stage (`Run` to `Step`, and so on).
    pub fn up<T: Stage>(self) -> Expr<T>
    where
        S: AtMost<T>,
    {
        Expr::from_parts_ref(self.node)
    }

    /// Wrap an untyped node, checking at run time that its stage is at most `S`.
    pub fn from_node(node: NodeRef) -> Result<Expr<S>, ExprError> {
        let found = stage(&node);
        if found > S::KIND {
            return Err(ExprError::StageMismatch {
                found,
                wanted: S::KIND,
            });
        }
        Ok(Expr::from_parts_ref(node))
    }

    fn unary(&self, op: UnaryOp) -> Expr<S> {
        Expr::from_parts(Node::Unary {
            op,
            arg: self.node.clone(),
        })
    }

    /// Element `index` of this array along its first axis (summer4's `Item(expr, index)`).
    /// An out-of-range index or a non-array value is reported when the kind is inferred.
    pub fn item(&self, index: usize) -> Expr<S> {
        Expr::from_parts(Node::Item {
            arg: self.node.clone(),
            index,
        })
    }

    /// `exp(x)`.
    pub fn exp(&self) -> Expr<S> {
        self.unary(UnaryOp::Exp)
    }
    /// Natural log.
    pub fn ln(&self) -> Expr<S> {
        self.unary(UnaryOp::Log)
    }
    /// `|x|`.
    pub fn abs(&self) -> Expr<S> {
        self.unary(UnaryOp::Abs)
    }
    /// `tanh(x)`.
    pub fn tanh(&self) -> Expr<S> {
        self.unary(UnaryOp::Tanh)
    }
    /// Square root.
    pub fn sqrt(&self) -> Expr<S> {
        self.unary(UnaryOp::Sqrt)
    }
    /// Round toward minus infinity (derivative zero).
    pub fn floor(&self) -> Expr<S> {
        self.unary(UnaryOp::Floor)
    }
    /// `sin(x)`.
    pub fn sin(&self) -> Expr<S> {
        self.unary(UnaryOp::Sin)
    }
    /// `cos(x)`.
    pub fn cos(&self) -> Expr<S> {
        self.unary(UnaryOp::Cos)
    }

    fn binary<E: Operand>(&self, op: BinaryOp, e: E) -> Expr<<S as Join<E::Stage>>::Out>
    where
        S: Join<E::Stage>,
    {
        Expr::from_parts(Node::Binary {
            op,
            lhs: self.node.clone(),
            rhs: e.into_node(),
        })
    }

    /// `self ** e`.
    pub fn powf<E: Operand>(&self, e: E) -> Expr<<S as Join<E::Stage>>::Out>
    where
        S: Join<E::Stage>,
    {
        self.binary(BinaryOp::Pow, e)
    }
    /// Pointwise maximum.
    pub fn max<E: Operand>(&self, e: E) -> Expr<<S as Join<E::Stage>>::Out>
    where
        S: Join<E::Stage>,
    {
        self.binary(BinaryOp::Maximum, e)
    }
    /// Pointwise minimum.
    pub fn min<E: Operand>(&self, e: E) -> Expr<<S as Join<E::Stage>>::Out>
    where
        S: Join<E::Stage>,
    {
        self.binary(BinaryOp::Minimum, e)
    }

    /// `minimum(maximum(self, lo), hi)`; both bounds `None` is `ClipNoBounds`
    /// (`rates.py:1033`). Pass `None::<f64>` for an omitted bound.
    #[allow(clippy::type_complexity)]
    pub fn clip<L: Operand, H: Operand>(
        &self,
        lo: Option<L>,
        hi: Option<H>,
    ) -> Result<Expr<<<S as Join<L::Stage>>::Out as Join<H::Stage>>::Out>, ExprError>
    where
        S: Join<L::Stage>,
        <S as Join<L::Stage>>::Out: Join<H::Stage>,
    {
        crate::ops::clip(self.clone(), lo, hi)
    }
}

/// Anything usable as an operand of a method or free function: an expression, a reference to
/// one, or an `f64` (a run-stage constant).
pub trait Operand {
    /// The operand's stage.
    type Stage: Stage;
    /// The operand as a tree node.
    fn into_node(self) -> NodeRef;
}

impl<S: Stage> Operand for Expr<S> {
    type Stage = S;
    fn into_node(self) -> NodeRef {
        self.node
    }
}
impl<S: Stage> Operand for &Expr<S> {
    type Stage = S;
    fn into_node(self) -> NodeRef {
        self.node.clone()
    }
}
impl Operand for f64 {
    type Stage = Run;
    fn into_node(self) -> NodeRef {
        Arc::new(Node::Const(self))
    }
}

impl From<Expr<Run>> for Expr<Step> {
    fn from(e: Expr<Run>) -> Self {
        e.up()
    }
}
impl From<Expr<Run>> for Expr<Post> {
    fn from(e: Expr<Run>) -> Self {
        e.up()
    }
}
impl From<Expr<Step>> for Expr<Post> {
    /// A step expression becomes a saved-expression leaf (`Saved(SavedExpr)`), so it is solved
    /// for and saved, then read after the run.
    fn from(e: Expr<Step>) -> Self {
        e.saved()
    }
}
impl From<Quantity> for Expr<Post> {
    fn from(q: Quantity) -> Self {
        Expr::from_parts(Node::Saved(q))
    }
}

impl Expr<Step> {
    /// Save this expression over the run and read it after the solve (a `SavedExpr` leaf).
    pub fn saved(self) -> Expr<Post> {
        Expr::from_parts(Node::Saved(Quantity::SavedExpr {
            expr: self.node,
            over: None,
        }))
    }
}

/// A saved quantity as a post expression (a `Saved` leaf).
pub fn saved(q: Quantity) -> Expr<Post> {
    q.into()
}

/// `Compartments(where=where_)`, ungrouped.
pub fn compartments(where_: Option<Selector>) -> Expr<Post> {
    saved(Quantity::Compartments {
        where_,
        group_by: None,
    })
}

/// `FlowMass(flow)`.
pub fn flow_mass(flow: &str) -> Expr<Post> {
    saved(Quantity::FlowMass {
        flows: [Arc::<str>::from(flow)].into_iter().collect(),
        where_: None,
        group_by: None,
    })
}

/// `outputs.ref(name)`: another output of the set, by name.
///
/// A post-stage expression is not a step expression, so it cannot be a flow rate or an
/// adjustment value (decision 0001):
///
/// ```compile_fail
/// use summer4_expr::{Expr, Step, output_ref};
/// let _rate: Expr<Step> = output_ref("x").into();
/// ```
///
/// ```compile_fail
/// use summer4_expr::{Expr, Step, output_ref};
/// fn flow_rate(_: impl Into<Expr<Step>>) {}
/// flow_rate(output_ref("x"));
/// ```
///
/// Mixing stages joins to `Post`; a step operand is saved, a run operand is a closed root:
///
/// ```
/// use summer4_expr::{Expr, Post, output_ref, param, time};
/// let e: Expr<Post> = output_ref("x") * param("beta") + time();
/// assert!(e.coerce().is_ok());
/// ```
pub fn output_ref(name: &str) -> Expr<Post> {
    Expr::from_parts(Node::OutputRef(Arc::from(name)))
}

/// Rewrite `node` so every maximal non-post subtree below a post node is a leaf: a `Step`
/// subtree becomes `Saved(SavedExpr)`, a `Run` subtree stays (a closed root of the post tape).
fn coerce_node(node: &NodeRef) -> Result<NodeRef, ExprError> {
    match stage(node) {
        StageKind::Run => Ok(node.clone()),
        StageKind::Step => Ok(Arc::new(Node::Saved(Quantity::SavedExpr {
            expr: node.clone(),
            over: None,
        }))),
        StageKind::Post => Ok(match &**node {
            Node::Saved(_) | Node::OutputRef(_) => node.clone(),
            Node::Unary { op, arg } => Arc::new(Node::Unary {
                op: *op,
                arg: coerce_node(arg)?,
            }),
            Node::Binary { op, lhs, rhs } => Arc::new(Node::Binary {
                op: *op,
                lhs: coerce_node(lhs)?,
                rhs: coerce_node(rhs)?,
            }),
            Node::PostOp { op, arg } => Arc::new(Node::PostOp {
                op: op.clone(),
                arg: coerce_node(arg)?,
            }),
            other => {
                let r = other.py_repr();
                let name = r.split('(').next().unwrap_or("this node").to_string();
                return Err(ExprError::PostUnsupported { node: name });
            }
        }),
    }
}

impl Expr<Post> {
    fn post_op(&self, op: PostOpKind) -> Expr<Post> {
        Expr::from_parts(Node::PostOp {
            op,
            arg: self.node.clone(),
        })
    }

    /// Rewrite maximal non-post subtrees as the post tape expects (spec §6.3): an `Expr<Step>`
    /// operand becomes a saved-expression leaf; an `Expr<Run>` operand stays and is a closed
    /// root. Idempotent. Fails for a post node that is neither arithmetic, a unary function nor
    /// a post op (an interpolation of an output, say).
    pub fn coerce(&self) -> Result<Expr<Post>, ExprError> {
        Ok(Expr::from_parts_ref(coerce_node(&self.node)?))
    }

    /// True when the tree has a saved leaf, an output reference or a post op (it denotes an
    /// output, not a bare constant or run-stage value).
    pub fn is_output(&self) -> bool {
        stage(&self.node) == StageKind::Post
    }

    /// Saved-quantity leaves in pre-order (`children()` order), with repeats.
    pub fn leaves(&self) -> Vec<Quantity> {
        let mut out = Vec::new();
        walk(&self.node, &mut |n| {
            if let Node::Saved(q) = n {
                out.push(q.clone());
            }
        });
        out
    }

    /// Names of the outputs this expression refers to, in walk order, with repeats.
    pub fn refs(&self) -> Vec<Arc<str>> {
        let mut out = Vec::new();
        walk(&self.node, &mut |n| {
            if let Node::OutputRef(r) = n {
                out.push(r.clone());
            }
        });
        out
    }

    /// `select(sel)` on compartments (or group or property traits).
    pub fn select(&self, sel: Selector) -> Expr<Post> {
        self.post_op(PostOpKind::Select(OutputSelector::Compartments(sel)))
    }

    /// `select(sel)` on edges.
    pub fn select_edges(&self, sel: EdgeSelector) -> Expr<Post> {
        self.post_op(PostOpKind::Select(OutputSelector::Edges(sel)))
    }

    /// `select(mask)` with a boolean mask over the strata axis.
    pub fn select_mask(&self, mask: &[bool]) -> Expr<Post> {
        self.post_op(PostOpKind::Select(OutputSelector::Mask(mask.into())))
    }

    /// `sum_by(*props)`; with no properties, the total.
    pub fn sum_by<P: PropName>(&self, props: &[P]) -> Expr<Post> {
        if props.is_empty() {
            return self.total();
        }
        self.post_op(PostOpKind::SumBy {
            props: props.iter().map(|p| p.prop_name()).collect(),
            side: None,
        })
    }

    /// `sum_by(*props, side=side)`.
    pub fn sum_by_side<P: PropName>(&self, props: &[P], side: Side) -> Expr<Post> {
        self.post_op(PostOpKind::SumBy {
            props: props.iter().map(|p| p.prop_name()).collect(),
            side: Some(side),
        })
    }

    /// `sum_by()`: sum over the strata axis.
    pub fn total(&self) -> Expr<Post> {
        self.post_op(PostOpKind::Total)
    }

    /// `rolling(window, how, center, min_periods)`.
    pub fn rolling(
        &self,
        window: usize,
        how: RollingHow,
        center: bool,
        min_periods: Option<usize>,
    ) -> Expr<Post> {
        self.post_op(PostOpKind::Rolling {
            window,
            how,
            center,
            min_periods,
        })
    }

    /// `cumsum(start, end)` (model times).
    pub fn cumsum(&self, start: Option<f64>, end: Option<f64>) -> Expr<Post> {
        self.post_op(PostOpKind::CumSum {
            start: start.map(F64Bits),
            end: end.map(F64Bits),
        })
    }

    /// `cumulative_integral(start, end)` (model times).
    pub fn cumulative_integral(&self, start: Option<f64>, end: Option<f64>) -> Expr<Post> {
        self.post_op(PostOpKind::CumulativeIntegral {
            start: start.map(F64Bits),
            end: end.map(F64Bits),
        })
    }

    /// `midpoint()`.
    pub fn midpoint(&self) -> Expr<Post> {
        self.post_op(PostOpKind::Midpoint)
    }

    /// `integrate_intervals(rule)`.
    pub fn integrate_intervals(&self, rule: IntegrateRule) -> Expr<Post> {
        self.post_op(PostOpKind::IntegrateIntervals(rule))
    }

    /// `integrate(rule)`.
    pub fn integrate(&self, rule: IntegrateRule) -> Expr<Post> {
        self.post_op(PostOpKind::Integrate(rule))
    }

    /// `at(t)`.
    pub fn at(&self, t: f64) -> Expr<Post> {
        self.post_op(PostOpKind::At(F64Bits(t)))
    }

    /// `at_times(ts)`.
    pub fn at_times(&self, ts: &[f64]) -> Expr<Post> {
        self.post_op(PostOpKind::AtTimes(
            ts.iter().copied().map(F64Bits).collect(),
        ))
    }
}

impl<S: Stage> Expr<S> {
    /// A pointwise unary function by op.
    pub fn unary_op(&self, op: UnaryOp) -> Expr<S> {
        self.unary(op)
    }
}

fn walk(node: &NodeRef, f: &mut dyn FnMut(&Node)) {
    f(node);
    for c in node.children() {
        walk(c, f);
    }
}
impl<S: Stage> From<f64> for Expr<S> {
    fn from(x: f64) -> Self {
        Expr::from_parts(Node::Const(x))
    }
}

fn bin<S: Stage>(op: BinaryOp, lhs: NodeRef, rhs: NodeRef) -> Expr<S> {
    Expr::from_parts(Node::Binary { op, lhs, rhs })
}

macro_rules! binop {
    ($Tr:ident, $m:ident, $op:expr) => {
        impl<A: Join<B>, B: Stage> $Tr<Expr<B>> for Expr<A> {
            type Output = Expr<<A as Join<B>>::Out>;
            fn $m(self, r: Expr<B>) -> Self::Output {
                bin($op, self.node, r.node)
            }
        }
        impl<'b, A: Join<B>, B: Stage> $Tr<&'b Expr<B>> for Expr<A> {
            type Output = Expr<<A as Join<B>>::Out>;
            fn $m(self, r: &'b Expr<B>) -> Self::Output {
                bin($op, self.node, r.node.clone())
            }
        }
        impl<'a, A: Join<B>, B: Stage> $Tr<Expr<B>> for &'a Expr<A> {
            type Output = Expr<<A as Join<B>>::Out>;
            fn $m(self, r: Expr<B>) -> Self::Output {
                bin($op, self.node.clone(), r.node)
            }
        }
        impl<'a, 'b, A: Join<B>, B: Stage> $Tr<&'b Expr<B>> for &'a Expr<A> {
            type Output = Expr<<A as Join<B>>::Out>;
            fn $m(self, r: &'b Expr<B>) -> Self::Output {
                bin($op, self.node.clone(), r.node.clone())
            }
        }
        impl<S: Stage> $Tr<f64> for Expr<S> {
            type Output = Expr<S>;
            fn $m(self, r: f64) -> Expr<S> {
                bin($op, self.node, Arc::new(Node::Const(r)))
            }
        }
        impl<S: Stage> $Tr<f64> for &Expr<S> {
            type Output = Expr<S>;
            fn $m(self, r: f64) -> Expr<S> {
                bin($op, self.node.clone(), Arc::new(Node::Const(r)))
            }
        }
        impl<S: Stage> $Tr<Expr<S>> for f64 {
            type Output = Expr<S>;
            fn $m(self, r: Expr<S>) -> Expr<S> {
                bin($op, Arc::new(Node::Const(self)), r.node)
            }
        }
        impl<S: Stage> $Tr<&Expr<S>> for f64 {
            type Output = Expr<S>;
            fn $m(self, r: &Expr<S>) -> Expr<S> {
                bin($op, Arc::new(Node::Const(self)), r.node.clone())
            }
        }
    };
}
binop!(Add, add, BinaryOp::Add);
binop!(Sub, sub, BinaryOp::Sub);
binop!(Mul, mul, BinaryOp::Mul);
binop!(Div, div, BinaryOp::Div);

impl<S: Stage> Neg for Expr<S> {
    type Output = Expr<S>;
    fn neg(self) -> Expr<S> {
        self.unary(UnaryOp::Neg)
    }
}
impl<S: Stage> Neg for &Expr<S> {
    type Output = Expr<S>;
    fn neg(self) -> Expr<S> {
        self.unary(UnaryOp::Neg)
    }
}

// ---- leaves

/// A parameter by one-component path (`Param(name)`).
pub fn param(name: &str) -> Expr<Run> {
    Expr::from_parts(Node::Param(ParamPath::from_name(name)))
}

/// A parameter by path (`FieldRef(path)`).
///
/// # Panics
/// If `path` is empty.
pub fn field(path: &[&str]) -> Expr<Run> {
    let p = ParamPath::new(path.iter().copied()).expect("a parameter path needs a component");
    Expr::from_parts(Node::Param(p))
}

/// A literal scalar.
pub fn constant(x: f64) -> Expr<Run> {
    Expr::from_parts(Node::Const(x))
}

/// A literal array.
pub fn array(a: NdArray) -> Expr<Run> {
    Expr::from_parts(Node::ArrayConst(Arc::new(a)))
}

/// The model time.
pub fn time() -> Expr<Step> {
    Expr::from_parts(Node::Time)
}

/// The compartment array.
pub fn state() -> Expr<Step> {
    Expr::from_parts(Node::State)
}

/// The count of compartments matching `where_` (everyone when `None`), a scalar.
pub fn reduce(where_: Option<Selector>) -> Expr<Step> {
    Expr::from_parts(Node::Reduce {
        group_by: None,
        where_,
    })
}

/// Counts of matching compartments, one per trait of `prop`.
pub fn reduce_by(prop: &Property, where_: Option<Selector>) -> Expr<Step> {
    Expr::from_parts(Node::Reduce {
        group_by: Some(prop.name_arc().clone()),
        where_,
    })
}

/// A reference to another flow's contribution.
pub fn flow_ref(flow: &str, reduce: FlowReduce) -> Expr<Step> {
    Expr::from_parts(Node::FlowRef {
        flow: Arc::from(flow),
        reduce,
    })
}

/// Stash a grouped value under `name` (stage `Step`, even when `inner` is `Run`).
pub fn capture<S: Stage>(name: &str, inner: Expr<S>) -> Expr<Step> {
    Expr::from_parts(Node::Capture {
        name: Arc::from(name),
        inner: inner.node,
    })
}

/// A force of infection as a rate; validates as `ForceOfInfection.__init__` does.
pub fn foi(f: ForceOfInfection) -> Result<Expr<Step>, ExprError> {
    f.validate()?;
    Ok(Expr::from_parts(Node::Foi(Arc::new(f))))
}

// ---- time-varying constructors (`timevarying.py`)

/// Breakpoint and value nodes of an interpolation.
type Knots = (Box<[NodeRef]>, Box<[NodeRef]>);

pub(crate) fn check_breakpoints(bps: &[NodeRef]) -> Result<(), ExprError> {
    if bps.is_empty() {
        return Err(ExprError::EmptyBreakpoints);
    }
    let consts: Vec<f64> = bps
        .iter()
        .filter_map(|b| match &**b {
            Node::Const(x) => Some(*x),
            _ => None,
        })
        .collect();
    if consts.len() == bps.len() && consts.windows(2).any(|w| w[0] >= w[1]) {
        return Err(ExprError::BreakpointsNotIncreasing);
    }
    Ok(())
}

fn knots<K: Stage>(breakpoints: Vec<Expr<K>>, values: Vec<Expr<K>>) -> Result<Knots, ExprError> {
    let bps: Box<[NodeRef]> = breakpoints.into_iter().map(|e| e.node).collect();
    check_breakpoints(&bps)?;
    if values.is_empty() {
        return Err(ExprError::EmptyValues);
    }
    let vals: Box<[NodeRef]> = values.into_iter().map(|e| e.node).collect();
    Ok((bps, vals))
}

fn interp<A: Stage + Join<K>, K: Stage>(
    kind: InterpKind,
    arg: Expr<A>,
    bps: Box<[NodeRef]>,
    vals: Box<[NodeRef]>,
    sharpness: f64,
) -> Expr<<A as Join<K>>::Out> {
    Expr::from_parts(Node::Interp {
        kind,
        breakpoints: bps,
        values: vals,
        arg: arg.node,
        sharpness,
    })
}

/// Linear interpolation of `values` at `breakpoints`, clamped outside the knots.
///
/// Errors as `timevarying.linear`: empty or (all-constant) non-increasing breakpoints, empty
/// values, `len(values) != len(breakpoints)`.
pub fn linear<A: Stage + Join<K>, K: Stage>(
    arg: Expr<A>,
    breakpoints: Vec<Expr<K>>,
    values: Vec<Expr<K>>,
) -> Result<Expr<<A as Join<K>>::Out>, ExprError> {
    let (bps, vals) = knots(breakpoints, values)?;
    if vals.len() != bps.len() {
        return Err(ExprError::InterpLengths {
            name: "linear",
            values: vals.len(),
            breakpoints: bps.len(),
        });
    }
    Ok(interp::<A, K>(InterpKind::Linear, arg, bps, vals, 1.0))
}

/// Piecewise sigmoidal blend between neighbouring knots; `sharpness` 1.0 is linear-equivalent.
pub fn sigmoidal<A: Stage + Join<K>, K: Stage>(
    arg: Expr<A>,
    breakpoints: Vec<Expr<K>>,
    values: Vec<Expr<K>>,
    sharpness: f64,
) -> Result<Expr<<A as Join<K>>::Out>, ExprError> {
    let (bps, vals) = knots(breakpoints, values)?;
    if vals.len() != bps.len() {
        return Err(ExprError::InterpLengths {
            name: "sigmoidal",
            values: vals.len(),
            breakpoints: bps.len(),
        });
    }
    if bps.len() < 2 {
        return Err(ExprError::SigmoidalNeedsTwo);
    }
    Ok(interp::<A, K>(
        InterpKind::Sigmoidal,
        arg,
        bps,
        vals,
        sharpness,
    ))
}

/// Right-continuous piecewise-constant function; `len(values) == len(breakpoints) + 1`.
pub fn step<A: Stage + Join<K>, K: Stage>(
    arg: Expr<A>,
    breakpoints: Vec<Expr<K>>,
    values: Vec<Expr<K>>,
) -> Result<Expr<<A as Join<K>>::Out>, ExprError> {
    let (bps, vals) = knots(breakpoints, values)?;
    if vals.len() != bps.len() + 1 {
        return Err(ExprError::StepLengths {
            values: vals.len(),
            breakpoints: bps.len(),
        });
    }
    Ok(interp::<A, K>(InterpKind::Step, arg, bps, vals, 1.0))
}

/// Alias of [`step`] (summer2's `get_piecewise_function`).
pub fn piecewise<A: Stage + Join<K>, K: Stage>(
    arg: Expr<A>,
    breakpoints: Vec<Expr<K>>,
    values: Vec<Expr<K>>,
) -> Result<Expr<<A as Join<K>>::Out>, ExprError> {
    step(arg, breakpoints, values)
}

/// `height * exp(-0.5 * ((arg - centre) / width)^2)`. Infallible.
pub fn gaussian_pulse<A: Stage + Join<K>, K: Stage>(
    arg: Expr<A>,
    centre: Expr<K>,
    width: Expr<K>,
    height: Expr<K>,
) -> Expr<<A as Join<K>>::Out> {
    Expr::from_parts(Node::GaussianPulse {
        arg: arg.node,
        centre: centre.node,
        width: width.node,
        height: height.node,
    })
}

/// Interpolate every column of a `(T, K)` table (`(T + 1, K)` for step) at `arg`; the result is
/// grouped over `over`. Validation and messages as `rates.py:676-706`.
pub fn table_interp<A: Stage>(
    kind: InterpKind,
    times: Vec<f64>,
    values: NdArray,
    over: &Property,
    arg: Expr<A>,
    sharpness: f64,
) -> Result<Expr<A>, ExprError> {
    if times.is_empty() {
        return Err(ExprError::TableNoTimes);
    }
    if values.shape.len() != 2 {
        return Err(ExprError::TableValuesNotMatrix {
            shape: values.shape.to_vec(),
        });
    }
    let (rows, cols) = (values.shape[0], values.shape[1]);
    if cols != over.n_traits() {
        return Err(ExprError::TableColumns {
            cols,
            property: over.name().to_string(),
            traits: over.traits().iter().map(|t| t.to_string()).collect(),
        });
    }
    if kind == InterpKind::Step {
        if rows != times.len() + 1 {
            return Err(ExprError::TableStepRows {
                rows,
                times: times.len(),
            });
        }
    } else {
        if times.len() < 2 {
            return Err(ExprError::TableTwoTimes { kind: kind.name() });
        }
        if rows != times.len() {
            return Err(ExprError::TableRows {
                kind: kind.name(),
                rows,
                times: times.len(),
            });
        }
    }
    if times.windows(2).any(|w| w[1] - w[0] <= 0.0) {
        return Err(ExprError::TableTimesNotIncreasing);
    }
    Ok(Expr::from_parts(Node::TableInterp {
        kind,
        times: times.into(),
        values: Arc::new(values),
        over: over.clone(),
        arg: arg.node,
        sharpness,
    }))
}

/// One row of `table` along its first axis. A literal scalar table is a `TypeError`
/// (`rates.py:740`).
pub fn lookup<T: Stage + Join<I>, I: Stage>(
    table: Expr<T>,
    index: Expr<I>,
    clamp: bool,
) -> Result<Expr<<T as Join<I>>::Out>, ExprError> {
    if let Node::Const(x) = &*table.node {
        return Err(ExprError::LookupScalarTable {
            value: py_float_repr(*x),
        });
    }
    Ok(Expr::from_parts(Node::Lookup {
        table: table.node,
        index: index.node,
        clamp,
    }))
}

/// Runtime stage of an expression.
pub fn stage_of<S: Stage>(e: &Expr<S>) -> StageKind {
    stage(&e.node)
}
