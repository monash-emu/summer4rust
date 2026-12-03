//! Typed expressions `Expr<S>` over the stage markers (decision 0001), operators, leaves and the
//! time-varying constructors of `summer4/timevarying.py`.

use std::fmt;
use std::marker::PhantomData;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::Arc;

use summer4_taxonomy::{Property, Selector};

use crate::error::ExprError;
use crate::foi::ForceOfInfection;
use crate::node::{FlowReduce, InterpKind, NdArray, Node, NodeRef, py_float_repr};
use crate::ops::{BinaryOp, UnaryOp};
use crate::param::ParamPath;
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
    fn from(e: Expr<Step>) -> Self {
        e.up()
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
