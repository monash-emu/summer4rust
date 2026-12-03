//! Post-stage expressions: what an [`OutputSet`](crate::outputset::OutputSet) stores per name.
//!
//! A [`PostExpr`] is a small immutable tree over saved quantities ([`Quantity`] leaves), other
//! outputs by name, post operations on an [`Output`](crate::Output) (select, sum, rolling, ...)
//! and pointwise algebra. It mirrors summer4's `OutputExpr`. Evaluation is eager: every node
//! calls the matching [`Output`] method, which runs the forward kernel of `crate::kernels`.
//!
//! Deviation from the spec (§6.1): the tree lives here, not in `summer4-expr`'s `Node`, because
//! card O3 may only change this crate. Nothing in the tree depends on that choice: the node and
//! op set are those of the spec's `PostOpKind`, so moving it later is mechanical.

use std::ops::{Add, Div, Mul, Sub};
use std::sync::Arc;

use summer4_expr::post::{IntegrateRule, Quantity, RollingHow};
use summer4_expr::{BinaryOp, UnaryOp};
use summer4_taxonomy::{EdgeSelector, PropRef, Selector, Side};

use crate::error::{OutputError, Result};
use crate::output::Output;

/// A post operation on one output (`PostOpKind` of the spec).
#[derive(Clone, Debug, PartialEq)]
pub enum PostOp {
    /// Keep the compartments (or group / property traits) where the selector is true.
    Select(Selector),
    /// Keep the edges the edge selector picks.
    SelectEdges(EdgeSelector),
    /// Sum over the strata keeping the traits of these properties (empty means total).
    SumBy {
        /// Property names kept.
        props: Vec<Arc<str>>,
        /// Edge side, for flow outputs.
        side: Option<Side>,
    },
    /// Sum over the strata axis.
    Total,
    /// Rolling sum or mean along time.
    Rolling {
        /// Window length.
        window: usize,
        /// Sum or mean.
        how: RollingHow,
        /// Centre the window.
        center: bool,
        /// Minimum observations (NaN below).
        min_periods: Option<usize>,
    },
    /// Running sum along time, optionally windowed by save times.
    CumSum {
        /// First save time kept.
        start: Option<f64>,
        /// Last save time kept.
        end: Option<f64>,
    },
    /// Running trapezoid integral along time.
    CumulativeIntegral {
        /// First save time of the integral.
        start: Option<f64>,
        /// Last save time of the integral.
        end: Option<f64>,
    },
    /// summer2's midpoint convention for flow values.
    Midpoint,
    /// One integral per save interval.
    IntegrateIntervals(IntegrateRule),
    /// The integral over the whole time axis (a time-free output).
    Integrate(IntegrateRule),
    /// Linear interpolation at times.
    AtTimes(Vec<f64>),
    /// The value at the nearest save time (time-free).
    At(f64),
}

impl PostOp {
    /// The method name summer4 uses in its error messages.
    pub fn method(&self) -> &'static str {
        match self {
            PostOp::Select(_) | PostOp::SelectEdges(_) => "select",
            PostOp::SumBy { .. } => "sum_by",
            PostOp::Total => "total",
            PostOp::Rolling { .. } => "rolling",
            PostOp::CumSum { .. } => "cumsum",
            PostOp::CumulativeIntegral { .. } => "cumulative_integral",
            PostOp::Midpoint => "midpoint",
            PostOp::IntegrateIntervals(_) => "integrate_intervals",
            PostOp::Integrate(_) => "integrate",
            PostOp::AtTimes(_) => "at_times",
            PostOp::At(_) => "at",
        }
    }

    /// Apply the operation to an output (the eager semantics).
    pub fn apply(&self, o: &Output) -> Result<Output> {
        match self {
            PostOp::Select(s) => o.select(s),
            PostOp::SelectEdges(s) => o.select_edges(s),
            PostOp::SumBy { props, side } => {
                let refs: Vec<PropRef<'_>> = props.iter().map(|p| PropRef::Name(p)).collect();
                o.sum_by(&refs, *side)
            }
            PostOp::Total => o.total(),
            PostOp::Rolling {
                window,
                how,
                center,
                min_periods,
            } => o.rolling(*window, *how, *center, *min_periods),
            PostOp::CumSum { start, end } => o.cumsum(*start, *end),
            PostOp::CumulativeIntegral { start, end } => o.cumulative_integral(*start, *end),
            PostOp::Midpoint => o.midpoint(),
            PostOp::IntegrateIntervals(r) => o.integrate_intervals(*r),
            PostOp::Integrate(r) => o.integrate(*r),
            PostOp::AtTimes(ts) => o.at_times(ts),
            PostOp::At(t) => o.at(*t),
        }
    }
}

/// One node of a [`PostExpr`].
#[derive(Clone, Debug)]
pub enum PostNode {
    /// A saved quantity of the run (a leaf: it becomes one request of the save plan).
    Saved(Quantity),
    /// Another output of the set, by name.
    Ref(Arc<str>),
    /// A post operation on `arg`.
    Op {
        /// The operation.
        op: PostOp,
        /// Its argument.
        arg: PostExpr,
    },
    /// A pointwise unary function.
    Unary {
        /// The function.
        op: UnaryOp,
        /// Its argument.
        arg: PostExpr,
    },
    /// A pointwise binary operation (an output with an output, or with a number).
    Binary {
        /// The operation.
        op: BinaryOp,
        /// Left operand.
        lhs: PostExpr,
        /// Right operand.
        rhs: PostExpr,
    },
    /// A number.
    Const(f64),
}

/// An immutable, cheaply cloned post-stage expression.
#[derive(Clone, Debug)]
pub struct PostExpr(pub Arc<PostNode>);

/// The value of a sub-expression: an output or a plain number.
#[derive(Clone, Debug)]
pub enum PostValue {
    /// A series, strata or time-free output.
    Out(Output),
    /// A number.
    Num(f64),
}

impl PostValue {
    /// The output, or summer4's error for applying `method` to a number.
    pub fn out(self, method: &str) -> Result<Output> {
        match self {
            PostValue::Out(o) => Ok(o),
            PostValue::Num(_) => Err(OutputError::type_err(format!(
                "{method}() applies to an Output, got ArrayImpl."
            ))),
        }
    }
}

impl PostExpr {
    fn node(n: PostNode) -> PostExpr {
        PostExpr(Arc::new(n))
    }

    /// A saved quantity leaf.
    pub fn saved(q: Quantity) -> PostExpr {
        Self::node(PostNode::Saved(q))
    }

    /// `Compartments(where=where_)`.
    pub fn compartments(where_: Option<Selector>) -> PostExpr {
        Self::saved(Quantity::Compartments {
            where_,
            group_by: None,
        })
    }

    /// `FlowMass(flow)`.
    pub fn flow_mass(flow: &str) -> PostExpr {
        Self::saved(Quantity::FlowMass {
            flows: [Arc::<str>::from(flow)].into_iter().collect(),
            where_: None,
            group_by: None,
        })
    }

    /// `outputs.ref(name)`.
    pub fn output_ref(name: &str) -> PostExpr {
        Self::node(PostNode::Ref(name.into()))
    }

    /// A number.
    pub fn constant(x: f64) -> PostExpr {
        Self::node(PostNode::Const(x))
    }

    fn op(&self, op: PostOp) -> PostExpr {
        Self::node(PostNode::Op {
            op,
            arg: self.clone(),
        })
    }

    /// `select(sel)`.
    pub fn select(&self, sel: Selector) -> PostExpr {
        self.op(PostOp::Select(sel))
    }

    /// `select(sel)` on edges.
    pub fn select_edges(&self, sel: EdgeSelector) -> PostExpr {
        self.op(PostOp::SelectEdges(sel))
    }

    /// `sum_by(*props)`; with no properties, the total.
    pub fn sum_by(&self, props: &[&str]) -> PostExpr {
        if props.is_empty() {
            return self.total();
        }
        self.op(PostOp::SumBy {
            props: props.iter().map(|p| Arc::<str>::from(*p)).collect(),
            side: None,
        })
    }

    /// `sum_by(*props, side=side)`.
    pub fn sum_by_side(&self, props: &[&str], side: Side) -> PostExpr {
        self.op(PostOp::SumBy {
            props: props.iter().map(|p| Arc::<str>::from(*p)).collect(),
            side: Some(side),
        })
    }

    /// `sum_by()`: sum over the strata axis.
    pub fn total(&self) -> PostExpr {
        self.op(PostOp::Total)
    }

    /// `rolling(window, how, center, min_periods)`.
    pub fn rolling(
        &self,
        window: usize,
        how: RollingHow,
        center: bool,
        min_periods: Option<usize>,
    ) -> PostExpr {
        self.op(PostOp::Rolling {
            window,
            how,
            center,
            min_periods,
        })
    }

    /// `cumsum(start, end)`.
    pub fn cumsum(&self, start: Option<f64>, end: Option<f64>) -> PostExpr {
        self.op(PostOp::CumSum { start, end })
    }

    /// `cumulative_integral(start, end)`.
    pub fn cumulative_integral(&self, start: Option<f64>, end: Option<f64>) -> PostExpr {
        self.op(PostOp::CumulativeIntegral { start, end })
    }

    /// `midpoint()`.
    pub fn midpoint(&self) -> PostExpr {
        self.op(PostOp::Midpoint)
    }

    /// `integrate_intervals(rule)`.
    pub fn integrate_intervals(&self, rule: IntegrateRule) -> PostExpr {
        self.op(PostOp::IntegrateIntervals(rule))
    }

    /// `integrate(rule)`.
    pub fn integrate(&self, rule: IntegrateRule) -> PostExpr {
        self.op(PostOp::Integrate(rule))
    }

    /// `at(t)`.
    pub fn at(&self, t: f64) -> PostExpr {
        self.op(PostOp::At(t))
    }

    /// `at_times(ts)`.
    pub fn at_times(&self, ts: &[f64]) -> PostExpr {
        self.op(PostOp::AtTimes(ts.to_vec()))
    }

    /// A pointwise unary function.
    pub fn unary(&self, op: UnaryOp) -> PostExpr {
        Self::node(PostNode::Unary {
            op,
            arg: self.clone(),
        })
    }

    fn binary(op: BinaryOp, lhs: PostExpr, rhs: PostExpr) -> PostExpr {
        Self::node(PostNode::Binary { op, lhs, rhs })
    }

    /// True when the tree has a saved leaf, a ref or a post op (it denotes an output, not a bare
    /// number).
    pub fn is_output(&self) -> bool {
        match &*self.0 {
            PostNode::Saved(_) | PostNode::Ref(_) | PostNode::Op { .. } => true,
            PostNode::Unary { arg, .. } => arg.is_output(),
            PostNode::Binary { lhs, rhs, .. } => lhs.is_output() || rhs.is_output(),
            PostNode::Const(_) => false,
        }
    }

    /// Saved-quantity leaves in pre-order (`children()` order), with repeats.
    pub fn leaves(&self) -> Vec<Quantity> {
        let mut out = Vec::new();
        self.walk(&mut |n| {
            if let PostNode::Saved(q) = n {
                out.push(q.clone());
            }
        });
        out
    }

    /// Names of the outputs this expression refers to, in walk order, with repeats.
    pub fn refs(&self) -> Vec<Arc<str>> {
        let mut out = Vec::new();
        self.walk(&mut |n| {
            if let PostNode::Ref(r) = n {
                out.push(r.clone());
            }
        });
        out
    }

    fn walk(&self, f: &mut dyn FnMut(&PostNode)) {
        f(&self.0);
        match &*self.0 {
            PostNode::Op { arg, .. } | PostNode::Unary { arg, .. } => arg.walk(f),
            PostNode::Binary { lhs, rhs, .. } => {
                lhs.walk(f);
                rhs.walk(f);
            }
            _ => {}
        }
    }

    /// Evaluate with `leaf` giving saved quantities and `refs` other outputs.
    pub fn eval(
        &self,
        leaf: &dyn Fn(&Quantity) -> Result<Output>,
        refs: &dyn Fn(&str) -> Result<Output>,
    ) -> Result<PostValue> {
        Ok(match &*self.0 {
            PostNode::Saved(q) => PostValue::Out(leaf(q)?),
            PostNode::Ref(n) => PostValue::Out(refs(n)?),
            PostNode::Const(x) => PostValue::Num(*x),
            PostNode::Op { op, arg } => {
                let o = arg.eval(leaf, refs)?.out(op.method())?;
                PostValue::Out(op.apply(&o)?)
            }
            PostNode::Unary { op, arg } => match arg.eval(leaf, refs)? {
                PostValue::Out(o) => PostValue::Out(o.unary(*op)),
                PostValue::Num(x) => {
                    let mut out = [0.0];
                    crate::kernels::unary_fwd(*op, &[x], &mut out);
                    PostValue::Num(out[0])
                }
            },
            PostNode::Binary { op, lhs, rhs } => {
                match (lhs.eval(leaf, refs)?, rhs.eval(leaf, refs)?) {
                    (PostValue::Out(a), PostValue::Out(b)) => PostValue::Out(a.binary(*op, &b)?),
                    (PostValue::Out(a), PostValue::Num(c)) => {
                        PostValue::Out(a.binary_array(*op, &[c], false)?)
                    }
                    (PostValue::Num(c), PostValue::Out(b)) => {
                        PostValue::Out(b.binary_array(*op, &[c], true)?)
                    }
                    (PostValue::Num(_), PostValue::Num(_)) => {
                        return Err(OutputError::type_err(
                            "arithmetic on two numbers is not an output expression.",
                        ));
                    }
                }
            }
        })
    }
}

impl From<Quantity> for PostExpr {
    fn from(q: Quantity) -> PostExpr {
        PostExpr::saved(q)
    }
}

macro_rules! post_binop {
    ($tr:ident, $m:ident, $op:expr) => {
        impl $tr<PostExpr> for PostExpr {
            type Output = PostExpr;
            fn $m(self, rhs: PostExpr) -> PostExpr {
                PostExpr::binary($op, self, rhs)
            }
        }
        impl $tr<&PostExpr> for &PostExpr {
            type Output = PostExpr;
            fn $m(self, rhs: &PostExpr) -> PostExpr {
                PostExpr::binary($op, self.clone(), rhs.clone())
            }
        }
        impl $tr<f64> for PostExpr {
            type Output = PostExpr;
            fn $m(self, rhs: f64) -> PostExpr {
                PostExpr::binary($op, self, PostExpr::constant(rhs))
            }
        }
        impl $tr<PostExpr> for f64 {
            type Output = PostExpr;
            fn $m(self, rhs: PostExpr) -> PostExpr {
                PostExpr::binary($op, PostExpr::constant(self), rhs)
            }
        }
    };
}
post_binop!(Add, add, BinaryOp::Add);
post_binop!(Sub, sub, BinaryOp::Sub);
post_binop!(Mul, mul, BinaryOp::Mul);
post_binop!(Div, div, BinaryOp::Div);
