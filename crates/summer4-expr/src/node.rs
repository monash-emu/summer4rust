//! The untyped expression tree (spec §2.1). Typed façades are [`crate::expr::Expr`].

use std::collections::{BTreeSet, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use smallvec::SmallVec;
use summer4_taxonomy::{Property, Selector, str_repr};

use crate::cond::CondNode;
use crate::error::{ExprError, shape_repr};
use crate::foi::ForceOfInfection;
use crate::hermite::RuleRef;
use crate::ops::{BinaryOp, UnaryOp};
use crate::param::ParamPath;
use crate::post::{PostOpKind, Quantity};
use crate::registry::FnRef;

/// A shared tree node.
pub type NodeRef = Arc<Node>;

/// A row-major dense array of `f64`.
#[derive(Clone, Debug)]
pub struct NdArray {
    /// Shape (empty for a scalar).
    pub shape: SmallVec<[usize; 3]>,
    /// Row-major data.
    pub data: Box<[f64]>,
}

impl NdArray {
    /// An array of `shape` from row-major `data`; the lengths must agree.
    pub fn new(shape: &[usize], data: Vec<f64>) -> Result<Self, ExprError> {
        let need: usize = shape.iter().product();
        if need != data.len() {
            return Err(ExprError::ShapeData {
                shape: shape.to_vec(),
                len: data.len(),
                need,
            });
        }
        Ok(NdArray {
            shape: shape.iter().copied().collect(),
            data: data.into_boxed_slice(),
        })
    }

    /// A 0-d array.
    pub fn scalar(x: f64) -> Self {
        NdArray {
            shape: SmallVec::new(),
            data: vec![x].into_boxed_slice(),
        }
    }

    /// A 1-d array.
    pub fn vector(data: Vec<f64>) -> Self {
        NdArray {
            shape: SmallVec::from_slice(&[data.len()]),
            data: data.into_boxed_slice(),
        }
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// True when there are no elements.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

impl PartialEq for NdArray {
    fn eq(&self, o: &Self) -> bool {
        self.shape == o.shape && eq_f64s(&self.data, &o.data)
    }
}
impl Eq for NdArray {}
impl Hash for NdArray {
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.shape.hash(h);
        hash_f64s(&self.data, h);
    }
}

/// An `f64` compared and hashed by its bit pattern, so containers of it can be `Eq + Hash`.
#[derive(Clone, Copy, Debug)]
pub struct F64Bits(pub f64);

impl PartialEq for F64Bits {
    fn eq(&self, o: &Self) -> bool {
        self.0.to_bits() == o.0.to_bits()
    }
}
impl Eq for F64Bits {}
impl Hash for F64Bits {
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.0.to_bits().hash(h);
    }
}

fn eq_f64s(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn hash_f64s<H: Hasher>(xs: &[f64], h: &mut H) {
    xs.len().hash(h);
    for x in xs {
        x.to_bits().hash(h);
    }
}

/// How a `FlowRef` reads the referenced flow (`rates.py:31`).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum FlowReduce {
    /// One value per edge.
    Identity,
    /// Sum over edges: a scalar.
    Sum,
    /// Sum over edges keeping one property: grouped.
    SumBy(Arc<str>),
}

/// Interpolation shape (`rates.py:37`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum InterpKind {
    /// Piecewise linear.
    Linear,
    /// Sigmoidal blend between knots.
    Sigmoidal,
    /// Right-continuous piecewise constant.
    Step,
}

impl InterpKind {
    /// summer4's string value (`"linear"`, ...).
    pub fn name(self) -> &'static str {
        match self {
            InterpKind::Linear => "linear",
            InterpKind::Sigmoidal => "sigmoidal",
            InterpKind::Step => "step",
        }
    }
}

/// One node of a rate expression. Stages are checked by [`crate::expr::Expr`]; here they are
/// computed by [`crate::stage::stage`].
#[derive(Clone, Debug)]
pub enum Node {
    // ---- run-stage leaves
    /// A literal scalar.
    Const(f64),
    /// A literal array (e.g. a static mixing matrix).
    ArrayConst(Arc<NdArray>),
    /// A parameter, by path (summer4 `FieldRef` / `Param`).
    Param(ParamPath),
    // ---- step-stage leaves
    /// The current model time.
    Time,
    /// The raw compartment array.
    State,
    /// Another flow's contribution.
    FlowRef {
        /// Flow name.
        flow: Arc<str>,
        /// How to read it.
        reduce: FlowReduce,
    },
    /// Population count of matching compartments (scalar, or grouped by a property).
    Reduce {
        /// Group by this property name.
        group_by: Option<Arc<str>>,
        /// Keep compartments matching this selector.
        where_: Option<Selector>,
    },
    // ---- interior
    /// Pointwise unary op.
    Unary {
        /// Op.
        op: UnaryOp,
        /// Operand.
        arg: NodeRef,
    },
    /// Pointwise binary op.
    Binary {
        /// Op.
        op: BinaryOp,
        /// Left operand.
        lhs: NodeRef,
        /// Right operand.
        rhs: NodeRef,
    },
    /// Interpolation between scalar knots, evaluated at `arg`.
    Interp {
        /// Shape.
        kind: InterpKind,
        /// Knot positions.
        breakpoints: Box<[NodeRef]>,
        /// Knot values.
        values: Box<[NodeRef]>,
        /// Evaluation point.
        arg: NodeRef,
        /// Sigmoidal curvature.
        sharpness: f64,
    },
    /// Interpolation of every column of a `(T, K)` table.
    TableInterp {
        /// Shape.
        kind: InterpKind,
        /// Knot times.
        times: Arc<[f64]>,
        /// `(T, K)` values (`(T + 1, K)` for step).
        values: Arc<NdArray>,
        /// The property whose traits the columns are.
        over: Property,
        /// Evaluation point.
        arg: NodeRef,
        /// Sigmoidal curvature.
        sharpness: f64,
    },
    /// The knot derivatives of a Hermite interpolant (card H1): `rule` applied to every column of
    /// `values`, with zero end derivatives. Kind `Array([order, n])` or `Array([order, n, K])`;
    /// run stage when the knots are.
    KnotDerivs {
        /// The derivative rule.
        rule: RuleRef,
        /// Highest derivative computed (1 or 2).
        order: u8,
        /// Knot positions (scalars).
        breakpoints: Box<[NodeRef]>,
        /// Knot values, `Array([n])` or `Array([n, K])` (usually a [`Node::Stack`]).
        values: NodeRef,
    },
    /// Piecewise Hermite interpolation of `values` at `arg`, with knot derivatives `derivs`
    /// (card H1). Order 0 ignores `derivs` (it holds the `values` node).
    HermiteInterp {
        /// Continuity order: 0, 1 or 2.
        order: u8,
        /// Evaluation point.
        arg: NodeRef,
        /// Knot positions (scalars).
        breakpoints: Box<[NodeRef]>,
        /// Knot values, `Array([n])` or `Array([n, K])`.
        values: NodeRef,
        /// Knot derivatives, `Array([order, n(, K)])`.
        derivs: NodeRef,
        /// The property whose traits the `K` columns are, when the result is grouped.
        over: Option<Property>,
    },
    /// Stack scalar (or one-axis array) operands into one array: `Array([n])` or `Array([n, K])`.
    Stack(Box<[NodeRef]>),
    /// One row of a table along its first axis.
    Lookup {
        /// The table.
        table: NodeRef,
        /// Row index.
        index: NodeRef,
        /// Clip the index into range.
        clamp: bool,
    },
    /// `height * exp(-0.5 * ((arg - centre) / width)^2)`.
    GaussianPulse {
        /// Evaluation point.
        arg: NodeRef,
        /// Centre.
        centre: NodeRef,
        /// Width.
        width: NodeRef,
        /// Height.
        height: NodeRef,
    },
    /// Evaluate `inner` and stash it under `name`.
    Capture {
        /// Capture name.
        name: Arc<str>,
        /// Grouped value.
        inner: NodeRef,
    },
    /// A force of infection (data only; lowering is in `summer4-model`).
    Foi(Arc<ForceOfInfection>),
    /// A registry function call (replaces summer4's `Defer`).
    Call {
        /// The function.
        f: FnRef,
        /// Arguments.
        args: Box<[NodeRef]>,
    },
    /// One field of a record-valued call (replaces `Item`).
    Field {
        /// The record.
        arg: NodeRef,
        /// Field name.
        name: Arc<str>,
    },
    /// One element of an array-valued `arg` along its first axis (summer4's `Item` with an
    /// integer key).
    Item {
        /// The array.
        arg: NodeRef,
        /// Index along the first axis.
        index: usize,
    },
    /// A hard conditional.
    Where {
        /// The condition.
        cond: Arc<CondNode>,
        /// Value when true.
        then: NodeRef,
        /// Value when false.
        else_: NodeRef,
    },
    // ---- post stage
    /// A saved quantity read after the solve.
    Saved(Quantity),
    /// A named output.
    OutputRef(Arc<str>),
    /// A post-stage operation.
    PostOp {
        /// Operation.
        op: PostOpKind,
        /// Operand.
        arg: NodeRef,
    },
}

fn same(a: &NodeRef, b: &NodeRef) -> bool {
    Arc::ptr_eq(a, b) || **a == **b
}

fn same_all(a: &[NodeRef], b: &[NodeRef]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same(x, y))
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        use Node::*;
        match (self, other) {
            (Const(a), Const(b)) => a.to_bits() == b.to_bits(),
            (ArrayConst(a), ArrayConst(b)) => Arc::ptr_eq(a, b) || **a == **b,
            (Param(a), Param(b)) => a == b,
            (Time, Time) | (State, State) => true,
            (
                FlowRef {
                    flow: f1,
                    reduce: r1,
                },
                FlowRef {
                    flow: f2,
                    reduce: r2,
                },
            ) => f1 == f2 && r1 == r2,
            (
                Reduce {
                    group_by: g1,
                    where_: w1,
                },
                Reduce {
                    group_by: g2,
                    where_: w2,
                },
            ) => g1 == g2 && w1 == w2,
            (Unary { op: o1, arg: a1 }, Unary { op: o2, arg: a2 }) => o1 == o2 && same(a1, a2),
            (
                Binary {
                    op: o1,
                    lhs: l1,
                    rhs: r1,
                },
                Binary {
                    op: o2,
                    lhs: l2,
                    rhs: r2,
                },
            ) => o1 == o2 && same(l1, l2) && same(r1, r2),
            (
                Interp {
                    kind: k1,
                    breakpoints: b1,
                    values: v1,
                    arg: a1,
                    sharpness: s1,
                },
                Interp {
                    kind: k2,
                    breakpoints: b2,
                    values: v2,
                    arg: a2,
                    sharpness: s2,
                },
            ) => {
                k1 == k2
                    && same_all(b1, b2)
                    && same_all(v1, v2)
                    && same(a1, a2)
                    && s1.to_bits() == s2.to_bits()
            }
            (
                TableInterp {
                    kind: k1,
                    times: t1,
                    values: v1,
                    over: o1,
                    arg: a1,
                    sharpness: s1,
                },
                TableInterp {
                    kind: k2,
                    times: t2,
                    values: v2,
                    over: o2,
                    arg: a2,
                    sharpness: s2,
                },
            ) => {
                k1 == k2
                    && eq_f64s(t1, t2)
                    && (Arc::ptr_eq(v1, v2) || **v1 == **v2)
                    && o1 == o2
                    && same(a1, a2)
                    && s1.to_bits() == s2.to_bits()
            }
            (
                KnotDerivs {
                    rule: r1,
                    order: o1,
                    breakpoints: b1,
                    values: v1,
                },
                KnotDerivs {
                    rule: r2,
                    order: o2,
                    breakpoints: b2,
                    values: v2,
                },
            ) => o1 == o2 && r1.key() == r2.key() && same_all(b1, b2) && same(v1, v2),
            (
                HermiteInterp {
                    order: o1,
                    arg: a1,
                    breakpoints: b1,
                    values: v1,
                    derivs: d1,
                    over: p1,
                },
                HermiteInterp {
                    order: o2,
                    arg: a2,
                    breakpoints: b2,
                    values: v2,
                    derivs: d2,
                    over: p2,
                },
            ) => {
                o1 == o2
                    && p1 == p2
                    && same(a1, a2)
                    && same_all(b1, b2)
                    && same(v1, v2)
                    && same(d1, d2)
            }
            (Stack(a), Stack(b)) => same_all(a, b),
            (
                Lookup {
                    table: t1,
                    index: i1,
                    clamp: c1,
                },
                Lookup {
                    table: t2,
                    index: i2,
                    clamp: c2,
                },
            ) => c1 == c2 && same(t1, t2) && same(i1, i2),
            (
                GaussianPulse {
                    arg: a1,
                    centre: c1,
                    width: w1,
                    height: h1,
                },
                GaussianPulse {
                    arg: a2,
                    centre: c2,
                    width: w2,
                    height: h2,
                },
            ) => same(a1, a2) && same(c1, c2) && same(w1, w2) && same(h1, h2),
            (
                Capture {
                    name: n1,
                    inner: i1,
                },
                Capture {
                    name: n2,
                    inner: i2,
                },
            ) => n1 == n2 && same(i1, i2),
            (Foi(a), Foi(b)) => Arc::ptr_eq(a, b) || **a == **b,
            (Call { f: f1, args: a1 }, Call { f: f2, args: a2 }) => {
                f1.name() == f2.name() && same_all(a1, a2)
            }
            (Field { arg: a1, name: n1 }, Field { arg: a2, name: n2 }) => n1 == n2 && same(a1, a2),
            (
                Item {
                    arg: a1,
                    index: i1,
                },
                Item {
                    arg: a2,
                    index: i2,
                },
            ) => i1 == i2 && same(a1, a2),
            (
                Where {
                    cond: c1,
                    then: t1,
                    else_: e1,
                },
                Where {
                    cond: c2,
                    then: t2,
                    else_: e2,
                },
            ) => (Arc::ptr_eq(c1, c2) || **c1 == **c2) && same(t1, t2) && same(e1, e2),
            (Saved(a), Saved(b)) => a == b,
            (OutputRef(a), OutputRef(b)) => a == b,
            (PostOp { op: o1, arg: a1 }, PostOp { op: o2, arg: a2 }) => o1 == o2 && same(a1, a2),
            _ => false,
        }
    }
}

impl Eq for Node {}

impl Hash for Node {
    fn hash<H: Hasher>(&self, h: &mut H) {
        use Node::*;
        std::mem::discriminant(self).hash(h);
        match self {
            Const(x) => x.to_bits().hash(h),
            ArrayConst(a) => a.hash(h),
            Param(p) => p.hash(h),
            Time | State => {}
            FlowRef { flow, reduce } => {
                flow.hash(h);
                reduce.hash(h);
            }
            Reduce { group_by, where_ } => {
                group_by.hash(h);
                where_.hash(h);
            }
            Unary { op, arg } => {
                op.hash(h);
                arg.hash(h);
            }
            Binary { op, lhs, rhs } => {
                op.hash(h);
                lhs.hash(h);
                rhs.hash(h);
            }
            Interp {
                kind,
                breakpoints,
                values,
                arg,
                sharpness,
            } => {
                kind.hash(h);
                breakpoints.hash(h);
                values.hash(h);
                arg.hash(h);
                sharpness.to_bits().hash(h);
            }
            TableInterp {
                kind,
                times,
                values,
                over,
                arg,
                sharpness,
            } => {
                kind.hash(h);
                hash_f64s(times, h);
                values.hash(h);
                over.hash(h);
                arg.hash(h);
                sharpness.to_bits().hash(h);
            }
            KnotDerivs {
                rule,
                order,
                breakpoints,
                values,
            } => {
                rule.key().hash(h);
                order.hash(h);
                breakpoints.hash(h);
                values.hash(h);
            }
            HermiteInterp {
                order,
                arg,
                breakpoints,
                values,
                derivs,
                over,
            } => {
                order.hash(h);
                arg.hash(h);
                breakpoints.hash(h);
                values.hash(h);
                derivs.hash(h);
                over.hash(h);
            }
            Stack(parts) => parts.hash(h),
            Lookup {
                table,
                index,
                clamp,
            } => {
                table.hash(h);
                index.hash(h);
                clamp.hash(h);
            }
            GaussianPulse {
                arg,
                centre,
                width,
                height,
            } => {
                arg.hash(h);
                centre.hash(h);
                width.hash(h);
                height.hash(h);
            }
            Capture { name, inner } => {
                name.hash(h);
                inner.hash(h);
            }
            Foi(f) => f.hash(h),
            Call { f, args } => {
                f.name().hash(h);
                args.hash(h);
            }
            Field { arg, name } => {
                arg.hash(h);
                name.hash(h);
            }
            Item { arg, index } => {
                arg.hash(h);
                index.hash(h);
            }
            Where { cond, then, else_ } => {
                cond.hash(h);
                then.hash(h);
                else_.hash(h);
            }
            Saved(q) => q.hash(h),
            OutputRef(n) => n.hash(h),
            PostOp { op, arg } => {
                op.hash(h);
                arg.hash(h);
            }
        }
    }
}

impl Node {
    /// Children in summer4's `rate_children` order (`rates.py:1081`):
    /// `Binary` lhs, rhs; `Unary` arg; `Interp` breakpoints, values, arg; `GaussianPulse` arg,
    /// centre, width, height; `TableInterp` arg; `Lookup` table, index; `Capture` inner;
    /// `Call` args; `Field` and `Item` arg; `Where` the condition's leaves left to right, then, else;
    /// `Foi` contact rate, exponent, infectiousness values, mixing matrix expression;
    /// `PostOp` arg.
    pub fn children(&self) -> SmallVec<[&NodeRef; 4]> {
        use Node::*;
        let mut v: SmallVec<[&NodeRef; 4]> = SmallVec::new();
        match self {
            Const(_) | ArrayConst(_) | Param(_) | Time | State | FlowRef { .. } | Reduce { .. } => {
            }
            Saved(_) | OutputRef(_) => {}
            Unary { arg, .. } | Field { arg, .. } | Item { arg, .. } | PostOp { arg, .. } => v.push(arg),
            Binary { lhs, rhs, .. } => {
                v.push(lhs);
                v.push(rhs);
            }
            Interp {
                breakpoints,
                values,
                arg,
                ..
            } => {
                v.extend(breakpoints.iter());
                v.extend(values.iter());
                v.push(arg);
            }
            TableInterp { arg, .. } => v.push(arg),
            KnotDerivs {
                breakpoints,
                values,
                ..
            } => {
                v.extend(breakpoints.iter());
                v.push(values);
            }
            HermiteInterp {
                arg,
                breakpoints,
                values,
                derivs,
                ..
            } => {
                v.extend(breakpoints.iter());
                v.push(values);
                v.push(derivs);
                v.push(arg);
            }
            Stack(parts) => v.extend(parts.iter()),
            Lookup { table, index, .. } => {
                v.push(table);
                v.push(index);
            }
            GaussianPulse {
                arg,
                centre,
                width,
                height,
            } => {
                v.push(arg);
                v.push(centre);
                v.push(width);
                v.push(height);
            }
            Capture { inner, .. } => v.push(inner),
            Call { args, .. } => v.extend(args.iter()),
            Where { cond, then, else_ } => {
                let mut leaves = Vec::new();
                cond.leaves(&mut leaves);
                v.extend(leaves);
                v.push(then);
                v.push(else_);
            }
            Foi(f) => {
                v.push(&f.contact_rate);
                if let Some(e) = &f.exponent {
                    v.push(e);
                }
                for (_, w) in &f.infectiousness {
                    v.push(w);
                }
                if let Some(m) = &f.mixing
                    && let crate::foi::MixingSource::Expr(e) = &m.matrix
                {
                    v.push(e);
                }
            }
        }
        v
    }

    fn walk<'a>(&'a self, seen: &mut HashSet<*const Node>, f: &mut impl FnMut(&'a Node)) {
        if !seen.insert(self as *const Node) {
            return;
        }
        f(self);
        for c in self.children() {
            c.walk(seen, f);
        }
    }

    /// Names of every flow referenced in the tree (`rates.py:1129`).
    pub fn flow_refs(&self) -> BTreeSet<Arc<str>> {
        let mut out = BTreeSet::new();
        self.walk(&mut HashSet::new(), &mut |n| {
            if let Node::FlowRef { flow, .. } = n {
                out.insert(flow.clone());
            }
        });
        out
    }

    /// Every parameter path read by the tree (`rates.py:1157`).
    pub fn param_paths(&self) -> BTreeSet<ParamPath> {
        let mut out = BTreeSet::new();
        self.walk(&mut HashSet::new(), &mut |n| {
            if let Node::Param(p) = n {
                out.insert(p.clone());
            }
        });
        out
    }

    /// Python dataclass repr of the node, used only in error messages that embed a rate repr.
    /// Exact for the leaves and arithmetic nodes; approximate for the rest.
    pub fn py_repr(&self) -> String {
        use Node::*;
        fn opt_sel(s: &Option<Selector>) -> String {
            s.as_ref().map_or("None".into(), |s| s.py_repr())
        }
        fn tup(xs: &[NodeRef]) -> String {
            let items: Vec<String> = xs.iter().map(|x| x.py_repr()).collect();
            if items.len() == 1 {
                format!("({},)", items[0])
            } else {
                format!("({})", items.join(", "))
            }
        }
        match self {
            Const(x) => format!("Const(value={})", py_float_repr(*x)),
            ArrayConst(a) => format!("ArrayConst(value=array(shape={}))", shape_repr(&a.shape)),
            Param(p) => format!("FieldRef(path={})", p.py_repr()),
            Time => "Time()".into(),
            State => "StateArray()".into(),
            FlowRef { flow, reduce } => {
                let r = match reduce {
                    FlowReduce::Identity => "'identity'".to_string(),
                    FlowReduce::Sum => "'sum'".to_string(),
                    FlowReduce::SumBy(p) => format!("('sum_by', {})", str_repr(p)),
                };
                format!("FlowRef(name={}, reduce={r})", str_repr(flow))
            }
            Reduce { group_by, where_ } => format!(
                "Reduce(group_by={}, where={})",
                group_by.as_ref().map_or("None".into(), |g| str_repr(g)),
                opt_sel(where_)
            ),
            Unary { op, arg } => {
                format!("UnaryOp(op={}, arg={})", str_repr(op.name()), arg.py_repr())
            }
            Binary { op, lhs, rhs } => format!(
                "BinOp(op={}, left={}, right={})",
                str_repr(op.name()),
                lhs.py_repr(),
                rhs.py_repr()
            ),
            Interp {
                kind,
                breakpoints,
                values,
                arg,
                sharpness,
            } => format!(
                "Interp(kind=<InterpKind.{}: {}>, breakpoints={}, values={}, arg={}, sharpness={})",
                kind.name().to_uppercase(),
                str_repr(kind.name()),
                tup(breakpoints),
                tup(values),
                arg.py_repr(),
                py_float_repr(*sharpness)
            ),
            TableInterp {
                kind,
                times,
                values,
                over,
                arg,
                sharpness,
            } => format!(
                "TableInterp(kind=<InterpKind.{}: {}>, times=ArrayConst(shape={}), values=ArrayConst(shape={}), over={}, arg={}, sharpness={})",
                kind.name().to_uppercase(),
                str_repr(kind.name()),
                shape_repr(&[times.len()]),
                shape_repr(&values.shape),
                str_repr(over.name()),
                arg.py_repr(),
                py_float_repr(*sharpness)
            ),
            KnotDerivs {
                rule,
                order,
                breakpoints,
                values,
            } => format!(
                "KnotDerivs(rule={}, order={order}, breakpoints={}, values={})",
                str_repr(&rule.key().name),
                tup(breakpoints),
                values.py_repr()
            ),
            HermiteInterp {
                order,
                arg,
                breakpoints,
                values,
                derivs,
                over,
            } => format!(
                "HermiteInterp(order={order}, breakpoints={}, values={}, derivs={}, arg={}, over={})",
                tup(breakpoints),
                values.py_repr(),
                derivs.py_repr(),
                arg.py_repr(),
                over.as_ref().map_or("None".into(), |o| str_repr(o.name()))
            ),
            Stack(parts) => format!("Stack({})", tup(parts)),
            Lookup {
                table,
                index,
                clamp,
            } => format!(
                "Lookup(table={}, index={}, clamp={})",
                table.py_repr(),
                index.py_repr(),
                if *clamp { "True" } else { "False" }
            ),
            GaussianPulse {
                arg,
                centre,
                width,
                height,
            } => format!(
                "GaussianPulse(arg={}, centre={}, width={}, height={})",
                arg.py_repr(),
                centre.py_repr(),
                width.py_repr(),
                height.py_repr()
            ),
            Capture { name, inner } => {
                format!(
                    "Capture(name={}, inner={})",
                    str_repr(name),
                    inner.py_repr()
                )
            }
            Foi(f) => format!("ForceOfInfection(name={})", str_repr(&f.name)),
            Call { f, args } => format!("Call(f={}, args={})", str_repr(f.name()), tup(args)),
            Field { arg, name } => format!("Field(arg={}, name={})", arg.py_repr(), str_repr(name)),
            Item { arg, index } => format!("Item(arg={}, key={index})", arg.py_repr()),
            Where { then, else_, .. } => {
                format!("Where(then={}, else_={})", then.py_repr(), else_.py_repr())
            }
            Saved(_) => "Saved(..)".into(),
            OutputRef(n) => format!("OutputRef({})", str_repr(n)),
            PostOp { op, arg } => format!("PostOp(op={op:?}, arg={})", arg.py_repr()),
        }
    }
}

/// Python `repr(float)`: `1.0`, `0.1`, `1e-05`, `1.5e+16`, `nan`, `inf`.
pub fn py_float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    let sign = if x < 0.0 { "-" } else { "" };
    let s = format!("{:e}", x.abs());
    let (mant, exp) = s.split_once('e').expect("exponent form");
    let exp: i32 = exp.parse().expect("integer exponent");
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    if !(-4..16).contains(&exp) {
        let m = if digits.len() == 1 {
            digits
        } else {
            format!("{}.{}", &digits[..1], &digits[1..])
        };
        let esign = if exp < 0 { '-' } else { '+' };
        format!("{sign}{m}e{esign}{:02}", exp.abs())
    } else if exp >= 0 {
        let int_len = exp as usize + 1;
        if digits.len() <= int_len {
            format!("{sign}{digits}{}.0", "0".repeat(int_len - digits.len()))
        } else {
            format!("{sign}{}.{}", &digits[..int_len], &digits[int_len..])
        }
    } else {
        format!("{sign}0.{}{digits}", "0".repeat((-exp - 1) as usize))
    }
}
