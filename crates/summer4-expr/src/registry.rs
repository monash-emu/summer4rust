//! Named Rust functions (spec `expr-model-tape.md` §2.8): the only way user code enters a model.
//!
//! Two function shapes, both generic over [`Scalar`] so forward mode is free and the VJP has a
//! default:
//!
//! * [`ElementwiseFn`]: a k-ary scalar function, broadcast like `Binary`.
//! * [`ArrayFn`]: fixed input shapes to named output fields (a record).
//!
//! The registry stores the erased [`DynFn`] (through the [`Elementwise`] and [`Arrayed`] wrappers).
//! Register with [`Registry::register`] or, at link time, with [`register_fn!`](crate::register_fn).

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, OnceLock, RwLock};

use smallvec::SmallVec;

use crate::error::ExprError;
use crate::expr::{Expr, Operand};
use crate::kind::{FieldSpec, Kind};
use crate::node::{Node, NodeRef};
use crate::scalar::Scalar;
use crate::stage::{Join, Stage};

#[cfg(feature = "dual")]
use crate::scalar::Dual64;

#[doc(hidden)]
pub use inventory;

/// An erased registry function (the object-safe face of [`ElementwiseFn`] / [`ArrayFn`]).
pub trait DynFn: Send + Sync {
    /// Globally unique registry name.
    fn name(&self) -> &str;
    /// Kind of the result given the kinds of the arguments.
    fn out_kind(&self, args: &[Kind]) -> Result<Kind, ExprError>;
    /// Forward evaluation in `f64`.
    fn eval_f64(&self, args: &[&[f64]], out: &mut [&mut [f64]]);
    /// Forward evaluation with one tangent.
    #[cfg(feature = "dual")]
    fn eval_dual(
        &self,
        args: &[&[crate::scalar::Dual64]],
        out: &mut [&mut [crate::scalar::Dual64]],
    );
    /// Reverse mode: accumulates into `args_bar`.
    fn vjp(&self, args: &[&[f64]], out_bar: &[&[f64]], args_bar: &mut [&mut [f64]]);
}

/// A shared handle to a registered function; compared by name.
pub type FnRef = Arc<dyn DynFn>;

impl fmt::Debug for dyn DynFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DynFn({})", self.name())
    }
}

/// An elementwise k-ary scalar function, broadcast like `Binary`. Covers `defer(f)(Time(),
/// Param(..))` patterns (lockdown, seasonality), `Transform(fn, prev, *args)` and the custom FOI
/// kind (per group).
pub trait ElementwiseFn: Send + Sync + 'static {
    /// Globally unique `snake_case` name, optionally `crate::name`.
    fn name(&self) -> &str;
    /// Number of arguments.
    fn arity(&self) -> usize;
    /// Evaluate on one element of each argument.
    fn eval<S: Scalar>(&self, args: &[S]) -> S
    where
        Self: Sized;
}

/// An array function: fixed input shapes to named output fields (a record). Covers `prepare_fn`,
/// `field_refs(defer(f)(...), Schema)` and `defer` over outputs.
pub trait ArrayFn: Send + Sync + 'static {
    /// Globally unique `snake_case` name, optionally `crate::name`.
    fn name(&self) -> &str;
    /// The output fields given the argument kinds.
    fn signature(&self, arg_kinds: &[Kind]) -> Result<Arc<[FieldSpec]>, ExprError>;
    /// Evaluate: `args[i]` is the flat data of argument `i`, `out[j]` that of output field `j`.
    fn eval<S: Scalar>(&self, args: &[&[S]], out: &mut [&mut [S]])
    where
        Self: Sized;
    /// Optional hand VJP (accumulates into `args_bar`); `None` selects the dual-number fallback.
    fn vjp(
        &self,
        _args: &[&[f64]],
        _out_bar: &[&[f64]],
        _args_bar: &mut [&mut [f64]],
    ) -> Option<()> {
        None
    }
}

/// Broadcast of two kinds without a compartment map: as `kind::bcast`, except that a one-axis
/// array against `PerCompartment` is accepted without checking its length (the length is checked
/// where the argument's own kind is inferred).
fn bcast_loose(a: &Kind, b: &Kind) -> Result<Kind, ExprError> {
    use Kind::*;
    if matches!(a, Record(_)) || matches!(b, Record(_)) {
        return Err(ExprError::RecordKind);
    }
    let one_axis = |s: &[usize]| s.len() == 1;
    match (a, b) {
        (Scalar, x) | (x, Scalar) => Ok(x.clone()),
        (Grouped(p), Grouped(q)) if p == q => Ok(Grouped(p.clone())),
        (Grouped(p), Grouped(q)) => Err(ExprError::GroupingsDiffer {
            a: p.name().into(),
            b: q.name().into(),
        }),
        (Grouped(p), Array(s)) | (Array(s), Grouped(p)) if s.len() == 1 && s[0] == p.n_traits() => {
            Ok(Grouped(p.clone()))
        }
        (PerCompartment, PerCompartment) => Ok(PerCompartment),
        (PerCompartment, Array(s)) | (Array(s), PerCompartment) if one_axis(s) => {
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

/// Erased wrapper of an [`ElementwiseFn`].
pub struct Elementwise<F: ElementwiseFn>(pub F);

impl<F: ElementwiseFn> Elementwise<F> {
    fn run<S: Scalar>(&self, args: &[&[S]], out: &mut [S]) {
        let mut buf: SmallVec<[S; 8]> = SmallVec::with_capacity(args.len());
        for (i, o) in out.iter_mut().enumerate() {
            buf.clear();
            buf.extend(args.iter().map(|a| if a.len() == 1 { a[0] } else { a[i] }));
            *o = self.0.eval(&buf);
        }
    }
}

impl<F: ElementwiseFn> DynFn for Elementwise<F> {
    fn name(&self) -> &str {
        self.0.name()
    }

    /// `bcast` over the arguments; the arity is checked ([`ExprError::ArityMismatch`]).
    fn out_kind(&self, args: &[Kind]) -> Result<Kind, ExprError> {
        if args.len() != self.0.arity() {
            return Err(ExprError::ArityMismatch {
                name: Arc::from(self.0.name()),
                expected: self.0.arity(),
                got: args.len(),
            });
        }
        let mut acc = Kind::Scalar;
        for a in args {
            acc = bcast_loose(&acc, a)?;
        }
        Ok(acc)
    }

    fn eval_f64(&self, args: &[&[f64]], out: &mut [&mut [f64]]) {
        self.run(args, out[0]);
    }

    #[cfg(feature = "dual")]
    fn eval_dual(&self, args: &[&[Dual64]], out: &mut [&mut [Dual64]]) {
        self.run(args, out[0]);
    }

    /// Per element, one `Dual64` evaluation per argument with that argument seeded; a length-1
    /// argument accumulates over the broadcast elements.
    fn vjp(&self, args: &[&[f64]], out_bar: &[&[f64]], args_bar: &mut [&mut [f64]]) {
        #[cfg(feature = "dual")]
        {
            let n = out_bar[0].len();
            let at = |a: &[f64], i: usize| if a.len() == 1 { a[0] } else { a[i] };
            let mut buf: SmallVec<[Dual64; 8]> = SmallVec::with_capacity(args.len());
            #[allow(clippy::needless_range_loop)]
            for i in 0..n {
                #[allow(clippy::needless_range_loop)]
                for j in 0..args.len() {
                    buf.clear();
                    buf.extend(
                        args.iter()
                            .enumerate()
                            .map(|(m, a)| Dual64::new(at(a, i), if m == j { 1.0 } else { 0.0 })),
                    );
                    let d = self.0.eval(&buf).eps;
                    let jj = if args_bar[j].len() == 1 { 0 } else { i };
                    args_bar[j][jj] += out_bar[0][i] * d;
                }
            }
        }
        #[cfg(not(feature = "dual"))]
        {
            let _ = (args, out_bar, args_bar);
            panic!("Elementwise::vjp needs the `dual` feature");
        }
    }
}

/// Erased wrapper of an [`ArrayFn`].
pub struct Arrayed<F: ArrayFn>(pub F);

impl<F: ArrayFn> DynFn for Arrayed<F> {
    fn name(&self) -> &str {
        self.0.name()
    }

    /// `Kind::Record(signature)`; a single field named `""` collapses to that field's kind.
    fn out_kind(&self, args: &[Kind]) -> Result<Kind, ExprError> {
        let sig = self.0.signature(args)?;
        if let [only] = &*sig
            && only.name.is_empty()
        {
            return Ok(only.kind.clone());
        }
        Ok(Kind::Record(sig))
    }

    fn eval_f64(&self, args: &[&[f64]], out: &mut [&mut [f64]]) {
        self.0.eval(args, out);
    }

    #[cfg(feature = "dual")]
    fn eval_dual(&self, args: &[&[Dual64]], out: &mut [&mut [Dual64]]) {
        self.0.eval(args, out);
    }

    /// The hand VJP if it returns `Some`, else forward mode input element by input element.
    /// The fallback allocates; state-sized inputs should supply a hand VJP.
    fn vjp(&self, args: &[&[f64]], out_bar: &[&[f64]], args_bar: &mut [&mut [f64]]) {
        if self.0.vjp(args, out_bar, args_bar).is_some() {
            return;
        }
        #[cfg(feature = "dual")]
        {
            let mut dargs: Vec<Vec<Dual64>> = args
                .iter()
                .map(|a| a.iter().map(|&x| Dual64::new(x, 0.0)).collect())
                .collect();
            let mut douts: Vec<Vec<Dual64>> = out_bar
                .iter()
                .map(|o| vec![Dual64::new(0.0, 0.0); o.len()])
                .collect();
            for a in 0..dargs.len() {
                for e in 0..dargs[a].len() {
                    dargs[a][e].eps = 1.0;
                    {
                        let views: Vec<&[Dual64]> = dargs.iter().map(|v| v.as_slice()).collect();
                        let mut outs: Vec<&mut [Dual64]> =
                            douts.iter_mut().map(|v| v.as_mut_slice()).collect();
                        self.0.eval(&views, &mut outs);
                    }
                    dargs[a][e].eps = 0.0;
                    let mut acc = 0.0;
                    for (ob, d) in out_bar.iter().zip(&douts) {
                        for (b, y) in ob.iter().zip(d) {
                            acc += b * y.eps;
                        }
                    }
                    args_bar[a][e] += acc;
                }
            }
        }
        #[cfg(not(feature = "dual"))]
        panic!("Arrayed::vjp without a hand VJP needs the `dual` feature");
    }
}

/// Wrap an [`ElementwiseFn`] as a [`FnRef`].
pub fn elementwise<F: ElementwiseFn>(f: F) -> FnRef {
    Arc::new(Elementwise(f))
}

/// Wrap an [`ArrayFn`] as a [`FnRef`].
pub fn arrayed<F: ArrayFn>(f: F) -> FnRef {
    Arc::new(Arrayed(f))
}

// ---- registry

/// The function registry: names to erased functions.
#[derive(Default)]
pub struct Registry {
    fns: RwLock<HashMap<Arc<str>, FnRef>>,
}

impl Registry {
    /// An empty registry (the process-wide one is [`registry`]).
    pub fn new() -> Self {
        Self::default()
    }

    /// Add `f` under its own name; a name already present is [`ExprError::DuplicateFn`].
    pub fn register(&self, f: FnRef) -> Result<(), ExprError> {
        let name: Arc<str> = Arc::from(f.name());
        let mut map = self.fns.write().expect("registry lock");
        if map.contains_key(&name) {
            return Err(ExprError::DuplicateFn { name });
        }
        map.insert(name, f);
        Ok(())
    }

    /// The function called `name`; unknown is [`ExprError::UnknownFn`] listing the known names.
    pub fn get(&self, name: &str) -> Result<FnRef, ExprError> {
        let hit = self.fns.read().expect("registry lock").get(name).cloned();
        hit.ok_or_else(|| ExprError::UnknownFn {
            name: name.to_string(),
            known: self.names().iter().map(|n| n.to_string()).collect(),
        })
    }

    /// Registered names, sorted.
    pub fn names(&self) -> Vec<Arc<str>> {
        let mut v: Vec<Arc<str>> = self
            .fns
            .read()
            .expect("registry lock")
            .keys()
            .cloned()
            .collect();
        v.sort();
        v
    }
}

/// A link-time registration entry; see [`register_fn!`](crate::register_fn).
pub struct StaticFn(pub fn() -> FnRef);

inventory::collect!(StaticFn);

/// Register a function at link time: `register_fn!(elementwise(MyFn))`. The expression must have
/// type [`FnRef`]. [`registry`] picks it up on first use.
#[macro_export]
macro_rules! register_fn {
    ($ctor:expr) => {
        $crate::registry::inventory::submit! {
            $crate::registry::StaticFn(|| $ctor)
        }
    };
}

/// The process-wide registry. On first use it drains every [`register_fn!`] entry; two entries
/// with one name panic naming it (a link-time programming error).
pub fn registry() -> &'static Registry {
    static REG: OnceLock<Registry> = OnceLock::new();
    REG.get_or_init(|| {
        let reg = Registry::new();
        for s in inventory::iter::<StaticFn> {
            let f = (s.0)();
            let name = f.name().to_string();
            if reg.register(f).is_err() {
                panic!("function {name:?} is registered twice with register_fn!");
            }
        }
        reg
    })
}

// ---- building `Call` nodes

/// `f(args…)` with all arguments of stage `S`.
pub fn call<S: Stage>(f: FnRef, args: Vec<Expr<S>>) -> Expr<S> {
    Expr::from_parts(Node::Call {
        f,
        args: args.into_iter().map(Expr::into_node).collect(),
    })
}

/// `f(args…)` over untyped nodes; the result stage is the maximum argument stage, checked against
/// `S` ([`ExprError::StageMismatch`]).
pub fn call_nodes<S: Stage>(f: FnRef, args: Vec<NodeRef>) -> Result<Expr<S>, ExprError> {
    Expr::from_node(Arc::new(Node::Call {
        f,
        args: args.into_boxed_slice(),
    }))
}

/// One-argument call.
pub fn call1<A: Operand>(f: FnRef, a: A) -> Expr<A::Stage> {
    Expr::from_parts(Node::Call {
        f,
        args: Box::new([a.into_node()]),
    })
}

/// Two-argument call; the stage is the join.
pub fn call2<A: Operand, B: Operand>(
    f: FnRef,
    a: A,
    b: B,
) -> Expr<<A::Stage as Join<B::Stage>>::Out>
where
    A::Stage: Join<B::Stage>,
{
    Expr::from_parts(Node::Call {
        f,
        args: Box::new([a.into_node(), b.into_node()]),
    })
}

/// Three-argument call; the stage is the join.
#[allow(clippy::type_complexity)]
pub fn call3<A: Operand, B: Operand, C: Operand>(
    f: FnRef,
    a: A,
    b: B,
    c: C,
) -> Expr<<<A::Stage as Join<B::Stage>>::Out as Join<C::Stage>>::Out>
where
    A::Stage: Join<B::Stage>,
    <A::Stage as Join<B::Stage>>::Out: Join<C::Stage>,
{
    Expr::from_parts(Node::Call {
        f,
        args: Box::new([a.into_node(), b.into_node(), c.into_node()]),
    })
}
