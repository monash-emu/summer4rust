//! The typed facade over [`Output`] (decision D12): the axis kinds of an output become type
//! parameters, so summer4's run-time errors for the wrong kind (`at_times` on a time-free
//! output, `sum_by` on edges without `side`) are compile errors in Rust-authored code.
//!
//! ```
//! use summer4_outputs::typed::{Groups, Timed, Typed};
//! use summer4_outputs::{AxisName, OutMeta, Output, Strata, TimeAxis};
//!
//! let meta = OutMeta {
//!     times: TimeAxis::new(vec![0.0, 1.0]),
//!     timed: true,
//!     strata: Some(Strata { name: AxisName::Group, width: 1, labels: None }),
//! };
//! let out = Output::new(meta, vec![1.0, 3.0]).unwrap();
//! let typed: Typed<Timed, Groups> = Typed::try_from(out).unwrap();
//! let half = typed.at_times(&[0.5]).unwrap();
//! assert_eq!(half.as_output().array(), &[2.0]);
//! ```
//!
//! `at_times` needs a time axis. On a time-free output it does not compile:
//!
//! ```compile_fail
//! use summer4_outputs::typed::{Groups, Untimed, Typed};
//! use summer4_outputs::{AxisName, OutMeta, Output, Strata, TimeAxis};
//!
//! let meta = OutMeta {
//!     times: TimeAxis::new(vec![1.0]),
//!     timed: false,
//!     strata: Some(Strata { name: AxisName::Group, width: 1, labels: None }),
//! };
//! let out = Output::new(meta, vec![1.0]).unwrap();
//! let typed: Typed<Untimed, Groups> = Typed::try_from(out).unwrap();
//! let _ = typed.at_times(&[0.5]);
//! ```
//!
//! `sum_by` keeping properties is not defined on an edge output (it needs a side); the
//! `sum_by_side` form is:
//!
//! ```
//! use summer4_outputs::typed::{Edges, Timed, Typed};
//! use summer4_outputs::{AxisName, OutMeta, Output, Strata, TimeAxis};
//!
//! let meta = OutMeta {
//!     times: TimeAxis::new(vec![0.0]),
//!     timed: true,
//!     strata: Some(Strata { name: AxisName::Edge, width: 2, labels: None }),
//! };
//! let flow: Typed<Timed, Edges> =
//!     Typed::try_from(Output::new(meta, vec![1.0, 2.0]).unwrap()).unwrap();
//! // The total needs no side, so it exists on edges.
//! assert_eq!(flow.total().unwrap().as_output().array(), &[3.0]);
//! ```
//!
//! ```compile_fail
//! use summer4_outputs::typed::{Edges, Timed, Typed};
//! use summer4_outputs::{AxisName, OutMeta, Output, Strata, TimeAxis};
//!
//! let meta = OutMeta {
//!     times: TimeAxis::new(vec![0.0]),
//!     timed: true,
//!     strata: Some(Strata { name: AxisName::Edge, width: 2, labels: None }),
//! };
//! let flow: Typed<Timed, Edges> =
//!     Typed::try_from(Output::new(meta, vec![1.0, 2.0]).unwrap()).unwrap();
//! let _ = flow.sum_by(&[summer4_taxonomy::PropRef::Name("age")]);
//! ```

use std::marker::PhantomData;

use summer4_expr::post::{IntegrateRule, RollingHow};
use summer4_expr::{BinaryOp, UnaryOp};
use summer4_taxonomy::{EdgeSelector, PropRef, Selector, Side};

use crate::axes::{AxisName, Strata};
use crate::error::{OutputError, Result};
use crate::output::Output;

mod sealed {
    pub trait Sealed {}
}

/// Marker: whether an output has a time axis.
pub trait TimeKind: sealed::Sealed {
    /// The value of `OutMeta::timed` this marker stands for.
    const TIMED: bool;
}

/// Marker: the output has a time axis.
pub struct Timed;
/// Marker: the output is time-free (reduced over time).
pub struct Untimed;

impl sealed::Sealed for Timed {}
impl sealed::Sealed for Untimed {}
impl TimeKind for Timed {
    const TIMED: bool = true;
}
impl TimeKind for Untimed {
    const TIMED: bool = false;
}

/// Marker: the kind of the strata axis.
pub trait StrataKind: sealed::Sealed {
    /// Whether `strata` is of this kind.
    fn matches(strata: Option<&Strata>) -> bool;
    /// Name of the kind, for error messages.
    const NAME: &'static str;
}

/// Marker: a compartment axis.
pub struct Compartments;
/// Marker: an edge (flow) axis.
pub struct Edges;
/// Marker: a group axis (the result of `sum_by`) or a property axis (a grouped capture).
pub struct Groups;
/// Marker: no strata axis.
pub struct NoStrata;

impl sealed::Sealed for Compartments {}
impl sealed::Sealed for Edges {}
impl sealed::Sealed for Groups {}
impl sealed::Sealed for NoStrata {}

impl StrataKind for Compartments {
    fn matches(s: Option<&Strata>) -> bool {
        s.is_some_and(|s| s.name == AxisName::Compartment)
    }
    const NAME: &'static str = "compartment";
}
impl StrataKind for Edges {
    fn matches(s: Option<&Strata>) -> bool {
        s.is_some_and(|s| s.name == AxisName::Edge)
    }
    const NAME: &'static str = "edge";
}
impl StrataKind for Groups {
    fn matches(s: Option<&Strata>) -> bool {
        s.is_some_and(|s| matches!(s.name, AxisName::Group | AxisName::Prop(_)))
    }
    const NAME: &'static str = "group";
}
impl StrataKind for NoStrata {
    fn matches(s: Option<&Strata>) -> bool {
        s.is_none()
    }
    const NAME: &'static str = "no strata";
}

/// Strata kinds with an axis to sum over.
pub trait HasStrata: StrataKind {}
impl HasStrata for Compartments {}
impl HasStrata for Edges {}
impl HasStrata for Groups {}

/// Strata kinds that `sum_by(props)` accepts without a side.
pub trait Summable: HasStrata {}
impl Summable for Compartments {}
impl Summable for Groups {}

/// An [`Output`] whose axis kinds are known at compile time.
pub struct Typed<T: TimeKind, S: StrataKind>(Output, PhantomData<(T, S)>);

impl<T: TimeKind, S: StrataKind> Clone for Typed<T, S> {
    fn clone(&self) -> Self {
        Typed(self.0.clone(), PhantomData)
    }
}

impl<T: TimeKind, S: StrataKind> std::fmt::Debug for Typed<T, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Typed").field(&self.0).finish()
    }
}

impl<T: TimeKind, S: StrataKind> TryFrom<Output> for Typed<T, S> {
    type Error = OutputError;

    fn try_from(o: Output) -> Result<Self> {
        if o.meta.timed != T::TIMED || !S::matches(o.meta.strata.as_ref()) {
            return Err(OutputError::Type(format!(
                "Output dims {} do not match the requested kinds (timed = {}, strata = {}).",
                crate::repr::dims_repr(&o.dims()),
                T::TIMED,
                S::NAME
            )));
        }
        Ok(Typed(o, PhantomData))
    }
}

impl<T: TimeKind, S: StrataKind> Typed<T, S> {
    /// Wrap an output known to have kinds `(T, S)` (the caller checked).
    fn wrap(o: Output) -> Self {
        Typed(o, PhantomData)
    }

    /// The untyped output.
    pub fn as_output(&self) -> &Output {
        &self.0
    }

    /// Unwrap to the untyped output.
    pub fn into_output(self) -> Output {
        self.0
    }

    /// Pointwise unary op.
    pub fn unary(&self, op: UnaryOp) -> Self {
        Self::wrap(self.0.unary(op))
    }

    /// `self ∘ c` for an array or scalar (see [`Output::binary_array`]).
    pub fn binary_array(&self, op: BinaryOp, c: &[f64], reflected: bool) -> Result<Self> {
        self.0.binary_array(op, c, reflected).map(Self::wrap)
    }
}

impl<T: TimeKind, S: HasStrata> Typed<T, S> {
    /// Sum over the strata axis (`sum_by()`): the result has no strata.
    pub fn total(&self) -> Result<Typed<T, NoStrata>> {
        self.0.total().map(Typed::wrap)
    }
}

impl<T: TimeKind, S: Summable> Typed<T, S> {
    /// Sum across the strata keeping the traits of `props` (`sum_by(props)`).
    pub fn sum_by(&self, props: &[PropRef<'_>]) -> Result<Typed<T, Groups>> {
        self.0.sum_by(props, None).map(Typed::wrap)
    }
}

impl<T: TimeKind> Typed<T, Edges> {
    /// Sum the edges by the traits of `props` at one end (`sum_by(props, side=...)`).
    pub fn sum_by_side(&self, props: &[PropRef<'_>], side: Side) -> Result<Typed<T, Groups>> {
        self.0.sum_by(props, Some(side)).map(Typed::wrap)
    }

    /// Restrict to the edges where `sel` is Kleene-true.
    pub fn select_edges(&self, sel: &EdgeSelector) -> Result<Self> {
        self.0.select_edges(sel).map(Self::wrap)
    }
}

impl<T: TimeKind> Typed<T, Compartments> {
    /// Restrict to the compartments where `sel` is Kleene-true.
    pub fn select(&self, sel: &Selector) -> Result<Self> {
        self.0.select(sel).map(Self::wrap)
    }
}

impl<T: TimeKind> Typed<T, Groups> {
    /// Restrict to the groups where `sel` is Kleene-true.
    pub fn select(&self, sel: &Selector) -> Result<Self> {
        self.0.select(sel).map(Self::wrap)
    }
}

impl<S: StrataKind> Typed<Timed, S> {
    /// Linear interpolation onto `ts` (`at_times`).
    pub fn at_times(&self, ts: &[f64]) -> Result<Self> {
        self.0.at_times(ts).map(Self::wrap)
    }

    /// The nearest save time, as a time-free output (`at`).
    pub fn at(&self, t: f64) -> Result<Typed<Untimed, S>> {
        self.0.at(t).map(Typed::wrap)
    }

    /// Windowed running sum (`cumsum`).
    pub fn cumsum(&self, start: Option<f64>, end: Option<f64>) -> Result<Self> {
        self.0.cumsum(start, end).map(Self::wrap)
    }

    /// Windowed running trapezoid integral (`cumulative_integral`).
    pub fn cumulative_integral(&self, start: Option<f64>, end: Option<f64>) -> Result<Self> {
        self.0.cumulative_integral(start, end).map(Self::wrap)
    }

    /// Summer2 midpoint convention (`midpoint`).
    pub fn midpoint(&self) -> Result<Self> {
        self.0.midpoint().map(Self::wrap)
    }

    /// Rolling sum or mean (`rolling`).
    pub fn rolling(
        &self,
        window: usize,
        how: RollingHow,
        center: bool,
        min_periods: Option<usize>,
    ) -> Result<Self> {
        self.0
            .rolling(window, how, center, min_periods)
            .map(Self::wrap)
    }

    /// One integral per save interval (`integrate_intervals`).
    pub fn integrate_intervals(&self, rule: IntegrateRule) -> Result<Self> {
        self.0.integrate_intervals(rule).map(Self::wrap)
    }

    /// The integral over the whole window (`integrate`): the result is time-free.
    pub fn integrate(&self, rule: IntegrateRule) -> Result<Typed<Untimed, S>> {
        self.0.integrate(rule).map(Typed::wrap)
    }
}
