//! [`Observation`]: how an [`OutputSet`](crate::OutputSet) computes quadratures of flow masses
//! (spec `docs/specs/cumulative-outputs.md` section 2.1).

/// How an `OutputSet` computes quadratures of flow masses (spec cumulative-outputs.md).
///
/// The default becomes `Exact` in card X4; until then it is `Trapezoid`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Observation {
    /// Exact integrals from hidden accumulator states (the default; decision D-phase5-1).
    Exact,
    /// summer4's rule: trapezoid or Simpson on the saved rates. Bitwise the pre-Phase-5 outputs.
    #[default]
    Trapezoid,
}
