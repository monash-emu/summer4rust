//! [`Observation`]: how an [`OutputSet`](crate::OutputSet) computes quadratures of flow masses
//! (spec `docs/specs/cumulative-outputs.md` section 2.1).

/// How an `OutputSet` computes quadratures of flow masses (spec cumulative-outputs.md).
///
/// The default is `Exact` (decision D-phase5-1); `Trapezoid` is the switch for parity with summer4
/// (spec cumulative-outputs.md section 5.1).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Observation {
    /// Exact integrals from hidden accumulator states (the default; decision D-phase5-1).
    #[default]
    Exact,
    /// summer4's rule: trapezoid or Simpson on the saved rates. Bitwise the pre-Phase-5 outputs.
    Trapezoid,
}
