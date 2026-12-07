//! Card X0 (spec cumulative-outputs.md section 6.1): the error norm covers only the leading
//! `error_dim` components; trailing components (hidden accumulators) do not affect the steps.

use summer4_solve::*;

/// `dy = -y`, dimension 1.
struct Decay;

impl OdeSystem for Decay {
    type Workspace = ();
    fn dim(&self) -> usize {
        1
    }
    fn workspace(&self) {}
    fn rhs(&self, _ws: &mut (), _t: f64, y: &[f64], dy: &mut [f64]) {
        dy[0] = -y[0];
    }
}

/// `dy0 = -y0`, `dy1 = 50 cos(50 t)` (so `y1 = sin(50 t)`), dimension 2 with the error norm
/// over the first component only.
struct DecayWithTrailing;

impl OdeSystem for DecayWithTrailing {
    type Workspace = ();
    fn dim(&self) -> usize {
        2
    }
    fn error_dim(&self) -> usize {
        1
    }
    fn workspace(&self) {}
    fn rhs(&self, _ws: &mut (), t: f64, y: &[f64], dy: &mut [f64]) {
        dy[0] = -y[0];
        dy[1] = 50.0 * (50.0 * t).cos();
    }
}

fn spec() -> SolveSpec {
    let mut spec = SolveSpec::new(0.0, 10.0, 0.1, (0..=10).map(f64::from).collect());
    spec.control = StepControl::Pid(PidController::with_tolerances(1e-6, 1e-9));
    spec
}

#[test]
fn error_dim_excludes_trailing_states() {
    let a = solve(&Decay, &mut (), &[1.0], &spec());
    let b = solve(&DecayWithTrailing, &mut (), &[1.0, 0.0], &spec());
    assert_eq!(a.stats.accepted, b.stats.accepted);
    assert_eq!(a.stats.rejected, b.stats.rejected);
    assert_eq!(a.stats.rhs_evals, b.stats.rhs_evals);
    for i in 0..=10 {
        assert_eq!(
            a.y(i)[0].to_bits(),
            b.y(i)[0].to_bits(),
            "save {i} of y0 differs"
        );
    }
    assert_eq!(a.max_err_norm.to_bits(), b.max_err_norm.to_bits());
}

#[test]
fn error_dim_default_is_dim() {
    assert_eq!(Decay.error_dim(), Decay.dim());
    assert_eq!(DecayWithTrailing.error_dim(), 1);
}
