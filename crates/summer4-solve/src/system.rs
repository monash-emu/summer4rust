//! The traits a model implements to be solved.

/// An ODE system `dy/dt = f(t, y; p)` over a flat `f64` state.
///
/// Scratch memory lives in a caller-owned [`OdeSystem::Workspace`], so `rhs` takes `&self` and
/// one system value can be shared between threads (each thread owns its workspace).
pub trait OdeSystem {
    /// Scratch space for [`OdeSystem::rhs`] (and [`OdeVjp::rhs_vjp`]). Use `()` if none is needed.
    type Workspace;
    /// Number of state variables.
    fn dim(&self) -> usize;
    /// Leading components that enter the error norm (spec cumulative-outputs.md section 3.3).
    /// Must not exceed [`OdeSystem::dim`] (a larger value makes the solve return an invalid-input
    /// `Solution`); the default is every component.
    fn error_dim(&self) -> usize {
        self.dim()
    }
    /// Create a workspace. Called once per solve (or by the caller); never inside the step loop.
    fn workspace(&self) -> Self::Workspace;
    /// Write `f(t, y)` into `dy` (`dy.len() == y.len() == self.dim()`); `dy` is overwritten.
    fn rhs(&self, ws: &mut Self::Workspace, t: f64, y: &[f64], dy: &mut [f64]);
}

/// A system that can also back-propagate cotangents (reverse mode), for the discrete adjoint.
pub trait OdeVjp: OdeSystem {
    /// Number of parameters `p` that [`OdeVjp::rhs_vjp`] differentiates with respect to.
    fn n_params(&self) -> usize;
    /// Accumulate cotangents of `dy = f(t, y; p)`: `y_bar += (df/dy)^T v`, `p_bar += (df/dp)^T v`.
    ///
    /// Both outputs are **added to**, never overwritten. `p_bar.len() == self.n_params()`.
    fn rhs_vjp(
        &self,
        ws: &mut Self::Workspace,
        t: f64,
        y: &[f64],
        v: &[f64],
        y_bar: &mut [f64],
        p_bar: &mut [f64],
    );

    /// [`OdeVjp::rhs_vjp`] for a workspace that already holds the forward evaluation at
    /// `(t, y)`: `ws` was last passed to [`OdeSystem::rhs`] with bitwise these `t` and `y`, and
    /// since then only to `rhs_vjp_after_rhs` (any number of times). An implementation may then
    /// skip its forward recomputation. The result must be bitwise what `rhs_vjp(ws, t, y, v, ..)`
    /// would give. Both outputs are **added to**.
    ///
    /// The default calls `rhs_vjp` (recomputes), which is always correct.
    fn rhs_vjp_after_rhs(
        &self,
        ws: &mut Self::Workspace,
        t: f64,
        y: &[f64],
        v: &[f64],
        y_bar: &mut [f64],
        p_bar: &mut [f64],
    ) {
        self.rhs_vjp(ws, t, y, v, y_bar, p_bar)
    }
}
