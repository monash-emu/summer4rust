//! Named Rust functions. **Stub from card E1**: only the erased function trait and `FnRef` that
//! `Node::Call` and `FoiKind::Custom` need to compile (spec §2.8). Card E2 adds
//! `ElementwiseFn`, `ArrayFn`, the wrappers, `Registry` and `register_fn!`.

use std::fmt;
use std::sync::Arc;

use crate::error::ExprError;
use crate::kind::Kind;

/// An erased registry function (the object-safe face of `ElementwiseFn` / `ArrayFn`).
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
