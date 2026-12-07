//! A model prepared for one parameter vector: the run tape has run, and the step tape is a
//! solvable ODE system with a reverse-mode (VJP) rule (spec sections 6.2-6.3).

use summer4_solve::{OdeSystem, OdeVjp};

use crate::compiled::CompiledModel;
use crate::error::ModelError;

type Result<T> = std::result::Result<T, ModelError>;

/// A [`CompiledModel`] with its run tape evaluated at one parameter vector.
///
/// It implements [`OdeSystem`] and [`OdeVjp`]. The `n_params` of the VJP is `n_h`, and the
/// `p_bar` of [`OdeVjp::rhs_vjp`] is the cotangent of the **hoisted vector `H`**, not of `p`;
/// [`Prepared::run_vjp`] carries it back to `p`.
#[derive(Debug)]
pub struct Prepared<'m> {
    model: &'m CompiledModel,
    p: Vec<f64>,
    h: Vec<f64>,
    y0: Vec<f64>,
    /// `y0` came from the caller: its cotangent is the caller's business.
    y0_explicit: bool,
    run_ws: Vec<f64>,
    /// Closed roots of a planned model, concatenated (card M5a).
    closed: Vec<f64>,
}

/// Scratch memory of one solve: the step workspace (constants and `H` filled) and its adjoint.
#[derive(Clone, Debug)]
pub struct StepWs {
    /// Forward values of the step tape.
    pub vals: Vec<f64>,
    /// Adjoints of the step tape (used by `rhs_vjp`).
    pub adj: Vec<f64>,
}

impl<'m> Prepared<'m> {
    pub(crate) fn new(model: &'m CompiledModel, p: &[f64], y0: Option<&[f64]>) -> Result<Self> {
        let expected = model.params().len();
        if p.len() != expected {
            return Err(ModelError::ParamLen {
                expected,
                got: p.len(),
            });
        }
        let n = model.n_states();
        if let Some(y0) = y0
            && y0.len() != n
        {
            return Err(ModelError::StateLen {
                expected: n,
                got: y0.len(),
            });
        }
        let rl = model.run_layout();
        if y0.is_none() && rl.y0.is_none() {
            return Err(ModelError::NoInitialPopulation);
        }
        let run = model.run_tape();
        let mut run_ws = run.new_ws::<f64>();
        run_ws[rl.p.range()].copy_from_slice(p);
        run.forward(&mut run_ws);
        let mut h = Vec::with_capacity(model.n_h());
        for s in &rl.h_slots {
            h.extend_from_slice(&run_ws[s.range()]);
        }
        let y0_explicit = y0.is_some();
        let y0 = match y0 {
            Some(y) => y.to_vec(),
            None => run_ws[rl.y0.expect("checked above").range()].to_vec(),
        };
        let closed = rl
            .closed
            .iter()
            .flat_map(|s| run_ws[s.range()].iter().copied())
            .collect();
        Ok(Prepared {
            model,
            closed,
            p: p.to_vec(),
            h,
            y0,
            y0_explicit,
            run_ws,
        })
    }

    /// The model.
    pub fn model(&self) -> &'m CompiledModel {
        self.model
    }

    /// The flat parameters this was prepared with.
    pub fn p(&self) -> &[f64] {
        &self.p
    }

    /// The hoisted vector `H(p)`.
    pub fn h(&self) -> &[f64] {
        &self.h
    }

    /// The initial state.
    pub fn y0(&self) -> &[f64] {
        &self.y0
    }

    /// The initial state of the solver: `y0` followed by one zero per accumulator state.
    pub fn solve_y0(&self) -> Vec<f64> {
        let mut v = self.y0.clone();
        v.resize(self.model.n_states() + self.model.n_acc(), 0.0);
        v
    }

    /// Copy `y` (model states, then accumulators) into the step workspace's input regions.
    fn write_y(&self, ws: &mut StepWs, y: &[f64]) {
        assert_eq!(
            y.len(),
            self.dim(),
            "y must have solver length dim() (model states, then accumulators; see solve_y0)"
        );
        let l = self.model.step_layout();
        let n = l.y.n();
        ws.vals[l.y.range()].copy_from_slice(&y[..n]);
        if let Some(a) = &l.acc {
            ws.vals[a.y.range()].copy_from_slice(&y[n..]);
        }
    }

    /// The closed roots' values (`PlanOptions::closed`), concatenated, in order.
    pub fn closed(&self) -> &[f64] {
        &self.closed
    }

    /// Write `t` and `y`, run the save tape and copy every request's slot into `s`
    /// (length `layout.width`). Does not allocate.
    ///
    /// `y` has solver length `dim()` (model states, then accumulators; see `solve_y0`).
    ///
    /// # Panics
    /// If the model has no save tape (build one with `CompiledModel::plan_saves`), or `y` is
    /// not of length `dim()`.
    pub fn save(&self, ws: &mut StepWs, t: f64, y: &[f64], s: &mut [f64]) {
        let st = self.model.save.as_ref().expect("model has no save tape");
        let l = self.model.step_layout();
        ws.vals[l.t.at(0)] = t;
        self.write_y(ws, y);
        st.tape.forward(&mut ws.vals);
        debug_assert_eq!(s.len(), st.layout.width);
        for r in st.layout.requests.values() {
            s[r.offset..r.offset + r.width].copy_from_slice(&ws.vals[r.slot.range()]);
        }
    }

    /// The vector-Jacobian product of [`Prepared::save`]: forward at `(t, y)`, seed every
    /// request slot with its part of `s_bar` (`+=`, since two requests can share a slot),
    /// reverse the whole save tape, then **accumulate** `y_bar += d/dy` and `h_bar += d/dH`.
    ///
    /// `y` and `y_bar` have solver length `dim()` (model states, then accumulators; see
    /// `solve_y0`).
    ///
    /// # Panics
    /// If the model has no save tape, or `y` is not of length `dim()`.
    pub fn save_vjp(
        &self,
        ws: &mut StepWs,
        t: f64,
        y: &[f64],
        s_bar: &[f64],
        y_bar: &mut [f64],
        h_bar: &mut [f64],
    ) {
        let st = self.model.save.as_ref().expect("model has no save tape");
        let l = self.model.step_layout();
        ws.vals[l.t.at(0)] = t;
        self.write_y(ws, y);
        st.tape.forward(&mut ws.vals);
        st.tape.zero_active_adj(&mut ws.adj);
        if let Some(a) = &l.acc {
            // No instruction reads `acc`, so a stale seed would survive `zero_active_adj`.
            ws.adj[a.y.range()].fill(0.0);
        }
        debug_assert_eq!(s_bar.len(), st.layout.width);
        for r in st.layout.requests.values() {
            for i in 0..r.width {
                ws.adj[r.slot.at(i)] += s_bar[r.offset + i];
            }
        }
        st.tape.reverse(&ws.vals, &mut ws.adj);
        let n = l.y.n();
        for (b, a) in y_bar[..n].iter_mut().zip(&ws.adj[l.y.range()]) {
            *b += a;
        }
        if let Some(acc) = &l.acc {
            for (b, a) in y_bar[n..].iter_mut().zip(&ws.adj[acc.y.range()]) {
                *b += a;
            }
        }
        for (b, a) in h_bar.iter_mut().zip(&ws.adj[l.h.range()]) {
            *b += a;
        }
    }

    /// Write `t` and `y` into `ws` and run the step tape forward. Read `dy`, the flow masses
    /// (`CompiledModel::flow_mass_slot`) and the captures from `ws.vals` afterwards.
    ///
    /// `y` has solver length `dim()` (model states, then accumulators; see `solve_y0`); panics
    /// otherwise.
    pub fn eval_step(&self, ws: &mut StepWs, t: f64, y: &[f64]) {
        let l = self.model.step_layout();
        ws.vals[l.t.at(0)] = t;
        self.write_y(ws, y);
        self.model.step_tape().forward(&mut ws.vals);
    }

    /// The reverse half of [`OdeVjp::rhs_vjp`]: zero the active adjoints, seed `dy` with `v`,
    /// reverse the step tape over the forward values in `ws.vals`, accumulate into `y_bar` and
    /// `p_bar`. Exact: a reverse never changes the forward values.
    fn step_reverse(&self, ws: &mut StepWs, v: &[f64], y_bar: &mut [f64], p_bar: &mut [f64]) {
        let l = self.model.step_layout();
        let step = self.model.step_tape();
        step.zero_active_adj(&mut ws.adj);
        let n = l.y.n();
        ws.adj[l.dy.range()].copy_from_slice(&v[..n]);
        if let Some(a) = &l.acc {
            // Two blocks can share one `dacc` slot (CSE interns identical segment sums), so
            // zero every slot first, then accumulate each block's seed.
            for (s, _) in &a.blocks {
                ws.adj[s.range()].fill(0.0);
            }
            for (s, off) in &a.blocks {
                let seed = &v[n + off..n + off + s.n()];
                for (d, x) in ws.adj[s.range()].iter_mut().zip(seed) {
                    *d += x;
                }
            }
        }
        step.reverse(&ws.vals, &mut ws.adj);
        // `y_bar[n..]` is not touched: no step instruction reads `acc`.
        for (b, a) in y_bar[..n].iter_mut().zip(&ws.adj[l.y.range()]) {
            *b += a;
        }
        for (b, a) in p_bar.iter_mut().zip(&ws.adj[l.h.range()]) {
            *b += a;
        }
    }

    /// Back-propagate cotangents of `H` and `y0` through the run tape to the flat parameters:
    /// `p_bar = (dH/dp)^T h_bar (+ (dy0/dp)^T y0_bar)`.
    ///
    /// With a `y0` supplied by the caller (`prepare_with_y0`) `y0_bar` is ignored: the caller
    /// owns that cotangent. With the model's own initial population (`prepare`), `y0_bar` seeds
    /// the adjoint of the `y0` slot.
    pub fn run_vjp(&self, h_bar: &[f64], y0_bar: &[f64]) -> Vec<f64> {
        self.run_vjp_full(h_bar, y0_bar, &[])
    }

    /// Whether `y0` was supplied by the caller (`prepare` with `Some(y0)`), so its cotangent is
    /// the caller's business.
    pub fn y0_is_explicit(&self) -> bool {
        self.y0_explicit
    }

    /// [`Prepared::run_vjp`] with a cotangent on the closed roots as well (`closed_bar` is
    /// [`Prepared::closed`]-shaped, or empty for none).
    ///
    /// # Panics
    /// If `h_bar`, `y0_bar` (when it is used) or a non-empty `closed_bar` has the wrong length.
    pub fn run_vjp_full(&self, h_bar: &[f64], y0_bar: &[f64], closed_bar: &[f64]) -> Vec<f64> {
        let rl = self.model.run_layout();
        assert_eq!(h_bar.len(), self.h.len(), "h_bar has the wrong length");
        let mut adj = vec![0.0; self.run_ws.len()];
        let mut o = 0;
        for s in &rl.h_slots {
            for i in 0..s.n() {
                adj[s.at(i)] += h_bar[o + i];
            }
            o += s.n();
        }
        if let (Some(s), false) = (rl.y0, self.y0_explicit) {
            assert_eq!(y0_bar.len(), s.n(), "y0_bar has the wrong length");
            for i in 0..s.n() {
                adj[s.at(i)] += y0_bar[i];
            }
        }
        if !closed_bar.is_empty() {
            assert_eq!(
                closed_bar.len(),
                self.closed.len(),
                "closed_bar has the wrong length"
            );
            let mut o = 0;
            for s in &rl.closed {
                for i in 0..s.n() {
                    adj[s.at(i)] += closed_bar[o + i];
                }
                o += s.n();
            }
        }
        self.model.run_tape().reverse(&self.run_ws, &mut adj);
        adj[rl.p.range()].to_vec()
    }
}

impl OdeSystem for Prepared<'_> {
    type Workspace = StepWs;

    fn dim(&self) -> usize {
        self.model.n_states() + self.model.n_acc()
    }

    fn error_dim(&self) -> usize {
        self.model.n_states()
    }

    fn workspace(&self) -> StepWs {
        let step = self.model.step_tape();
        let mut vals = step.new_ws::<f64>();
        vals[self.model.step_layout().h.range()].copy_from_slice(&self.h);
        StepWs {
            adj: vec![0.0; vals.len()],
            vals,
        }
    }

    fn rhs(&self, ws: &mut StepWs, t: f64, y: &[f64], dy: &mut [f64]) {
        self.eval_step(ws, t, y);
        let l = self.model.step_layout();
        let n = l.y.n();
        dy[..n].copy_from_slice(&ws.vals[l.dy.range()]);
        if let Some(a) = &l.acc {
            for (s, off) in &a.blocks {
                dy[n + off..n + off + s.n()].copy_from_slice(&ws.vals[s.range()]);
            }
        }
    }
}

impl OdeVjp for Prepared<'_> {
    fn n_params(&self) -> usize {
        self.model.n_h()
    }

    fn rhs_vjp(
        &self,
        ws: &mut StepWs,
        t: f64,
        y: &[f64],
        v: &[f64],
        y_bar: &mut [f64],
        p_bar: &mut [f64],
    ) {
        // Recompute the forward values at (t, y), then one reverse sweep seeded at `dy`.
        self.eval_step(ws, t, y);
        self.step_reverse(ws, v, y_bar, p_bar);
    }

    fn rhs_vjp_after_rhs(
        &self,
        ws: &mut StepWs,
        t: f64,
        y: &[f64],
        v: &[f64],
        y_bar: &mut [f64],
        p_bar: &mut [f64],
    ) {
        let l = self.model.step_layout();
        debug_assert_eq!(
            ws.vals[l.t.at(0)].to_bits(),
            t.to_bits(),
            "rhs_vjp_after_rhs: t mismatch: ws.t={:e} vs t={:e}",
            ws.vals[l.t.at(0)],
            t
        );
        debug_assert_eq!(
            y.len(),
            self.dim(),
            "rhs_vjp_after_rhs: y length mismatch: {} vs {}",
            y.len(),
            self.dim()
        );
        for (i, (&a, &b)) in ws.vals[l.y.range()].iter().zip(y).enumerate() {
            debug_assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "rhs_vjp_after_rhs: y[{i}] mismatch: ws={a:e} vs y={b:e}"
            );
        }
        self.step_reverse(ws, v, y_bar, p_bar);
    }
}
