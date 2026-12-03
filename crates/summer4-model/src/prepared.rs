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
        Ok(Prepared {
            model,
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

    /// Write `t` and `y` into `ws` and run the step tape forward. Read `dy`, the flow masses
    /// (`CompiledModel::flow_mass_slot`) and the captures from `ws.vals` afterwards.
    pub fn eval_step(&self, ws: &mut StepWs, t: f64, y: &[f64]) {
        let l = self.model.step_layout();
        ws.vals[l.t.at(0)] = t;
        ws.vals[l.y.range()].copy_from_slice(y);
        self.model.step_tape().forward(&mut ws.vals);
    }

    /// Back-propagate cotangents of `H` and `y0` through the run tape to the flat parameters:
    /// `p_bar = (dH/dp)^T h_bar (+ (dy0/dp)^T y0_bar)`.
    ///
    /// With a `y0` supplied by the caller (`prepare_with_y0`) `y0_bar` is ignored: the caller
    /// owns that cotangent. With the model's own initial population (`prepare`), `y0_bar` seeds
    /// the adjoint of the `y0` slot.
    pub fn run_vjp(&self, h_bar: &[f64], y0_bar: &[f64]) -> Vec<f64> {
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
        self.model.run_tape().reverse(&self.run_ws, &mut adj);
        adj[rl.p.range()].to_vec()
    }
}

impl OdeSystem for Prepared<'_> {
    type Workspace = StepWs;

    fn dim(&self) -> usize {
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
        dy.copy_from_slice(&ws.vals[self.model.step_layout().dy.range()]);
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
        let l = self.model.step_layout();
        ws.adj.fill(0.0);
        ws.adj[l.dy.range()].copy_from_slice(v);
        self.model.step_tape().reverse(&ws.vals, &mut ws.adj);
        for (b, a) in y_bar.iter_mut().zip(&ws.adj[l.y.range()]) {
            *b += a;
        }
        for (b, a) in p_bar.iter_mut().zip(&ws.adj[l.h.range()]) {
            *b += a;
        }
    }
}
