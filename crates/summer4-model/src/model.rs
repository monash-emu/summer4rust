//! The flow-model builder (`FlowModel`, spec section 3.2) and the actualized model that
//! `compile` builds first (spec section 4.1-4.2). Lowering to tapes is card M2.

use std::collections::BTreeMap;
use std::sync::Arc;

use summer4_expr::{Expr, FlowReduce, ParamLayout, ParamPath, Step, flow_ref};
use summer4_taxonomy::{Property, PropertyMap, Selector, str_repr};

use crate::actualize::actualize;
use crate::adjust::Adjustment;
use crate::compiled::{CompiledModel, Source};
use crate::error::ModelError;
use crate::flow::{Flow, FlowEdges};
use crate::init::InitialPopulation;
use crate::lower::lower_model;
use crate::topo::{CaptureInfo, check_flow_stages, collect_captures, topo_sort};

type Result<T> = std::result::Result<T, ModelError>;

/// A reference to a declared flow, for use in later rate expressions.
#[derive(Clone, Debug)]
pub struct FlowHandle {
    name: Arc<str>,
}

impl FlowHandle {
    /// The flow's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The flow's per-edge mass (`FlowRef(name)`).
    pub fn mass(&self) -> Expr<Step> {
        flow_ref(&self.name, FlowReduce::Identity)
    }

    /// The flow's total mass (`FlowRef(name).sum_by()`).
    pub fn sum(&self) -> Expr<Step> {
        flow_ref(&self.name, FlowReduce::Sum)
    }

    /// The flow's mass summed over the traits of `p` (`FlowRef(name).sum_by(p)`).
    pub fn sum_by(&self, p: &Property) -> Expr<Step> {
        flow_ref(&self.name, FlowReduce::SumBy(p.name_arc().clone()))
    }
}

/// Options of [`FlowModel::actualize`] (and, later, `compile`).
#[derive(Clone, Debug)]
pub struct CompileOptions {
    /// Reject a flow that moves people along a property no selector binds (default `true`).
    pub strict_pairing: bool,
    /// Declared shapes of array parameters (break N6); unused until lowering.
    pub param_shapes: BTreeMap<ParamPath, Vec<usize>>,
    /// Tape lowering and interpreter switches of the performance track (decision D-perf-1).
    /// The default is the fast tape; [`TapeOptions::reference`] is the original interpreter.
    pub tape: TapeOptions,
}

impl Default for CompileOptions {
    fn default() -> Self {
        CompileOptions {
            strict_pairing: true,
            param_shapes: BTreeMap::new(),
            tape: TapeOptions::default(),
        }
    }
}

/// Lowering, interpreter and solver switches of the performance track (specs perf-phase-a.md,
/// perf-phase-b.md, perf-phase-c.md and perf-phase-d.md). Every default-on rewrite keeps forward
/// values and gradients bit for bit against the reference interpreter, except the one documented
/// edge case of [`TapeOptions::slice_save_tape`]. The switches exist for equivalence tests, A/B
/// timing and bisecting.
///
/// Where a fast kernel or lowering does not exist yet, the corresponding switch has no effect and
/// the reference behaviour runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TapeOptions {
    /// Run the slice kernels; `false` runs the reference interpreter (`tape/reference.rs`).
    pub fast_kernels: bool,
    /// Lower each flow's mass and its `dy` updates to one `FlowAccum`.
    pub fuse_flows: bool,
    /// Lower `MatVec` of a constant or run-stage matrix to `MatVecT` over a transposed copy.
    pub matvec_transpose: bool,
    /// Don't emit a `Gather` whose index is the identity over its whole source.
    pub elide_identity_gather: bool,
    /// Fold `Unary` and `Binary` instructions whose operands are all constants, and lower a
    /// masked `Multiply` adjustment by a finite literal to one `Mul` by a per-edge constant
    /// factor (spec perf-phase-b.md section 5). Exact on every `f64` path. In a `Dual64` forward a
    /// folded constant has tangent exactly 0, where the unfolded instruction would compute
    /// `partial × 0` (NaN when the partial is infinite).
    pub fold_constants: bool,
    /// Solver: the adjoint reuses stage evaluations (`SolverKernels::reuse_stages`). Exact.
    pub solver_reuse_stages: bool,
    /// Solver: vectorisable stage loops (`SolverKernels::vector_loops`). Exact.
    pub solver_vector_loops: bool,
    /// Fast reverse: answer `Tape::slot_active` from prefix counts of the activity array (O(1))
    /// instead of scanning the slot (spec perf-phase-c.md section 4). Exact: same boolean.
    pub activity_index: bool,
    /// Lower each run of `Binary(Mul)` instructions (each optionally followed by its
    /// `MaskSelect`) to one `MulChain` (spec perf-phase-c.md section 5). Exact.
    pub fuse_mul_chains: bool,
    /// Fast `MatVecT` forward and `MatVec`/`MatVecT` reverse `x` pass with a register-resident
    /// accumulator for a side of 2 to 16 (spec perf-phase-c.md section 6). Exact.
    pub matvec_blocked: bool,
    /// Card D2 (spec perf-phase-d.md section 4): the save tape keeps only the instructions the save
    /// requests read (a backward liveness slice of the step tape plus save suffix). Forward values
    /// of every request slot are unchanged bit for bit; the save VJP drops only reverse terms whose
    /// cotangent is exactly zero. `false`: the save tape is the whole step tape plus the suffix.
    ///
    /// Edge case (D-perf-10): when a removed instruction's forward values are non-finite, or it
    /// divides by zero, the full tape's zero-cotangent reverse can produce NaN in `y_bar` /
    /// `h_bar` (refused by the failure rule) while the sliced tape stays finite. This can only
    /// happen in a branch the saves do not read.
    pub slice_save_tape: bool,
}

impl Default for TapeOptions {
    /// The fast tape: every optimisation on.
    fn default() -> Self {
        TapeOptions {
            fast_kernels: true,
            fuse_flows: true,
            matvec_transpose: true,
            elide_identity_gather: true,
            fold_constants: true,
            solver_reuse_stages: true,
            solver_vector_loops: true,
            activity_index: true,
            fuse_mul_chains: true,
            matvec_blocked: true,
            slice_save_tape: true,
        }
    }
}

impl TapeOptions {
    /// Today's lowering and interpreter (every switch off).
    pub fn reference() -> Self {
        TapeOptions {
            fast_kernels: false,
            fuse_flows: false,
            matvec_transpose: false,
            elide_identity_gather: false,
            fold_constants: false,
            solver_reuse_stages: false,
            solver_vector_loops: false,
            activity_index: false,
            fuse_mul_chains: false,
            matvec_blocked: false,
            slice_save_tape: false,
        }
    }

    /// The solver kernels these options select.
    pub(crate) fn solver_kernels(&self) -> summer4_solve::SolverKernels {
        let mut k = summer4_solve::SolverKernels::default();
        k.reuse_stages = self.solver_reuse_stages;
        k.vector_loops = self.solver_vector_loops;
        k
    }
}

/// Named flows over one property map.
#[derive(Clone, Debug)]
pub struct FlowModel {
    pmap: Arc<PropertyMap>,
    flows: Vec<Flow>,
    /// Initial population (set by `set_initial_population` in `init.rs`).
    pub(crate) init: Option<InitialPopulation>,
}

/// Every flow of a model resolved against its map, in topological order, with capture metadata.
#[derive(Clone, Debug)]
pub struct ActualizedModel {
    /// The compartment map the flows were resolved against.
    pub pmap: Arc<PropertyMap>,
    /// Flows in topological order.
    pub flows: Vec<FlowEdges>,
    /// Flow names in topological order.
    pub order: Vec<Arc<str>>,
    /// Captures in first-sight order.
    pub captures: Vec<CaptureInfo>,
}

impl ActualizedModel {
    /// The actualized flow called `name`.
    pub fn flow(&self, name: &str) -> Option<&FlowEdges> {
        self.flows.iter().find(|f| &*f.name == name)
    }
}

impl FlowModel {
    /// An empty model over `pmap`.
    pub fn new(pmap: PropertyMap) -> Self {
        FlowModel {
            pmap: Arc::new(pmap),
            flows: Vec::new(),
            init: None,
        }
    }

    /// The compartment map.
    pub fn pmap(&self) -> &PropertyMap {
        &self.pmap
    }

    /// The declared flows, in declaration order.
    pub fn flows(&self) -> &[Flow] {
        &self.flows
    }

    /// Register a named flow. Names must be unique.
    pub fn add_flow(&mut self, flow: impl Into<Flow>) -> Result<FlowHandle> {
        let flow = flow.into();
        if self.flows.iter().any(|f| f.name() == flow.name()) {
            return Err(ModelError::DuplicateFlow {
                name: str_repr(flow.name()),
            });
        }
        let handle = FlowHandle {
            name: flow.name().clone(),
        };
        self.flows.push(flow);
        Ok(handle)
    }

    fn index_of(&self, name: &str) -> Result<usize> {
        self.flows
            .iter()
            .position(|f| &**f.name() == name)
            .ok_or_else(|| ModelError::UnknownFlow {
                name: str_repr(name),
                known: self
                    .flows
                    .iter()
                    .map(|f| str_repr(f.name()))
                    .collect::<Vec<_>>()
                    .join(", "),
            })
    }

    /// The declared flow called `name`.
    pub fn flow(&self, name: &str) -> Result<&Flow> {
        Ok(&self.flows[self.index_of(name)?])
    }

    /// Mutable access to a declared flow (replaces `update_flow`).
    pub fn flow_mut(&mut self, name: &str) -> Result<&mut Flow> {
        let i = self.index_of(name)?;
        Ok(&mut self.flows[i])
    }

    /// Append adjustments to a declared flow; precedence decides evaluation order.
    pub fn adjust_flow(&mut self, name: &str, adj: Vec<Adjustment>) -> Result<FlowHandle> {
        if adj.is_empty() {
            return Err(ModelError::AdjustNeedsOne);
        }
        let flow = self.flow_mut(name)?;
        flow.adjust_mut().extend(adj);
        Ok(FlowHandle {
            name: flow.name().clone(),
        })
    }

    /// Stratify the model's map in place. Declared flows re-resolve at `actualize`/`compile`
    /// time, so errors surface there, as in summer4.
    pub fn stratify(&mut self, prop: Property, where_: Option<Selector>) -> Result<()> {
        self.pmap = Arc::new(self.pmap.stratify(&prop, where_.as_ref())?);
        Ok(())
    }

    /// Resolve every flow against the map, order them topologically, check stages and collect
    /// captures (the front half of `compile`).
    pub fn actualize(&self, opts: &CompileOptions) -> Result<ActualizedModel> {
        if self.flows.is_empty() {
            return Err(ModelError::NoFlows);
        }
        let resolved = self
            .flows
            .iter()
            .map(|f| actualize(f, &self.pmap, opts.strict_pairing))
            .collect::<Result<Vec<_>>>()?;
        check_flow_stages(&resolved)?;
        let flows = topo_sort(resolved)?;
        let captures = collect_captures(&flows, &self.pmap)?;
        let order = flows.iter().map(|f| f.name.clone()).collect();
        Ok(ActualizedModel {
            pmap: self.pmap.clone(),
            flows,
            order,
            captures,
        })
    }

    /// Compile to a [`CompiledModel`]: actualize, order, lower to the run and step tapes
    /// (spec section 4). The flat parameter layout is the sorted set of parameter paths read by
    /// the flows' expressions, with shapes from `opts.param_shapes` (scalar by default).
    ///
    /// An initial population, when set, is appended to the run tape (`InitY0`), so
    /// `CompiledModel::prepare` needs no explicit `y0`; its parameters join the layout.
    pub fn compile(&self, opts: &CompileOptions) -> Result<CompiledModel> {
        let am = self.actualize(opts)?;
        let paths = model_param_paths(&am, self.init.as_ref());
        let params = ParamLayout::new(paths, &opts.param_shapes)?;
        let lowered = lower_model(&am, &params, self.init.as_ref(), None, opts.tape)?;
        let analysis = crate::diagnostics::analyze(&am.flows, self.init.as_ref(), &params, &[]);
        let mut cm = CompiledModel::new(
            am.pmap.clone(),
            params,
            am.order.clone(),
            am.flows.clone(),
            lowered,
        );
        cm.analysis = analysis;
        cm.src = Some(Arc::new(Source {
            am,
            init: self.init.clone(),
            opts: opts.clone(),
        }));
        Ok(cm)
    }
}

/// Every parameter path read by the flows' expressions and the initial population.
pub(crate) fn model_param_paths(
    am: &ActualizedModel,
    init: Option<&InitialPopulation>,
) -> std::collections::BTreeSet<ParamPath> {
    let mut paths: std::collections::BTreeSet<ParamPath> = am
        .flows
        .iter()
        .flat_map(|f| f.roots())
        .flat_map(|r| r.param_paths())
        .collect();
    if let Some(pop) = init {
        paths.extend(pop.param_paths());
    }
    paths
}
