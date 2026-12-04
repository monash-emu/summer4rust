//! Errors of the expression crate, each carrying summer4's exception class and message (B11).

use std::sync::Arc;

use summer4_taxonomy::{PyExc, TaxonomyError, str_repr, tuple_repr};

use crate::param::ParamPath;
use crate::stage::StageKind;

/// Python `repr` of a shape tuple: `(3,)`, `(2, 3)`, `()`.
pub fn shape_repr(shape: &[usize]) -> String {
    match shape.len() {
        1 => format!("({},)", shape[0]),
        _ => {
            let items: Vec<String> = shape.iter().map(ToString::to_string).collect();
            format!("({})", items.join(", "))
        }
    }
}

fn cubic_note(rule: &str) -> &'static str {
    if rule == "spline" { " (cubic)" } else { "" }
}

/// Every error of `summer4-expr`. `to_string()` equals summer4's message where one exists.
#[derive(thiserror::Error, Clone, PartialEq, Debug)]
#[allow(missing_docs)]
pub enum ExprError {
    #[error(transparent)]
    Taxonomy(#[from] TaxonomyError),
    #[error("breakpoints must be non-empty.")]
    EmptyBreakpoints,
    #[error("values must be non-empty.")]
    EmptyValues,
    #[error("breakpoints must be strictly increasing.")]
    BreakpointsNotIncreasing,
    #[error("{name} requires len(values) == len(breakpoints); got {values} vs {breakpoints}.")]
    InterpLengths {
        name: &'static str,
        values: usize,
        breakpoints: usize,
    },
    #[error(
        "step requires len(values) == len(breakpoints) + 1; got {values} vs {breakpoints} + 1."
    )]
    StepLengths { values: usize, breakpoints: usize },
    #[error("sigmoidal requires at least two breakpoints.")]
    SigmoidalNeedsTwo,
    #[error("clip requires a lower bound, an upper bound, or both.")]
    ClipNoBounds,
    #[error("TableInterp requires at least one time.")]
    TableNoTimes,
    #[error("TableInterp values must have shape (n_times, n_traits), got {}.", shape_repr(.shape))]
    TableValuesNotMatrix { shape: Vec<usize> },
    #[error("TableInterp has {cols} columns but property {} has traits {}.", str_repr(.property), tuple_repr(.traits))]
    TableColumns {
        cols: usize,
        property: String,
        traits: Vec<String>,
    },
    #[error("step TableInterp requires len(values) == len(times) + 1; got {rows} vs {times} + 1.")]
    TableStepRows { rows: usize, times: usize },
    #[error("{kind} TableInterp requires at least two times.")]
    TableTwoTimes { kind: &'static str },
    #[error(
        "{kind} TableInterp requires one value row per time; got {rows} rows and {times} times."
    )]
    TableRows {
        kind: &'static str,
        rows: usize,
        times: usize,
    },
    #[error("TableInterp times must be strictly increasing.")]
    TableTimesNotIncreasing,
    #[error(
        "Lookup table must be an array-valued rate expression (a Param, an array, or a value computed from the parameters), got the scalar {value}."
    )]
    LookupScalarTable { value: String },
    #[error("array data has {len} elements but shape {} needs {need}.", shape_repr(.shape))]
    ShapeData {
        shape: Vec<usize>,
        len: usize,
        need: usize,
    },
    #[error("expression of stage {found:?} cannot be used where stage {wanted:?} is required.")]
    StageMismatch { found: StageKind, wanted: StageKind },
    #[error(
        "Op {} has no jax.numpy equivalent. Use a NumPy ufunc name (for example 'sin'), or a summer4 spelling such as 'mul', 'sub', 'div', 'pow', 'neg' or 'abs'.",
        str_repr(.name)
    )]
    UnknownOp { name: String },
    #[error(
        "Op {} cannot be a rate. Boolean and integer masks belong to Selector, not rate arithmetic, and 'matmul' is reserved for GroupedRate's @ operator. Refused: {}.",
        str_repr(.name),
        crate::ops::DENY_OPS.join(", ")
    )]
    DeniedOp { name: String },
    #[error("GroupedRate groupings differ: ({a}) vs ({b}).")]
    GroupingsDiffer { a: String, b: String },
    #[error("Incompatible value kinds {a} and {b}.")]
    IncompatibleKinds { a: String, b: String },
    #[error("A record-valued result can only be consumed by Field.")]
    RecordKind,
    #[error("Lookup index must be a scalar, got {kind}.")]
    LookupIndexNotScalar { kind: String },
    #[error("Lookup table must be an array of at least one axis, got {kind}.")]
    LookupTableKind { kind: String },
    #[error("Interp values must be all scalars or all arrays of one length, got {kinds}.")]
    InterpValueKinds { kinds: String },
    #[error("Interp breakpoints and argument must be scalars, got {kind}.")]
    InterpBreakpointKinds { kind: String },
    #[error("Capture({}) inner must evaluate to GroupedRate, got {got}.", str_repr(.name))]
    CaptureNotGrouped { name: String, got: String },
    #[error("Unknown field {} of a record-valued call.", str_repr(.name))]
    UnknownField { name: String },
    #[error("Field {} applied to a value that is not a record, got {kind}.", str_repr(.name))]
    FieldOnNonRecord { name: String, kind: String },
    #[error("Item index {index} is out of range for an array whose first axis has length {len}.")]
    ItemIndex { index: usize, len: usize },
    #[error("Item applied to a value that is not an array, got {kind}.")]
    ItemOnNonArray { kind: String },
    #[error("Unknown flow {}.", str_repr(.name))]
    UnknownFlow { name: String },
    #[error("Kind inference is not defined for post-stage node {node}.")]
    PostKind { node: &'static str },
    #[error(
        "A post-stage expression cannot go through {node}: only arithmetic, unary functions and \
         post operations apply to outputs."
    )]
    PostUnsupported { node: String },
    #[error("Parameters have no field {}.", .path.py_repr())]
    MissingParam { path: ParamPath },
    #[error("Parameter {} has shape {}, expected {}.", .path.py_repr(), shape_repr(.got), shape_repr(.expected))]
    ParamShape {
        path: ParamPath,
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    #[error("Unexpected parameter {}.", .path.py_repr())]
    ExtraParam { path: ParamPath },
    #[error("A parameter path needs at least one component.")]
    EmptyParamPath,
    #[error("Function {name:?} is already registered.")]
    DuplicateFn { name: Arc<str> },
    #[error("Unknown function {name:?}; registered functions: {}.", .known.join(", "))]
    UnknownFn { name: String, known: Vec<String> },
    #[error(
        "staircase needs at least one time and exactly one more level than times, got {times} times and {levels} levels."
    )]
    StaircaseLengths { times: usize, levels: usize },
    #[error("Hermite order must be 0, 1 or 2, got {order}.")]
    HermiteOrder { order: u8 },
    #[error("{rule} is implemented for order={max}{} only", cubic_note(.rule))]
    RuleOrder { rule: Arc<str>, order: u8, max: u8 },
    #[error("Hermite interpolation requires at least two breakpoints, got {n}.")]
    HermiteTooFewKnots { n: usize },
    #[error("Hermite knots are inconsistent: {detail}.")]
    HermiteKinds { detail: String },
    #[error("Function {name} takes {expected} arguments, got {got}.")]
    ArityMismatch {
        name: Arc<str>,
        expected: usize,
        got: usize,
    },
    #[error(
        "ForceOfInfection kind=FOIKind.GENERALISED requires exponent= (a float, Param, or other rate expression)."
    )]
    FoiNeedsExponent,
    #[error(
        "ForceOfInfection exponent= is only valid with kind=FOIKind.GENERALISED, not kind={kind}."
    )]
    FoiExponentNotAllowed { kind: String },
    #[error(
        "ForceOfInfection mixing= needs group_by=: with group_by=None the whole population is one group, so there is nothing to mix between."
    )]
    FoiMixingNeedsGroupBy,
    #[error("MixingMatrix property {} does not match ForceOfInfection group_by {}.", str_repr(.mixing), str_repr(.group_by))]
    FoiMixingProperty { mixing: String, group_by: String },
    #[error("MixingMatrix for {} expects shape ({n}, {n}), got {}.", str_repr(.prop), shape_repr(.got))]
    MixingShape {
        prop: String,
        n: usize,
        got: Vec<usize>,
    },
    #[error("MixingMatrix for {}: cannot normalize rows with a zero sum.", str_repr(.prop))]
    MixingZeroRow { prop: String },
}

impl ExprError {
    /// The Python exception class summer4 raises for this error.
    pub fn py_exc(&self) -> PyExc {
        use ExprError::*;
        match self {
            Taxonomy(e) => e.py_exc(),
            MissingParam { .. } | UnknownField { .. } | UnknownFlow { .. } | UnknownFn { .. } => {
                PyExc::KeyError
            }
            LookupScalarTable { .. }
            | CaptureNotGrouped { .. }
            | StageMismatch { .. }
            | FieldOnNonRecord { .. }
            | ItemOnNonArray { .. }
            | RecordKind => PyExc::TypeError,
            _ => PyExc::ValueError,
        }
    }
}
