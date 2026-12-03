//! Stages `Run <: Step <: Post` as sealed marker types (decision 0001), and the runtime stage of
//! an untyped node.

use std::collections::HashMap;

use crate::node::{Node, NodeRef};

mod sealed {
    pub trait Sealed {}
}

/// The runtime value of a stage.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum StageKind {
    /// Depends on parameters only; evaluated once per run.
    Run = 0,
    /// Depends on time or state; evaluated at every step.
    Step = 1,
    /// Depends on saved solver output; evaluated after the solve.
    Post = 2,
}

/// A stage marker: [`Run`], [`Step`] or [`Post`]. Sealed.
pub trait Stage: sealed::Sealed + Copy + Send + Sync + 'static {
    /// The runtime stage.
    const KIND: StageKind;
}

/// Run stage marker.
#[derive(Clone, Copy, Debug)]
pub struct Run;
/// Step stage marker.
#[derive(Clone, Copy, Debug)]
pub struct Step;
/// Post stage marker.
#[derive(Clone, Copy, Debug)]
pub struct Post;

impl sealed::Sealed for Run {}
impl sealed::Sealed for Step {}
impl sealed::Sealed for Post {}
impl Stage for Run {
    const KIND: StageKind = StageKind::Run;
}
impl Stage for Step {
    const KIND: StageKind = StageKind::Step;
}
impl Stage for Post {
    const KIND: StageKind = StageKind::Post;
}

/// The stage of a binary operation on `Self` and `B`: the later of the two.
pub trait Join<B: Stage>: Stage {
    /// `max(Self, B)`.
    type Out: Stage;
}

/// `A <: B`: a value of stage `A` can be used where stage `B` is expected.
pub trait AtMost<B: Stage>: Stage {}

macro_rules! join {
    ($a:ident, $b:ident => $o:ident) => {
        impl Join<$b> for $a {
            type Out = $o;
        }
    };
}
join!(Run, Run => Run);
join!(Run, Step => Step);
join!(Run, Post => Post);
join!(Step, Run => Step);
join!(Step, Step => Step);
join!(Step, Post => Post);
join!(Post, Run => Post);
join!(Post, Step => Post);
join!(Post, Post => Post);

impl AtMost<Run> for Run {}
impl AtMost<Step> for Run {}
impl AtMost<Post> for Run {}
impl AtMost<Step> for Step {}
impl AtMost<Post> for Step {}
impl AtMost<Post> for Post {}

/// Per-compile memo for [`stage_with`], keyed by node address.
pub type StageMemo = HashMap<*const Node, StageKind>;

/// The runtime stage of `node` (port of `stages.py:100-118` plus post nodes).
pub fn stage(node: &NodeRef) -> StageKind {
    stage_with(node, &mut StageMemo::new())
}

/// [`stage`] with a caller-held memo, so a whole model's trees are classified once.
pub fn stage_with(node: &Node, memo: &mut StageMemo) -> StageKind {
    let key = node as *const Node;
    if let Some(k) = memo.get(&key) {
        return *k;
    }
    let k = match node {
        Node::Const(_) | Node::ArrayConst(_) | Node::Param(_) => StageKind::Run,
        Node::Time
        | Node::State
        | Node::FlowRef { .. }
        | Node::Reduce { .. }
        | Node::Capture { .. }
        | Node::Foi(_) => StageKind::Step,
        Node::Saved(_) | Node::OutputRef(_) | Node::PostOp { .. } => StageKind::Post,
        _ => node
            .children()
            .into_iter()
            .map(|c| stage_with(c, memo))
            .max()
            .unwrap_or(StageKind::Run),
    };
    memo.insert(key, k);
    k
}
