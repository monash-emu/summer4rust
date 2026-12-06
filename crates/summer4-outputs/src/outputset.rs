//! [`OutputSet`]: named post-stage outputs over a run's saves, with summer2-style requests as
//! sugar (spec §6.2; summer4 `results/outputset.py`).
//!
//! Each name holds an `Expr<Post>` (coerced: a step operand is a saved-expression leaf, a run operand a closed root). [`OutputSet::plan`] adds one save request per distinct saved
//! quantity the expressions read; [`OutputSet::evaluate`] computes outputs from a
//! [`RawResult`] by running each expression eagerly (see [`crate::postexpr`]).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use summer4_expr::post::Quantity;
use summer4_expr::stage::{StageKind, stage};
use summer4_expr::{Expr, NodeRef, Post, compartments, flow_mass, output_ref};
use summer4_model::{CompiledModel, RawResult, SavePlan, SaveRequest};
use summer4_taxonomy::{EdgeSelector, Property, Selector, Side, Trait};

use crate::error::{OutputError, Result};
use crate::exact::ExactReport;
use crate::observation::Observation;
use crate::output::Output;
use crate::post_tape::{ClosedRoot, PostTape, closed_lens, dedup_closed};
use crate::raw::save_meta;

/// Which values a flow request reads (`outputset.py` `FlowValues`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FlowValues {
    /// The instantaneous rate at each save time.
    #[default]
    Rate,
    /// summer2's midpoint convention (`midpoint()` of the rate).
    Midpoint,
}

/// A naming function: base name and the stratum's traits to the output name.
pub type NamingFn = Arc<dyn Fn(&str, &[Trait]) -> String + Send + Sync>;

/// How [`OutputSet::fan_out`] names the strata of a grouping.
#[derive(Clone)]
pub enum Naming {
    /// A suffix template using only `{prop}` and `{trait}`, formatted once per property and
    /// appended to the name (default `"X{prop}_{trait}"`).
    Suffix(String),
    /// A whole-name template using `{name}` and the grouping's property names, each replaced by
    /// that property's trait.
    Whole(String),
    /// A function of the base name and the stratum's traits.
    Fn(NamingFn),
}

impl std::fmt::Debug for Naming {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Naming::Suffix(s) => write!(f, "Suffix({s:?})"),
            Naming::Whole(s) => write!(f, "Whole({s:?})"),
            Naming::Fn(_) => write!(f, "Fn(..)"),
        }
    }
}

impl Default for Naming {
    fn default() -> Self {
        Naming::Suffix("X{prop}_{trait}".into())
    }
}

pub(crate) fn names_repr(names: &[Arc<str>]) -> String {
    format!(
        "[{}]",
        names
            .iter()
            .map(|n| format!("'{n}'"))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn stratum_name(naming: &Naming, name: &str, traits: &[Trait]) -> Result<String> {
    match naming {
        Naming::Fn(f) => Ok(f(name, traits)),
        Naming::Suffix(t) => {
            let mut out = name.to_string();
            for tr in traits {
                out.push_str(
                    &t.replace("{prop}", &tr.property)
                        .replace("{trait}", &tr.name),
                );
            }
            if let Some(i) = out[name.len()..].find('{') {
                return Err(OutputError::value(format!(
                    "naming suffix template '{t}' may use only {{prop}} and {{trait}} (found a field at \
                     offset {i})."
                )));
            }
            Ok(out)
        }
        Naming::Whole(t) => {
            let mut out = t.replace("{name}", name);
            for tr in traits {
                out = out.replace(&format!("{{{}}}", tr.property), &tr.name);
            }
            if let Some(a) = out.find('{') {
                let field: String = out[a + 1..].chars().take_while(|c| *c != '}').collect();
                let mut known: Vec<String> = vec!["name".into()];
                known.extend(traits.iter().map(|t| t.property.to_string()));
                return Err(OutputError::key(format!(
                    "naming template '{t}' names ['{field}'], which this grouping does not have. \
                     Known fields: [{}].",
                    known
                        .iter()
                        .map(|k| format!("'{k}'"))
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
            Ok(out)
        }
    }
}

/// Named outputs over a run's saves.
#[derive(Clone, Debug, Default)]
pub struct OutputSet {
    pub(crate) order: Vec<Arc<str>>,
    pub(crate) exprs: HashMap<Arc<str>, Expr<Post>>,
    hidden: HashSet<Arc<str>>,
    pub(crate) observation: Observation,
    pub(crate) rewritten: bool,
    /// Default values of flow requests.
    pub flow_values: FlowValues,
    /// Default naming of fan-out strata.
    pub naming: Naming,
}

impl OutputSet {
    /// An empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// How this set computes quadratures of flow masses.
    pub fn observation(&self) -> Observation {
        self.observation
    }

    /// Set how this set computes quadratures of flow masses.
    pub fn set_observation(&mut self, o: Observation) {
        self.observation = o;
        self.rewritten = false;
    }

    /// [`OutputSet::set_observation`], by value.
    pub fn with_observation(mut self, o: Observation) -> Self {
        self.set_observation(o);
        self
    }

    /// Which outputs went exact and which quadratures kept summer4's rule (empty with
    /// `Observation::Trapezoid`).
    pub fn exact_report(&self) -> ExactReport {
        if matches!(self.observation, Observation::Exact) {
            crate::exact::rewrite_set(self).1
        } else {
            ExactReport::default()
        }
    }

    /// The set the plan, bindings, closure and post tape work on: `self` with `Trapezoid` (or
    /// once rewritten), else the rewritten set (spec cumulative-outputs.md section 3.4).
    #[doc(hidden)]
    pub fn effective(&self) -> Cow<'_, OutputSet> {
        if matches!(self.observation, Observation::Exact) && !self.rewritten {
            Cow::Owned(crate::exact::rewrite_set(self).0)
        } else {
            Cow::Borrowed(self)
        }
    }

    /// Assign `value` to `name` (`outputs[name] = value`), kept (visible) unless `keep` is false.
    /// A new name goes last; reassigning replaces the expression.
    pub fn set(
        &mut self,
        name: &str,
        value: impl Into<Expr<Post>>,
        keep: bool,
    ) -> Result<Expr<Post>> {
        if name.is_empty() {
            return Err(OutputError::value(
                "Output name must be a non-empty string, got ''.",
            ));
        }
        let value: Expr<Post> = value.into();
        let value = value
            .coerce()
            .map_err(|e| OutputError::value(e.to_string()))?;
        if !value.is_output() {
            return Err(OutputError::value(format!(
                "Output '{name}' is a constant (it reads only parameters), not a time series. \
                 Multiply a saved quantity by it, or save an expression that reads time, state \
                 or flows."
            )));
        }
        self.rewritten = false;
        let key: Arc<str> = name.into();
        if !self.exprs.contains_key(&key) {
            self.order.push(key.clone());
        }
        if keep {
            self.hidden.remove(&key);
        } else {
            self.hidden.insert(key.clone());
        }
        self.exprs.insert(key, value.clone());
        Ok(value)
    }

    /// `set(name, value, keep = true)`.
    pub fn insert(&mut self, name: &str, value: impl Into<Expr<Post>>) -> Result<Expr<Post>> {
        self.set(name, value, true)
    }

    /// The expression of `name`.
    pub fn get(&self, name: &str) -> Result<&Expr<Post>> {
        self.exprs.get(name).ok_or_else(|| {
            OutputError::key(format!(
                "OutputSet has no output '{name}'. Known: {}.",
                names_repr(&self.order)
            ))
        })
    }

    /// `outputs.ref(name)`: a reference expression (checked when evaluated).
    pub fn output_ref(&self, name: &str) -> Expr<Post> {
        output_ref(name)
    }

    /// Every name, in assignment order.
    pub fn keys(&self) -> Vec<Arc<str>> {
        self.order.clone()
    }

    /// The visible names (`keep = true`), in assignment order.
    pub fn kept(&self) -> Vec<Arc<str>> {
        self.order
            .iter()
            .filter(|n| !self.hidden.contains(*n))
            .cloned()
            .collect()
    }

    /// A set with only `names` (in that order), keeping their `keep` flags.
    pub fn subset(&self, names: &[&str]) -> Result<OutputSet> {
        let missing: Vec<Arc<str>> = names
            .iter()
            .filter(|n| !self.exprs.contains_key(**n))
            .map(|n| Arc::<str>::from(*n))
            .collect();
        if !missing.is_empty() {
            return Err(OutputError::key(format!(
                "OutputSet has no outputs {}. Known: {}.",
                names_repr(&missing),
                names_repr(&self.order)
            )));
        }
        let mut out = OutputSet {
            flow_values: self.flow_values,
            naming: self.naming.clone(),
            observation: self.observation,
            ..Default::default()
        };
        for n in names {
            let k: Arc<str> = (*n).into();
            if !out.exprs.contains_key(&k) {
                out.order.push(k.clone());
                out.exprs.insert(k.clone(), self.exprs[&k].clone());
                if self.hidden.contains(&k) {
                    out.hidden.insert(k);
                }
            }
        }
        Ok(out)
    }

    // --- summer2-style requests -----------------------------------------------------------

    /// Total size of the compartments matching `where_`, per save time (`compartments`).
    pub fn compartments(
        &mut self,
        name: &str,
        where_: Option<Selector>,
        by: &[Vec<Property>],
        naming: Option<&Naming>,
        keep: bool,
    ) -> Result<Expr<Post>> {
        let leaf = compartments(None);
        let base = match where_ {
            Some(w) => leaf.select(w),
            None => leaf,
        };
        let expr = self.set(name, base.total(), keep)?;
        self.fan_out(name, &base, by, None, false, naming, keep)?;
        Ok(expr)
    }

    /// Total of `flow` over the edges whose source matches `source` and destination `dest`
    /// (`flow`). `values` defaults to the set's [`FlowValues`]; `side` is the edge end that
    /// `by` groups (summer4's default is the source).
    #[allow(clippy::too_many_arguments)]
    pub fn flow(
        &mut self,
        name: &str,
        flow: &str,
        source: Option<Selector>,
        dest: Option<Selector>,
        values: Option<FlowValues>,
        by: &[Vec<Property>],
        side: Side,
        naming: Option<&Naming>,
        keep: bool,
    ) -> Result<Expr<Post>> {
        let values = values.unwrap_or(self.flow_values);
        let leaf = flow_mass(flow);
        let sel = match (source, dest) {
            (Some(s), Some(d)) => Some(EdgeSelector::Source(s) & EdgeSelector::Dest(d)),
            (Some(s), None) => Some(EdgeSelector::Source(s)),
            (None, Some(d)) => Some(EdgeSelector::Dest(d)),
            (None, None) => None,
        };
        let base = match sel {
            Some(s) => leaf.select_edges(s),
            None => leaf,
        };
        let midpoint = values == FlowValues::Midpoint;
        let total = base.total();
        let expr = self.set(name, if midpoint { total.midpoint() } else { total }, keep)?;
        self.fan_out(name, &base, by, Some(side), midpoint, naming, keep)?;
        Ok(expr)
    }

    /// Left-to-right sum of the named outputs (`aggregate`).
    pub fn aggregate(&mut self, name: &str, sources: &[&str], keep: bool) -> Result<Expr<Post>> {
        let Some((first, rest)) = sources.split_first() else {
            return Err(OutputError::value(format!(
                "aggregate('{name}') needs at least one source. summer2 gave zeros for an empty \
                 list; write 0.0 * outputs.ref(<any output>) for that."
            )));
        };
        let mut expr = output_ref(first);
        for s in rest {
            expr = expr + output_ref(s);
        }
        self.set(name, expr, keep)
    }

    /// Running integral of the rate `source` from `start` (`cumulative_integral`).
    pub fn cumulative_integral(
        &mut self,
        name: &str,
        source: &str,
        start: Option<f64>,
        keep: bool,
    ) -> Result<Expr<Post>> {
        let e = output_ref(source).cumulative_integral(start, None);
        self.set(name, e, keep)
    }

    /// Running sum of the amounts `source` from `start` (`cumsum`).
    pub fn cumsum(
        &mut self,
        name: &str,
        source: &str,
        start: Option<f64>,
        keep: bool,
    ) -> Result<Expr<Post>> {
        let e = output_ref(source).cumsum(start, None);
        self.set(name, e, keep)
    }

    /// One output per stratum of `expr` for each grouping in `by` (each grouping a list of
    /// properties): a hidden `"{name}[p1,p2]"` per grouping and one output per trait
    /// combination, named by `naming` (default: the set's). Returns the names added.
    #[allow(clippy::too_many_arguments)]
    pub fn fan_out(
        &mut self,
        name: &str,
        expr: &Expr<Post>,
        by: &[Vec<Property>],
        side: Option<Side>,
        midpoint: bool,
        naming: Option<&Naming>,
        keep: bool,
    ) -> Result<Vec<Arc<str>>> {
        let naming = naming.cloned().unwrap_or_else(|| self.naming.clone());
        let mut added: Vec<Arc<str>> = Vec::new();
        for grouping in by.iter().filter(|g| !g.is_empty()) {
            let pnames: Vec<&str> = grouping.iter().map(|p| p.name()).collect();
            let group_name = format!("{name}[{}]", pnames.join(","));
            let mut grouped = match side {
                None => expr.sum_by(pnames.as_slice()),
                Some(s) => expr.sum_by_side(pnames.as_slice(), s),
            };
            if midpoint {
                grouped = grouped.midpoint();
            }
            self.set(&group_name, grouped, false)?;
            // itertools.product over each property's traits, last property fastest.
            let mut combo = vec![0usize; grouping.len()];
            loop {
                let mut traits = Vec::with_capacity(grouping.len());
                let mut sel: Option<Selector> = None;
                for (p, &c) in grouping.iter().zip(&combo) {
                    let t = p.trait_named(&p.traits()[c])?;
                    let s: Selector = p.sel(&p.traits()[c])?;
                    sel = Some(match sel {
                        None => s,
                        Some(prev) => prev & s,
                    });
                    traits.push(t);
                }
                let stratum: Arc<str> = stratum_name(&naming, name, &traits)?.into();
                if added.contains(&stratum) {
                    return Err(OutputError::value(format!(
                        "naming gives two strata of '{name}' the name '{stratum}'; name every \
                         grouping property in the template."
                    )));
                }
                let e = output_ref(&group_name)
                    .select(sel.expect("non-empty grouping"))
                    .total();
                self.set(&stratum, e, keep)?;
                added.push(stratum);
                // advance the odometer
                let mut i = grouping.len();
                loop {
                    if i == 0 {
                        break;
                    }
                    i -= 1;
                    combo[i] += 1;
                    if combo[i] < grouping[i].n_traits() {
                        i = usize::MAX;
                        break;
                    }
                    combo[i] = 0;
                }
                if i != usize::MAX {
                    break;
                }
            }
        }
        Ok(added)
    }

    // --- plan, bindings, topology ---------------------------------------------------------

    /// Distinct saved quantities with their save keys (`bindings`): per name in assignment order,
    /// each leaf in pre-order, deduplicated by equality; the key is the name, then `name__2`,
    /// `name__3`, ... while taken.
    ///
    /// With `Observation::Exact` the bindings are those of the rewritten set: a
    /// `FlowCumulative` leaf takes the key `"{name}__cumulative"` (then `__cumulative__2`, ...),
    /// so a hidden key never shadows an output name.
    pub fn bindings(&self) -> Vec<(Quantity, Arc<str>)> {
        let eff = self.effective();
        let set: &OutputSet = &eff;
        let mut bound: Vec<(Quantity, Arc<str>)> = Vec::new();
        let mut used: HashSet<Arc<str>> = HashSet::new();
        for name in &set.order {
            for q in set.exprs[name].leaves() {
                if bound.iter().any(|(e, _)| *e == q) {
                    continue;
                }
                let cumulative = matches!(q, Quantity::FlowCumulative { .. });
                let base: Arc<str> = if cumulative {
                    format!("{name}__cumulative").into()
                } else {
                    name.clone()
                };
                let mut key: Arc<str> = base.clone();
                let mut n = 2;
                while used.contains(&key) || (cumulative && set.exprs.contains_key(&key)) {
                    key = format!("{base}__{n}").into();
                    n += 1;
                }
                used.insert(key.clone());
                bound.push((q, key));
            }
        }
        bound
    }

    /// Names in dependency order (a name after every name it refers to). A cycle is
    /// `OutputSet cycle: a -> b -> a.`, a missing name the `get` error.
    pub fn topo(&self) -> Result<Vec<Arc<str>>> {
        fn visit(
            set: &OutputSet,
            name: &Arc<str>,
            visiting: &mut Vec<Arc<str>>,
            visited: &mut HashSet<Arc<str>>,
            order: &mut Vec<Arc<str>>,
        ) -> Result<()> {
            if visited.contains(name) {
                return Ok(());
            }
            if let Some(i) = visiting.iter().position(|v| v == name) {
                let mut cycle: Vec<String> = visiting[i..].iter().map(|s| s.to_string()).collect();
                cycle.push(name.to_string());
                return Err(OutputError::value(format!(
                    "OutputSet cycle: {}.",
                    cycle.join(" -> ")
                )));
            }
            let expr = set.get(name)?;
            visiting.push(name.clone());
            let mut seen = HashSet::new();
            for dep in expr.refs() {
                if seen.insert(dep.clone()) {
                    visit(set, &dep, visiting, visited, order)?;
                }
            }
            visiting.pop();
            visited.insert(name.clone());
            order.push(name.clone());
            Ok(())
        }
        let (mut visiting, mut visited, mut order) = (Vec::new(), HashSet::new(), Vec::new());
        for name in &self.order {
            visit(self, name, &mut visiting, &mut visited, &mut order)?;
        }
        Ok(order)
    }

    /// `base` plus one request per distinct saved quantity (`plan`). An existing key whose
    /// quantity differs is an error; the plan-level `ts` of `base` is kept.
    pub fn plan(&self, base: &SavePlan) -> Result<SavePlan> {
        self.topo()?;
        let mut plan = base.clone();
        for (q, key) in self.bindings() {
            match plan.requests.get(&key) {
                Some(r) if r.what != q => {
                    return Err(OutputError::value(format!(
                        "OutputSet save key '{key}' is already {:?}, not {q:?}.",
                        r.what
                    )));
                }
                Some(_) => {}
                None => {
                    plan.requests.insert(key, SaveRequest { what: q, ts: None });
                }
            }
        }
        Ok(plan)
    }

    /// The save key a quantity is bound to.
    pub fn key_of(&self, q: &Quantity) -> Option<Arc<str>> {
        self.bindings()
            .into_iter()
            .find(|(e, _)| e == q)
            .map(|(_, k)| k)
    }

    // --- closure, closed roots ------------------------------------------------------------

    /// `wanted` and every output they read, transitively.
    pub fn closure(&self, wanted: &[Arc<str>]) -> Result<HashSet<Arc<str>>> {
        let eff = self.effective();
        let mut needed: HashSet<Arc<str>> = HashSet::new();
        let mut stack: Vec<Arc<str>> = wanted.to_vec();
        while let Some(n) = stack.pop() {
            if needed.insert(n.clone()) {
                stack.extend(eff.get(&n)?.refs());
            }
        }
        Ok(needed)
    }

    /// The closed roots the outputs `wanted` (and what they read) need: the maximal run-stage
    /// subtrees (other than literal numbers) of their expressions, in topological order and
    /// pre-order, deduplicated structurally. Pass them (with any other closed roots) to
    /// `PlanOptions::closed` before planning the saves.
    pub fn closed_roots(&self, wanted: &[Arc<str>]) -> Result<Vec<NodeRef>> {
        fn walk(n: &NodeRef, out: &mut Vec<NodeRef>) {
            if stage(n) != StageKind::Post {
                if !matches!(**n, summer4_expr::Node::Const(_)) {
                    out.push(n.clone());
                }
                return;
            }
            for c in n.children() {
                walk(c, out);
            }
        }
        let eff = self.effective();
        let needed = eff.closure(wanted)?;
        let mut roots = Vec::new();
        for name in eff.topo()? {
            if needed.contains(&name) {
                walk(eff.get(&name)?.node(), &mut roots);
            }
        }
        Ok(dedup_closed(&roots))
    }

    // --- evaluation -----------------------------------------------------------------------

    /// Compute `names` (default: the kept outputs) from `raw`, for an output set that reads no
    /// run-stage expression. See [`OutputSet::evaluate_closed`].
    pub fn evaluate(
        &self,
        raw: &RawResult,
        model: &CompiledModel,
        names: Option<&[Arc<str>]>,
    ) -> Result<IndexMap<Arc<str>, Output>> {
        self.evaluate_closed(raw, model, names, &[], &[])
    }

    /// Compute `names` (default: the kept outputs) from `raw`. Every name an output needs is
    /// computed too but only `names` are returned, in assignment order. `model` is the
    /// planned model the raw result came from; `closed_roots` are the roots it was planned
    /// with and `closed_values` their values (`Prepared::closed()`).
    ///
    /// This compiles a [`PostTape`] and runs it once; a caller that evaluates repeatedly
    /// compiles once with [`PostTape::compile`].
    pub fn evaluate_closed(
        &self,
        raw: &RawResult,
        model: &CompiledModel,
        names: Option<&[Arc<str>]>,
        closed_roots: &[NodeRef],
        closed_values: &[f64],
    ) -> Result<IndexMap<Arc<str>, Output>> {
        let wanted: Vec<Arc<str>> = match names {
            Some(n) => n.to_vec(),
            None => self.kept(),
        };
        let closed_roots = dedup_closed(closed_roots);
        let lens = if closed_roots.is_empty() {
            Vec::new()
        } else {
            closed_lens(model)
        };
        if lens.len() != closed_roots.len() {
            return Err(OutputError::value(format!(
                "the model has {} closed roots but {} were given.",
                lens.len(),
                closed_roots.len()
            )));
        }
        let pairs: Vec<ClosedRoot> = closed_roots.into_iter().zip(lens).collect();
        let meta_of = |key: &str| -> Result<crate::output::OutMeta> {
            let save = raw.saves.get(key).ok_or_else(|| {
                OutputError::key(format!(
                    "the result has no save '{key}'; build the save plan with OutputSet::plan."
                ))
            })?;
            save_meta(&save.ts, save.width, &save.axis, model)
        };
        let tape = PostTape::compile_with(self, &wanted, &pairs, &meta_of)?;
        let saves: Vec<&[f64]> = tape
            .save_keys()
            .iter()
            .map(|k| raw.saves[k].values.as_slice())
            .collect();
        let mut ws = tape.new_ws();
        tape.forward(&mut ws, &saves, closed_values)?;
        self.order
            .iter()
            .filter(|n| wanted.contains(n))
            .map(|n| Ok((n.clone(), tape.to_output(&ws, n)?)))
            .collect()
    }
}
