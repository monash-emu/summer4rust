//! Compartment selectors and edge selectors (break B7: separate types).

use std::collections::BTreeSet;
use std::ops::{BitAnd, BitOr, Not};
use std::sync::Arc;

use crate::error::TaxonomyError;
use crate::property::Trait;
use crate::pyrepr::{str_repr, tuple_repr};

/// A selector over compartments, evaluated three-valued by a `PropertyMap`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(from = "wire::SelectorWire", into = "wire::SelectorWire")
)]
pub enum Selector {
    /// One trait of a property.
    Trait(Trait),
    /// One of several traits of a property (by name, resolved per map).
    IsIn {
        /// Property name.
        property: Arc<str>,
        /// Trait names.
        names: Box<[Arc<str>]>,
    },
    /// The property is defined (two-valued).
    Present(Arc<str>),
    /// The property is not defined (two-valued).
    Absent(Arc<str>),
    /// Everything.
    Everything,
    /// Nothing.
    Nothing,
    /// Kleene AND.
    And(Box<Selector>, Box<Selector>),
    /// Kleene OR.
    Or(Box<Selector>, Box<Selector>),
    /// Kleene NOT.
    Not(Box<Selector>),
}

/// A selector over flow edges: compartment selectors wrapped in `Source` / `Dest`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(from = "wire::EdgeSelectorWire", into = "wire::EdgeSelectorWire")
)]
pub enum EdgeSelector {
    /// Applies the selector to the edge's source compartment.
    Source(Selector),
    /// Applies the selector to the edge's destination compartment.
    Dest(Selector),
    /// Every edge (not gated).
    Everything,
    /// No edge.
    Nothing,
    /// Kleene AND.
    And(Box<EdgeSelector>, Box<EdgeSelector>),
    /// Kleene OR.
    Or(Box<EdgeSelector>, Box<EdgeSelector>),
    /// Kleene NOT.
    Not(Box<EdgeSelector>),
}

/// `where=` of an adjustment: either kind (B7). Polarity of the compartment form is decided by
/// summer4-model.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum FlowWhere {
    /// A compartment selector.
    Compartment(Selector),
    /// An edge selector.
    Edge(EdgeSelector),
}

impl Selector {
    /// `Everything`.
    pub fn everything() -> Self {
        Selector::Everything
    }

    /// `Nothing`.
    pub fn nothing() -> Self {
        Selector::Nothing
    }

    /// summer4 `IsIn(property, names)`: rejects an empty list, then duplicates.
    pub fn is_in<S: AsRef<str>>(property: &str, names: &[S]) -> Result<Self, TaxonomyError> {
        if names.is_empty() {
            return Err(TaxonomyError::IsInEmpty);
        }
        let mut seen = BTreeSet::new();
        if !names.iter().all(|n| seen.insert(n.as_ref())) {
            return Err(TaxonomyError::IsInDuplicate {
                names: names.iter().map(|n| n.as_ref().to_string()).collect(),
            });
        }
        Ok(Selector::IsIn {
            property: Arc::from(property),
            names: names.iter().map(|n| Arc::from(n.as_ref())).collect(),
        })
    }

    fn collect(&self, with_presence: bool, out: &mut BTreeSet<Arc<str>>) {
        match self {
            Selector::Trait(t) => {
                out.insert(t.property.clone());
            }
            Selector::IsIn { property, .. } => {
                out.insert(property.clone());
            }
            Selector::Present(p) | Selector::Absent(p) => {
                if with_presence {
                    out.insert(p.clone());
                }
            }
            Selector::Everything | Selector::Nothing => {}
            Selector::And(a, b) | Selector::Or(a, b) => {
                a.collect(with_presence, out);
                b.collect(with_presence, out);
            }
            Selector::Not(a) => a.collect(with_presence, out),
        }
    }

    /// Properties whose trait values the selector tests (`selector_values`).
    pub fn values(&self) -> BTreeSet<Arc<str>> {
        let mut out = BTreeSet::new();
        self.collect(false, &mut out);
        out
    }

    /// Properties the selector mentions, presence tests included (`selector_properties`).
    pub fn properties(&self) -> BTreeSet<Arc<str>> {
        let mut out = BTreeSet::new();
        self.collect(true, &mut out);
        out
    }

    /// Python dataclass repr, recursively.
    pub fn py_repr(&self) -> String {
        match self {
            Selector::Trait(t) => t.py_repr(),
            Selector::IsIn { property, names } => format!(
                "IsIn(property={}, names={})",
                str_repr(property),
                tuple_repr(names)
            ),
            Selector::Present(p) => format!("Present(property={})", str_repr(p)),
            Selector::Absent(p) => format!("Absent(property={})", str_repr(p)),
            Selector::Everything => "Everything()".to_string(),
            Selector::Nothing => "Nothing()".to_string(),
            Selector::And(l, r) => format!("And(left={}, right={})", l.py_repr(), r.py_repr()),
            Selector::Or(l, r) => format!("Or(left={}, right={})", l.py_repr(), r.py_repr()),
            Selector::Not(i) => format!("Not(inner={})", i.py_repr()),
        }
    }
}

impl EdgeSelector {
    /// Python dataclass repr, recursively.
    pub fn py_repr(&self) -> String {
        match self {
            EdgeSelector::Source(s) => format!("Source(inner={})", s.py_repr()),
            EdgeSelector::Dest(s) => format!("Dest(inner={})", s.py_repr()),
            EdgeSelector::Everything => "Everything()".to_string(),
            EdgeSelector::Nothing => "Nothing()".to_string(),
            EdgeSelector::And(l, r) => {
                format!("And(left={}, right={})", l.py_repr(), r.py_repr())
            }
            EdgeSelector::Or(l, r) => format!("Or(left={}, right={})", l.py_repr(), r.py_repr()),
            EdgeSelector::Not(i) => format!("Not(inner={})", i.py_repr()),
        }
    }
}

impl From<Trait> for Selector {
    fn from(t: Trait) -> Self {
        Selector::Trait(t)
    }
}

impl<R: Into<Selector>> BitAnd<R> for Selector {
    type Output = Selector;
    fn bitand(self, rhs: R) -> Selector {
        Selector::And(Box::new(self), Box::new(rhs.into()))
    }
}
impl<R: Into<Selector>> BitOr<R> for Selector {
    type Output = Selector;
    fn bitor(self, rhs: R) -> Selector {
        Selector::Or(Box::new(self), Box::new(rhs.into()))
    }
}
impl Not for Selector {
    type Output = Selector;
    fn not(self) -> Selector {
        Selector::Not(Box::new(self))
    }
}
impl<R: Into<Selector>> BitAnd<R> for Trait {
    type Output = Selector;
    fn bitand(self, rhs: R) -> Selector {
        Selector::from(self) & rhs
    }
}
impl<R: Into<Selector>> BitOr<R> for Trait {
    type Output = Selector;
    fn bitor(self, rhs: R) -> Selector {
        Selector::from(self) | rhs
    }
}
impl Not for Trait {
    type Output = Selector;
    fn not(self) -> Selector {
        !Selector::from(self)
    }
}

impl BitAnd for EdgeSelector {
    type Output = EdgeSelector;
    fn bitand(self, rhs: EdgeSelector) -> EdgeSelector {
        EdgeSelector::And(Box::new(self), Box::new(rhs))
    }
}
impl BitOr for EdgeSelector {
    type Output = EdgeSelector;
    fn bitor(self, rhs: EdgeSelector) -> EdgeSelector {
        EdgeSelector::Or(Box::new(self), Box::new(rhs))
    }
}
impl Not for EdgeSelector {
    type Output = EdgeSelector;
    fn not(self) -> EdgeSelector {
        EdgeSelector::Not(Box::new(self))
    }
}

/// Serde wire forms: internally tagged (`{"kind": ...}`) struct variants, since serde cannot
/// internally tag newtype/tuple variants of the public enums.
#[cfg(feature = "serde")]
mod wire {
    use super::{EdgeSelector, Selector};
    use crate::property::Trait;
    use std::sync::Arc;

    #[derive(serde::Serialize, serde::Deserialize)]
    #[serde(tag = "kind")]
    pub enum SelectorWire {
        Trait {
            property: Arc<str>,
            name: Arc<str>,
            code: u16,
        },
        IsIn {
            property: Arc<str>,
            names: Vec<Arc<str>>,
        },
        Present {
            property: Arc<str>,
        },
        Absent {
            property: Arc<str>,
        },
        Everything,
        Nothing,
        And {
            left: Box<SelectorWire>,
            right: Box<SelectorWire>,
        },
        Or {
            left: Box<SelectorWire>,
            right: Box<SelectorWire>,
        },
        Not {
            inner: Box<SelectorWire>,
        },
    }

    impl From<Selector> for SelectorWire {
        fn from(s: Selector) -> Self {
            match s {
                Selector::Trait(t) => SelectorWire::Trait {
                    property: t.property,
                    name: t.name,
                    code: t.code,
                },
                Selector::IsIn { property, names } => SelectorWire::IsIn {
                    property,
                    names: names.into_vec(),
                },
                Selector::Present(property) => SelectorWire::Present { property },
                Selector::Absent(property) => SelectorWire::Absent { property },
                Selector::Everything => SelectorWire::Everything,
                Selector::Nothing => SelectorWire::Nothing,
                Selector::And(l, r) => SelectorWire::And {
                    left: Box::new((*l).into()),
                    right: Box::new((*r).into()),
                },
                Selector::Or(l, r) => SelectorWire::Or {
                    left: Box::new((*l).into()),
                    right: Box::new((*r).into()),
                },
                Selector::Not(i) => SelectorWire::Not {
                    inner: Box::new((*i).into()),
                },
            }
        }
    }

    impl From<SelectorWire> for Selector {
        fn from(w: SelectorWire) -> Self {
            match w {
                SelectorWire::Trait {
                    property,
                    name,
                    code,
                } => Selector::Trait(Trait {
                    property,
                    name,
                    code,
                }),
                SelectorWire::IsIn { property, names } => Selector::IsIn {
                    property,
                    names: names.into_boxed_slice(),
                },
                SelectorWire::Present { property } => Selector::Present(property),
                SelectorWire::Absent { property } => Selector::Absent(property),
                SelectorWire::Everything => Selector::Everything,
                SelectorWire::Nothing => Selector::Nothing,
                SelectorWire::And { left, right } => {
                    Selector::And(Box::new((*left).into()), Box::new((*right).into()))
                }
                SelectorWire::Or { left, right } => {
                    Selector::Or(Box::new((*left).into()), Box::new((*right).into()))
                }
                SelectorWire::Not { inner } => Selector::Not(Box::new((*inner).into())),
            }
        }
    }

    #[derive(serde::Serialize, serde::Deserialize)]
    #[serde(tag = "kind")]
    pub enum EdgeSelectorWire {
        Source {
            inner: Selector,
        },
        Dest {
            inner: Selector,
        },
        Everything,
        Nothing,
        And {
            left: Box<EdgeSelector>,
            right: Box<EdgeSelector>,
        },
        Or {
            left: Box<EdgeSelector>,
            right: Box<EdgeSelector>,
        },
        Not {
            inner: Box<EdgeSelector>,
        },
    }

    impl From<EdgeSelector> for EdgeSelectorWire {
        fn from(s: EdgeSelector) -> Self {
            match s {
                EdgeSelector::Source(inner) => EdgeSelectorWire::Source { inner },
                EdgeSelector::Dest(inner) => EdgeSelectorWire::Dest { inner },
                EdgeSelector::Everything => EdgeSelectorWire::Everything,
                EdgeSelector::Nothing => EdgeSelectorWire::Nothing,
                EdgeSelector::And(left, right) => EdgeSelectorWire::And { left, right },
                EdgeSelector::Or(left, right) => EdgeSelectorWire::Or { left, right },
                EdgeSelector::Not(inner) => EdgeSelectorWire::Not { inner },
            }
        }
    }

    impl From<EdgeSelectorWire> for EdgeSelector {
        fn from(w: EdgeSelectorWire) -> Self {
            match w {
                EdgeSelectorWire::Source { inner } => EdgeSelector::Source(inner),
                EdgeSelectorWire::Dest { inner } => EdgeSelector::Dest(inner),
                EdgeSelectorWire::Everything => EdgeSelector::Everything,
                EdgeSelectorWire::Nothing => EdgeSelector::Nothing,
                EdgeSelectorWire::And { left, right } => EdgeSelector::And(left, right),
                EdgeSelectorWire::Or { left, right } => EdgeSelector::Or(left, right),
                EdgeSelectorWire::Not { inner } => EdgeSelector::Not(inner),
            }
        }
    }
}
