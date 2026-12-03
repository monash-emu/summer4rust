//! Properties (named, ordered sets of traits) and traits.

use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::error::TaxonomyError;
use crate::pyrepr::{str_repr, tuple_repr};
use crate::selector::Selector;

/// A named property with an ordered list of traits; trait codes are `0..n` in order.
#[derive(Clone)]
pub struct Property(Arc<PropertyInner>);

struct PropertyInner {
    name: Arc<str>,
    traits: Box<[Arc<str>]>,
    index: HashMap<Arc<str>, u16>,
}

/// One trait of a property, with its code.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Trait {
    /// Owning property name.
    pub property: Arc<str>,
    /// Trait name.
    pub name: Arc<str>,
    /// Code of the trait within its property.
    pub code: u16,
}

impl Trait {
    /// Python dataclass repr: `Trait(property='state', name='S', code=0)`.
    pub fn py_repr(&self) -> String {
        format!(
            "Trait(property={}, name={}, code={})",
            str_repr(&self.property),
            str_repr(&self.name),
            self.code
        )
    }
}

/// Python `str.isidentifier()`.
fn is_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c == '_' || unicode_ident::is_xid_start(c) => {}
        _ => return false,
    }
    chars.all(unicode_ident::is_xid_continue)
}

impl Property {
    /// Build a property. Validation order (first failure wins): empty name, non-identifier
    /// name, no traits, empty trait name, duplicate traits (then Rust-only `TooManyTraits`).
    pub fn new<N, I, T>(name: N, traits: I) -> Result<Property, TaxonomyError>
    where
        N: Into<Arc<str>>,
        I: IntoIterator<Item = T>,
        T: Into<Arc<str>>,
    {
        let name: Arc<str> = name.into();
        let traits: Vec<Arc<str>> = traits.into_iter().map(Into::into).collect();
        if name.is_empty() {
            return Err(TaxonomyError::EmptyPropertyName);
        }
        if !is_identifier(&name) {
            return Err(TaxonomyError::NotIdentifier {
                name: name.to_string(),
            });
        }
        if traits.is_empty() {
            return Err(TaxonomyError::NoTraits {
                name: name.to_string(),
            });
        }
        if traits.iter().any(|t| t.is_empty()) {
            return Err(TaxonomyError::EmptyTraitName {
                name: name.to_string(),
            });
        }
        let mut index = HashMap::with_capacity(traits.len());
        for (i, t) in traits.iter().enumerate() {
            if index.insert(t.clone(), i as u16).is_some() {
                return Err(TaxonomyError::DuplicateTraits {
                    name: name.to_string(),
                });
            }
        }
        if traits.len() > i16::MAX as usize {
            return Err(TaxonomyError::TooManyTraits {
                name: name.to_string(),
                n: traits.len(),
            });
        }
        Ok(Property(Arc::new(PropertyInner {
            name,
            traits: traits.into_boxed_slice(),
            index,
        })))
    }

    /// The property name.
    pub fn name(&self) -> &str {
        &self.0.name
    }

    /// The property name as a shared string.
    pub fn name_arc(&self) -> &Arc<str> {
        &self.0.name
    }

    /// Trait names in code order.
    pub fn traits(&self) -> &[Arc<str>] {
        &self.0.traits
    }

    /// Number of traits.
    pub fn n_traits(&self) -> usize {
        self.0.traits.len()
    }

    /// Code of `trait_name`, if it is a trait of this property.
    pub fn code_of(&self, trait_name: &str) -> Option<u16> {
        self.0.index.get(trait_name).copied()
    }

    /// The trait with `code`, if any.
    pub fn trait_by_code(&self, code: usize) -> Option<Trait> {
        self.0.traits.get(code).map(|name| Trait {
            property: self.0.name.clone(),
            name: name.clone(),
            code: code as u16,
        })
    }

    fn unknown_trait(&self, trait_name: &str) -> TaxonomyError {
        TaxonomyError::UnknownTrait {
            property: self.name().to_string(),
            trait_name: trait_name.to_string(),
            known: self.0.traits.iter().map(|t| t.to_string()).collect(),
        }
    }

    /// summer4 `Property.trait(name)`.
    pub fn trait_named(&self, name: &str) -> Result<Trait, TaxonomyError> {
        match self.0.index.get_key_value(name) {
            Some((tname, &code)) => Ok(Trait {
                property: self.0.name.clone(),
                name: tname.clone(),
                code,
            }),
            None => Err(self.unknown_trait(name)),
        }
    }

    /// summer4 `Property[name]`: a selector for one trait.
    pub fn sel(&self, name: &str) -> Result<Selector, TaxonomyError> {
        self.trait_named(name).map(Selector::Trait)
    }

    /// summer4 `Property[a, b]` / `Property.isin`: empty list, then first unknown name, then
    /// duplicates (the last via `IsIn`'s own check) are rejected.
    pub fn isin<S: AsRef<str>>(&self, names: &[S]) -> Result<Selector, TaxonomyError> {
        if names.is_empty() {
            return Err(TaxonomyError::PropertyIsInEmpty {
                property: self.name().to_string(),
            });
        }
        for n in names {
            if !self.0.index.contains_key(n.as_ref()) {
                return Err(self.unknown_trait(n.as_ref()));
            }
        }
        Selector::is_in(self.name(), names)
    }

    /// True where this property is defined.
    pub fn present(&self) -> Selector {
        Selector::Present(self.0.name.clone())
    }

    /// True where this property is not defined.
    pub fn absent(&self) -> Selector {
        Selector::Absent(self.0.name.clone())
    }
}

impl PartialEq for Property {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.0.name == other.0.name && self.0.traits == other.0.traits)
    }
}
impl Eq for Property {}

impl Hash for Property {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.name.hash(state);
        self.0.traits.hash(state);
    }
}

impl fmt::Debug for Property {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Property(name={}, traits={})",
            str_repr(self.name()),
            tuple_repr(self.traits())
        )
    }
}
