//! `PropertyMap`: the compartment table (one row per compartment, one column per property).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

use crate::error::TaxonomyError;
use crate::kleene::Kleene;
use crate::property::{Property, Trait};
use crate::selector::Selector;

type Result<T> = std::result::Result<T, TaxonomyError>;

/// Code meaning "the property does not apply to this compartment".
pub const NA: i16 = -1;

/// A stratification step: a property applied where `where_` is Kleene-true (or everywhere).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Stratification {
    /// The property added.
    pub property: Property,
    /// Which compartments are stratified (all when `None`).
    pub where_: Option<Selector>,
}

impl Stratification {
    /// Apply this step to `pmap`.
    pub fn apply(&self, pmap: &PropertyMap) -> Result<PropertyMap> {
        pmap.stratify(&self.property, self.where_.as_ref())
    }
}

/// A property argument given by name or by value (summer4's `Property | str`).
#[derive(Clone, Copy, Debug)]
pub enum PropRef<'a> {
    /// By name.
    Name(&'a str),
    /// By value (its traits must equal the registered property's).
    Prop(&'a Property),
}

impl<'a> From<&'a str> for PropRef<'a> {
    fn from(s: &'a str) -> Self {
        PropRef::Name(s)
    }
}
impl<'a> From<&'a Property> for PropRef<'a> {
    fn from(p: &'a Property) -> Self {
        PropRef::Prop(p)
    }
}

impl PropRef<'_> {
    /// The referenced property's name.
    pub fn name(&self) -> &str {
        match self {
            PropRef::Name(n) => n,
            PropRef::Prop(p) => p.name(),
        }
    }
}

/// `group_by` result: ordered `(key traits, member rows)`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Groups(pub Vec<(Vec<Trait>, Vec<u32>)>);

/// Dense group ids over the product of some properties' traits.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GroupIds {
    /// Per row: group id, or `-1` if any property is absent.
    pub ids: Vec<i32>,
    /// Number of groups (product of trait counts).
    pub n_groups: usize,
    /// The resolved properties, in request order.
    pub props: Vec<Property>,
}

/// The compartment table. Cheap to share; its Kleene query cache is internally synchronised.
pub struct PropertyMap {
    properties: Vec<Property>,
    codes: Box<[i16]>,
    size: usize,
    history: Vec<Stratification>,
    parent_row: Option<Box<[u32]>>,
    prop_index: HashMap<Arc<str>, usize>,
    cache: Mutex<HashMap<Selector, Arc<[Kleene]>>>,
}

/// `from_property(p0).stratify(p1)…` with every stratification unconditional.
pub fn product_map(props: &[Property]) -> Result<PropertyMap> {
    let (first, rest) = props
        .split_first()
        .ok_or(TaxonomyError::FromPropertiesEmpty)?;
    let mut pm = PropertyMap::from_property(first);
    for p in rest {
        pm = pm.stratify(p, None)?;
    }
    Ok(pm)
}

/// Row-major `ravel_multi_index` over the given per-row code columns.
fn ids_from_columns(sizes: &[usize], columns: &[Vec<i16>], n_rows: usize) -> Vec<i32> {
    (0..n_rows)
        .map(|r| {
            let mut id: usize = 0;
            for (i, col) in columns.iter().enumerate() {
                let c = col[r];
                if c < 0 {
                    return -1;
                }
                id = id * sizes[i] + c as usize;
            }
            id as i32
        })
        .collect()
}

pub(crate) fn group_ids_from_columns(
    props: Vec<Property>,
    columns: &[Vec<i16>],
    n_rows: usize,
) -> Result<GroupIds> {
    let names: Vec<String> = props.iter().map(|p| p.name().to_string()).collect();
    let uniq: HashSet<&String> = names.iter().collect();
    if uniq.len() != names.len() {
        return Err(TaxonomyError::SumByRepeats { names });
    }
    let sizes: Vec<usize> = props.iter().map(|p| p.n_traits()).collect();
    let ids = ids_from_columns(&sizes, columns, n_rows);
    Ok(GroupIds {
        ids,
        n_groups: sizes.iter().product(),
        props,
    })
}

impl PropertyMap {
    /// Checked constructor. `codes` is row-major, `size × properties.len()`.
    pub fn new(
        properties: Vec<Property>,
        codes: Vec<i16>,
        history: Vec<Stratification>,
        parent_row: Option<Vec<u32>>,
    ) -> Result<Self> {
        let names: Vec<String> = properties.iter().map(|p| p.name().to_string()).collect();
        let uniq: HashSet<&String> = names.iter().collect();
        if uniq.len() != names.len() {
            return Err(TaxonomyError::DuplicatePropertyNames { names });
        }
        let p = properties.len();
        let size = match codes.len().checked_div(p) {
            None => {
                if !codes.is_empty() {
                    return Err(TaxonomyError::CodesColumns {
                        cols: codes.len(),
                        props: 0,
                    });
                }
                0
            }
            Some(rows) => {
                if rows * p != codes.len() {
                    // No whole number of rows fits; report the floor.
                    return Err(TaxonomyError::CodesColumns {
                        cols: rows,
                        props: p,
                    });
                }
                rows
            }
        };
        if let Some(pr) = &parent_row
            && pr.len() != size
        {
            return Err(TaxonomyError::ParentRowLength {
                len: pr.len(),
                n: size,
            });
        }
        for row in 0..size {
            for (c, prop) in properties.iter().enumerate() {
                let code = codes[row * p + c];
                if code < NA || code as i32 >= prop.n_traits() as i32 {
                    return Err(TaxonomyError::InvalidCode {
                        row,
                        property: prop.name().to_string(),
                        code,
                    });
                }
            }
        }
        Ok(Self::build(properties, codes, size, history, parent_row))
    }

    fn build(
        properties: Vec<Property>,
        codes: Vec<i16>,
        size: usize,
        history: Vec<Stratification>,
        parent_row: Option<Vec<u32>>,
    ) -> Self {
        let prop_index = properties
            .iter()
            .enumerate()
            .map(|(i, p)| (p.name_arc().clone(), i))
            .collect();
        PropertyMap {
            properties,
            codes: codes.into_boxed_slice(),
            size,
            history,
            parent_row: parent_row.map(Vec::into_boxed_slice),
            prop_index,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// A map whose compartments are `prop`'s traits.
    pub fn from_property(prop: &Property) -> Self {
        let n = prop.n_traits();
        Self::build(vec![prop.clone()], (0..n as i16).collect(), n, vec![], None)
    }

    /// A fully crossed map (first property slowest).
    pub fn from_properties(props: &[Property]) -> Result<Self> {
        product_map(props)
    }

    /// Number of compartments (rows).
    pub fn size(&self) -> usize {
        self.size
    }
    /// Same as [`size`](Self::size).
    pub fn len(&self) -> usize {
        self.size
    }
    /// True when there are no compartments.
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }
    /// Number of properties (columns).
    pub fn n_properties(&self) -> usize {
        self.properties.len()
    }
    /// The properties, in column order.
    pub fn properties(&self) -> &[Property] {
        &self.properties
    }
    /// Row-major codes, `size × n_properties`.
    pub fn codes(&self) -> &[i16] {
        &self.codes
    }
    /// Code at `(row, col)`.
    pub fn code(&self, row: usize, col: usize) -> i16 {
        self.codes[row * self.properties.len() + col]
    }
    /// Stratification history.
    pub fn history(&self) -> &[Stratification] {
        &self.history
    }
    /// Row of the parent map each row came from (stratify/take).
    pub fn parent_row(&self) -> Option<&[u32]> {
        self.parent_row.as_deref()
    }

    /// The registered property called `name`.
    pub fn get_property(&self, name: &str) -> Result<&Property> {
        match self.prop_index.get(name) {
            Some(&i) => Ok(&self.properties[i]),
            None => Err(TaxonomyError::UnknownProperty {
                name: name.to_string(),
                known: self
                    .properties
                    .iter()
                    .map(|p| p.name().to_string())
                    .collect(),
            }),
        }
    }

    /// Resolve a name or a property value against this map.
    pub fn resolve(&self, prop: PropRef<'_>) -> Result<&Property> {
        match prop {
            PropRef::Name(n) => self.get_property(n),
            PropRef::Prop(p) => {
                let existing = self.get_property(p.name())?;
                if existing.traits() != p.traits() {
                    return Err(TaxonomyError::PropertyTraitsMismatch {
                        name: p.name().to_string(),
                        registered: existing.traits().iter().map(|t| t.to_string()).collect(),
                        given: p.traits().iter().map(|t| t.to_string()).collect(),
                    });
                }
                Ok(existing)
            }
        }
    }

    /// Column index of a property.
    pub fn column_index(&self, prop: PropRef<'_>) -> Result<usize> {
        let p = self.resolve(prop)?;
        Ok(self.prop_index[p.name()])
    }

    /// The code column of a property.
    pub fn column(&self, prop: PropRef<'_>) -> Result<Vec<i16>> {
        let c = self.column_index(prop)?;
        Ok(self.col(c))
    }

    fn col(&self, c: usize) -> Vec<i16> {
        let p = self.properties.len();
        (0..self.size).map(|r| self.codes[r * p + c]).collect()
    }

    /// Display name of a compartment: `state=S_age=child`.
    pub fn label(&self, row: usize) -> String {
        let p = self.properties.len();
        let mut parts = Vec::new();
        for (c, prop) in self.properties.iter().enumerate() {
            let code = self.codes[row * p + c];
            if code != NA {
                parts.push(format!("{}={}", prop.name(), prop.traits()[code as usize]));
            }
        }
        parts.join("_")
    }

    /// All compartment labels.
    pub fn labels(&self) -> Vec<String> {
        (0..self.size).map(|r| self.label(r)).collect()
    }

    /// Per row: `(property, trait)` for each present property.
    pub fn to_dicts(&self) -> Vec<Vec<(Arc<str>, Arc<str>)>> {
        let p = self.properties.len();
        (0..self.size)
            .map(|r| {
                self.properties
                    .iter()
                    .enumerate()
                    .filter_map(|(c, prop)| {
                        let code = self.codes[r * p + c];
                        (code != NA).then(|| {
                            (
                                prop.name_arc().clone(),
                                prop.traits()[code as usize].clone(),
                            )
                        })
                    })
                    .collect()
            })
            .collect()
    }

    /// Apply `prop` to the rows where `where_` is Kleene-true (all rows when `None`).
    /// Row order reproduces `np.repeat`: a matched row expands in place into one row per trait.
    pub fn stratify(&self, prop: &Property, where_: Option<&Selector>) -> Result<PropertyMap> {
        if self.prop_index.contains_key(prop.name()) {
            return Err(TaxonomyError::AlreadyOnMap {
                name: prop.name().to_string(),
            });
        }
        let matched: Vec<bool> = match where_ {
            None => vec![true; self.size],
            Some(w) => self.mask(w)?,
        };
        let p = self.properties.len();
        let k = prop.n_traits();
        let mut codes = Vec::with_capacity(self.codes.len() + self.size);
        let mut parents: Vec<u32> = Vec::with_capacity(self.size);
        for r in 0..self.size {
            let row = &self.codes[r * p..(r + 1) * p];
            if matched[r] {
                for c in 0..k {
                    codes.extend_from_slice(row);
                    codes.push(c as i16);
                    parents.push(r as u32);
                }
            } else {
                codes.extend_from_slice(row);
                codes.push(NA);
                parents.push(r as u32);
            }
        }
        let mut properties = self.properties.clone();
        properties.push(prop.clone());
        let mut history = self.history.clone();
        history.push(Stratification {
            property: prop.clone(),
            where_: where_.cloned(),
        });
        let size = parents.len();
        Ok(Self::build(properties, codes, size, history, Some(parents)))
    }

    /// Gather rows `idx`; the result's `parent_row` is `idx`.
    pub fn take(&self, idx: &[u32]) -> Result<PropertyMap> {
        let p = self.properties.len();
        let mut codes = Vec::with_capacity(idx.len() * p);
        for &i in idx {
            if i as usize >= self.size {
                return Err(TaxonomyError::IndexOutOfRange {
                    index: i as i64,
                    size: self.size,
                });
            }
            codes.extend_from_slice(&self.codes[i as usize * p..(i as usize + 1) * p]);
        }
        Ok(Self::build(
            self.properties.clone(),
            codes,
            idx.len(),
            self.history.clone(),
            Some(idx.to_vec()),
        ))
    }

    /// Check that `sel` refers only to properties and traits of this map.
    pub fn validate_selector(&self, sel: &Selector) -> Result<()> {
        match sel {
            Selector::And(l, r) | Selector::Or(l, r) => {
                self.validate_selector(l)?;
                self.validate_selector(r)
            }
            Selector::Not(i) => self.validate_selector(i),
            Selector::Everything | Selector::Nothing => Ok(()),
            Selector::Present(n) | Selector::Absent(n) => self.get_property(n).map(|_| ()),
            Selector::IsIn { property, names } => {
                let prop = self.get_property(property)?;
                let unknown: Vec<String> = names
                    .iter()
                    .filter(|n| prop.code_of(n).is_none())
                    .map(|n| n.to_string())
                    .collect();
                if unknown.is_empty() {
                    Ok(())
                } else {
                    Err(TaxonomyError::UnknownTraits {
                        unknown,
                        property: property.to_string(),
                        known: prop.traits().iter().map(|t| t.to_string()).collect(),
                    })
                }
            }
            Selector::Trait(t) => {
                let prop = self.get_property(&t.property)?;
                if prop.code_of(&t.name) != Some(t.code) {
                    return Err(TaxonomyError::TraitMismatch {
                        trait_repr: t.py_repr(),
                        property: prop.name().to_string(),
                    });
                }
                Ok(())
            }
        }
    }

    /// Validate `sel`, then evaluate it to a cached Kleene array over rows.
    pub fn kleene(&self, sel: &Selector) -> Result<Arc<[Kleene]>> {
        self.validate_selector(sel)?;
        self.eval(sel)
    }

    fn eval(&self, sel: &Selector) -> Result<Arc<[Kleene]>> {
        let cached = self
            .cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(sel)
            .cloned();
        if let Some(c) = cached {
            return Ok(c);
        }
        let p = self.properties.len();
        let n = self.size;
        let out: Vec<Kleene> = match sel {
            Selector::Everything => vec![Kleene::True; n],
            Selector::Nothing => vec![Kleene::False; n],
            Selector::Present(name) | Selector::Absent(name) => {
                self.get_property(name)?;
                let c = self.prop_index[&**name];
                let want_present = matches!(sel, Selector::Present(_));
                (0..n)
                    .map(|r| {
                        if (self.codes[r * p + c] != NA) == want_present {
                            Kleene::True
                        } else {
                            Kleene::False
                        }
                    })
                    .collect()
            }
            Selector::Trait(t) => {
                self.get_property(&t.property)?;
                let c = self.prop_index[&*t.property];
                (0..n)
                    .map(|r| match self.codes[r * p + c] {
                        NA => Kleene::Unknown,
                        x if x == t.code as i16 => Kleene::True,
                        _ => Kleene::False,
                    })
                    .collect()
            }
            Selector::IsIn { property, names } => {
                let prop = self.get_property(property)?;
                let hits: Vec<i16> = names
                    .iter()
                    .filter_map(|n| prop.code_of(n))
                    .map(|c| c as i16)
                    .collect();
                let c = self.prop_index[&**property];
                (0..n)
                    .map(|r| match self.codes[r * p + c] {
                        NA => Kleene::Unknown,
                        x if hits.contains(&x) => Kleene::True,
                        _ => Kleene::False,
                    })
                    .collect()
            }
            Selector::And(l, r) => {
                let (a, b) = (self.eval(l)?, self.eval(r)?);
                a.iter().zip(b.iter()).map(|(x, y)| x.and(*y)).collect()
            }
            Selector::Or(l, r) => {
                let (a, b) = (self.eval(l)?, self.eval(r)?);
                a.iter().zip(b.iter()).map(|(x, y)| x.or(*y)).collect()
            }
            Selector::Not(i) => self.eval(i)?.iter().map(|x| x.not()).collect(),
        };
        let arc: Arc<[Kleene]> = Arc::from(out);
        self.cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(sel.clone(), arc.clone());
        Ok(arc)
    }

    /// Rows where `sel` is Kleene-true, as a boolean mask.
    pub fn mask(&self, sel: &Selector) -> Result<Vec<bool>> {
        Ok(self.kleene(sel)?.iter().map(|k| k.is_true()).collect())
    }

    /// Ascending indices of rows where `sel` is Kleene-true.
    pub fn select(&self, sel: &Selector) -> Result<Vec<u32>> {
        Ok(self
            .kleene(sel)?
            .iter()
            .enumerate()
            .filter(|(_, k)| k.is_true())
            .map(|(i, _)| i as u32)
            .collect())
    }

    /// The single row matching `sel`, or an error.
    pub fn select_one(&self, sel: &Selector) -> Result<u32> {
        let idx = self.select(sel)?;
        if idx.len() != 1 {
            return Err(TaxonomyError::SelectOneCount {
                sel: sel.py_repr(),
                found: idx.len(),
            });
        }
        Ok(idx[0])
    }

    /// One entry per trait in code order (empty ones included): rows with that trait.
    pub fn partition(&self, prop: PropRef<'_>) -> Result<Vec<(Trait, Vec<u32>)>> {
        let resolved = self.resolve(prop)?;
        let col = self.col(self.prop_index[resolved.name()]);
        Ok((0..resolved.n_traits())
            .map(|code| {
                let rows = col
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| **c == code as i16)
                    .map(|(r, _)| r as u32)
                    .collect();
                (resolved.trait_by_code(code).expect("code in range"), rows)
            })
            .collect())
    }

    /// Groups of rows for each existing combination of `props`' traits, ordered
    /// lexicographically by code (first property most significant); rows lacking any of
    /// `props` are omitted.
    pub fn group_by(&self, props: &[PropRef<'_>]) -> Result<Groups> {
        if props.is_empty() {
            return Err(TaxonomyError::GroupByEmpty);
        }
        let resolved: Vec<&Property> = props
            .iter()
            .map(|p| self.resolve(*p))
            .collect::<Result<_>>()?;
        let cols: Vec<Vec<i16>> = resolved
            .iter()
            .map(|p| self.col(self.prop_index[p.name()]))
            .collect();
        let mut map: BTreeMap<Vec<i16>, Vec<u32>> = BTreeMap::new();
        for r in 0..self.size {
            if cols.iter().all(|c| c[r] != NA) {
                map.entry(cols.iter().map(|c| c[r]).collect())
                    .or_default()
                    .push(r as u32);
            }
        }
        Ok(Groups(
            map.into_iter()
                .map(|(key, rows)| {
                    let traits = key
                        .iter()
                        .zip(&resolved)
                        .map(|(&c, p)| p.trait_by_code(c as usize).expect("code in range"))
                        .collect();
                    (traits, rows)
                })
                .collect(),
        ))
    }

    /// Dense product-map group ids (see `propertydata.group_ids` in summer4).
    pub fn group_ids(&self, props: &[PropRef<'_>]) -> Result<GroupIds> {
        if props.is_empty() {
            return Err(TaxonomyError::GroupByEmpty);
        }
        let resolved: Vec<Property> = props
            .iter()
            .map(|p| self.resolve(*p).cloned())
            .collect::<Result<_>>()?;
        let cols: Vec<Vec<i16>> = resolved
            .iter()
            .map(|p| self.col(self.prop_index[p.name()]))
            .collect();
        group_ids_from_columns(resolved, &cols, self.size)
    }

    #[cfg(test)]
    pub(crate) fn cache_len(&self) -> usize {
        self.cache.lock().unwrap().len()
    }
}

impl Clone for PropertyMap {
    /// Copies the table with an empty query cache.
    fn clone(&self) -> Self {
        PropertyMap {
            properties: self.properties.clone(),
            codes: self.codes.clone(),
            size: self.size,
            history: self.history.clone(),
            parent_row: self.parent_row.clone(),
            prop_index: self.prop_index.clone(),
            cache: Mutex::new(HashMap::new()),
        }
    }
}

impl PartialEq for PropertyMap {
    fn eq(&self, other: &Self) -> bool {
        self.properties == other.properties
            && self.history == other.history
            && self.codes == other.codes
            && self.parent_row == other.parent_row
    }
}
impl Eq for PropertyMap {}

impl Hash for PropertyMap {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.properties.hash(state);
        self.history.hash(state);
        self.codes.hash(state);
        self.parent_row.hash(state);
    }
}

impl fmt::Display for PropertyMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<&str> = self.properties.iter().map(|p| p.name()).collect();
        write!(
            f,
            "PropertyMap(n={}, properties={})",
            self.size,
            crate::pyrepr::tuple_repr(&names)
        )?;
        for i in 0..self.size.min(20) {
            write!(f, "\n  {i:>4}  {}", self.label(i))?;
        }
        if self.size > 20 {
            write!(f, "\n  ... ({} more)", self.size - 20)?;
        }
        Ok(())
    }
}

impl fmt::Debug for PropertyMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_copy_has_empty_cache() {
        let state = Property::new("state", ["S", "I", "R"]).unwrap();
        let pm = PropertyMap::from_property(&state);
        pm.select(&state.sel("I").unwrap()).unwrap();
        assert_eq!(pm.cache_len(), 1);
        let clone = pm.clone();
        assert!(clone == pm);
        assert_eq!(clone.cache_len(), 0);
    }
}
