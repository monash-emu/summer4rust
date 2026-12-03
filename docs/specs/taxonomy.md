# Spec: `crates/summer4-taxonomy`

Status: implementation spec, 2026-12-03. Implements plan lane 1c. Source of truth for semantics:
summer4 v0.3.0a6 (D8). All summer4 references are repo-relative paths in summer4.

Not blocked by D1–D3. Adopts break **B7** (separate `Selector` / `EdgeSelector` types) and
**B11** (`Result` errors carrying summer4's exception class and message).

## 1. Crate

```toml
[package]
name = "summer4-taxonomy"
edition.workspace = true
rust-version.workspace = true
license.workspace = true

[dependencies]
thiserror = "2"
indexmap = "2"
unicode-ident = "1"          # Python str.isidentifier()
serde = { version = "1", features = ["derive", "rc"], optional = true }

[features]
serde = ["dep:serde"]

[dev-dependencies]
serde_json = "1"
ndarray = "0.16"
ndarray-npy = { version = "0.9", default-features = false, features = ["npz"] }
proptest = "1"
```

Modules (one file each under `src/`): `lib.rs` (re-exports), `property.rs`, `selector.rs`,
`kleene.rs`, `pmap.rs`, `edges.rs`, `error.rs`, `pyrepr.rs`. No `unsafe`. Everything public is
`Send + Sync`.

## 2. Types and functions

### 2.1 `pyrepr.rs` — Python `repr` formatting for error messages

Error messages must equal summer4's, which embed Python `repr`s.

```rust
pub fn str_repr(s: &str) -> String;            // Python repr(str)
pub fn list_repr<S: AsRef<str>>(xs: &[S]) -> String;   // ['a', 'b']   ([] when empty)
pub fn tuple_repr<S: AsRef<str>>(xs: &[S]) -> String;  // ('a', 'b'), ('a',), ()
```

`str_repr`: quote with `'` unless the string contains `'` and no `"`, then `"`. Escape `\\`, the
chosen quote, `\n`, `\r`, `\t`; other chars with `char::is_control()` as `\xNN` (≤ 0xFF) or
`\uNNNN`. Everything else verbatim (Python leaves printable non-ASCII as is).

### 2.2 `property.rs`

```rust
#[derive(Clone)]
pub struct Property(Arc<PropertyInner>);
struct PropertyInner { name: Arc<str>, traits: Box<[Arc<str>]>, index: HashMap<Arc<str>, u16> }

impl Property {
    pub fn new<N, I, T>(name: N, traits: I) -> Result<Property, TaxonomyError>
        where N: Into<Arc<str>>, I: IntoIterator<Item = T>, T: Into<Arc<str>>;
    pub fn name(&self) -> &str;
    pub fn traits(&self) -> &[Arc<str>];
    pub fn n_traits(&self) -> usize;
    pub fn code_of(&self, trait_name: &str) -> Option<u16>;
    pub fn trait_named(&self, name: &str) -> Result<Trait, TaxonomyError>;      // summer4 Property.trait
    pub fn sel(&self, name: &str) -> Result<Selector, TaxonomyError>;           // Property[name]
    pub fn isin<S: AsRef<str>>(&self, names: &[S]) -> Result<Selector, TaxonomyError>; // Property[a, b] / isin
    pub fn present(&self) -> Selector;
    pub fn absent(&self) -> Selector;
}
impl PartialEq/Eq/Hash for Property  // by (name, traits) only — summer4 dataclass eq, `_index` compare=False
impl fmt::Debug  // Property(name='state', traits=('S', 'I', 'R'))

#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Trait { pub property: Arc<str>, pub name: Arc<str>, pub code: u16 }
```

Validation order in `Property::new` (`src/summer4/properties.py:21-34`), first failure wins:
empty name → name not an identifier → no traits → any empty trait name → duplicate traits.
Identifier = Python `str.isidentifier()`: first char `_` or `unicode_ident::is_xid_start`, the rest
`unicode_ident::is_xid_continue`. Codes are `0..n` in declaration order; `n ≤ i16::MAX`
(else `TooManyTraits`, Rust-only). `isin` rejects an empty list, then unknown names (first unknown,
`properties.py:105-111`), and does not reject duplicates (summer4's `IsIn.__post_init__` does,
so `Selector::is_in` below does).

summer4's `Property._mangled` (`@`-names for edge tables) is **not ported**: `EdgeMap` (§2.6)
evaluates edge selectors without a doubled table. The string-traits `TypeError`
(`properties.py:11-18`) is a Python-binding check only (the Rust signature cannot receive it).

### 2.3 `selector.rs`

```rust
#[derive(Clone, PartialEq, Eq, Hash)]
pub enum Selector {
    Trait(Trait),
    IsIn { property: Arc<str>, names: Box<[Arc<str>]> },   // names, not codes: resolved per map
    Present(Arc<str>),
    Absent(Arc<str>),
    Everything,
    Nothing,
    And(Box<Selector>, Box<Selector>),
    Or(Box<Selector>, Box<Selector>),
    Not(Box<Selector>),
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub enum EdgeSelector {                       // B7
    Source(Selector),
    Dest(Selector),
    Everything,
    Nothing,
    And(Box<EdgeSelector>, Box<EdgeSelector>),
    Or(Box<EdgeSelector>, Box<EdgeSelector>),
    Not(Box<EdgeSelector>),
}

/// `where=` of an adjustment: either kind (B7). Polarity of the compartment form is decided by
/// summer4-model (source by default; see expr-model-tape spec).
#[derive(Clone, PartialEq, Eq, Hash)]
pub enum FlowWhere { Compartment(Selector), Edge(EdgeSelector) }

impl Selector {
    pub fn everything() -> Self; pub fn nothing() -> Self;
    pub fn is_in<S: AsRef<str>>(property: &str, names: &[S]) -> Result<Self, TaxonomyError>;
    pub fn values(&self) -> BTreeSet<Arc<str>>;      // flows/join.py:154 selector_values
    pub fn properties(&self) -> BTreeSet<Arc<str>>;  // flows/join.py:173 selector_properties
    pub fn py_repr(&self) -> String;
}
impl EdgeSelector { pub fn py_repr(&self) -> String; }
impl From<Trait> for Selector;
impl<R: Into<Selector>> BitAnd<R> for Selector / Trait   → Selector::And(l, r)
impl<R: Into<Selector>> BitOr<R>  for Selector / Trait   → Selector::Or(l, r)
impl Not for Selector / Trait                             → Selector::Not
impl BitAnd/BitOr<EdgeSelector> for EdgeSelector; impl Not for EdgeSelector
```

- Operators build nodes verbatim; no simplification (`Everything & x` stays an `And`). Equality is
  structural (`test_operators_build_and_or_not`).
- `is_in` errors: empty → `IsInEmpty`; duplicates → `IsInDuplicate` (`selectors.py:54-58`).
- `values()`: `Trait`/`IsIn` contribute their property; `Present`/`Absent`/`Everything`/`Nothing`
  nothing; `And`/`Or`/`Not` union. `properties()`: like `values()` but `Present`/`Absent` also
  contribute.
- `py_repr` reproduces Python dataclass reprs, recursively:
  `Trait(property='state', name='S', code=0)`, `IsIn(property='age', names=('a', 'b'))`,
  `Present(property='x')`, `Absent(property='x')`, `Everything()`, `Nothing()`,
  `And(left=…, right=…)`, `Or(left=…, right=…)`, `Not(inner=…)`, `Source(inner=…)`,
  `Dest(inner=…)`. Strings via `str_repr`.
- No `bool` conversion exists (summer4's `__bool__` `TypeError` is Python-only).
- With feature `serde`: internally tagged `#[serde(tag = "kind")]`, variant names as above, fields
  `property`, `name`, `code`, `names`, `left`, `right`, `inner`
  (e.g. `{"kind":"Trait","property":"state","name":"S","code":0}`). This is the format proposed
  to the exporter lane for `meta.json`; **to be confirmed with the exporter**.

### 2.4 `kleene.rs`

```rust
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
#[repr(i8)]
pub enum Kleene { False = -1, Unknown = 0, True = 1 }
impl Kleene {
    pub fn and(self, o: Kleene) -> Kleene;  // min
    pub fn or(self, o: Kleene) -> Kleene;   // max
    pub fn not(self) -> Kleene;             // negation
    pub fn is_true(self) -> bool;
    pub fn as_i8(self) -> i8;
}
```

### 2.5 `pmap.rs`

```rust
pub const NA: i16 = -1;

#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Stratification { pub property: Property, pub where_: Option<Selector> }
impl Stratification { pub fn apply(&self, pmap: &PropertyMap) -> Result<PropertyMap, TaxonomyError>; }

pub struct PropertyMap {
    properties: Vec<Property>,
    codes: Box<[i16]>,                 // row-major, size × n_properties, NA = absent
    history: Vec<Stratification>,
    parent_row: Option<Box<[u32]>>,    // summer4 int32
    prop_index: HashMap<Arc<str>, usize>,
    cache: Mutex<HashMap<Selector, Arc<[Kleene]>>>,
}

/// A property argument given by name or by value (summer4's `Property | str`).
pub enum PropRef<'a> { Name(&'a str), Prop(&'a Property) }
impl<'a> From<&'a str> for PropRef<'a>; impl<'a> From<&'a Property> for PropRef<'a>;

pub struct Groups(pub Vec<(Vec<Trait>, Vec<u32>)>);   // ordered; group_by result
pub struct GroupIds { pub ids: Vec<i32>, pub n_groups: usize, pub props: Vec<Property> }
```

| Method | Semantics (summer4 source) |
|---|---|
| `new(properties, codes: Vec<i16>, history, parent_row) -> Result<Self>` | `propertymap.py:114-139`: unique names (`DuplicatePropertyNames`), `codes.len() % p == 0` and column count (`CodesColumns`), `parent_row.len() == size` (`ParentRowLength`). Rust-only extra check: each code in `-1..n_traits` (`InvalidCode`). |
| `from_property(&Property) -> Self` | rows = traits, codes `0..n`, no history, `parent_row = None` (`:142`) |
| `from_properties(&[Property]) -> Result<Self>` | empty → `FromPropertiesEmpty`; else `from_property(p0)` then `stratify(p_i, None)` (`:149`) |
| `size()`, `len()`, `n_properties()`, `properties()`, `codes()`, `code(row, col)`, `history()`, `parent_row() -> Option<&[u32]>` | accessors |
| `get_property(&str) -> Result<&Property>` | `UnknownProperty { name, known }` (`:172`) |
| `resolve(PropRef) -> Result<&Property>` | by name, or by value with equal traits else `PropertyTraitsMismatch` (`:336-345`) |
| `column_index(PropRef) -> Result<usize>`, `column(PropRef) -> Result<Vec<i16>>` | `:179-185` |
| `label(row) -> String`, `labels() -> Vec<String>` | `"{prop}={trait}"` for each non-NA column in property order, joined with `"_"` (`:187-194`). These are the compartment display names (also used by outputs, `src/summer4/results/output.py:79`). |
| `to_dicts() -> Vec<Vec<(Arc<str>, Arc<str>)>>` | per row, `(property, trait)` for non-NA columns, property order (`:311`) |
| `stratify(&Property, Option<&Selector>) -> Result<Self>` | see algorithm below (`:205-233`) |
| `take(&[u32]) -> Result<Self>` | rows gathered, same properties and history, `parent_row = idx` (`:235-248`); out of range → `IndexOutOfRange` |
| `validate_selector(&Selector) -> Result<()>` | `:347-380`, rules below |
| `kleene(&Selector) -> Result<Arc<[Kleene]>>` | validate, then evaluate with cache (`:382-423`) |
| `mask(&Selector) -> Result<Vec<bool>>`, `select(&Selector) -> Result<Vec<u32>>` | `kleene == True`; select ascending (`:250-257`) |
| `select_one(&Selector) -> Result<u32>` | count ≠ 1 → `SelectOneCount { sel: sel.py_repr(), found }` (`:259`) |
| `partition(PropRef) -> Result<Vec<(Trait, Vec<u32>)>>` | one entry per trait in code order, **including empty**, rows ascending where column == code (`:266-277`) |
| `group_by(&[PropRef]) -> Result<Groups>` | algorithm below (`:279-305`) |
| `group_ids(&[PropRef]) -> Result<GroupIds>` | dense product-map ids (`src/summer4/jax/propertydata.py:31-39`), below |
| `product_map(&[Property]) -> Result<PropertyMap>` (free fn) | `from_property(p0).stratify(p1)…` (`propertydata.py:23`); first property slowest |
| `Clone` | copies the table, **empty cache** (summer4 `copy()`, `:196`) |
| `PartialEq/Eq/Hash` | properties, history, codes, parent_row (`:425-441`); cache excluded |
| `Display` | `PropertyMap(n={size}, properties=('a', 'b'))` then up to 20 lines `format!("  {i:>4}  {label}")`, then `  ... ({k} more)` (`:443-451`) |

**`stratify(prop, where_)`** — must reproduce `np.repeat` row order exactly:

```
if prop.name ∈ prop_index → Err(AlreadyOnMap)
matched[r] = where_.map_or(true, |w| kleene(w)?[r] == True)     // validates w first
k = prop.n_traits()
for r in 0..size:                                // output rows in this order
    if matched[r]: for c in 0..k: push row (codes[r] ++ [c as i16]), parent r
    else:                         push row (codes[r] ++ [NA]),       parent r
properties += prop; history += Stratification(prop, where_.cloned()); parent_row = Some(parents)
```

**`validate_selector(sel)`** (recursive, first error in left-to-right order):
`And`/`Or` both sides; `Not` inner; `Everything`/`Nothing` ok; `Present(p)`/`Absent(p)` →
`get_property(p)`; `IsIn{p,names}` → `get_property(p)`, then all unknown names collected in order
→ `UnknownTraits { unknown, property, known }`; `Trait(t)` → `get_property(t.property)`, then
`t.name` must be a trait with code `t.code`, else `TraitMismatch { trait_repr, property }`.

**Evaluation** (`propertymap.py:392-423`), per row, `col` = the property's column:

| Selector | Value |
|---|---|
| `Everything` / `Nothing` | `True` / `False` |
| `Present(p)` / `Absent(p)` | two-valued: `col != NA` → True/False; `Absent` the reverse |
| `Trait(t)` | `NA` → Unknown; `== t.code` → True; else False |
| `IsIn{p, names}` | `NA` → Unknown; code ∈ codes(names) → True; else False |
| `And` / `Or` / `Not` | `min` / `max` / negation of the children's (cached) arrays |

Cache: look up under the lock, release it, evaluate (children recurse through `kleene`), insert.
Never hold the lock across recursion.

**`group_by(props)`**: empty → `GroupByEmpty`. Resolve each. Rows where every column is present;
distinct code tuples sorted lexicographically (first property most significant; `np.unique` +
`lexsort(unique.T[::-1])` give exactly this order); each group's members ascending. Keys are
`Vec<Trait>`. No present rows → empty `Groups`.

**`group_ids(props)`**: empty → `GroupByEmpty` (Rust-only; summer4's `sum_by()` with no props sums
everything and is handled by callers). Duplicate names → `SumByRepeats { names }`
(`propertydata.py:170`). `sizes[i] = n_traits`; `id[r] = Σ_i code_i · Π_{j>i} sizes[j]` (row-major
`ravel_multi_index`) if all codes present, else `-1`; `n_groups = Π sizes`. Group `g`'s traits are
row `g` of `product_map(props)`.

### 2.6 `edges.rs`

summer4 stores an edge map as a doubled `PropertyMap` with `@source`/`@dest` columns
(`src/summer4/flows/edges.py:237-316`). Rust stores the endpoints and evaluates directly; the
results are identical (proof sketch in the table below).

```rust
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Side { Source, Dest }
impl FromStr for Side   // "source" | "dest", else InvalidSide (edges.py:198)

#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct EdgeRoles { pub bound: BTreeSet<Arc<str>>, pub free: BTreeSet<Arc<str>>,
    pub dest_only: BTreeSet<Arc<str>>, pub src_only: BTreeSet<Arc<str>>, pub paired: BTreeSet<Arc<str>> }

#[derive(Clone)]
pub struct EdgeMap {
    pmap: Arc<PropertyMap>,
    src_idx: Option<Arc<[u32]>>,
    dest_idx: Option<Arc<[u32]>>,
    roles: EdgeRoles,
}
impl EdgeMap {
    pub fn from_indices(pmap: Arc<PropertyMap>, src_idx: Option<Vec<u32>>, dest_idx: Option<Vec<u32>>,
                        roles: EdgeRoles) -> Result<Self, TaxonomyError>;
    pub fn n_edges(&self) -> usize;
    pub fn pmap(&self) -> &Arc<PropertyMap>;
    pub fn src_idx(&self) -> Option<&[u32]>; pub fn dest_idx(&self) -> Option<&[u32]>;
    pub fn roles(&self) -> &EdgeRoles;
    pub fn validate(&self, sel: &EdgeSelector) -> Result<(), TaxonomyError>;
    pub fn kleene(&self, sel: &EdgeSelector) -> Result<Vec<Kleene>, TaxonomyError>;
    pub fn mask(&self, sel: &EdgeSelector) -> Result<Vec<bool>, TaxonomyError>;
    pub fn mask_from_bools(&self, mask: Vec<bool>) -> Result<Vec<bool>, TaxonomyError>;
    pub fn select(&self, sel: &EdgeSelector) -> Result<Vec<u32>, TaxonomyError>;
    pub fn moves_mask(&self, prop: PropRef) -> Result<Vec<bool>, TaxonomyError>;
    pub fn side_codes(&self, prop: PropRef, side: Side) -> Result<Vec<i16>, TaxonomyError>;
    pub fn group_ids(&self, props: &[PropRef], side: Side) -> Result<GroupIds, TaxonomyError>;
    pub fn labels(&self) -> Vec<String>;
}
```

- `from_indices`: both `None` → `EdgeMapNoIndices`; lengths differ → `EdgeMapLengthMismatch`
  (`edges.py:270-275`); index ≥ `pmap.size()` → `IndexOutOfRange`.
- `validate`: `Source(s)`/`Dest(s)` → `pmap.validate_selector(s)`; combinators recurse;
  `Everything`/`Nothing` ok (`edges.py:326-343`).
- `kleene` per edge `e`:

| EdgeSelector | Value | Why it equals summer4 |
|---|---|---|
| `Everything` / `Nothing` | True / False | not gated (`edges.py:122`) |
| `Source(s)`, `src_idx` present | `pmap.kleene(s)[src_idx[e]]` | renamed columns are the gathered codes |
| `Source(s)`, `src_idx` absent | `Unknown.and(k_absent(s))` for every edge | gate `@source=yes` on an all-NA column is Unknown (`edges.py:80-98`) |
| `Dest(s)` | same with `dest_idx` | |
| `And` / `Or` / `Not` | min / max / negation | |

  `k_absent(s)` = `s` evaluated on a row where every property is NA: `Trait`/`IsIn` → Unknown,
  `Present` → False, `Absent` → True, `Everything` → True, `Nothing` → False, combinators as usual.
  Validation still runs on the absent side. Check: `test_source_dest_kleene_table`
  (`tests/test_flows.py:718`).
- `mask_from_bools`: length ≠ `n_edges` → `MaskShape { shape: "(len,)", n_edges }` (`edges.py:352`).
- `moves_mask(p)`: `pmap.get_property` first (KeyError); true where both endpoints exist, both
  codes present and differ (`edges.py:364-371`).
- `side_codes(p, side)`: the column gathered at the side's index; all `NA` if that side is absent.
- `group_ids(props, side)`: as `PropertyMap::group_ids` over `side_codes` (`edges.py:181-224`,
  `sum_by_edge`). Unknown property message uses summer4's mangled table names:
  `Unknown property 'age@dest'. Known: ['state@source', 'state@dest', …, '@source', '@dest']`
  (per pmap property `p`: `p@source`, `p@dest`; then the two markers).
- `labels()` (`edges.py:162-178`): `src = pmap.label(src_idx[e])`, `dest = pmap.label(dest_idx[e])`;
  no source → `"-> {dest}"`; no dest → `"{src} ->"`; else `"{src} -> {dest}"`.

### 2.7 `error.rs`

```rust
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PyExc { ValueError, KeyError, TypeError, IndexError }

#[derive(thiserror::Error, Clone, PartialEq, Debug)]
pub enum TaxonomyError { … }
impl TaxonomyError { pub fn py_exc(&self) -> PyExc; }
```

`{x!r}` below means `str_repr(x)`; `{xs:list}`/`{xs:tuple}` mean `list_repr`/`tuple_repr`. The
`#[error]` text is the message **exactly**.

| Variant (fields) | Py | Message | Source |
|---|---|---|---|
| `EmptyPropertyName` | ValueError | `Property name must be a non-empty string.` | `properties.py:23` |
| `NotIdentifier{name}` | ValueError | `Property name {name!r} must be a Python identifier (cannot contain '@' or other non-identifier characters).` | `:25` |
| `NoTraits{name}` | ValueError | `Property {name!r} must have at least one trait.` | `:30` |
| `EmptyTraitName{name}` | ValueError | `Property {name!r} has an empty trait name.` | `:32` |
| `DuplicateTraits{name}` | ValueError | `Property {name!r} has duplicate traits.` | `:34` |
| `TooManyTraits{name, n}` | ValueError | `Property {name!r} has {n} traits; at most 32767 are supported.` | Rust-only |
| `UnknownTrait{property, trait_name, known}` | KeyError | `Unknown trait {trait_name!r} for property {property!r}. Known: {known:list}` | `:91`, `:109` |
| `PropertyIsInEmpty{property}` | ValueError | `Property {property!r}.isin() requires at least one trait.` | `:106` |
| `IsInEmpty` | ValueError | `IsIn requires at least one trait name.` | `selectors.py:56` |
| `IsInDuplicate{names}` | ValueError | `IsIn has duplicate trait names: {names:tuple}.` | `:58` |
| `DuplicatePropertyNames{names}` | ValueError | `Property names must be unique, got {names:list}.` | `propertymap.py:117` |
| `CodesColumns{cols, props}` | ValueError | `codes has {cols} columns but {props} properties.` | `:123` |
| `ParentRowLength{len, n}` | ValueError | `parent_row length {len} does not match {n} compartments.` | `:130` |
| `InvalidCode{row, property, code}` | ValueError | `code {code} in row {row} is out of range for property {property!r}.` | Rust-only |
| `FromPropertiesEmpty` | ValueError | `from_properties requires at least one property.` | `:152` |
| `UnknownProperty{name, known}` | KeyError | `Unknown property {name!r}. Known: {known:list}` | `:177` |
| `PropertyTraitsMismatch{name, registered, given}` | ValueError | `Property {name!r} is registered with traits {registered:tuple}, not {given:tuple}.` | `:341` |
| `AlreadyOnMap{name}` | ValueError | `Property {name!r} is already on this map.` | `:212` |
| `SelectOneCount{sel, found}` | ValueError | `Expected exactly one compartment for {sel}, found {found}.` (`sel` is a `py_repr`) | `:263` |
| `UnknownTraits{unknown, property, known}` | KeyError | `Unknown trait(s) {unknown:list} for property {property!r}. Known: {known:list}` | `:367` |
| `TraitMismatch{trait_repr, property}` | ValueError | `Trait {trait_repr} does not match registered property {property!r}.` | `:374` |
| `GroupByEmpty` | ValueError | `group_by requires at least one property.` | `:287` |
| `SumByRepeats{names}` | ValueError | `sum_by() repeats a property: {names:list}.` | `propertydata.py:171` |
| `EdgeSelectorOnCompartments` | TypeError | `Source()/Dest() select flow edges, not compartments` | `propertymap.py:378` (raised by the Python converter) |
| `CompartmentSelectorOnEdges{type_name}` | TypeError | `{type_name} is a compartment selector; on a flow it must be wrapped in Source(...) or Dest(...).` | `edges.py:126` (Python converter) |
| `NestedEdgeSelector` | TypeError | `Source()/Dest() cannot be nested inside Source()/Dest().` | `edges.py:75` (Python converter) |
| `InvalidSide{side}` | ValueError | `side must be 'source' or 'dest', got {side!r}.` | `edges.py:199` |
| `EdgeMapNoIndices` | ValueError | `EdgeMap requires at least one of src_idx or dest_idx.` | `edges.py:271` |
| `EdgeMapLengthMismatch{src, dest}` | ValueError | `src_idx length {src} does not match dest_idx length {dest}.` | `:273` |
| `MaskShape{shape, n_edges}` | ValueError | `Boolean mask shape {shape} does not match n_edges {n_edges}.` | `:354` |
| `IndexOutOfRange{index, size}` | IndexError | `index {index} is out of bounds for axis 0 with size {size}` | NumPy's message |

The three `TypeError` variants marked "Python converter" are unreachable from typed Rust (B7); the
`summer4-py` converter from Python selector objects to `Selector`/`EdgeSelector` raises them.

## 3. Tests

Unit tests in `src/*` `#[cfg(test)]`; ports and parity in `tests/`. Each ported test keeps its
summer4 name.

### 3.1 Ports (`tests/port_properties.rs`, `port_selectors.rs`, `port_propertymap.rs`, `port_edges.rs`)

| summer4 test (`tests/…`) | Rust assertion |
|---|---|
| `test_properties.py::test_property_assigns_codes_in_order`, `test_getitem_single_and_multi`, `test_present_and_absent`, `test_empty_name_raises`, `test_non_identifier_name_raises`, `test_empty_traits_raises`, `test_duplicate_traits_raise`, `test_empty_trait_name_raises`, `test_unknown_trait_raises`, `test_empty_isin_raises`, `test_equal_properties_are_equal` | same assertions; errors compared by variant **and** full `to_string()` |
| `test_property_hashable.py::test_list_and_tuple_built_properties_are_equal_and_hash_alike`, `test_traits_from_any_iterable` | `Property::new` from `Vec`, array and iterator are equal and hash alike |
| `test_selectors.py::test_kleene_not_truth_table`, `test_kleene_and_or_truth_tables` | on `Kleene` (all 9 pairs) |
| `test_selectors.py::test_operators_build_and_or_not`, `test_everything_and_nothing`, `test_selectors_are_hashable`, `test_source_and_dest_compose` | operator structure; `HashMap<Selector,_>` lookup by an equal rebuilt selector |
| `test_propertymap.py::test_from_property_one_row_per_trait` … `test_mask_matches_select` (all of lines 19–180), `test_repr_contains_size_and_labels`, `test_mismatched_property_traits_raise`, `test_len_matches_size`, `test_from_properties_is_fully_crossed`, `test_from_properties_empty_raises`, `test_public_column_accessors`, `test_equal_maps_share_hash`, `test_take_gathers_rows_and_sets_parent_row`, `test_take_hash_differs_by_subset`, `test_take_composes_with_partition_and_to_frame` (without the frame part) | same index lists and parent rows |
| `test_propertymap.py::test_query_cache_reuses_result` | second `kleene()` returns an `Arc` that is `ptr_eq` to the first |
| `test_propertymap.py::test_copy_has_empty_cache` | clone equals original; clone's cache empty (`#[cfg(test)]` accessor) |
| `test_taxonomy_properties.py` (7 hypothesis tests) | `proptest` with the same generator as `tests/helpers/strategies.py` (2–4 properties `p{i}`, 2–4 traits each, property `i ≥ 1` partial on `p{i-1}`'s first trait with probability ½); 60 cases |
| `test_flows.py::test_selector_properties_and_values` | `Selector::properties()` / `values()` |
| `test_flows.py::test_edgemap_labels_demangle` | `EdgeMap::from_indices(pm, [0], [3])` on SIR×age(3) → `["state=S_age=0-4 -> state=I_age=0-4"]` |
| `test_flows.py::test_source_dest_kleene_table` | build the three edge maps by hand: transition S→I with `src=select(S)`, `dest=select(I)`; exit `src=0..9`, no dest; entry `dest=select(S)`, no src; same assertions |
| `test_flows.py::test_select_moves_mask` | hand-built S→I edges on SIR×age: `moves_mask(state)` all true, `moves_mask(age)` all false, `select(Source(age["0-4"]))` has 1 edge |

Not ported: `test_taxonomy_modules_do_not_import_jax`, `test_rebuilt_map_hits_jit_cache` (B12),
`test_to_frame_uses_null_for_absent` (polars, Python layer), `test_selector_bool_raises`,
`test_and_with_non_selector_is_notimplemented`, `test_string_traits_are_rejected`,
`test_mangled_*`, `test_source_dest_rejected_on_compartment_map` (type-level in Rust; the Python
binding ports them).

### 3.2 New Rust tests

1. `stratify_row_order_matches_np_repeat`: SIR, stratify `severity` where `I`, then `age(3)`
   unconditionally: codes equal a hand-written 12×3 table; `parent_row` of the second step is
   `[0,0,0,1,1,1,2,2,2,3,3,3]`.
2. `group_by_order_lexicographic`: on SIR×age(3)×sev(where I), `group_by([age, state])` keys are
   in `(age, state)` lexicographic code order; members ascending.
3. `group_ids_ravel`: `group_ids([state, age])` on SIR×age(3) is `0..9`; on a ragged map, absent
   rows are `-1`; `n_groups == 9`.
4. `edge_absent_side_semantics`: for each leaf kind `s`, `Source(s)` on an entry map equals
   `Unknown.and(k_absent(s))` (table in §2.6).
5. `error_messages_exact`: one assertion per `TaxonomyError` variant comparing `to_string()` to
   the literal message with Python reprs (e.g. `UnknownProperty` →
   `Unknown property 'age'. Known: ['state']`), and `py_exc()`.
6. `pyrepr_str`: `str_repr("a'b") == "\"a'b\""`, `str_repr("a\"b'") == "'a\"b\\''"`,
   `tuple_repr(&["a"]) == "('a',)"`.
7. `send_sync`: `fn assert<T: Send + Sync>()` for `PropertyMap`, `EdgeMap`, `Selector`.

### 3.3 L0 parity (`tests/parity_l0_pmap.rs`)

For each case in `P1 P2 P3 P5 P6 P7` with `parity/refs/models/<case>/` present (skip with an
`eprintln!` when the directory is missing; fail when present but malformed):

1. Rebuild the map from `meta.json`: `pmap.properties` (first property → `from_property`) and
   `pmap.history` (each `{property, where}` applied with `stratify`). **Key names to be confirmed
   with the exporter**; proposed: `meta["pmap"]["properties"] = [{"name", "traits"}]`,
   `meta["pmap"]["history"] = [{"property": name, "where": <selector JSON | null>}]`,
   `meta["pmap"]["labels"] = [str]`.
2. Compare exactly with `arrays.npz`: `pmap_codes` (int16, size × p) and `pmap_parent_row`
   (int32, size; absent key when `None`) — **array names to be confirmed with the exporter**.
3. `labels()` equals `meta["pmap"]["labels"]`.
4. For P5(b) (ragged stage × focus) also compare `select(focus.present())` with the exported
   `pmap_select_focus_present` if the exporter provides it (optional).

Edge arrays (`src_idx`, `dest_idx`, weights) are L0 checks of `summer4-model`, not this crate.

## 4. Break candidates and open questions

New break candidates (beyond B1–B18), for the maintainers:

- **N1 — `sum_by_edge` trusts a passed `Property`.** summer4 uses a `Property` object's own traits
  without checking them against the map (`src/summer4/flows/edges.py:202-204`), so a mismatched
  property silently mis-sizes the groups. Rust resolves through `PropRef` and raises
  `PropertyTraitsMismatch`. Minor; propose adopting.
- **N2 — stricter `PropertyMap::new`.** Rust validates code ranges (`InvalidCode`) and caps traits
  at 32 767 (`TooManyTraits`); summer4 does neither (int16 overflow is silent). Propose adopting.

Open questions:

1. Exporter key and array names (§3.3) and the selector JSON format (§2.3): confirm with lane 1b.
2. Should `Selector` keep `IsIn` by names (summer4) or resolve to codes at construction? This spec
   keeps names so an `IsIn` can outlive its `Property` value, as in summer4.
