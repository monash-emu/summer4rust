//! Ports of summer4 `test_properties.py` and `test_property_hashable.py`.
mod common;

use common::prop;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use summer4_taxonomy::{Property, PyExc, Selector, TaxonomyError, Trait};

fn hash_of<T: Hash>(t: &T) -> u64 {
    let mut h = DefaultHasher::new();
    t.hash(&mut h);
    h.finish()
}

#[test]
fn test_property_assigns_codes_in_order() {
    let age = prop("age", &["0-4", "5-9", "10+"]);
    assert_eq!(
        age.trait_named("0-4").unwrap(),
        Trait {
            property: "age".into(),
            name: "0-4".into(),
            code: 0
        }
    );
    assert_eq!(age.trait_named("10+").unwrap().code, 2);
}

#[test]
fn test_getitem_single_and_multi() {
    let age = prop("age", &["0-4", "5-9", "10+"]);
    assert_eq!(
        age.sel("0-4").unwrap(),
        Selector::Trait(Trait {
            property: "age".into(),
            name: "0-4".into(),
            code: 0
        })
    );
    assert_eq!(
        age.isin(&["0-4", "10+"]).unwrap(),
        Selector::IsIn {
            property: "age".into(),
            names: vec!["0-4".into(), "10+".into()].into_boxed_slice()
        }
    );
    assert_eq!(
        age.isin(&["0-4", "5-9"]).unwrap(),
        Selector::is_in("age", &["0-4", "5-9"]).unwrap()
    );
}

#[test]
fn test_present_and_absent() {
    let age = prop("age", &["0-4", "5-9"]);
    assert_eq!(age.present(), Selector::Present("age".into()));
    assert_eq!(age.absent(), Selector::Absent("age".into()));
}

fn err_of(name: &str, traits: &[&str]) -> TaxonomyError {
    Property::new(name, traits.iter().copied()).unwrap_err()
}

#[test]
fn test_empty_name_raises() {
    let e = err_of("", &["a"]);
    assert_eq!(e, TaxonomyError::EmptyPropertyName);
    assert!(e.to_string().contains("non-empty"));
    assert_eq!(e.py_exc(), PyExc::ValueError);
}

#[test]
fn test_non_identifier_name_raises() {
    for n in ["age@dest", "age-band"] {
        let e = err_of(n, &["young", "old"]);
        assert!(matches!(e, TaxonomyError::NotIdentifier { .. }));
        assert!(e.to_string().contains("identifier"));
    }
    assert_eq!(
        err_of("age-band", &["a"]).to_string(),
        "Property name 'age-band' must be a Python identifier (cannot contain '@' or other non-identifier characters)."
    );
}

#[test]
fn test_empty_traits_raises() {
    let e = err_of("age", &[]);
    assert_eq!(e, TaxonomyError::NoTraits { name: "age".into() });
    assert_eq!(
        e.to_string(),
        "Property 'age' must have at least one trait."
    );
}

#[test]
fn test_duplicate_traits_raise() {
    let e = err_of("age", &["young", "young"]);
    assert!(matches!(e, TaxonomyError::DuplicateTraits { .. }));
    assert_eq!(e.to_string(), "Property 'age' has duplicate traits.");
}

#[test]
fn test_empty_trait_name_raises() {
    let e = err_of("age", &["young", ""]);
    assert!(matches!(e, TaxonomyError::EmptyTraitName { .. }));
    assert_eq!(e.to_string(), "Property 'age' has an empty trait name.");
}

#[test]
fn test_unknown_trait_raises() {
    let age = prop("age", &["0-4", "5-9"]);
    let e = age.sel("old").unwrap_err();
    assert_eq!(e.py_exc(), PyExc::KeyError);
    assert_eq!(
        e.to_string(),
        "Unknown trait 'old' for property 'age'. Known: ['0-4', '5-9']"
    );
    let e = age.isin(&["0-4", "old"]).unwrap_err();
    assert!(matches!(e, TaxonomyError::UnknownTrait { .. }));
    assert!(e.to_string().contains("old"));
}

#[test]
fn test_empty_isin_raises() {
    let age = prop("age", &["0-4"]);
    let e = age.isin::<&str>(&[]).unwrap_err();
    assert_eq!(
        e.to_string(),
        "Property 'age'.isin() requires at least one trait."
    );
}

#[test]
fn test_equal_properties_are_equal() {
    let a = prop("age", &["0-4", "5-9"]);
    let b = prop("age", &["0-4", "5-9"]);
    assert_eq!(a, b);
    assert_eq!(
        hash_of(&a.trait_named("0-4").unwrap()),
        hash_of(&b.trait_named("0-4").unwrap())
    );
}

#[test]
fn test_list_and_tuple_built_properties_are_equal_and_hash_alike() {
    let from_vec = Property::new("focus", vec!["low", "high"]).unwrap();
    let from_array = Property::new("focus", ["low", "high"]).unwrap();
    assert_eq!(from_vec, from_array);
    assert_eq!(hash_of(&from_vec), hash_of(&from_array));
    let mut m = std::collections::HashMap::new();
    m.insert(from_vec, 1);
    assert_eq!(m[&from_array], 1);
}

#[test]
fn test_traits_from_any_iterable() {
    let p = Property::new("age", (0..3).map(|i| format!("a{i}"))).unwrap();
    let names: Vec<&str> = p.traits().iter().map(|t| &**t).collect();
    assert_eq!(names, ["a0", "a1", "a2"]);
}
