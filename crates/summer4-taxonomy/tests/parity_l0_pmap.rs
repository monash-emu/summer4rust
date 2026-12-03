//! L0 parity: rebuild each reference model's `PropertyMap` and compare with summer4's exports.
//!
//! Skips (with a message) when `parity/refs/models/` is absent. Exporter keys used (see
//! `parity/README.md`):
//! - `meta.json`: `properties` = `[{name, traits}]`, `compartments` = `[label]`;
//! - `arrays.npz`: `L0.pmap.codes` (int16, size x p), `L0.pmap.parent_row` (int32, size;
//!   absent when `None`).
//!
//! The exporter does not record the stratification history, so each step's `where` selector is
//! reconstructed from the exported codes (an `Or` of exact row descriptions of the matched
//! rows), then the replayed map is compared with the export.
mod common;

use ndarray::{Array1, Array2, OwnedRepr};
use ndarray_npy::NpzReader;
use std::collections::BTreeSet;
use std::fs::File;
use std::path::PathBuf;
use summer4_taxonomy::{Property, PropertyMap, Selector};

fn models_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../parity/refs/models")
}

/// Selector that is Kleene-true on exactly the rows of `pm` whose codes are in `matched`
/// (each over the first `i` columns).
fn row_selector(props: &[Property], matched: &BTreeSet<Vec<i16>>, i: usize) -> Selector {
    let mut out: Option<Selector> = None;
    for row in matched {
        let mut term: Option<Selector> = None;
        for (j, &c) in row.iter().enumerate().take(i) {
            let leaf = if c < 0 {
                props[j].absent()
            } else {
                props[j].sel(&props[j].traits()[c as usize]).unwrap()
            };
            term = Some(match term {
                None => leaf,
                Some(t) => t & leaf,
            });
        }
        let term = term.unwrap();
        out = Some(match out {
            None => term,
            Some(o) => o | term,
        });
    }
    out.unwrap_or(Selector::Nothing)
}

/// `json` with bare `NaN` / `Infinity` / `-Infinity` tokens outside strings replaced by `null`.
/// Python's `json.dump` writes them (P9's rolling warm-up rows). A copy of
/// `summer4_parity::npz::nulls_for_non_finite`: summer4-parity depends on this crate.
fn nulls_for_non_finite(json: &str) -> String {
    let b = json.as_bytes();
    let mut out = String::with_capacity(json.len());
    let (mut i, mut in_str) = (0, false);
    while i < b.len() {
        if in_str {
            if b[i] == b'\\' {
                out.push(b[i] as char);
                i += 1;
            } else if b[i] == b'"' {
                in_str = false;
            }
        } else if b[i] == b'"' {
            in_str = true;
        } else if let Some(n) = ["-Infinity", "Infinity", "NaN"]
            .iter()
            .find(|t| json[i..].starts_with(**t))
            .map(|t| t.len())
        {
            out.push_str("null");
            i += n;
            continue;
        }
        let ch = json[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn check_case(dir: &std::path::Path) {
    let case = dir.file_name().unwrap().to_string_lossy().to_string();
    let meta: serde_json::Value = serde_json::from_str(&nulls_for_non_finite(
        &std::fs::read_to_string(dir.join("meta.json")).unwrap(),
    ))
    .unwrap();
    let props: Vec<Property> = meta["properties"]
        .as_array()
        .unwrap_or_else(|| panic!("{case}: meta.properties missing"))
        .iter()
        .map(|p| {
            Property::new(
                p["name"].as_str().unwrap(),
                p["traits"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|t| t.as_str().unwrap().to_string()),
            )
            .unwrap()
        })
        .collect();
    let labels: Vec<String> = meta["compartments"]
        .as_array()
        .unwrap_or_else(|| panic!("{case}: meta.compartments missing"))
        .iter()
        .map(|l| l.as_str().unwrap().to_string())
        .collect();

    let mut npz = NpzReader::new(File::open(dir.join("arrays.npz")).unwrap()).unwrap();
    let codes: Array2<i16> = npz
        .by_name::<OwnedRepr<i16>, _>("L0.pmap.codes")
        .unwrap_or_else(|e| panic!("{case}: L0.pmap.codes: {e}"));
    let has_parent = npz
        .names()
        .unwrap()
        .iter()
        .any(|n| n.trim_end_matches(".npy") == "L0.pmap.parent_row");
    let parent: Option<Array1<i32>> = has_parent.then(|| {
        npz.by_name::<OwnedRepr<i32>, _>("L0.pmap.parent_row")
            .unwrap_or_else(|e| panic!("{case}: L0.pmap.parent_row: {e}"))
    });
    assert_eq!(codes.ncols(), props.len(), "{case}: columns");

    // Replay the stratifications.
    let rows: Vec<Vec<i16>> = codes.outer_iter().map(|r| r.to_vec()).collect();
    let mut pm = PropertyMap::from_property(&props[0]);
    for i in 1..props.len() {
        let prefix = |r: &Vec<i16>| r[..i].to_vec();
        let matched: BTreeSet<Vec<i16>> = rows.iter().filter(|r| r[i] >= 0).map(prefix).collect();
        let current: BTreeSet<Vec<i16>> = (0..pm.size())
            .map(|r| (0..i).map(|c| pm.code(r, c)).collect())
            .collect();
        let where_ = (matched != current).then(|| row_selector(&props, &matched, i));
        pm = pm.stratify(&props[i], where_.as_ref()).unwrap();
    }

    let flat: Vec<i16> = rows.iter().flatten().copied().collect();
    assert_eq!(pm.codes(), &flat[..], "{case}: codes");
    match parent {
        Some(p) => {
            let p: Vec<u32> = p.iter().map(|&x| x as u32).collect();
            assert_eq!(pm.parent_row().unwrap(), &p[..], "{case}: parent_row");
        }
        None => assert!(pm.parent_row().is_none(), "{case}: parent_row"),
    }
    assert_eq!(pm.labels(), labels, "{case}: labels");
}

#[test]
fn parity_l0_pmap() {
    let root = models_dir();
    if !root.is_dir() {
        eprintln!("skipping parity_l0_pmap: {} is absent", root.display());
        return;
    }
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.join("meta.json").is_file())
        .collect();
    dirs.sort();
    if dirs.is_empty() {
        eprintln!("skipping parity_l0_pmap: no cases under {}", root.display());
        return;
    }
    for d in dirs {
        check_case(&d);
    }
}
