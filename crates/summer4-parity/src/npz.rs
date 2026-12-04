//! Reading `parity/refs/models/<case>/{meta.json, arrays.npz}` (keys: `parity/README.md`).

use std::fs::File;
use std::path::PathBuf;

use ndarray::{Array2, OwnedRepr};
use ndarray_npy::NpzReader;

/// An open `arrays.npz` of a parity case.
pub type Npz = NpzReader<File>;

/// The directory of a parity case under `parity/refs/models`.
pub fn case_dir(case: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../parity/refs/models")
        .join(case)
}

/// The case's `meta.json` and arrays, or `None` (with a message) when the case is absent.
pub fn open_case(case: &str) -> Option<(serde_json::Value, Npz)> {
    let dir = case_dir(case);
    if !dir.is_dir() {
        eprintln!("skipping {case}: {} is absent", dir.display());
        return None;
    }
    let meta = read_meta(&dir);
    let npz = NpzReader::new(File::open(dir.join("arrays.npz")).unwrap()).unwrap();
    Some((meta, npz))
}

/// A case directory's `meta.json`.
///
/// Python's `json.dump` writes non-finite floats as bare `NaN` / `Infinity` (P9's
/// `l5_gradients.outputs.loss` is NaN: the rolling outputs' warm-up rows), which is not JSON;
/// they are read as null.
pub fn read_meta(dir: &std::path::Path) -> serde_json::Value {
    let text = nulls_for_non_finite(&std::fs::read_to_string(dir.join("meta.json")).unwrap());
    serde_json::from_str(&text).unwrap()
}

/// `json` with every bare `NaN`, `Infinity` and `-Infinity` token (outside strings) replaced by
/// `null`.
pub fn nulls_for_non_finite(json: &str) -> String {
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

/// Whether the archive holds the array `key`.
pub fn has(npz: &mut Npz, key: &str) -> bool {
    npz.names()
        .unwrap()
        .iter()
        .any(|n| n.trim_end_matches(".npy") == key)
}

/// An array of any rank, flattened row-major (`None` if absent).
pub fn get1<T: ndarray_npy::ReadableElement + Clone>(npz: &mut Npz, key: &str) -> Option<Vec<T>> {
    if !has(npz, key) {
        return None;
    }
    // Any rank (a hoisted scalar is stored 0-d), flattened row-major.
    let a: ndarray::ArrayD<T> = npz
        .by_name::<OwnedRepr<T>, _>(key)
        .unwrap_or_else(|e| panic!("{key}: {e}"));
    Some(a.iter().cloned().collect())
}

/// An `f64` array of any rank as `n` rows of its flattened trailing axes (`None` if absent).
pub fn get_rows(npz: &mut Npz, key: &str, n: usize) -> Option<Vec<Vec<f64>>> {
    if !has(npz, key) {
        return None;
    }
    let a: ndarray::ArrayD<f64> = npz
        .by_name::<OwnedRepr<f64>, _>(key)
        .unwrap_or_else(|e| panic!("{key}: {e}"));
    assert_eq!(a.shape()[0], n, "{key}: leading axis");
    Some(
        a.axis_iter(ndarray::Axis(0))
            .map(|r| r.iter().copied().collect())
            .collect(),
    )
}

/// A 2-d array as its rows (`None` if absent).
pub fn get2<T: ndarray_npy::ReadableElement + Clone>(
    npz: &mut Npz,
    key: &str,
) -> Option<Vec<Vec<T>>> {
    if !has(npz, key) {
        return None;
    }
    let a: Array2<T> = npz
        .by_name::<OwnedRepr<T>, _>(key)
        .unwrap_or_else(|e| panic!("{key}: {e}"));
    Some(a.outer_iter().map(|r| r.to_vec()).collect())
}
