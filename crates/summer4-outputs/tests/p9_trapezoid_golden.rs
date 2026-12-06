//! Card X0 (spec cumulative-outputs.md section 6.6): golden capture of today's P9 trapezoid
//! behaviour, recorded on the untouched base before any cumulative card merges.
//!
//! * `record_p9_trapezoid_golden` (ignored): writes `tests/fixtures/p9_trapezoid_golden.json`
//!   with, per case and L5 point, the log-likelihood, its gradient and the `cases_<g>` outputs,
//!   every value as its bit pattern in hex.
//! * `p9_trapezoid_matches_golden`: skips (with a message) when the fixture or the refs are
//!   absent, or when the fixture was recorded on another `os`/`arch`; otherwise recomputes every
//!   value and asserts it bitwise, printing the first difference.

mod common;
#[path = "common/p9.rs"]
mod p9;

use std::path::PathBuf;

use serde_json::{Map, Value, json};
use summer4_outputs::Problem;
use summer4_parity::p9::GROUP_NAMES;

const CASES: [&str; 2] = ["P9_linear", "P9_smooth"];

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/p9_trapezoid_golden.json")
}

fn hex(x: f64) -> String {
    format!("{:016x}", x.to_bits())
}

/// The golden record of L5 point `i` of `c`: `point`, `ll`, `grad` and `outputs`.
fn capture_point(c: &mut p9::P9Case, p: &Problem, i: usize) -> Value {
    let point = c.points[i].clone();
    let theta = c.row("L5.theta", i);
    let ll = p.log_likelihood(&theta).unwrap().value;
    let (_, grad, _) = p.log_likelihood_and_grad(&theta).unwrap();
    let ev = p.evaluate(&theta).unwrap();
    let mut outputs = Map::new();
    for g in GROUP_NAMES {
        let key = format!("cases_{g}");
        let out = ev
            .outputs
            .get(key.as_str())
            .unwrap_or_else(|| panic!("{key} missing"));
        let bits: Vec<String> = out.values.iter().map(|x| hex(*x)).collect();
        outputs.insert(key, json!(bits));
    }
    json!({
        "point": point,
        "ll": hex(ll),
        "grad": grad.iter().map(|x| hex(*x)).collect::<Vec<_>>(),
        "outputs": outputs,
    })
}

/// The first leaf where `got` and `want` differ, as a path with both values.
fn first_diff(path: &str, got: &Value, want: &Value) -> Option<String> {
    match (got, want) {
        (Value::Object(a), Value::Object(b)) => {
            for (k, v) in a {
                let w = b.get(k).unwrap_or(&Value::Null);
                if let Some(d) = first_diff(&format!("{path}.{k}"), v, w) {
                    return Some(d);
                }
            }
            None
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return Some(format!("{path}: length {} vs golden {}", a.len(), b.len()));
            }
            a.iter()
                .zip(b)
                .enumerate()
                .find_map(|(i, (x, y))| first_diff(&format!("{path}[{i}]"), x, y))
        }
        _ => (got != want).then(|| format!("{path}: got {got} vs golden {want}")),
    }
}

#[test]
#[ignore]
fn record_p9_trapezoid_golden() {
    let mut cases = Map::new();
    for case in CASES {
        let mut c = p9::load(case).unwrap_or_else(|| panic!("{case}: refs absent, cannot record"));
        let p = c.problem(c.spec.clone());
        let rows: Vec<Value> = (0..c.points.len())
            .map(|i| capture_point(&mut c, &p, i))
            .collect();
        cases.insert(case.to_string(), Value::Array(rows));
    }
    let doc = json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "cases": cases,
    });
    let path = fixture_path();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap() + "\n").unwrap();
    println!("recorded {}", path.display());
}

#[test]
fn p9_trapezoid_matches_golden() {
    // Bitwise goldens are only comparable on the machine type that recorded them, so other
    // platforms skip; S4_REQUIRE_GOLDEN=1 turns every skip into a failure.
    let require = std::env::var_os("S4_REQUIRE_GOLDEN").is_some();
    let skip = |why: String| {
        assert!(!require, "S4_REQUIRE_GOLDEN is set but {why}");
        eprintln!("skipping: {why}");
    };
    let path = fixture_path();
    let Ok(text) = std::fs::read_to_string(&path) else {
        skip(format!("{} is absent", path.display()));
        return;
    };
    let golden: Value = serde_json::from_str(&text).unwrap();
    if golden["os"] != std::env::consts::OS || golden["arch"] != std::env::consts::ARCH {
        skip("the fixture was recorded on another os/arch".to_string());
        return;
    }
    for case in CASES {
        let Some(mut c) = p9::load(case) else {
            skip(format!("the P9 references for {case} are not present"));
            continue;
        };
        let p = c.problem(c.spec.clone());
        let recorded = golden["cases"][case]
            .as_array()
            .unwrap_or_else(|| panic!("{case} missing from the fixture"));
        assert!(!recorded.is_empty(), "{case} has no recorded points");
        assert_eq!(
            recorded.len(),
            c.points.len(),
            "{case}: recorded point count differs"
        );
        for (i, rec) in recorded.iter().enumerate() {
            let got = capture_point(&mut c, &p, i);
            if let Some(d) = first_diff(case, &got, rec) {
                panic!("P9 trapezoid differs from golden: {d}");
            }
        }
    }
}
