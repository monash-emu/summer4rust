//! Python `repr` helpers for error messages.

use summer4_taxonomy::tuple_repr;

/// Python `repr(float)`: shortest round-trip digits, `1.0` for integral values, exponent form
/// below 1e-4 or from 1e16 (`1e-08`, `1e+16`), `inf`, `-inf`, `nan`.
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0.0".into()
        } else {
            "0.0".into()
        };
    }
    let a = x.abs();
    if (1e-4..1e16).contains(&a) {
        // Rust's `{:?}` uses positional form over exactly this range.
        format!("{x:?}")
    } else {
        // `{:e}` gives the shortest digits (`1e-8`, `1.5e16`); Python pads the exponent.
        let s = format!("{x:e}");
        let (m, e) = s.split_once('e').expect("exponent form");
        let e: i32 = e.parse().expect("exponent");
        let sign = if e < 0 { '-' } else { '+' };
        format!("{m}e{sign}{:02}", e.abs())
    }
}

/// Python `repr(list_of_float)`: `[0.0, 0.5]`.
pub fn float_list_repr(xs: &[f64]) -> String {
    let items: Vec<String> = xs.iter().map(|&x| float_repr(x)).collect();
    format!("[{}]", items.join(", "))
}

/// Python `repr` of a tuple of ints: `(61,)`, `(61, 3)`, `()`.
pub fn shape_repr(shape: &[usize]) -> String {
    match shape.len() {
        1 => format!("({},)", shape[0]),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Python `repr` of a tuple of dim names: `('time', 'group')`.
pub fn dims_repr<S: AsRef<str>>(dims: &[S]) -> String {
    tuple_repr(dims)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_match_python() {
        assert_eq!(float_repr(1.0), "1.0");
        assert_eq!(float_repr(1.5), "1.5");
        assert_eq!(float_repr(0.1), "0.1");
        assert_eq!(float_repr(1e-8), "1e-08");
        assert_eq!(float_repr(1e16), "1e+16");
        assert_eq!(float_repr(1.5e300), "1.5e+300");
        assert_eq!(float_repr(1e15), "1000000000000000.0");
        assert_eq!(float_repr(-2.0), "-2.0");
        assert_eq!(float_repr(0.0), "0.0");
        assert_eq!(float_list_repr(&[0.0, 0.5]), "[0.0, 0.5]");
        assert_eq!(shape_repr(&[61]), "(61,)");
        assert_eq!(shape_repr(&[]), "()");
        assert_eq!(shape_repr(&[61, 3]), "(61, 3)");
        assert_eq!(dims_repr(&["group"]), "('group',)");
        assert_eq!(dims_repr::<&str>(&[]), "()");
    }
}
