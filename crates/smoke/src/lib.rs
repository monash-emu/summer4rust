//! Placeholder crate proving the build loop; removed once real crates land.

/// Returns the crate's name, so the smoke test has something to check.
pub fn name() -> &'static str {
    "summer4rust"
}

#[cfg(test)]
mod tests {
    #[test]
    fn builds_and_runs() {
        assert_eq!(super::name(), "summer4rust");
    }
}
