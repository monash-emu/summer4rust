//! Three-valued (Kleene) logic, encoded as summer4's `int8` `-1 / 0 / 1`.

/// A Kleene truth value.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
#[repr(i8)]
pub enum Kleene {
    /// Definitely false.
    False = -1,
    /// Unknown (the property does not apply to the compartment).
    Unknown = 0,
    /// Definitely true.
    True = 1,
}

impl Kleene {
    /// Kleene AND (minimum).
    pub fn and(self, o: Kleene) -> Kleene {
        self.min(o)
    }
    /// Kleene OR (maximum).
    pub fn or(self, o: Kleene) -> Kleene {
        self.max(o)
    }
    /// Kleene NOT (negation; Unknown stays Unknown).
    #[allow(clippy::should_implement_trait)]
    pub fn not(self) -> Kleene {
        match self {
            Kleene::False => Kleene::True,
            Kleene::Unknown => Kleene::Unknown,
            Kleene::True => Kleene::False,
        }
    }
    /// True only for [`Kleene::True`].
    pub fn is_true(self) -> bool {
        self == Kleene::True
    }
    /// The `int8` encoding used by summer4.
    pub fn as_i8(self) -> i8 {
        self as i8
    }
}
