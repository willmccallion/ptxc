//! `TokenId`: a token as a language model numbers it.

/// A token's place in a model's vocabulary.
// NOTE: vocabularies number from 0, but ONNX models take ids as i64, so
// that is what an id holds.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct TokenId(i64);

impl TokenId {
    /// The token numbered `id`.
    pub const fn new(id: i64) -> Self {
        Self(id)
    }

    /// Its number.
    pub const fn get(self) -> i64 {
        self.0
    }
}
