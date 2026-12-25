//! `TextStream`: the text of tokens as they come.

use crate::error::TokenizerError;
use crate::tokenizer::Tokenizer;
use ptxc_core::TokenId;

/// The text of a sequence of tokens, given out as soon as it is whole: a
/// character's bytes can be split between tokens.
#[derive(Debug)]
pub struct TextStream<'t> {
    tokenizer: &'t Tokenizer,
    /// The bytes of a character whose last has not come.
    unfinished: Vec<u8>,
}

impl<'t> TextStream<'t> {
    /// A stream of `tokenizer`'s tokens, none of which has come.
    pub const fn new(tokenizer: &'t Tokenizer) -> Self {
        Self { tokenizer, unfinished: Vec::new() }
    }

    /// The text that `token` finishes. Bytes that are part of no character
    /// give U+FFFD, as `tokenizers` decodes them.
    pub fn push(&mut self, token: TokenId) -> Result<String, TokenizerError> {
        self.unfinished.extend_from_slice(self.tokenizer.bytes(token)?);
        let whole = self.unfinished.len() - unfinished_length(&self.unfinished);
        let text = String::from_utf8_lossy(&self.unfinished[..whole]).into_owned();
        let _ = self.unfinished.drain(..whole);
        Ok(text)
    }

    /// What is left once no more tokens come: U+FFFD for a character whose
    /// last byte never did, or nothing.
    pub fn finish(self) -> String {
        String::from_utf8_lossy(&self.unfinished).into_owned()
    }
}

/// The bytes at the end of `bytes` that begin a character but do not end it.
fn unfinished_length(bytes: &[u8]) -> usize {
    bytes.utf8_chunks().last().map_or(0, |chunk| {
        let invalid = chunk.invalid();
        let is_begun = std::str::from_utf8(invalid).is_err_and(|error| error.error_len().is_none());
        if is_begun { invalid.len() } else { 0 }
    })
}
