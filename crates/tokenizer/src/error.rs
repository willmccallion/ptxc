//! Why a tokenizer cannot be read, or text cannot be encoded.

use ptxc_core::TokenId;
use thiserror::Error;

/// A `tokenizer.json` ptxc cannot use, or a token it does not have.
#[derive(Debug, Error)]
pub enum TokenizerError {
    /// A file that is not JSON, or of a kind of tokenizer ptxc does not have.
    #[error("not a byte-level BPE tokenizer ptxc reads: {0}")]
    File(#[from] serde_json::Error),
    /// A pattern splitting text otherwise than Qwen's.
    #[error("text split by the pattern {0} is not supported")]
    Pattern(String),
    /// A token of the vocabulary that is not written in GPT-2's characters
    /// for bytes.
    #[error("the token {0:?} is not written in characters for bytes")]
    Spelling(String),
    /// A merge of, or into, tokens the vocabulary does not have.
    #[error("the merge of {0:?} and {1:?} names tokens the vocabulary does not have")]
    Merge(String, String),
    /// A vocabulary without a token for one of the 256 bytes.
    #[error("the vocabulary has no token for the byte {0:#04x}")]
    Byte(u8),
    /// Two tokens numbered alike, or a number past the count of tokens.
    #[error("the vocabulary numbers {0:?} {1}, which is taken or out of range")]
    Number(String, i64),
    /// A token the vocabulary does not have.
    #[error("the vocabulary has no token {}", .0.get())]
    NoToken(TokenId),
}
