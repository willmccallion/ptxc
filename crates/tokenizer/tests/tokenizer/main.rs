//! Tests of `ptxc-tokenizer` against Hugging Face's `tokenizers`.

#![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

mod encoding;
mod file;
mod streaming;
mod wikitext;

use ptxc_core::TokenId;
use ptxc_tokenizer::Tokenizer;
use serde::Deserialize;
use serde::de::DeserializeOwned;

/// The first merges of Qwen3's tokenizer, and a merge across each place the
/// cases' texts are split.
const SMALL: &str = include_str!("../golden/tokenizer.json");

/// What `tokenizers` makes of texts and tokens by [`SMALL`].
#[derive(Deserialize)]
struct Cases {
    encoded: Vec<Case>,
    decoded: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    text: String,
    tokens: Vec<i64>,
}

fn small() -> Tokenizer {
    Tokenizer::from_json(SMALL.as_bytes()).unwrap()
}

fn cases() -> Cases {
    parsed(include_str!("../golden/cases.json"))
}

fn parsed<T: DeserializeOwned>(json: &str) -> T {
    serde_json::from_str(json).unwrap()
}

fn numbers(tokens: &[TokenId]) -> Vec<i64> {
    tokens.iter().map(|token| token.get()).collect()
}
